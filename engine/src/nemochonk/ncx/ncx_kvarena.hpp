// ncx_kvarena.hpp - elastic KV cache: virtual address range reserved for the whole context, physical memory mapped as the
// context grows (2 MiB granules, CUDA VMM) and given back when it shrinks (nc-spark lane; NCX_ELASTIC_KV=1).
//
// The DSA layers keep K, V and the indexer key per token (bf16: 512 + 512 + 256 B x 8 layers = 10 KiB per token). A 1M-token
// context is 10 GiB, a 4K one 40 MiB: the arena maps only what the positions in use need, so the footprint follows the
// context in both directions (the shrink happens in reset()). The kernels see one contiguous pointer per tensor.
#pragma once
#include <cstddef>
namespace ncx {

// Shared by the arena and the VRAM planner: one KV region maps multiples of the VMM granule; ensure(tokens)
// grows a region at least 8 MiB past what is mapped (or to the token need), never past its full-context reservation.
inline size_t kv_arena_round_up(size_t n, size_t gran) {
    if (gran <= 1) return n;
    return ((n + gran - 1) / gran) * gran;
}
inline size_t kv_arena_region_target(size_t tokens, size_t bytes_per_token, size_t mapped, size_t reserved, size_t gran) {
    const size_t need = kv_arena_round_up(tokens * bytes_per_token, gran);
    if (need <= mapped) return mapped;
    const size_t grow = mapped + (8ull << 20);
    const size_t want = need > grow ? need : grow;
    const size_t target = kv_arena_round_up(want, gran);
    return target < reserved ? target : reserved;
}

}  // namespace ncx

#if defined(STRATA_USE_HIP)
// AMD: the CUDA driver VMM API is not available. HIP builds use ncx_elastic_hip.hpp (ElasticBuf, NCX_ELASTIC_KV=1, self-tested: off where the chunks alias,
// i.e. TheRock 10.2 on Windows); this stub keeps the engine code that talks to a KvArena compiling and always reports "unavailable".
namespace ncx {
class KvArena {
public:
    bool init(int, size_t) { return false; }
    size_t granule() const { return 0; }
    void* add(size_t) { return nullptr; }
    bool ensure(size_t) { return true; }
    void shrink(size_t) {}
    size_t mapped_bytes() const { return 0; }
    size_t reserved_bytes() const { return 0; }
    size_t growth_bytes(size_t) const { return 0; }
};
}  // namespace ncx
#else
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "nc_elastic.hpp"  // NcVmmApi (driver entry points resolved at run time, no -lcuda)

namespace ncx {

class KvArena {
public:
    struct Region {
        CUdeviceptr va = 0;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        size_t mapped = 0;
        struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
        std::vector<Chunk> chunks;
    };

    bool init(int dev, size_t max_tokens) {
        dev_ = dev;
        max_tokens_ = max_tokens;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        return gran_ != 0;
    }
    size_t granule() const { return gran_; }

    // reserve VA for one tensor of max_tokens x bytes_per_token; returns the device pointer (nothing mapped yet) or null
    void* add(size_t bytes_per_token) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.reserved = kv_arena_round_up(max_tokens_ * bytes_per_token, gran_);
        if (a.reserve(&r.va, r.reserved, gran_, 0, 0) != CUDA_SUCCESS) return nullptr;
        regions_.push_back(r);
        return (void*)r.va;
    }

    // map physical memory so that the first `tokens` rows of every tensor are backed; false when the GPU is out of memory
    bool ensure(size_t tokens) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            // grow in steps of at least 8 MiB (fewer driver calls), never past the reservation
            const size_t target = kv_arena_region_target(tokens, r.bytes_per_token, r.mapped, r.reserved, gran_);
            if (target <= r.mapped) continue;
            const size_t add = target - r.mapped;
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_;
            CUmemGenericAllocationHandle h;
            if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) return false;
            if (a.map(r.va + r.mapped, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); return false; }
            CUmemAccessDesc d{};
            d.location = prop.location;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (a.access(r.va + r.mapped, add, &d, 1) != CUDA_SUCCESS) { a.unmap(r.va + r.mapped, add); a.release(h); return false; }
            r.chunks.push_back({h, r.mapped, add});
            r.mapped = target;
        }
        return true;
    }

    // give back every chunk that lies wholly beyond the first `tokens` rows
    void shrink(size_t tokens) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                a.unmap(r.va + c.off, c.size);
                a.release(c.h);
                r.mapped = c.off;
            }
        }
    }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.mapped;
        return t;
    }
    // physical bytes ensure(tokens) would add now (0 when every region already covers the position)
    size_t growth_bytes(size_t tokens) const {
        size_t now = 0, target = 0;
        for (const auto& r : regions_) {
            now += r.mapped;
            target += kv_arena_region_target(tokens, r.bytes_per_token, r.mapped, r.reserved, gran_);
        }
        return target > now ? target - now : 0;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
private:
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    size_t max_tokens_ = 0, gran_ = 0;
    std::vector<Region> regions_;
};

}  // namespace ncx
#endif  // STRATA_USE_HIP
