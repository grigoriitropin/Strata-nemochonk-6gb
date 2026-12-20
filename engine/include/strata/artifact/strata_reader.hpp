// include/strata/artifact/strata_reader.hpp - .strata header-frame types and constants (docs/FORMAT-SPEC.md §2)
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::artifact {

constexpr size_t STRATA_PAGE_SIZE = 4096;
constexpr size_t STRATA_PAGE_SIZE_16K = 16384;
constexpr size_t STRATA_TABLE_OFFSET_4K = 0x10;   // section table of the 4 KiB layout (every file up to 0.2.22)
constexpr size_t STRATA_TABLE_OFFSET_16K = 0x20;  // section table of the 16 KiB layout (strata_layout.hpp tells them apart)
constexpr uint16_t STRATA_NUM_SECTIONS = 6;

enum class StrataLayout : uint8_t {
    Page4K  = 0,  // table at 0x10, sections 4 KiB aligned, Section 3 exactly as long as its entries
    Page16K = 1,  // table at 0x20, sections 16 KiB aligned, Section 3 padded to 16 KiB
};

enum class StrataProfile : uint16_t {
    Tiered      = 0,
    Unified     = 1,
    EngramShard = 2,
};

#pragma pack(push, 1)
struct StrataSectionEntry {
    uint64_t file_offset;
    uint64_t byte_length;
    uint8_t  sha256[32];
    uint32_t section_id;
    uint32_t flags;
    uint64_t reserved;
};
static_assert(sizeof(StrataSectionEntry) == 64, "StrataSectionEntry must be 64 B");

struct StrataExpertEntry {
    uint16_t expert_id;
    uint8_t  gu_code_id;
    uint8_t  dn_code_id;
    uint16_t cluster_id;
    uint16_t flags;
    uint64_t body_offset;
    uint32_t body_bytes;
    uint32_t dn_offset;
    uint32_t aux_offsets[2];
};
static_assert(sizeof(StrataExpertEntry) == 32, "StrataExpertEntry must be 32 B");
#pragma pack(pop)

struct StrataHeader {
    uint32_t flags = 0;
    StrataProfile profile = StrataProfile::Tiered;
    uint16_t num_sections = 0;
    StrataLayout layout = StrataLayout::Page4K;
    uint32_t page_size = STRATA_PAGE_SIZE;                    // the alignment of the sections
    uint32_t section_table_offset = STRATA_TABLE_OFFSET_4K;   // where the 6 section entries start in the header frame
    uint16_t tile_layout_id = 0;                              // 16 KiB layout only: the u16 at 0x10, recorded, not interpreted
    StrataSectionEntry sections[STRATA_NUM_SECTIONS]{};
    uint8_t engram_shard_sha256[32]{};
};

}  // namespace strata::artifact
