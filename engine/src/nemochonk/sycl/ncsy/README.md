# ncsy: NemoChonk-Nano-95B-A7B on Intel Arc (SYCL / Level Zero)

SYCL runtime for `.strata v3.1` packs, written from the wire format and the model description. No ggml or llama.cpp code.

Build (oneAPI 2026.x, Windows or Linux; AOT for Battlemage):

    cmake -S engine/src/nemochonk/sycl/ncsy -B build-sycl -G Ninja -DCMAKE_CXX_COMPILER=icx -DNCSY_TARGETS=intel_gpu_bmg_g31
    cmake --build build-sycl

The target is `ncsy`; the output binary is `strata-nemochonk`.

Run (token ids in, token ids out; the tokenizer and chat template are not part of `ncsy`):

    python3 engine/src/nemochonk/sycl/ncsy/make_idx.py <pack manifest.json> Compact.idx   # flat index of the trunk tensors (manifest = Section 0 of the pack)
    ./build-sycl/strata-nemochonk --pack NemoChonk-Nano-95B-A7B-Compact.strata --idx Compact.idx --prompts prompts.txt --gen 64
    ./build-sycl/strata-nemochonk --pack ... --idx ... --prompts golden.txt --golden --dump out.bin     # teacher-forced top-64 + logsumexp of every position
    ./build-sycl/strata-nemochonk --pack ... --idx ... --speed 4096_32768 --speed-decode 64 --ctx 33000 --chunk 2048 --speed-tokens ids.txt
    ./build-sycl/strata-nemochonk --spills        # every kernel of the binary with its Level Zero spill size
    ./build-sycl/strata-nemochonk --bench-gemv / --bench-xmx / --selftest-topk         # kernel checks

`prompts.txt`: one prompt per line, `<name> <id> <id> ...`.

Memory: the trunk and as many routed experts as fit (hottest first by the pack's Section 2 prior) live in VRAM; the other experts sit in a pinned RAM
tier (what fits in available RAM minus 8 GiB) and are copied to a scratch slot when routed to; whatever is left is read from the mapped pack.
`--ctx` is the maximum context (KV cache is fp32, 20 KB per token), `--chunk` the prefill chunk (1024 to 2048; 4096 is a little faster).
