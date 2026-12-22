#!/usr/bin/env python3
"""Stage 3.3 Task 1: verify corpus blocks do not overlap Speed+ calibration/eval token streams.

Exact longest common contiguous token substring per block against every calibration/eval
prompt entry (calib_64k.json, calib_prompts.json, eval_16k.json, eval_prompts.json) and
the raw eval-500K-tekken.txt stream, using a suffix automaton built on each block.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ENGINE_INCLUDE = SCRIPT_DIR.parents[1] / "engine" / "src" / "nemochonk"


class SAM:
    def __init__(self, seq: list[int]):
        self.next: list[dict[int, int]] = [{}]
        self.link: list[int] = [-1]
        self.length: list[int] = [0]
        last = 0
        for c in seq:
            cur = len(self.next)
            self.next.append({})
            self.length.append(self.length[last] + 1)
            self.link.append(0)
            p = last
            while p != -1 and c not in self.next[p]:
                self.next[p][c] = cur
                p = self.link[p]
            if p == -1:
                self.link[cur] = 0
            else:
                q = self.next[p][c]
                if self.length[p] + 1 == self.length[q]:
                    self.link[cur] = q
                else:
                    clone = len(self.next)
                    self.next.append(self.next[q].copy())
                    self.length.append(self.length[p] + 1)
                    self.link.append(self.link[q])
                    while p != -1 and self.next[p].get(c) == q:
                        self.next[p][c] = clone
                        p = self.link[p]
                    self.link[q] = self.link[cur] = clone
            last = cur

    def scan(self, seq: list[int]) -> tuple[int, int, int]:
        """Return (best_len, best_end, positions_ge_12)."""
        v = 0
        l = 0
        best = 0
        best_end = -1
        ge12 = 0
        for idx, c in enumerate(seq):
            while v and c not in self.next[v]:
                v = self.link[v]
                l = self.length[v]
            nxt = self.next[v].get(c)
            if nxt is not None:
                v = nxt
                l += 1
            else:
                v = 0
                l = 0
            if l > best:
                best = l
                best_end = idx + 1
            if l >= 12:
                ge12 += 1
        return best, best_end, ge12


def load_sets(cal_dir: Path, tekken: Path, tok_bin: Path):
    sets = []
    for name in ["calib_64k.json", "calib_prompts.json", "eval_16k.json", "eval_prompts.json"]:
        d = json.loads((cal_dir / name).read_text(encoding="utf-8"))
        for i, x in enumerate(d):
            sets.append((name, str(x.get("id", i)), x["ids"]))
    # concatenated prompt streams
    for name in ["calib_64k.json", "eval_16k.json"]:
        d = json.loads((cal_dir / name).read_text(encoding="utf-8"))
        sets.append((name, "CONCAT", [t for x in d for t in x["ids"]]))
    # raw eval text through the native tokenizer
    p = subprocess.run(
        [str(tok_bin), str(tekken), "plain"],
        input=(cal_dir / "eval-500K-tekken.txt").read_bytes(),
        capture_output=True, check=True,
    )
    sets.append(("eval-500K-tekken.txt", "FILE", json.loads(p.stdout)))
    return sets


def ensure_tokenizer(tok_src: Path, tok_bin: Path, engine_include: Path) -> None:
    if tok_bin.exists():
        return
    tok_bin.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "g++", "-O2", "-std=c++17", f"-I{engine_include}",
        str(tok_src), "-o", str(tok_bin),
    ], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Check corpus overlap with calibration/eval token streams.")
    ap.add_argument("--corpus", type=Path, default=Path("corpus.json"), help="Corpus JSON path")
    ap.add_argument("--calib-dir", type=Path, required=True,
                    help="Directory containing calibration/eval JSON files")
    ap.add_argument("--tekken", type=Path, required=True, help="Original tekken.json path")
    ap.add_argument("--out", type=Path, default=Path("overlap_check.json"), help="Report JSON output path")
    ap.add_argument("--tok-src", type=Path, default=SCRIPT_DIR / "tekken_tok.cpp",
                    help="Standalone tokenizer wrapper source")
    ap.add_argument("--tok-bin", type=Path,
                    default=Path(tempfile.gettempdir()) / "nemochonk_eval" / "tekken_tok",
                    help="Compiled tekken_tok binary (built on demand)")
    ap.add_argument("--engine-include", type=Path, default=DEFAULT_ENGINE_INCLUDE,
                    help="Directory containing nc_tekken.hpp")
    args = ap.parse_args()

    ensure_tokenizer(args.tok_src, args.tok_bin, args.engine_include)
    blocks = json.loads(args.corpus.read_text(encoding="utf-8"))
    sets = load_sets(args.calib_dir, args.tekken, args.tok_bin)
    report = {
        "reference_datasets": {},
        "blocks": [],
        "next_token_positions": {},
    }
    counts = {}
    for name, eid, ids in sets:
        key = name if eid == "FILE" else (name + " CONCAT" if eid == "CONCAT" else name + " entries")
        counts[key] = counts.get(key, 0) + len(ids)
    report["reference_datasets"] = {
        "files_checked": [
            "calib_64k.json (64 entries, Speed+ 64K calibration)",
            "calib_prompts.json (4 entries)",
            "eval_16k.json (16 entries, Speed+ 16K held-out eval)",
            "eval_prompts.json (3 entries)",
            "eval-500K-tekken.txt (raw text, native tokenizer plain)",
            "plus CONCAT streams for calib_64k/edit",
        ],
        "tokens_scanned": counts,
    }
    valid_pos = {}
    for b in blocks:
        ids = b["ids"]
        sam = SAM(ids)
        overall = {"max_common_run": 0, "where": None, "positions_ge_12": 0}
        per_dataset = {}
        for name, eid, cal_ids in sets:
            best, end, ge12 = sam.scan(cal_ids)
            cur = per_dataset.setdefault(name, {"max_common_run": 0, "entry": None})
            if best > cur["max_common_run"]:
                cur["max_common_run"] = best
                cur["entry"] = eid
            if best > overall["max_common_run"]:
                matched = cal_ids[end - best:end] if best else []
                try:
                    off = ids.index(matched[0]) if best else -1
                except ValueError:
                    off = -1
                overall = {
                    "max_common_run": best,
                    "where": f"{name}:{eid}",
                    "positions_ge_12": ge12,
                    "matched_ids": matched,
                    "block_offset": off,
                    "block_tokens": ids[off:off + best] if off >= 0 else ids[:best],
                }
            if ge12:
                per_dataset[name]["positions_ge_12"] = max(per_dataset[name].get("positions_ge_12", 0), ge12)
        valid_pos[b["name"]] = max(0, len(ids) - 1)
        report["blocks"].append({
            "name": b["name"],
            "n_tokens": len(ids),
            "valid_next_token_positions": len(ids) - 1,
            "max_common_run_with_calibration_or_eval": overall["max_common_run"],
            "overall_best": overall,
            "per_dataset_max_run": per_dataset,
        })
    report["next_token_positions"] = {
        "rule": "predict target ids[1..n-1] from logits at positions [0..n-2]; each block has n-1 valid positions",
        "per_block": valid_pos,
        "sum_per_block": sum(valid_pos.values()),
        "concatenated_blocks": sum(len(b["ids"]) for b in blocks) - 1,
        "all_blocks_valid": all(v > 0 for v in valid_pos.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
