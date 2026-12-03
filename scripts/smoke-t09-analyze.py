#!/usr/bin/env python3
"""M1 Task 09 (S2) smoke analyzer.

Reads a smoke-t09 turns JSONL + profiler JSONL pair and derives, per turn,
the MoE expert-cache access census from the profiler cycle deltas over the
turn's profiler line range:

    accesses = hits + colds + fills
    hit_rate = hits / accesses

`hits` and `colds` are exact per-cycle deltas in the profiler JSONL.
`fills` is not emitted as a count; it is estimated from `fill_mb` using the
mean per-table expert slice bytes of this model (gate 332800 + up 332800 +
down 384000 = 1049600 B per expert across the layer's three tables, mean
349866.67 B per fill). In steady turns fills are rare, so the estimate's
error contribution to the rate is negligible; the raw hits/colds are also
printed so the rate can be re-derived.

Usage: smoke-t09-analyze.py <turns.jsonl> <prof.jsonl>
"""
import json
import sys

MEAN_SLICE_BYTES = 1049600 / 3.0


def main() -> int:
    turns_path, prof_path = sys.argv[1], sys.argv[2]
    prof = []
    with open(prof_path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                prof.append(json.loads(line))
    turns = []
    with open(turns_path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                turns.append(json.loads(line))

    def turn_stats(rec):
        lo = int(rec.get("prof_lines_start") or 0)
        hi = int(rec.get("prof_lines_end") or 0)
        hits = colds = 0
        fill_mb = 0.0
        for cyc in prof[lo:hi]:
            hits += int(cyc.get("hits") or 0)
            colds += int(cyc.get("colds") or 0)
            fill_mb += float(cyc.get("fill_mb") or 0.0)
        fills = fill_mb * 1048576.0 / MEAN_SLICE_BYTES
        acc = hits + colds + fills
        return {
            "turn": rec["turn"],
            "hits": hits,
            "colds": colds,
            "fills_est": round(fills, 1),
            "hit_rate": (hits / acc) if acc > 0 else None,
            "tg": rec.get("tg"),
            "prompt_per_second": rec.get("prompt_per_second"),
            "sha256": rec.get("sha256"),
        }

    rows = [turn_stats(r) for r in turns]
    out = {"turns": rows}

    def window(ts, label):
        sel = [r for r in rows if r["turn"] in ts]
        hits = sum(r["hits"] for r in sel)
        colds = sum(r["colds"] for r in sel)
        fills = sum(r["fills_est"] for r in sel)
        acc = hits + colds + fills
        out[label] = {
            "hits": hits,
            "colds": colds,
            "fills_est": round(fills, 1),
            "hit_rate": (hits / acc) if acc > 0 else None,
        }

    window([2, 3, 4, 5], "turns_2_5")
    window(list(range(2, 11)), "turns_2_10")
    hashes = {r["sha256"] for r in rows if r["sha256"]}
    out["all_turn_hashes_identical"] = len(hashes) == 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
