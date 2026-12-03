#!/usr/bin/env python3
"""M0 Task 06 (F2) analyzer: slice the 1 Hz counter capture and the S0
profiler JSONL by the recorded turn windows for one arm and emit an
analysis JSON. Steady state = turns 5..20 window (turn5 start .. turn20 end).

Usage: smoke-f2-analyze.py <results-dir> <arm>   # arm = A or B
Reads:  f2-arm<arm>-turns.jsonl, f2-arm<arm>-counters.csv,
        f2-arm<arm>-prof.jsonl, f2-arm<arm>-server.err, f2-arm<arm>-session.json
Writes: f2-arm<arm>-analysis.json (and prints it).
"""
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path


def parse_ts(s):
    return datetime.fromisoformat(s)


def pct(vals, q):
    if not vals:
        return None
    vs = sorted(vals)
    i = min(len(vs) - 1, max(0, int(round(q * (len(vs) - 1)))))
    return vs[i]


def stats(vals):
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None, "min": None}
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": pct(vals, 0.50),
        "p95": pct(vals, 0.95),
        "max": max(vals),
        "min": min(vals),
    }


def main():
    outdir = Path(sys.argv[1])
    arm = sys.argv[2]
    tag = f"f2-arm{arm}"

    turns = [json.loads(l) for l in (outdir / f"{tag}-turns.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    session = json.loads((outdir / f"{tag}-session.json").read_text(encoding="utf-8-sig"))

    counters = []
    with open(outdir / f"{tag}-counters.csv", newline="") as f:
        for row in csv.DictReader(f):
            counters.append({
                "ts": parse_ts(row["ts"]),
                "page_reads_sec": float(row["page_reads_sec"]),
                "disk_read_bytes_sec": float(row["disk_read_bytes_sec"]),
                "standby_normal_bytes": float(row["standby_normal_bytes"]),
                "available_bytes": float(row["available_bytes"]),
            })

    prof = []
    prof_path = outdir / f"{tag}-prof.jsonl"
    if prof_path.exists():
        prof = [json.loads(l) for l in prof_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]

    err = (outdir / f"{tag}-server.err").read_text(encoding="utf-8", errors="replace")
    preflight = [l for l in err.splitlines() if "moe_cache_preflight" in l]
    pool_lines = [l for l in err.splitlines() if "host_pool=DISABLED" in l or "report_host_expert_placement" in l]
    ring_lines = [l for l in err.splitlines() if "cold_ring=" in l]

    def prof_slice(t):
        a, b = t["prof_lines_start"], t["prof_lines_end"]
        rows = prof[a:b] if b > a else []
        return {
            "cycles": len(rows),
            "host_update_fill_ms_sum": sum(r.get("host_update_fill_ms", 0.0) for r in rows),
            "host_update_ms_sum": sum(r.get("host_update_ms", 0.0) for r in rows),
            "host_update_fill_ms_max": max((r.get("host_update_fill_ms", 0.0) for r in rows), default=0.0),
        }

    per_turn = []
    for t in turns:
        ps = prof_slice(t)
        per_turn.append({
            "turn": t["turn"],
            "tg": t["tg"],
            "prompt_n": t["prompt_n"],
            "prompt_per_second": t["prompt_per_second"],
            "predicted_n": t["predicted_n"],
            "stop_type": t["stop_type"],
            "elapsed_s": t["elapsed_s"],
            **ps,
        })

    t5 = next((t for t in turns if t["turn"] == 5), None)
    t20 = turns[-1]
    steady = None
    if t5:
        w0, w1 = parse_ts(t5["ts_start"]), parse_ts(t20["ts_end"])
        win = [c for c in counters if w0 <= c["ts"] <= w1]
        avail = [c["available_bytes"] for c in win]
        steady = {
            "window": [w0.isoformat(), w1.isoformat()],
            "disk_read_bytes_sec": stats([c["disk_read_bytes_sec"] for c in win]),
            "disk_read_mb_sec_mean": (sum(c["disk_read_bytes_sec"] for c in win) / len(win) / 1e6) if win else None,
            "page_reads_sec": stats([c["page_reads_sec"] for c in win]),
            "standby_normal_gib": stats([c["standby_normal_bytes"] / 2**30 for c in win]),
            "available_gib": stats([c["available_bytes"] / 2**30 for c in win]),
            "headroom_min_gib": (min(avail) / 2**30) if avail else None,
        }

    full_prof = {
        "cycles_total": len(prof),
        "host_update_fill_ms_sum": sum(r.get("host_update_fill_ms", 0.0) for r in prof),
        "host_update_ms_sum": sum(r.get("host_update_ms", 0.0) for r in prof),
        "host_update_fill_ms_max": max((r.get("host_update_fill_ms", 0.0) for r in prof), default=0.0),
    }

    analysis = {
        "arm": arm,
        "session": session,
        "turns_completed": len(turns),
        "turn1_prompt": next(({"prompt_n": t["prompt_n"], "prompt_per_second": t["prompt_per_second"],
                               "prompt_ms": t["prompt_ms"]} for t in turns if t["turn"] == 1), None),
        "steady_tg_turns5_20": [t["tg"] for t in turns if t["turn"] >= 5],
        "preflight_lines": preflight,
        "preflight_disabled_cache": any("disabling the MoE expert cache" in l for l in preflight),
        "pool_lines": pool_lines,
        "host_pool_disabled_line": any("host_pool=DISABLED" in l for l in pool_lines),
        "ring_lines": ring_lines,
        "steady_state": steady,
        "profiler_session": full_prof,
        "per_turn": per_turn,
    }
    out = outdir / f"{tag}-analysis.json"
    out.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(json.dumps({k: analysis[k] for k in
                      ("arm", "turns_completed", "turn1_prompt", "preflight_disabled_cache",
                       "host_pool_disabled_line", "steady_state", "profiler_session")}, indent=2))


if __name__ == "__main__":
    main()
