#!/usr/bin/env python3
"""S9a harness analyzer: paired cold-restart determinism classification.

Reads the raw JSONL written by scripts/smoke-s9a.ps1 (one record per turn:
{session, turn, ts, sha256, response}) and classifies the OFF-vs-OFF pair.

Rules (from the Stage 0 baseline determinism record):
- Regime per session from turn-1 prompt-pass speed: fast >= 200 tok/s,
  slow <= 150 tok/s, otherwise indeterminate.
- Identity claims are only made within one regime. Divergent bytes across
  regimes classify CROSS-REGIME (inconclusive, not a failure).
- Within one regime, a first divergence that is a top-2 swap whose top-1/top-2
  logprob margin is <= 0.25 in both sessions is INSTRUMENT-NOISE. Anything
  else (margin > 0.25, non-top-2 change, pred_n == 1 anomaly, non-finite
  logits, unexpected graph aborts) is CONTROL-UNSTABLE.
- Every turn must carry the five S9a fields (finish_reason, stop_type,
  first_token_id, logits_finite, graph_aborts), and first_token_id must equal
  the first sampled token id from completion_probabilities.

Exit code: 0 for IDENTICAL / INSTRUMENT-NOISE / CROSS-REGIME, 1 otherwise.
"""
import json
import sys

MARGIN_MAX = 0.25
FIELDS = ["finish_reason", "stop_type", "first_token_id", "logits_finite", "graph_aborts"]


def regime(prompt_tps):
    if prompt_tps is None:
        return "indeterminate"
    if prompt_tps >= 200.0:
        return "fast"
    if prompt_tps <= 150.0:
        return "slow"
    return "indeterminate"


def top2(entry):
    tops = entry.get("top_logprobs") or []
    ids = [t["id"] for t in tops[:2]]
    margin = None
    if len(tops) >= 2:
        margin = tops[0]["logprob"] - tops[1]["logprob"]
    return ids, margin


def main():
    raw_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else None
    sessions = {}
    with open(raw_path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "response" in rec:
                sessions.setdefault(rec["session"], {})[rec["turn"]] = rec

    names = sorted(sessions)
    result = {"sessions": {}, "verdict": None, "details": []}
    if len(names) != 2:
        result["verdict"] = "FIELDS-MISSING"
        result["details"].append(f"expected 2 sessions, found {names}")
        return finish(result, out_path)

    regimes = {}
    for name in names:
        t1 = sessions[name].get(1)
        tps = None
        if t1:
            tps = (t1["response"].get("timings") or {}).get("prompt_per_second")
        regimes[name] = regime(tps)
        result["sessions"][name] = {"regime": regimes[name], "prompt_tps_turn1": tps}

    a_name, b_name = names
    turns = sorted(set(sessions[a_name]) & set(sessions[b_name]))
    if not turns:
        result["verdict"] = "FIELDS-MISSING"
        result["details"].append("no paired turns")
        return finish(result, out_path)

    unstable = []
    noise = []
    for t in turns:
        ra = sessions[a_name][t]["response"]
        rb = sessions[b_name][t]["response"]
        for tag, r in ((a_name, ra), (b_name, rb)):
            for fld in FIELDS:
                if r.get(fld) is None:
                    unstable.append(f"turn {t} {tag}: field {fld} missing/null")
            probs = r.get("completion_probabilities") or []
            if probs and r.get("first_token_id") is not None and r["first_token_id"] != probs[0]["id"]:
                unstable.append(
                    f"turn {t} {tag}: first_token_id {r['first_token_id']} != first sampled id {probs[0]['id']}")
            if r.get("logits_finite") is False:
                unstable.append(f"turn {t} {tag}: logits_finite is false")
            if r.get("graph_aborts") not in (None, 0):
                unstable.append(f"turn {t} {tag}: graph_aborts = {r.get('graph_aborts')} (expected 0 before S5)")
            if (r.get("timings") or {}).get("predicted_n") == 1:
                unstable.append(f"turn {t} {tag}: pred_n == 1 anomaly")
        if sessions[a_name][t]["sha256"] == sessions[b_name][t]["sha256"]:
            result["details"].append(f"turn {t}: identical bytes")
            continue
        # first divergence position from the sampled id sequences
        pa = (ra.get("completion_probabilities") or [])
        pb = (rb.get("completion_probabilities") or [])
        k = None
        for i in range(min(len(pa), len(pb))):
            if pa[i]["id"] != pb[i]["id"]:
                k = i
                break
        if k is None:
            unstable.append(f"turn {t}: bytes differ but sampled ids agree over {min(len(pa), len(pb))} tokens")
            continue
        a_ids, a_margin = top2(pa[k])
        b_ids, b_margin = top2(pb[k])
        is_swap = (
            len(a_ids) == 2 and len(b_ids) == 2
            and set(a_ids) == set(b_ids)
            and pa[k]["id"] == a_ids[0] and pb[k]["id"] == b_ids[0]
            and pa[k]["id"] != pb[k]["id"]
        )
        info = (f"turn {t}: first divergence at token {k}: {a_name} chose {pa[k]['id']} "
                f"(top2 {a_ids}, margin {a_margin}), {b_name} chose {pb[k]['id']} "
                f"(top2 {b_ids}, margin {b_margin})")
        result["details"].append(info)
        if regimes[a_name] != regimes[b_name] or regimes[a_name] == "indeterminate":
            noise.append(f"turn {t}: divergence across regimes ({regimes[a_name]} vs {regimes[b_name]})")
        elif is_swap and a_margin is not None and b_margin is not None and max(a_margin, b_margin) <= MARGIN_MAX:
            noise.append(f"turn {t}: top-2 swap, margins {a_margin:.4f}/{b_margin:.4f} <= {MARGIN_MAX}")
        else:
            unstable.append(f"turn {t}: divergence is not an in-margin top-2 swap")

    if unstable:
        result["verdict"] = "CONTROL-UNSTABLE"
        result["details"] += unstable
        code = 1
    elif any(d.startswith("turn") and "across regimes" in d for d in noise):
        result["verdict"] = "CROSS-REGIME"
        result["details"] += noise
        code = 0
    elif noise:
        result["verdict"] = "INSTRUMENT-NOISE"
        result["details"] += noise
        code = 0
    else:
        result["verdict"] = "IDENTICAL"
        code = 0
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return code


def finish(result, out_path):
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 1


if __name__ == "__main__":
    sys.exit(main())
