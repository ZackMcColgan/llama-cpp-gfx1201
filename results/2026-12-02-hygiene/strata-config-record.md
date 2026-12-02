# Strata configuration & parity logging — Stage 0, Task 01

**Captured:** December 2, 2026, 11:17–11:23 CT, from the host itself, while Strata was
running under the gate wrapper's restart (serve.server on 127.0.0.1:8080).
**Raw data in this directory:** `strata-raw.json` (endpoint probes + first /completion
attempts), `strata-raw2.json` (/v1/chat/completions smoke), `strata-launch-config.json`
(the launch config file, copied verbatim).

## Versions (as observed live)

| Component | Version | Evidence |
|---|---|---|
| Engine | **0.1.67** | Live process: `C:\Users\zackm\AppData\Local\Strata\components\engine\0.1.67-windows-x86_64-hip-rx9070\strata.exe --serve …` |
| Control | **0.1.67** | `components\control\active.json` = `{"version": "0.1.67", "folder": "0.1.67", …}`; expert-profile path in the launch config also resolves under `control\0.1.67` |
| Vision | 0.1.52 | Live process `components\engine\0.1.52-windows-x86_64-hip-rx9070\strata-vision.exe` |
| Terminal / server host | 0.1.51 | `terminal\current\python\python.exe -m serve.server --engine strata --config … --host 127.0.0.1 --port 8080 --parallel 1` (live command line) |
| App shell | **NOT EXPOSED** | No `/version` route (404); no version stamp found in the launch config, `install\`, or `shell-prefs.json` |

Also installed but not active: engine 0.1.52 / 0.1.58, control 0.1.58.

## Launch config in force

File: `C:\Users\zackm\AppData\Local\Strata\launch\hermes-strata-gyro-64k.json`
(preserved verbatim as `strata-launch-config.json` in this directory). Engine arguments:

```
--pack C:\AI\Strata-data\packs\gyro-gyro-s
--native C:\AI\Strata-data\models\gyro-Gyro-S\Signal-2-Flash-Next-Gyro-S-TQ1_0.gguf
--ple-gguf C:\AI\Strata-data\models\gyro-Gyro-S\Signal-2-Flash-Next-Gyro-S-TQ1_0.gguf
--expert-profile C:\Users\zackm\AppData\Local\Strata\components\control\0.1.67\data\expert-profile.bin
--expert-cache auto
--prefill auto
--spec 3
--mtp C:\AI\Strata-data\mtp\rt
--max-context 131072
--kv k8v4
--adapt-async 1
--resident-experts
--resident-budget-gib 14
--vision
--pcie-frac 1.00
--spec-min-p 0.70
--adapt-every 1
--adapt-swaps 160
--adapt-decay 0.97
```

Config environment: `STRATA_RESIDENT_PIN=1`, `STRATA_RESIDENT_HEADROOM_GIB=2`.
Model name: `qwen3.8-flash-next-gyro-gyro-s`. Backend: hip. Port: 8080.

**KV quantization as configured: `--kv k8v4`** (K at 8-bit, V at 4-bit, in Strata's flag
naming). Context: 131,072.

## Model file

- Path: `C:\AI\Strata-data\models\gyro-Gyro-S\Signal-2-Flash-Next-Gyro-S-TQ1_0.gguf`
- Size: 59,548,699,008 bytes (measured Dec 2).
- **SHA-256 measured Dec 2, 2026: `76BC87090EF5AB7FB8A3ED9F20DF14F81FE4AADB2E8885070302E7169D39262F`**
  — the same model file the fork smoke runs against.

## API surface (probed Dec 2)

| Route | Result |
|---|---|
| `GET /` | 200 — Strata web UI |
| `GET /health` | 200 — `{"status": "ok", "max_context": 131072, "model": "qwen3.8-flash-next-gyro-gyro-s", "images": true, "api_key": false, "image_generation": false, "loaded": true, "service": "strata"}` |
| `GET /props` | 200 — n_ctx 131072, total_slots 1, server default params temperature 1.0 / top_p 0.95 / top_k 20 / n_predict −1 (requests below overrode temperature and length) |
| `GET /v1/models` | 200 — id `qwen3.8-flash-next-gyro-gyro-s`, status loaded, n_ctx 131072, input modalities text+image |
| `GET /slots` | 200 — 1 slot, idle at probe time |
| `GET /version` | 404 |
| `POST /completion` | **404 — not a route on this server** |
| `POST /v1/completions` | **404 — not a route on this server** |
| `POST /v1/chat/completions` | 200 — the only generation route found |

## Smoke run (parity attempt)

Same prompt content as the fork smoke (`bench-xl.txt`) sent as a single user message —
note the server applies its chat template, so Strata processed 50,436 prompt tokens vs the
fork's raw 50,384. Request: `max_tokens=128, temperature=0.0, seed=42`.

| Turn | Elapsed (ms) | Prompt_n | Prompt_ms | pp (tok/s) | Cached tokens | Pred_n | Pred_ms | **tg (tok/s)** | draft_n | draft_n_accepted | Finish |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 82,182 | 50,436 | 78,583.7 | 641.8 | 0 | 128 | 3,530.6 | **36.3** | 64 | 58 | length |
| 2 | 3,257 | 5 | 85.8 | — | 50,431 | 128 | 3,144.8 | **40.7** | 78 | 60 | length |
| 3 | 3,259 | 5 | 92.4 | — | 50,431 | 128 | 3,140.1 | **40.8** | 78 | 60 | length |

Turns 2 and 3 returned byte-identical content to each other.

**Implied E[L] (accepted length per verify cycle), derived from the exposed fields:**
with cycles = predicted_n − draft_n_accepted (each cycle emits one non-draft token plus its
accepted drafts), E[L] = predicted_n / cycles — turn 1: 128 / 70 = **1.83**; turns 2–3:
128 / 68 = **1.88**. Caveat: the exposed `draft_n` (64 / 78) is smaller than the draft
volume a spec-3 configuration would produce over 68–70 cycles, so `draft_n`'s exact
semantics are not documented by the response; the E[L] above uses the self-consistent
cycle estimator (cycles × E[L] = predicted_n exactly) and the raw fields are preserved in
`strata-raw2.json` for re-derivation.

## Parity notes vs the fork smoke (Task 02 conditions)

- Same model file (SHA-256 identical), same 131,072 context, same draft shape
  (n_max 3, p_min 0.70 on both).
- KV differs: Strata `--kv k8v4`; fork smoke `-ctk q8_0 -ctv q4_0`.
- tg on this prompt: Strata **36.3 cold / 40.7–40.8 warm** vs fork 9.95–13.17 (fast regime)
  and 3.68–9.72 (slow regime). Prompt processing: Strata 641.8 tok/s vs fork ~436 (fast) /
  ~80 (slow).
- Strata's E[L] ≈ 1.83–1.88 at spec 3 on this prompt; the fork's MTP acceptance under the
  Dec 1 corrected tables ran higher (E[L] 3.47 at verify-4) under different width/settings —
  the two are not directly comparable as acceptance measurements.

## Ops note for future gate work

The gate wrapper stops Strata by matching the `serve.server` python process only. On
Dec 2 the engine (`strata.exe`) was observed still running and holding 13,375 MiB of VRAM
after its launcher process had exited, which failed one gate's quiet-card check
(`INFRA_DIRTY_VRAM`, HYG02 detB1 first attempt; the job was re-run successfully after a
full stop). A complete Strata stop requires ending `strata.exe`, `strata-vision.exe`, and
the `serve.server` python process.
