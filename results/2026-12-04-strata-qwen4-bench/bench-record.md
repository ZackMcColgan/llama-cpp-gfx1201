# Strata Qwen4 bench — record (2026-12-04)

**Outcome: BENCH NOT RUN — the model route is blocked by C: disk space. Phase 1 (backup + update) completed and verified; Phase 2 stopped on the space math per the brief's pre-authorized stop rule; Phase 3 never opened (no GPU window was taken; the T1 ceiling job held the card throughout).**

## Versions verified (first-hand, on the box)
- Before: Strata app 0.2.21 (strata-desktop.exe FileVersion read 0.2.7, the known on-disk quirk), engine/control 0.1.67 active (components\control\active.json -> 0.1.67; components\engine held 0.1.52 / 0.1.58 / 0.1.67, all -windows-x86_64-hip-rx9070), Terminal 0.1.51.
- Installer: `Strata-0.2.26-windows-x64-setup.exe` from the GitHub release v0.2.26 asset list, 102,881,156 B, SHA-256 `19c9a08eca463d54180ca51b20986f3de06a6fd220cb35c818865f43d79b78f3` == the release API digest. (A first attempt with a guessed asset name returned a 9-byte "Not Found" body; that file, `C:\Users\zackm\Strata-0.2.26-Setup.exe`, was left in place under this job's no-deletions rule.)
- The setup ran silently (`/S` via one-shot scheduled task) and completed: **strata-desktop.exe FileVersion = 0.2.26**; bundled control `Programs\Strata\control\VERSION` = **0.1.74**; `strata_control\qwen4_family.py` present in the 0.2.26 control tree.
- NOT yet present: the `strata-q4-lite` engine component itself. `components\engine` still holds only the gyro engines (0.1.52/0.1.58/0.1.67) and `components\control\active.json` still names 0.1.67 — the q4-lite 0.1.74 engine package is fetched by the app/control during Qwen4 model setup, which is the blocked step below. Terminal remains 0.1.51 (the desktop setup does not update it).

## Backup (Phase 1, before the update)
- Root: `C:\Users\zackm\strata-backup-20261204\` (2,535,782,943 B total).
- `Strata-data`: small-file pass complete — 17 config/metadata files (10.72 MB); 27.03 GB of payloads skipped by the 10 MB cap, 0 failures.
- AppData `launch\` copied twice (comprehensive pass + a `launch-critical\` copy); `hermes-strata-gyro-64k.json` SHA-256 in backup == source == `da324c85135d08e0988af99680efbfaa9f7b5ff2b2c48136082c3f844a3aec3b`.
- Post-update diff of the whole launch folder vs the backup: **every .json byte-identical**; the only differing file is `hermes-strata-gyro-64k.engine.log` (a log, not a config). The updater did NOT rewrite Zack's calibrated launch config; nothing needed restoring.

## Phase 2 — model route: STOPPED on space (the brief's stop rule)
Route examined in the shipped 0.2.26 control code (`strata_control/qwen4_family.py`, read first-hand): the UD-IQ4_XS build is app-recognized (pinned Unsloth revision 85a51187; shard1 SHA-256 pinned `513d029c...b813120c`, 20,516,282,464 B — the on-disk set at `C:\AI\models\Qwen4-35B-A3B-IQ4XS\` matches the pinned sizes exactly: shard1 20,516,282,464 B, shard2 11,520,258,240 B, MTP Q8_0 2,006,805,984 B, mmproj present). But setup does not serve the shards as-is; per the family's own table it writes, beside the model files:

| install artifact | bytes |
|---|---|
| trunk view `trunk40-UD-IQ4_XS.gguf` (qwen4_split_gguf.py) | ~20,000,000,000 (their figure is an ESTIMATE, unmeasured for IQ4_XS; the measured Q4_K_XL ratio — 24,125,226,112 view vs 24,719,106,144 shard1 — implies ~19–20 GB here too) |
| iq_pack output `pack-UD-IQ4_XS` | ~800,000,000 |
| MTP runtime `mtp-rt` (BF16 chain or mtp_qwen4_rt.py) | ~968,000,000 (923 MiB) |
| **total beyond the model files (their `extra_gb` for UD-IQ4_XS)** | **23.0 GB** |

Space: C: free was 9,984,651,264 B at job start and **7,204,139,008 B after the backup + update** (the backup alone is 2.54 GB). Shortfall vs the install's own extra-disk figure: **~13–16 GB**, before counting the model files themselves (34.04 GB if the app downloads its own copies instead of registering the on-disk set). No Qwen4 route fits: UD-IQ3_XXS still needs 19.5 GB extra; the Compact .strata download alone is 11.49 GB (+ 11.52 GB PLE). Writing the trunk view to the D: HDD was rejected — benches run from the C: SSD only (standing rule; D: placement measurably poisons prompt speed). Per the brief: route stopped, no deletions made, no manual split/pack improvisation.

**What unblocks it:** ~14+ GB freed on C: (named candidates already flagged elsewhere: the Gate-2 upstream clone/build tree), after which the app route proceeds with the on-disk IQ4_XS set (hardlink/registration into the family model folder, then setup's split+pack+MTP-runtime build), or a smaller-footprint engine path if one appears.

## Phase 3 — bench (not run)
Intended config, for the record: Strata serve, UD-IQ4_XS, context 131,072, KV int8 (family default), `--expert-cache auto --prefill 4096`, vision off; arms (a) MTP on per GGUF defaults (`--spec 3 --spec-min-p 0.5`, MTP runtime drafter), (b) plain `--spec 2` lookup-only; fresh-01..05, n_predict 256, temp 0, seed 42 via /v1/chat/completions, plus one bench-xl turn on the better arm. Baselines stood at: fork + IQ4_XS decode 26.50/26.78 (acc 0.866/0.8905); fork + Q4_K_M winner 28.4 warm fresh, prompt ~600.

- **MTP-on-HIP verdict for gfx1201: UNTESTED** — no serve ever started. Issue #7852's 0%-acceptance reports (gfx1100/gfx1101) remain neither confirmed nor refuted on this card.
- Per-arm tables: none (no arms ran).

## GPU / production state
- This job took no GPU window and killed nothing. At job start the card was held by a T1 arm server (:8099; production :11434 had been pre-killed by T1 at ~10:55 under its own gate discipline). T1 cycled arms throughout (llama-server PIDs 34348 -> 12156 observed, Session 1). Production therefore remains under T1's gate discipline at this report — T1 restores it at its own completion; restoring it from this job mid-T1 would have seized the card and NOSTARTed T1's next arm (the exact failure T1 hit at 10:55 in reverse).

## Incidents
- Guessed-URL download returned a 9-byte Not Found body (see Versions) — corrected via the release API asset list; hashes verified thereafter.
- The first backup verification raced the still-running comprehensive robocopy (AppData pass); resolved by a targeted launch-folder copy + hash verification, and the comprehensive pass later completed cleanly (BACKUP-DONE, 0 failed files in both passes).
- C: free fell 9.98 GB -> 7.20 GB across this job (backup 2.54 GB + installer/app growth) — below the program's 8 GiB build floor; flagged for the parent.
