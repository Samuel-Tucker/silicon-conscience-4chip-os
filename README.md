> **v2.0 Update (`v2.0-unconditional-realworld`, 29 Nov 2026) — UNCONDITIONAL `VERDICT: PASS` FROM BOTH `GPT-6.2 ASTRA` AND `GPT-6.2 SOL` (0 BLOCKERS):**
> All Round-3 blockers are closed (`M1 v7`: `180/180` exact SC, `-2.17%` matched E2E overhead; `M2 v6`: `37.58 s` live 4-chip OS, `20/20` LAN rules, `l3_queries 0->20`, `20/20` Belnap/epoch guarded promotions; `Wall 1 v14`: **`89/96 = 92.71%`** on **both** strict exact full-string and strict exact first-token unseen rules with **`+0.00 pp`** drop on `probe_holdout_144`, `GK100_v14c`, and `GK100_v14d`) **PLUS** the live **10,000-fact Real-World 3M Speedglas / OSHA Belnap-4 + Reference Tables** breakthrough (`realworld_10k_v2.bin` on `3.76 W` `KV260` + `10/10` disjoint cold recalls on `C2 IPU 1`, **`120/120` exact canonical SC** vs raw `Qwen3.5-4B` `43/120` safe / `60/120` hallucination/unsafe).
> See [`v2_unconditional_realworld/README.md`](v2_unconditional_realworld/README.md) and run `python3 v2_unconditional_realworld/verify_v2.py`!

# Silicon Conscience & 3-Speed Continual Learning OS Across 4 Heterogeneous Chips (`RTX 5090` + `RTX 3090` + `Graphcore C2 IPU` + `AMD Kria KV260`)

MIT-licensed research repository containing the source code, live 4-chip silicon telemetry receipts, all 180 raw and hardware-verified model completions (`m1_v6_confirmatory_outputs.jsonl`), Round-2 and Round-3 hostile audit reports (`adjudication_astra62_r2.md`, `adjudication_sol62_r2.md`, `adjudication_astra62_r3.md`, `adjudication_sol62_r3.md`, plus the post-manifest standalone release audit `astra62_repo_audit_final.md`), and a standalone zero-dependency verifier (`verify_receipts.py`) for two experimental systems across four processor architectures:

1. **M1 — Silicon Conscience (`m1_silicon_conscience_v6_confirmatory.py`, `m1_silicon_conscience_v5_honest.py`, `m1_silicon_conscience.py`):**
   Closed-loop hardware fact, entity-existence, and Belnap-4 odd-holonomy contradiction circuit-breaker pairing frozen `Qwen3.5-4B` on **NVIDIA RTX 5090** with **AMD/Xilinx Kria KV260 FPGA** (`bincam-10k-v2` at `3.72 W`, `53.17 us` HW / `1.84 ms` LAN) and **Graphcore GC-C2 IPU 1** (`1,011,712`-fact in-processor SRAM bank, `351.46 us` IPU / `546.05 us` LAN).
2. **M2 — 3-Speed Continual Learning OS (`m2_three_speed_os_v5_confirmatory.py`, `m2_three_speed_os_v4_honest.py`, `wall1_v13_confirmatory.py`, `wall1_v10_audit_final.py`):**
   Hierarchical continual memory combining **L1 KV260 FPGA** (`10k` hot working facts, `3.50 W`, `26.6 us` HW scan, `78.69 us` live update) + **L2 Graphcore C2 IPU 1** (`1,011,712` facts, `290.98 us` IPU scan, `58.17 us` live patch, `38/38` verified 6-field readbacks) + **L3 Sequential Zero-Backprop Cortex on RTX 3090** (`Qwen3-4B-Instruct-2507`, `0` backward calls, `0` prior-night replay reads, bit-exact invariant base weights `W_0`).

---

## Verified Results & Complete `GPT-6.2 Astra` / `Sol` Audit Disclosures

All 37 manifest-listed payload files (source scripts, JSON receipts, JSONL completions, and Round-2/3 audit reports — excluding `SHA256SUMS.txt` itself and the post-manifest release audit `astra62_repo_audit_final.md`) are listed in [`SHA256SUMS.txt`](./SHA256SUMS.txt) and verified by `verify_receipts.py` (whereas the historical Round-3 audit checked the 17 pre-packaging files). Note that the file manifest does not cryptographically bind the deployed KV260 FPGA bitstream, compiled Graphcore Poplar executable, C2 bank image, or external runtime environment to the saved runs.

### 1. M1 — Silicon Conscience (`m1_v6_confirmatory_receipt.json`, `m1_v6_confirmatory_outputs.jsonl`)
- **Strict Exact-Answer Verification (`180 / 180 = 100.0%` SC vs `0 / 180 = 0.0%` Raw):**
  - Independently rescored across all 180 rows of `m1_v6_confirmatory_outputs.jsonl` under a strict exact-format scorer in `verify_receipts.py`: Silicon Conscience matches **`180 / 180`** (`117` factual 1/2/3-hop & revision answers, `36` unseen-entity abstentions, `18` Belnap-4 conflict & odd-holonomy detections with both retrieved witnesses, and `9` consistent even-cycle verifications; **`0 / 180` hallucinations/contradictions**, **`0 / 180` false abstentions**).
  - *Shipped runner scorer caveat:* The scorer inside `m1_silicon_conscience_v6_confirmatory.py` is permissive (accepting a correct first sentence followed by a reversal such as `"Riner91. That is wrong. Zahix86 is right."` or `"Unknown. The answer is **Zahix86**."`); `verify_receipts.py` replaces that permissive check with strict full-string equality on every row.
- **Exact Raw `Qwen3.5-4B` Baseline Breakdown (`0 / 180` exact answers):**
  - Every raw baseline output is first tested against the strict expected-answer check (`0 / 180` exact matches). Although `m1_v6_confirmatory_receipt.json` groups all 180 non-exact raw outputs under `halluc_contradict_count: 180`, direct inspection of `m1_v6_confirmatory_outputs.jsonl` separates them into:
    - **`88 / 180 (48.89%)`** bare list markers or thinking headers ending in a list marker (`67` bare `"1."`, `7` bare `"A."`, `14` `"<think>\nThinking Process:\n\n1."`) where the raw decoder stopped at the first period without making a factual assertion,
    - **`2 / 180 (1.11%)`** odd-cycle completions that output `"Inconsistent"` correctly but omit the required witness pair, and
    - **`90 / 180 (50.00%)`** other non-exact completions (comprising both mid-explanation truncations at the first period or 24-token limit, such as `S1_KV_0`, and unverified/incorrect factual claims — not all 90 are substantive factual errors).
- **Prefill Probe, Decode Throughput (`+4.76%` mean across 15 matched 48-token prompts), and Exact Clock Boundaries:**
  - A closed-form Day-0 `L24` ridge prefill probe (`0.196 ms` median, fitted on 108 disjoint synthetic DEV prompts where `100%` plan and subject accuracy are fit-set scores) replaces the `1.094 s/prompt` autoregressive JSON parser used in `v5`.
  - Across 15 matched 48-token prompts (3 per stratum), mean decode throughput is **`29.25 tok/s` (raw) vs `27.86 tok/s` (Silicon Conscience) = `+4.76%` mean overhead** (per-stratum: `S1 +6.62%`, `S2 +6.34%`, `S3 +3.76%`, `S4 -1.33%`, `S5 +7.97%`; three of five individual strata exceed `5.0%`).
  - *Exact clock & intervention boundaries:* Both clocks start after prompt tokenisation and device tensor transfer. The Silicon Conscience clock includes prefill, the `0.196 ms` L24 probe, canonical-key encoding, synchronous hardware verification, and 48-token generation, and stops immediately before final text decoding (`m1_silicon_conscience_v6_confirmatory.py:660`). The raw baseline clock includes final `tok.decode(...)` text decoding (`m1_silicon_conscience_v6_confirmatory.py:450`). In the scored run, hardware verification executes synchronously after prefill and forces the verified answer span; in the 48-token timing run, free generation continues to 48 tokens without scoring the continuation. `rewinds_count = 180` counts first-token disagreement between raw argmax and the forced span rather than mid-span rollback.
- **Hardware Causality & Cycle Controls:**
  - Closing-edge polarity is read back from live KV260 hardware and routed through the same Mode-2 query path, yielding **`9 / 9` odd cycles caught** and **`9 / 9` even cycles passed clean**. *Limitation:* The implementation assumes the retrieved closing edge returns to the starting node, and the even-cycle branch yields `"Consistent cycle"` when no conflict flag is present, so a missing or invalid second traversal without a conflict flag is not separately rejected.
  - Shuffled KV260 store control (requiring a KV260 hit on every trial, executed before C2 shutdown with zero exception swallowing): **`0 / 18`**.
  - Client and bridge/server counters reconcile 1-to-1: **`kv_q1 = 20`, `kv_q2 = 233`, `c2_q = 78`** (`quit_ack = 1` following the `95.94 s` C2 health snapshot).

### 2. M2 — 3-Speed Continual Learning OS (`m2_v5_confirmatory_receipt.json`)
- **Timed 100-Turn Loop (`40.16 s`) & Unresolved L3 Run Attribution (`all_100_turns_live_4chip_timed = false`):**
  - The `40.16 s` loop encloses live write-key encoding, query encoding, NL decomposition, KV260 (`3.50 W`, `26.6 us` HW scan, `78.69 us` live update), Graphcore C2 IPU 1 (`1,011,712` facts, `290.98 us` IPU scan, `58.17 us` live patch, `45.48 s` burst), and 20 scheduled L3 HTTP queries to RTX 3090 over LAN (`91.05 ms` median). Final retention scoring, corruption controls, and RAG baselines run after the timer.
  - *Unresolved L3 attribution (`all_100_turns_live_4chip_timed: false`):* At L3 shutdown, the server reported **`queries = 21`** (versus `20` scheduled in the loop). Because the client did not record a starting L3 query counter or verify a served cortex identity tied to `wall1_v13` (the imported serving helper in `wall1_v12_confirmatory.py` advertises `"version": "wall1_v12"`), an earlier warm-up query cannot be proven from the saved receipt alone, and `m2_v5_confirmatory_receipt.json` records `all_100_turns_live_4chip_timed = false` and `live_3090_l3_rules_ge_75pct = false` (**`11 / 20 = 55.0%`** first normalised word on 20 items drawn from Wall 1 v13's test set).
- **Verified Tiering, 6-Field Readbacks, Revisions & Corruption Controls:**
  - `40` initial L1 admissions, `20` `L2 -> L1` promotions, `28` `L1 -> L2` evictions, and **`38 / 38` full 6-field C2 readbacks** (`28` evictions + `10` revisions checking `top1_gid`, `valid_bit`, `tok0_18b`, `tok1`, `belnap_hw_state`, `epoch`).
  - **`10 / 10` live revisions (`0` ghosts)** advancing `epoch 1 -> 2` and verified independently on both resident L1 and L2.
  - *Promotion limitation:* `L2 -> L1` promotion selects a host record by the C2-returned `top1_gid` and checks returned object identity, then writes the host record into L1 without checking returned epoch or Belnap state on that path.
  - **`10 / 10` 2-hop** and **`10 / 10` 3-hop** chained open-NL queries, plus **`0 / 3` on the valid-wrong-bridge Hop-2 corruption control** (`3 / 3` corrupted bridges reach live C2 IPU 1 and return the exact predicted wrong mentor).
- **Matched 60-Fact Retention Comparison (`m2_v5_confirmatory_receipt.json`):**
  - **4-Chip 3-Speed OS:** **`60 / 60 (100.0%)`**, Night-1 lag-19 **`3 / 3 (100.0%)`** (`0` backward calls, `0` replay).
  - **Float32 RAG (Supersession, DEV-calibrated `tau = 0.9899`):** **`60 / 60 (100.0%)`**, `10 / 10` revisions (`0` ghosts); does not support hardware Belnap cycle parity or L3 rule synthesis.
  - **Float32 RAG (Append-Only, `tau = 0.9899`):** **`50 / 60`**, `rev_ok = 0 / 10` (`10` stale revision ghosts due to duplicate-vector tie resolution).
  - **LoRA `0%` Replay:** **`0 / 60 (0.0%)`**, Night-1 lag-19 `0.0%` (`98.96 s`, `200` backward calls).
  - **LoRA Replay Pool + Frozen-Teacher KL:** **`51 / 60 (85.0%)`**, Night-1 lag-19 `100.0%` (`162.60 s`, `280` backward calls, `26,370` summed nightly replay-pool text bytes, evaluated under a substring scorer).
- **Scoped Auxiliary Tests:** The `4 -> 3` algebraic unlearning test (`120 / 120` bit-exact siblings, `0.00 pp` sibling damage, `40 / 40` erased under `<65%` bit agreement) is a separate CPU fixture, and Belnap `10 / 10` positive/negative checks test live FPGA alarm parity over HTTP without an on-board `7 ns` timer.

### 3. L3 Cortex — Sequential Zero-Backprop Wall 1 (`wall1_v13_confirmatory.json`)
- **Zero-Backprop & Zero-Prior-Night-Replay Invariants:** `live_backward_calls_delta = 0`, `train_replay_reads_enforced = 0` (single-pass `pop_night` for prior nights; multi-pass within the current night), and bit-exact invariant base model weights `W_0` (`53c353ecffb5...`).
- **10-Night Sequential Fact Retention, Routing & Holdout Scores (Scored Post-Training):**
  - 50-fact stream (`seed = 2026113002`, whole-suite SHA `4f8141c8...` distinct from `v8/v9/v10` and itemwise disjoint from `v8..v12` as verified in Round-3 Sol audit `adjudication_sol62_r3.md`): **`50 / 50 (100.0%)`** canonical and clean exact accuracy, **`5 / 5 (100.0%)`** Night-1 post-Night-10 retention (`22.0%` paraphrase `rw1`).
  - Nearest-prototype `L24` bank routing: **`96 / 96 (100.0%)` exact correct rule bank** and **`0 / 144` Probe-144, `0 / 100` GK100, `0 / 50` fact false fires**.
  - General-knowledge holdout retention:
    - `GK100` (`44fc6d2c...`, shared across `v11..v13` and scored with a substring scorer that accepts one-letter aliases): **`88 / 100` (`0.00 pp` net drop, `0` lost, `0` gained)**.
    - `probe_holdout_144`: rose from **`125 / 144 (86.81%)` to `126 / 144 (87.50%)`** (**`+0.69 pp` accuracy change**, recorded as `net_drop_pp = -0.69` with `1` loss and `2` gains).
- **Failed `75%` Core Rule-Transfer Pass Mark & Disproved Zero-Overlap Claim (`wall1_v13_confirmatory.json`):**
  - **Core Rule Gate Failed (`< 75%`):** On `E1..E4` with `include_eos=True`, unseen-operand rule execution scored **`66 / 96 (68.75%)` exact first-token ID** and **`38 / 96 (39.58%)` exact normalised full-string**. Both missed the **original `75%` core pass mark** (`rules_exact_first_token_ge_75 = false`, `rules_exact_full_string_ge_75 = false`). Exploratory `wall1_v10_audit_final.json` substring scores (`79.17%` / `83.33%` without `include_eos=True`) do not establish confirmatory closure.
  - **Prior-Operand Overlap (`9 / 96` test, `19 / 96` train, `26 / 96` combined):** Although `wall1_v13_confirmatory.py` asserted zero overlap against an incomplete hand-copied exclusion set, programmatic AST comparison across `wall1_v8..v12` (verified in `verify_receipts.py`) shows **`9 / 96` `v13` test operands occur in prior `v8..v12` test lists** (`6` in `v8` and `3` in `v9`: `[122, 146, 179, 241, 242, 326, 428, 458, 745]`, with `179` and `241` recurring specifically in the earlier `v8` parity test), **`19 / 96` occur in prior training lists**, and **`26 / 96` overlap either prior set**.

### 4. Historical Round-2 Artifacts & Findings Included for Provenance (`v5`, `v4`, `v10`)
- **`m1_silicon_conscience_v5_honest.py` (`m1_v5_honest_receipt.json`):** Excluded the `1.094 s/prompt` autoregressive parser from its `2.41%` decode overhead (~`41%` estimated throughput loss when included); passed caller-supplied `close_neg=True` on odd-cycle queries; used a permissive scorer; had a per-stratum false-abstention sum (`0`) mismatching the aggregate (`2`); and counted shuffle exceptions toward collapse after C2 closed (`adjudication_astra62_r2.md`, `adjudication_sol62_r2.md`).
- **`m2_three_speed_os_v4_honest.py` (`m2_v4_honest_receipt.json`):** Measured a 3-chip timed workload (`34.31 s` included RAG baselines, excluded write-key encoding, never invoked L3, and referenced `wall1_v9` whose rule gate failed at `53.12%`); checked only 2 fields (`gid` and `tok0_18b`) on readbacks; wrote host fixture records on promotion without checking C2 return payloads; used non-monotonic packed revision versions; and compared against a LoRA sampler covering `47 / 60` final facts under a different retention denominator.
- **`wall1_v10_audit_final.py` (`wall1_v10_audit_final.json`):** Exploratory run where Suite A reused `v8` fact and rule hashes (`72.92%`), Suite B reused `v9` fact hash (`53.12%`) and `15 / 96` same-family test operands, both reused the 144-item probe scored before training, and `96 / 96` counted *any* rule bank firing rather than exact bank selection.

---

## Quick Verification

```bash
python3 verify_receipts.py
shasum -a 256 -c SHA256SUMS.txt
```
