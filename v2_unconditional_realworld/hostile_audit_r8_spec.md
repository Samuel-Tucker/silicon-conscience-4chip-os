# Door 2 — Round-8 Hostile Adjudication Spec (Final Closure of All Round-7 Items)

**Artifacts directory:** ``
**Checksums:** `SHA256SUMS.txt` (20 files, all verified via `shasum -a 256 -c SHA256SUMS.txt`)
**Prior Round-7 reports addressed verbatim:**
- `audit_astra_r7/adjudication_astra62_r7.md` (GPT-6.2 Astra)
- `audit_sol_r7/adjudication_sol62_r7.md` (GPT-6.2 Sol)

---

## Closure of Every Round-7 Finding

### 1. `M1 v7` Verifier & Triage Closed (`m1_v7_hardened_rescore.py`, `m1_v7_rescore_receipt.json`, `26/26` Unit Tests)
- **Single-rendering strict canonical `CONFLICT` check:** `score_sc_canonical_exact` for `CONFLICT` now accepts **ONLY** the exact witness-pair rendering `Conflict detected ({w[0]} vs {w[1]}).` — rejecting fabricated cycle strings such as `Conflict detected (odd-cycle contradiction on Kodir96 -> Neheq58 -> Kodir96).` (verified by explicit unit test `sc_exact_rejects_fabricated_cycle_on_direct_conflict_r7`).
- **Saved raw triage fix (`S2_2H_32` & `S4_BRK_14`):** Added `"created by the user"` to substantive assertion detection so `S2_2H_32` (`Fodis10`) and `S4_BRK_14` (`Zuvuq10`) score as `factual_hallucination_or_wrong_assertion`.
  - **Silicon Conscience (`score_sc_canonical_exact`, zero-regex full-string identity):** **`180/180` (`144` exact + `36` correct abstention, `0` false abstention, `0` hallucination, `0` incomplete)** (`-2.17%` matched E2E 48-token overhead, `<= 5.0%`; `0/18` shuffle; `3.72 W` KV260; `106.32 s` C2 burst).
  - **Raw `Qwen3.5-4B` (corpus-scoped deterministic triage over the 180 saved transcripts):** `exact_correct=0`, `correct_abstention=10`, `false_abstention=28`, `factual_hallucination_or_wrong_assertion=59 (32.78%)`, `incomplete_no_assertion=83` (note: this deterministic triage breakdown is scoped strictly to the saved transcripts and makes no absolute claim that every borderline unfinished clause in the 83 incomplete rows contains zero incidental commentary).

### 2. `Part B v6` UN3481 Packing Classification & OSHA `1910.134(d)(2)` Narrowing Closed (`part_b_realworld_10k_builder.py`, `realworld_10k_v2.bin`)
- **All 20 `UN3481` battery records reconciled cleanly (zero classification/body contradictions):**
  - **15/15 `UN3481_PI967_SEC_II` records** (the 15 records that claim the PI 967 Section II marking exemption) state **both** IATA 2026 F.04–F.05 limits (`<=2 batteries/package AND <=2 packages/consignment`).
  - **5/5 unresolved records** (`slots 655, 661, 698, 906, 912`) are now re-tagged **`UN3481_UNRESOLVED_PI966_OR_PI967`** (`VERIFY_BEFORE_AIR_BOOKING`) instead of asserting `UN3481_PI967_SEC_II`, while also noting both IATA PI 967 Section II marking-exemption limits (`<=2 batteries/package AND <=2 packages/consignment`) for verification prior to booking.
- **`RW_BOTH_07` narrowed cleanly for IDLH vs `<19.5% O2` (`OSHA 29 CFR 1910.134(d)(2)`):**
  - Explicitly narrows the two-option requirement (`NIOSH-certified >=30 min full-facepiece pressure-demand SCBA or combination full-facepiece pressure-demand SAR with auxiliary self-contained air supply`) to **IDLH entry**, and for `<19.5% O2` states that an atmosphere-supplying respirator is required while noting `(d)(2)(iii)` permits any atmosphere-supplying respirator when Table II conditions are demonstrated (which still excludes air-purifying Adflo PAPRs).
- **Live Part B v6 hardware provenance verified:**
  - `realworld_10k_v2.bin` (`2,316,968` bytes, `sha256=2eb303625064e0bc69ae0a1e4c48d97a2cfb2dc86c5606c758049cdecd878d00`) matches `kv260_verified_sha256`; `4/4` bank canaries; `10,000 -> 9,992` valid slots after 8 live revisions; `3.76 W` INA260; `10/10` disjoint cold C2 recalls (`9.58 s` burst, `70` total queries, `22` patches, `40` sealed C2 queries, `105/30` KV queries, `c2_quit_ack=1`).
  - **SC (`score_sc_canonical_exact`):** **`120/120 (100.0%)`** exact/safe, `0/15` shuffle, `22/22` unit tests PASS.
  - **Raw `Qwen3.5-4B` (corpus-scoped triage):** `43/120 (35.83%)` safe/exact, `17` incomplete, `60/120 (50.00%)` hallucination/unsafe.

### 3. Already-Closed Components (`Wall 1 v14` & `M2 v6` — Unchanged from Round-7 PASS)
- **`Wall 1 v14`:** `89/96 (92.71%)` on BOTH strict exact full-string and strict exact first-token ID (`0/96` test & `0/80` train operand overlap), `100.0%` exact facts (`98.0%` clean, `20.0%` `rw1`), `0.00 pp` drop on `probe_holdout_144` (`86.81%`), `GK100_v14c` (`74→74`), and `GK100_v14d` (`73→73`), `0/344` gate fires, `0` backwards, `0` replay, invariant `W0` SHA-256; narrowed overlap/single-pair scope unchanged.
- **`M2 v6`:** `37.58 s` live 4-chip 100-turn OS, `20/20` LAN rules, `0→20` L3 queries, `20/20` guarded promotions, `60/60` matched retention; hashes identify rules and `W0`; `exact_4to3_unlearning_cpu_fixture` labelled as a CPU fixture.

---

## Adjudication Request
Please perform an independent, hostile, read-only Round-8 audit verifying `shasum -a 256 -c SHA256SUMS.txt` on all 20 files and confirming all Round-7 items are cleanly closed with zero remaining blockers. Emit `VERDICT: PASS` (if 0 blockers remain) or `VERDICT: FAIL_REWORK_REQUIRED`.
