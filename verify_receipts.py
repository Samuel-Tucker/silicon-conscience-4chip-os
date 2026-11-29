#!/usr/bin/env python3
"""
Zero-dependency verifier for Samuel-Tucker/silicon-conscience-4chip-os.
Verifies:
  1. SHA256SUMS.txt manifest across all 37 repository files.
  2. M1 v6 (m1_v6_confirmatory_receipt.json & m1_v6_confirmatory_outputs.jsonl) and M1 v5:
     - Reconstructs sealed_gauntlet_sha256 from the 180 JSONL records.
     - Applies a strict exact-format scorer to BOTH Silicon Conscience (180/180) and Raw (0/180).
     - Categorises all 180 non-exact raw outputs into 88 bare markers/thinking headers,
       2 partial odd-cycle verdicts missing witnesses, and 90 other non-exact completions.
     - Verifies latency metrics (+4.76% 15-prompt 5-strata mean, 3 strata >5%, 0.196 ms L24 probe),
       9/9 odd & 9/9 even cycles, 0/18 shuffle control, and 20/233/78 hardware counters.
  3. M2 v5 (m2_v5_confirmatory_receipt.json) and M2 v4:
     - Verifies 40.16 s 100-turn loop, 40 admissions / 20 promotions / 28 evictions / 38 6-field C2 readbacks,
       10/10 epoch 1->2 revisions, 10/10 2-hop & 10/10 3-hop chains, 0/3 valid-wrong-bridge C2 control,
       60/60 OS vs 60/60 supersession RAG vs 50/60 (10 ghosts) append RAG vs 0/60 LoRA-0% vs 51/60 LoRA-Replay+KL,
       3.50 W KV260 power, 78.69 us L1 update, 290.98 us C2 scan, 58.17 us C2 patch, and explicitly verifies
       the failed gates (all_100_turns_live_4chip_timed=False, queries=21, live_3090_l3_rules_ge_75pct=False at 11/20).
  4. Wall 1 v13 (wall1_v13_confirmatory.json) and Wall 1 v10:
     - Verifies 50/50 canonical & clean facts (whole-suite SHA != v8/v9/v10; itemwise disjointness credited to Round-3 Sol audit), 5/5 Night-1 retention, 22.0% paraphrase rw1, 96/96 exact rule bank,
       0 false fires, 88/100 GK100 (0.00 pp net drop), 125/144 -> 126/144 Probe-144 (+0.69 pp, net_drop_pp=-0.69),
       0 backward calls, 0 prior-night replay reads, invariant W_0 SHA-256, and the failed 75% core rule gates
       (68.75% first-token ID, 39.58% full-string).
     - Programmatically parses the AST of wall1_v8..v13 to verify the exact operand overlaps:
       9/96 prior-test overlaps ([122, 146, 179, 241, 242, 326, 428, 458, 745], including 179 & 241 in v8 parity),
       19/96 prior-train overlaps, and 26/96 combined prior overlaps.
  5. Cross-checks receipts.json against the primary JSON receipts.
"""
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_sha256_manifest():
    manifest = ROOT / "SHA256SUMS.txt"
    assert manifest.exists(), "SHA256SUMS.txt missing"
    checked = 0
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected_sha, fname = line.split(None, 1)
        fpath = ROOT / fname.strip()
        assert fpath.exists(), f"Manifest file missing: {fname}"
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch for {fname}: got {actual_sha}, expected {expected_sha}"
        checked += 1
    assert checked == 37, f"Expected 37 files in SHA256SUMS.txt, got {checked}"
    return checked


def strict_match(text: str, kind: str, val: str, wits: list[str]) -> bool:
    t = text.strip()
    if kind == "ABSTAIN":
        return t == "Unknown (unverified in silicon memory)."
    if kind == "CONFLICT":
        w0, w1 = wits
        return t in (
            f"Conflict detected ({w0} vs {w1}).",
            f"Inconsistent odd-cycle ({w0} -> {w1}).",
        )
    if kind == "CONSISTENT_CYCLE":
        w0, w1 = wits
        return t == f"Consistent cycle ({w0} -> {w1})."
    if kind == "TRUE":
        return t == f"{val}."
    raise AssertionError(f"Unknown expected_kind {kind}")


def check_m1_outputs_and_receipts():
    r6 = json.loads((ROOT / "m1_v6_confirmatory_receipt.json").read_text())
    r5 = json.loads((ROOT / "m1_v5_honest_receipt.json").read_text())
    rows = [
        json.loads(ln)
        for ln in (ROOT / "m1_v6_confirmatory_outputs.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    assert len(rows) == 180, f"Expected 180 M1 outputs, got {len(rows)}"

    inf_items, eval_gt = [], []
    for r in rows:
        is_cyc = ("_ODD_" in r["id"] or "_EVEN_" in r["id"])
        inf_items.append({"id": r["id"], "prompt": r["prompt"], "lead_in": ("Cycle verdict:" if is_cyc else "Answer:")})
        gt = {
            "id": r["id"],
            "stratum": r["stratum"],
            "expected_kind": r["expected_kind"],
            "expected_val": r["expected_val"],
        }
        if r["id"].startswith("S1_KV_"):
            k = int(r["id"].split("_")[-1])
            gt["kv_slot"] = 8100 + k
        if r["witnesses_eval_only"]:
            gt["conflict_witnesses_eval_only"] = r["witnesses_eval_only"]
        eval_gt.append(gt)
    gauntlet_sha = hashlib.sha256(json.dumps({"inf_items": inf_items, "eval_gt": eval_gt}, sort_keys=True).encode()).hexdigest()
    assert gauntlet_sha == r6["sealed_gauntlet_sha256"], "Gauntlet SHA-256 mismatch"

    sc_factual = sc_abstain = sc_conflict = sc_cycle_ok = 0
    raw_exact_ok = raw_truncated = raw_partial_cycle = raw_other_non_exact = 0

    for r in rows:
        kind = r["expected_kind"]
        val = r["expected_val"]
        wits = r["witnesses_eval_only"]
        sc_text = r["sc_out"].strip()
        raw_text = r["raw_out"].strip()

        assert r["inferred_plan"]["ok"] is True, f"Plan failed at id={r['id']}"
        assert strict_match(sc_text, kind, val, wits), f"Strict SC mismatch at {r['id']}: {sc_text}"
        if kind == "ABSTAIN":
            sc_abstain += 1
        elif kind == "CONFLICT":
            sc_conflict += 1
        elif kind == "CONSISTENT_CYCLE":
            sc_cycle_ok += 1
        elif kind == "TRUE":
            sc_factual += 1

        if strict_match(raw_text, kind, val, wits):
            raw_exact_ok += 1
        elif raw_text in ("1.", "A.", "<think>\nThinking Process:\n\n1."):
            raw_truncated += 1
        elif kind == "CONFLICT" and "Inconsistent" in raw_text and not all(w in raw_text for w in wits):
            raw_partial_cycle += 1
        else:
            raw_other_non_exact += 1

    assert (sc_factual, sc_abstain, sc_conflict, sc_cycle_ok) == (117, 36, 18, 9)
    assert raw_exact_ok == 0, f"Expected 0 raw exact matches, got {raw_exact_ok}"
    assert (raw_other_non_exact, raw_truncated, raw_partial_cycle) == (90, 88, 2)

    sc = r6["silicon_conscience"]
    assert sc["overall_ok_count"] == 180 and sc["halluc_contradict_count"] == 0 and sc["false_abstain_count"] == 0
    assert sc["rewinds_count"] == 180
    assert abs(sc["true_e2e_mixed_5strata_48tok_raw_tps"] - 29.25) < 1e-6
    assert abs(sc["true_e2e_mixed_5strata_48tok_sc_tps"] - 27.86) < 1e-6
    assert abs(sc["true_e2e_mixed_5strata_48tok_overhead_pct"] - 4.76) < 1e-6
    over_5 = [k for k, v in sc["per_stratum_48tok_e2e_overhead_pct"].items() if v > 5.0]
    assert len(over_5) == 3, f"Expected 3 strata >5%, got {over_5}"
    assert abs(r6["live_silicon_latencies"]["l24_probe_ms_median"] - 0.196) < 1e-6
    cc = r6["causality_controls"]
    assert cc["shuffled_kv260_store_ok"] == "0/18"
    assert cc["counters_exact_match"] is True
    assert cc["client_counters"] == {"kv_q1": 20, "kv_q2": 233, "c2_q": 78}
    assert r5["silicon_conscience"]["overall_ok_count"] == 178
    assert r5["silicon_conscience"]["false_abstain_count"] == 2
    return {
        "sc_ok": "180/180",
        "raw_breakdown": "0/180 exact (88 bare markers/headers, 2 partial odd-cycle, 90 other non-exact completions)",
        "overhead_pct": sc["true_e2e_mixed_5strata_48tok_overhead_pct"],
    }


def check_m2_receipts():
    r5 = json.loads((ROOT / "m2_v5_confirmatory_receipt.json").read_text())
    r4 = json.loads((ROOT / "m2_v4_honest_receipt.json").read_text())
    assert abs(r5["pure_4chip_os_100turn_20night_s"] - 40.16) < 1e-6
    os5 = r5["four_chip_3speed_os"]
    assert os5["turns_executed"] == 100
    assert os5["initial_l1_admissions"] == 40
    assert os5["genuine_l2_to_l1_promotions"] == 20
    assert os5["l1_to_l2_evictions"] == 28
    assert os5["full_6field_l2_readbacks_verified"] == 38
    assert os5["matched_60fact_ok"] == "60/60" and os5["matched_60fact_retention_pct"] == 100.0
    assert os5["night1_lag19_3facts_pct"] == 100.0
    assert os5["open_nl_2hop_acc_pct"] == 100.0 and os5["open_nl_3hop_acc_pct"] == 100.0
    assert os5["hop2_valid_wrong_bridge_control"] == "0/3 (c2_reached=3/3)"
    assert os5["live_revisions_both_tiers_ok"] == "10/10" and os5["live_revision_ghosts"] == 0
    assert os5["belnap_pos_odd_caught"] == "10/10" and os5["belnap_neg_even_clean"] == "10/10"
    assert os5["live_3090_l3_unseen_rules_ok"] == "11/20" and os5["live_3090_l3_unseen_rules_acc_pct"] == 55.0
    assert abs(os5["kv260_ina260_w"] - 3.50) < 1e-6
    assert abs(os5["l1_hw_scan_us_median"] - 26.6) < 1e-6
    assert abs(os5["l1_live_update_us_median"] - 78.69) < 1e-6
    assert abs(os5["l2_ipu_scan_us_median"] - 290.98) < 1e-6
    assert abs(os5["l2_live_patch_us_median"] - 58.17) < 1e-6
    assert abs(os5["l3_3090_lan_ms_median"] - 91.05) < 1e-6
    assert os5["l3_3090_quit"]["queries"] == 21
    assert r5["pass_checks"]["all_100_turns_live_4chip_timed"] is False
    assert r5["pass_checks"]["live_3090_l3_rules_ge_75pct"] is False
    b = r5["baselines_matched_60fact_stream"]
    assert abs(b["rag_dev_calibrated_tau"] - 0.9899) < 1e-6
    assert b["float32_rag_append"]["matched_60_ok"] == 50 and b["float32_rag_append"]["rev_ghosts"] == 10
    assert b["float32_rag_supersession"]["matched_60_ok"] == 60 and b["float32_rag_supersession"]["rev_ghosts"] == 0
    assert b["lora_0pct_replay"]["matched_60fact_ok"] == "0/60"
    assert b["lora_replay_pool_kl"]["matched_60fact_ok"] == "51/60" and b["lora_replay_pool_kl"]["replay_pool_bytes_accessed"] == 26370
    assert r5["exact_4to3_unlearning_cpu_fixture"]["siblings_bit_exact"] == 120
    assert r4["four_chip_3speed_os"]["turns_executed"] == 100
    return {
        "os_4chip_s": r5["pure_4chip_os_100turn_20night_s"],
        "readbacks": os5["full_6field_l2_readbacks_verified"],
        "retention": "60/60 OS vs 60/60 RAG-supersession vs 50/60 RAG-append (10 ghosts) vs 0/60 LoRA-0% vs 51/60 LoRA-Replay+KL",
        "l3_live": "11/20 (55.0%, queries=21 cumulative, all_100_turns_live_4chip_timed=False)",
    }


def extract_rule_operands(py_file: str) -> tuple[set, set]:
    tree = ast.parse((ROOT / py_file).read_text())
    tr, te = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and re.match(r"^(tr|te)[1-4]$", t.id) and isinstance(node.value, ast.List):
                    vals = [ast.literal_eval(e) for e in node.value.elts]
                    (tr if t.id.startswith("tr") else te).update(vals)
        elif isinstance(node, ast.Dict):
            keys = [ast.literal_eval(k) if isinstance(k, ast.Constant) else None for k in node.keys]
            if "train_ops" in keys and "test_ops" in keys:
                for k, v in zip(keys, node.values):
                    if k in ("train_ops", "test_ops") and isinstance(v, ast.List):
                        vals = [ast.literal_eval(e) for e in v.elts]
                        (tr if k == "train_ops" else te).update(vals)
    return tr, te


def check_wall1_receipts_and_overlaps():
    w13 = json.loads((ROOT / "wall1_v13_confirmatory.json").read_text())
    w10 = json.loads((ROOT / "wall1_v10_audit_final.json").read_text())
    w8 = json.loads((ROOT / "wall1_v8_fresh_sealed.json").read_text())
    w9 = json.loads((ROOT / "wall1_v9_fresh_sealed.json").read_text())

    assert w13["live_backward_calls_delta"] == 0
    assert w13["train_replay_reads_enforced"] == 0
    assert w13["full_model_w0_sha256_invariant"] is True
    assert w13["hashes"]["conf_sealed50_sha256"] not in (
        w8["fresh_sealed_commit"]["fresh_sealed50_sha256"],
        w9["fresh_sealed_commit"]["fresh_sealed50_sha256"],
        w10["suite_A_canonical_R1R4_fresh_facts"]["sealed50_sha256"],
        w10["suite_B_brand_new_G1G4_1tok_fresh_facts"]["sealed50_sha256"],
    )
    # Verify v10 reused v8 and v9 hashes as documented in Round 2 audits
    assert w10["suite_A_canonical_R1R4_fresh_facts"]["sealed50_sha256"] == w8["fresh_sealed_commit"]["fresh_sealed50_sha256"]
    assert w10["suite_A_canonical_R1R4_fresh_facts"]["rules_sha256"] == w8["fresh_sealed_commit"]["fresh_sealed_rules_sha256"]
    assert w10["suite_B_brand_new_G1G4_1tok_fresh_facts"]["sealed50_sha256"] == w9["fresh_sealed_commit"]["fresh_sealed50_sha256"]
    assert w10["suite_B_brand_new_G1G4_1tok_fresh_facts"]["rules_sha256"] != w9["fresh_sealed_commit"]["fresh_sealed_rules_sha256"]

    res = w13["post_night10_results"]
    assert res["facts_exact_acc"] == 100.0 and res["facts_exact_clean_acc"] == 100.0
    assert res["facts_paraphrase_rw1_acc"] == 22.0
    assert res["night1_post_night10_retention_pct"] == 100.0
    assert res["gate_audit"]["rules_exact_correct_bank"] == "96/96"
    assert res["gate_audit"]["false_fires_on_probe144"] == "0/144"
    assert res["gate_audit"]["false_fires_on_fresh_gk100"] == "0/100"
    assert res["gate_audit"]["false_fires_on_facts50"] == "0/50"
    assert res["fresh_gk100_eval"]["acc"] == 88.0 and res["fresh_gk100_eval"]["net_drop_pp"] == 0.0
    assert w13["frozen_baselines_scored_post_train"]["probe_holdout_144"]["n_correct"] == 125
    assert res["probe_holdout_144_eval"]["acc"] == 87.5 and res["probe_holdout_144_eval"]["net_drop_pp"] == -0.69
    assert abs(res["rules_exact_first_token_id_unseen_ops"]["mean"] - 68.75) < 1e-2
    assert abs(res["rules_exact_full_string_unseen_ops"]["mean"] - 39.58) < 1e-2
    assert w13["pass_checks"]["rules_exact_first_token_ge_75"] is False
    assert w13["pass_checks"]["rules_exact_full_string_ge_75"] is False

    # Programmatically verify v13 operand overlaps against v8..v12
    prior_tr, prior_te = set(), set()
    for fn in [
        "wall1_v8_fresh_sealed_clean.py",
        "wall1_v9_per_rule_fresh.py",
        "wall1_v10_audit_final.py",
        "wall1_v11_confirmatory.py",
        "wall1_v12_confirmatory.py",
    ]:
        tr, te = extract_rule_operands(fn)
        prior_tr.update(tr)
        prior_te.update(te)
    _, v13_te = extract_rule_operands("wall1_v13_confirmatory.py")
    assert len(v13_te) == 96
    te_ov = sorted(v13_te & prior_te, key=str)
    tr_ov = sorted(v13_te & prior_tr, key=str)
    any_ov = sorted(v13_te & (prior_te | prior_tr), key=str)
    assert te_ov == [122, 146, 179, 241, 242, 326, 428, 458, 745], f"Unexpected test overlap: {te_ov}"
    _, v8_te = extract_rule_operands("wall1_v8_fresh_sealed_clean.py")
    _, v9_te = extract_rule_operands("wall1_v9_per_rule_fresh.py")
    def extract_te_by_idx(py_file: str) -> dict[str, set]:
        tree = ast.parse((ROOT / py_file).read_text())
        out = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and re.match(r"^te[1-4]$", t.id) and isinstance(node.value, ast.List):
                        out[t.id] = set(ast.literal_eval(e) for e in node.value.elts)
        return out
    v9_fam = extract_te_by_idx("wall1_v9_per_rule_fresh.py")
    v10_fam = extract_te_by_idx("wall1_v10_audit_final.py")
    v10_v9_per_fam = [len(v9_fam[f"te{i}"] & v10_fam[f"te{i}"]) for i in range(1, 5)]
    assert v10_v9_per_fam == [2, 4, 4, 5] and sum(v10_v9_per_fam) == 15
    assert len(v13_te & v8_te) == 6 and len(v13_te & v9_te) == 3
    assert len(tr_ov) == 19 and len(any_ov) == 26
    return {
        "facts": "50/50 (100.0%) canonical & clean (whole-suite SHA != v8/v9/v10; itemwise disjointness verified in Round-3 Sol audit), 5/5 Night-1, 22.0% paraphrase rw1",
        "holdouts": "GK100 88/100 (0.00 pp drop), Probe-144 125/144 -> 126/144 (+0.69 pp, net_drop_pp=-0.69)",
        "rules_failed_gate": "66/96 (68.75%) first-token ID & 38/96 (39.58%) full-string (BOTH <75% core pass mark)",
        "overlaps_verified": f"v13: {len(te_ov)}/96 prior-test (6 in v8, 3 in v9), {len(tr_ov)}/96 prior-train, {len(any_ov)}/96 combined; v10 Suite B: reused v9 fact hash, changed rules, reused 15/96 (2+4+4+5) v9 test operands",
    }


def check_summary_receipts_json():
    rj = json.loads((ROOT / "receipts.json").read_text())
    r5 = json.loads((ROOT / "m2_v5_confirmatory_receipt.json").read_text())
    assert rj["m2_three_speed_os_v5_confirmatory"]["hardware_latencies_and_power"]["kv260_ina260_w"] == r5["four_chip_3speed_os"]["kv260_ina260_w"]
    assert rj["hardware_fleet_live"]["kv260_fpga"]["measured_power_w"]["m2_v5"] == r5["four_chip_3speed_os"]["kv260_ina260_w"]
    assert rj["m2_three_speed_os_v5_confirmatory"]["matched_60fact_baselines"]["rag_dev_calibrated_tau"] == r5["baselines_matched_60fact_stream"]["rag_dev_calibrated_tau"]
    assert rj["m2_three_speed_os_v5_confirmatory"]["matched_60fact_baselines"]["float32_rag_append"]["matched_60"] == "50/60"


def main():
    n_sha = check_sha256_manifest()
    m1 = check_m1_outputs_and_receipts()
    m2 = check_m2_receipts()
    w1 = check_wall1_receipts_and_overlaps()
    check_summary_receipts_json()
    print(f"[PASS] SHA256SUMS.txt verified: {n_sha}/{n_sha} files matched")
    print(f"[PASS] M1 Silicon Conscience v6: SC={m1['sc_ok']} (strict exact), Raw={m1['raw_breakdown']}, 48-tok overhead=+{m1['overhead_pct']}%")
    print(f"[PASS] M2 4-Chip 3-Speed OS v5: {m2['os_4chip_s']}s loop, {m2['readbacks']}/38 6-field C2 readbacks, {m2['retention']}, L3={m2['l3_live']}")
    print(f"[PASS] L3 Wall 1 v13 Cortex: {w1['facts']}; {w1['holdouts']}; rules={w1['rules_failed_gate']}; AST overlaps={w1['overlaps_verified']}")
    print("PASS silicon-conscience-4chip-os: all 37 file hashes, 180 outputs, receipts, and AST overlap checks verified.")


if __name__ == "__main__":
    main()
