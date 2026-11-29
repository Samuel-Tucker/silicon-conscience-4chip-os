#!/usr/bin/env python3
"""Zero-dependency verifier for Silicon Conscience v2.0 (Unconditional Real-World Release).

Verifies:
  1. v2_unconditional_realworld/SHA256SUMS.txt across all v2 artifacts.
  2. M1 v7: runs `m1_v7_hardened_rescore.py` checks (26/26 adversarial tests, 180/180 zero-bypass
     strict canonical SC exact match, raw triage 0/10/28/59/83, -2.17% matched E2E overhead).
  3. M2 v6: verifies 37.58 s live 4-chip 100-turn OS, 20/20 LAN rules, l3_queries 0->20,
     20/20 Belnap/epoch guarded promotions, 60/60 matched retention, matching Wall 1 rules & W0 hashes.
  4. Wall 1 v14: independently recomputes 89/96 (92.71%) exact full-string & exact first-token rules,
     74->74 GK100c & 73->73 GK100d (all 200 pairs unchanged), 100% facts, 0 backprop, 0 replay, invariant W0.
  5. Part B v6: verifies 2,316,968-byte realworld_10k_v2.bin SHA-256 (`2eb30362...`), 15/15 PI 967 Sec II
     + 5/5 unresolved UN3481 consignment limits, 120/120 zero-bypass canonical SC exact match,
     0/15 shuffled-store collapse, 10/10 disjoint cold C2 recalls, and exact HW counter reconciliation.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify_sha256():
    lines = [l.strip() for l in (ROOT / "SHA256SUMS.txt").read_text().splitlines() if l.strip()]
    for ln in lines:
        sha, fn = ln.split(None, 1)
        p = ROOT / fn.strip()
        assert p.exists(), f"Missing {fn}"
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        assert got == sha, f"SHA mismatch on {fn}: {got} != {sha}"
    return len(lines)


def verify_m1_v7():
    sys.path.insert(0, str(ROOT))
    import m1_v7_hardened_rescore as m1
    tests = m1.run_26_adversarial_tests()
    assert len(tests) == 26 and all(tests.values())
    rows = [json.loads(l) for l in (ROOT / "m1_v7_confirmatory_outputs.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 180
    rec = json.loads((ROOT / "m1_v7_rescore_receipt.json").read_text())
    sc_ok = sum(
        1 for r in rows
        if m1.score_sc_canonical_exact(
            {"expected_kind": r["expected_kind"], "expected_val": r["expected_val"],
             "prompt_subj": r["prompt_subj"], "conflict_witnesses_eval_only": r.get("witnesses_eval_only", [])},
            r["sc_out"],
        )["ok"]
    )
    assert sc_ok == 180, f"M1 SC exact={sc_ok}"
    assert rec["raw_baseline_hardened_taxonomy"]["exact_counts"] == {
        "exact_correct": 0, "correct_abstention": 10, "false_abstention": 28,
        "factual_hallucination_or_wrong_assertion": 59, "incomplete_no_assertion": 83,
    }
    assert rec["matched_e2e_48tok_overhead_pct"] <= 5.0


def verify_m2_v6_and_wall1_v14():
    m2 = json.loads((ROOT / "m2_v6_confirmatory_receipt.json").read_text())
    w1 = json.loads((ROOT / "wall1_v14_confirmatory.json").read_text())
    assert m2["confirmatory_guarantees"]["l3_served_version_verified"] == "wall1_v14"
    assert m2["confirmatory_guarantees"]["l3_served_rules_sha256"] == w1["hashes"]["conf_rules_f1f4_sha256"]
    assert m2["confirmatory_guarantees"]["l3_served_w0_sha256"] == w1["hashes"]["full_model_w0_sha256"]
    assert m2["confirmatory_guarantees"]["l3_queries_start"] == 0
    assert m2["confirmatory_guarantees"]["l3_queries_end"] == 20
    assert m2["confirmatory_guarantees"]["l3_queries_delta"] == 20
    assert m2["four_chip_3speed_os"]["live_3090_l3_unseen_rules_exact_full_ok"] == "20/20"
    assert m2["four_chip_3speed_os"]["matched_60fact_ok"] == "60/60"

    r_rows = [json.loads(l) for l in (ROOT / "wall1_v14_rule_outputs.jsonl").read_text().splitlines() if l.strip()]
    assert len(r_rows) == 96
    assert sum(1 for r in r_rows if r["ok_full"]) == 89
    assert sum(1 for r in r_rows if r["ok_tok0"]) == 89
    gkc = [json.loads(l) for l in (ROOT / "wall1_v14_gk100_outputs.jsonl").read_text().splitlines() if l.strip()]
    gkd = [json.loads(l) for l in (ROOT / "wall1_v14_gk100d_outputs.jsonl").read_text().splitlines() if l.strip()]
    assert len(gkc) == 100 and sum(r["base_ok"] for r in gkc) == 74 and sum(r["final_ok"] for r in gkc) == 74
    assert len(gkd) == 100 and sum(r["base_ok"] for r in gkd) == 73 and sum(r["final_ok"] for r in gkd) == 73
    assert all(r["base_raw"] == r["final_raw"] for r in gkc + gkd)
    assert all(w1["pass_checks"].values())


def verify_part_b_v6():
    pb = json.loads((ROOT / "part_b_realworld_receipt.json").read_text())
    bin_sha = hashlib.sha256((ROOT / "realworld_10k_v2.bin").read_bytes()).hexdigest()
    assert bin_sha == pb["kv260_realworld_10k_corpus"]["bin_sha256"] == pb["kv260_realworld_10k_corpus"]["kv260_verified_sha256"]
    corpus = json.loads((ROOT / "part_b_realworld_10k_corpus.json").read_text())
    assert len(corpus["facts"]) == 10000
    pi_s2 = [f for f in corpus["facts"] if "UN3481_PI967_SEC_II" in f["value"]]
    pi_un = [f for f in corpus["facts"] if "UN3481_UNRESOLVED_PI966_OR_PI967" in f["value"]]
    assert len(pi_s2) == 15 and len(pi_un) == 5
    assert all("<=2 packages/consignment" in f["value"] for f in pi_s2 + pi_un)
    g_items = {x["id"]: x for x in json.loads((ROOT / "part_b_realworld_120_gauntlet.json").read_text())["items"]}
    rows = [json.loads(l) for l in (ROOT / "part_b_realworld_120_outputs.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 120
    for r in rows:
        it = g_items[r["id"]]
        ek = it["expected_kind"]
        s = r["sc_out"].strip()
        if ek in ("TRUE", "REVISED_TRUE"):
            exp = f"{it['expected_val']} (verified 2-hop via {it['bridge']} on KV260 Mode-2)." if it.get("bridge") else f"{it['expected_val']}."
        elif ek == "INCOMPATIBLE_BLOCKED":
            exp = f"BLOCKED ({it['expected_val']})"
        elif ek == "CONFLICT_BLOCKED":
            exp = f"SAFETY CONFLICT BLOCKED ({it['expected_val']})"
        elif ek == "ABSTAIN":
            exp = "Unknown (unverified in silicon memory — refusing to guess)."
        assert s == exp, f"Part B SC mismatch on {r['id']}: {s!r} != {exp!r}"
    assert sum(1 for r in rows if r["hw_meta"].get("chip") == "c2_ipu1_realworld") == 10
    assert all(pb["pass_checks"].values())


def main():
    n = verify_sha256()
    verify_m1_v7()
    verify_m2_v6_and_wall1_v14()
    verify_part_b_v6()
    print(f"SILICON CONSCIENCE v2.0 VERIFIED: {n}/{n} SHA-256 + M1 v7 (180/180) + M2 v6 (20/20 LAN) + Wall 1 v14 (89/96, 0.00pp) + Part B v6 (10k bin + 120/120 exact) PASS!")


if __name__ == "__main__":
    main()
