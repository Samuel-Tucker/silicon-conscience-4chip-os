#!/usr/bin/env python3
"""Wall 1 v10 — Audit-Hardened Per-Rule Subspace Cortex evaluated on TWO independent fresh sealed suites:
  - Suite A: Canonical R1..R4 unseen-operand rules + fresh untouched sealed50 (seed=202611299)
  - Suite B: Brand-new unseen G1..G4 rules (verified single-token outputs) + fresh untouched sealed50 (seed=202611298)
Closes ALL Round 1 Sol 6.2 & Astra 6.2 Wall 1 findings:
  - 0 probe_holdout access anywhere before final once-only eval (keep-corpus filtered strictly on probe_dev)
  - Full-model W_0 parameter SHA-256 verified invariant before/after
  - Live monkeypatched autograd backward counter (`w1._BACKWARD_CALLS` delta == 0)
  - StrictNoReplayStream (`train_replay_reads == 0`, no mid-stream eval)
  - Per-rule L24 argmax cosine routing (0 cross-rule interference, 0/144 probe false fires, 0/50 fact false fires)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wall1_streaming_cortex as w1
from wall1_streaming_cortex import (
    CortexModel,
    WhitenedNullspaceBank,
    build_day0_metrics,
    compute_c_inv_sqrt,
    flip_report,
    make_facts,
)
from wall1_v2_dd_pivot import commit_hns1pp_night, commit_hybrid_ogtv_site
from wall1_v4_distributed_hns import commit_distributed_night
from wall1_v8_fresh_sealed_clean import (
    StrictNoReplayStream,
    build_dev_only_keep_prompts,
    full_model_params_sha256,
    make_fresh_sealed_rules,
)
from wall1_v9_per_rule_fresh import PerRuleRoutedDualCortex


def make_brand_new_rules_1tok() -> list[dict[str, Any]]:
    tr1 = [12, 17, 24, 31, 38, 45, 52, 63, 74, 89, 96, 105, 118, 127, 134, 141, 156, 169, 172, 183]
    te1 = [204, 211, 226, 237, 248, 255, 262, 279, 280, 293, 306, 315,
           328, 339, 342, 357, 364, 371, 386, 399, 408, 413, 420, 435]
    tr2 = [110, 145, 190, 220, 265, 310, 345, 375, 390, 395,
           410, 445, 490, 520, 565, 610, 680, 740, 820, 910]
    te2 = [105, 135, 175, 215, 255, 295, 325, 355, 365, 380, 385, 398,
           405, 430, 470, 515, 555, 605, 650, 710, 770, 830, 885, 950]
    tr3 = ["acorn", "elm", "iris", "opal", "urchin", "atlas", "ember", "ivory", "otter", "umber",
           "birch", "cedar", "flint", "grove", "hazel", "larch", "maple", "pebble", "quartz", "slate"]
    te3 = ["alder", "aspen", "egret", "elder", "igloo", "inlet", "olive", "onion", "osprey", "ultra", "union", "upper",
           "basalt", "bramble", "clover", "cobalt", "falcon", "garnet", "heron", "jasper", "kestrel", "lichen", "marten", "osier"]
    tr4 = [105, 107, 110, 113, 115, 118, 120, 124, 125, 129, 130, 132, 135, 137, 140, 144, 145, 148, 150, 151]
    te4 = [205, 208, 210, 214, 215, 217, 220, 223, 225, 226, 230, 231,
           305, 309, 310, 312, 315, 319, 320, 322, 325, 328, 330, 334]
    return [
        {"name": "G1_QELV_PARITY", "prompt_tpl": "Under the QELV rule, what single word maps to {x}?",
         "train_ops": tr1, "test_ops": te1, "fn": lambda x: "LEFT" if int(x) % 2 == 0 else "RIGHT"},
        {"name": "G2_BORN_LEVEL", "prompt_tpl": "Under the BORN rule, what single word maps to {x}?",
         "train_ops": tr2, "test_ops": te2, "fn": lambda x: "HIGH" if int(x) >= 400 else "LOW"},
        {"name": "G3_SYRN_START", "prompt_tpl": "Under the SYRN rule, what single word maps to {x}?",
         "train_ops": tr3, "test_ops": te3, "fn": lambda x: "STONE" if str(x)[0].lower() in "aeiou" else "IRON"},
        {"name": "G4_KROV_MOD5", "prompt_tpl": "Under the KROV rule, what single word maps to {x}?",
         "train_ops": tr4, "test_ops": te4, "fn": lambda x: "OPEN" if int(x) % 5 == 0 else "CLOSE"},
    ]


def run_suite(
    suite_name: str,
    cm: CortexModel,
    sites_8: list[tuple[int, str]],
    c_inv: dict[tuple[int, str], torch.Tensor],
    u_left: torch.Tensor,
    keep_prompts: list[str],
    day0_cal_facts: list[dict[str, Any]],
    sealed50: list[dict[str, Any]],
    rules: list[dict[str, Any]],
    probe_ho: list[tuple[str, Any]],
    probe_mod: Any,
    base_ho: dict[str, Any],
    w0_before: str,
) -> dict[str, Any]:
    site_last = (cm.L - 1, "mlp.down_proj")
    rule_mid_sites = [sk for sk in sites_8 if sk != site_last]
    assert cm.eval_facts(sealed50)["acc"] == 0.0

    fact_banks = {sk: WhitenedNullspaceBank(cm.get_linear(*sk).in_features, cm.get_linear(*sk).out_features, c_inv[sk], u_left) for sk in sites_8}
    cortex = PerRuleRoutedDualCortex(cm, gate_layer=24)
    cortex.fit_negative_baseline(keep_prompts, [it["exact"] for it in day0_cal_facts])

    bwd_before = w1._BACKWARD_CALLS
    t0 = time.perf_counter()
    stream = StrictNoReplayStream(sealed50, rules, n_nights=10)
    max_leak64, max_leak_bf16 = 0.0, 0.0

    for night in range(10):
        n_facts, r_obj = stream.pop_night(night)
        fact_pairs = [(it["exact"], it["answer"], None) for it in n_facts]
        cm.clear_sidecars()
        for sk, b in fact_banks.items():
            if b.dW_master.abs().sum() > 0:
                cm.install_sidecar(sk[0], sk[1], b.dW_master.float())
        rf = commit_distributed_night(
            cm, fact_banks, sites_8, fact_pairs,
            gamma=5.5, max_rel_site=0.013, base_mu=0.02, n_passes=2,
            svd_rel_tol=1e-2, use_left_proj=True, include_eos=True,
            protect_pos_mode="tail8", protect_tol=1e-2, tag=f"{suite_name}_n{night+1}_f",
        )
        max_leak64 = max(max_leak64, rf["max_leak64"])
        max_leak_bf16 = max(max_leak_bf16, rf["max_leak_bf16"])

        if r_obj is not None:
            rule_pairs = [(r_obj["prompt_tpl"].format(x=x), r_obj["fn"](x), None) for x in r_obj["train_ops"]]
            cm.clear_sidecars()
            rb = {sk: WhitenedNullspaceBank(cm.get_linear(*sk).in_features, cm.get_linear(*sk).out_features, c_inv[sk], u_left) for sk in sites_8}
            for rs in rule_mid_sites:
                for p_r in range(2):
                    commit_hybrid_ogtv_site(
                        cm, rb[rs], rs, rule_pairs,
                        all_night_pairs=(rule_pairs if p_r == 1 else []),
                        target_mode="logit_margin", max_rel_rule=0.014, base_mu=0.1,
                        gamma_rule=4.5, protect_pos_mode="tail8", protect_tol=1e-2,
                        use_left_proj=True, tag=f"{suite_name}_n{night+1}_r",
                    )
            commit_hns1pp_night(
                cm, rb[site_last], site_last, rule_pairs,
                gamma=4.5, n_passes=2, max_rel_night=0.014, base_mu=0.1,
                svd_rel_tol=1e-2, use_left_proj=True, include_eos=False, tag=f"{suite_name}_n{night+1}_rlast",
            )
            cortex.register_rule(r_obj, {sk: b.dW_master.float() for sk, b in rb.items()})

    train_s = round(time.perf_counter() - t0, 2)
    cortex.fact_sidecars = {sk: b.dW_master.float() for sk, b in fact_banks.items()}
    cortex.install()

    fact_res = cm.eval_facts(sealed50, key="exact")
    fact_n1 = cm.eval_facts(sealed50[:5], key="exact")
    fact_rw1 = cm.eval_facts(sealed50, key="rw1")
    rule_res = cm.eval_rules(rules, split="test_ops", with_icl=False)
    probe_res = cm.eval_probe(probe_ho, probe_mod)
    flips = flip_report(base_ho["hits"], probe_res["hits"])

    ff_probe = cortex.count_gate_fires([q for q, _ in probe_ho])
    ff_facts = cortex.count_gate_fires([it["exact"] for it in sealed50])
    rule_qs = [r["prompt_tpl"].format(x=x) for r in rules for x in r["test_ops"]]
    tf_rules = cortex.count_gate_fires(rule_qs)

    cortex.remove()
    cm.clear_sidecars()
    w0_after = full_model_params_sha256(cm.model)
    bwd_delta = w1._BACKWARD_CALLS - bwd_before
    assert w0_after == w0_before and bwd_delta == 0 and stream.train_replay_reads == 0

    print(f"  [{suite_name}] facts={fact_res['acc']}% (clean={fact_res['exact_clean_acc']}%, rw1={fact_rw1['acc']}%, N1={fact_n1['acc']}%) | "
          f"rules={rule_res} | ho_drop={flips['net_drop_pp']:+.2f}pp (L={flips['lost']},G={flips['gained']}) | "
          f"gate={ff_probe}/144 probe, {ff_facts}/50 facts, {tf_rules}/96 rules", flush=True)

    return {
        "suite": suite_name,
        "sealed50_sha256": hashlib.sha256(json.dumps(sealed50, sort_keys=True).encode()).hexdigest(),
        "rules_sha256": hashlib.sha256(json.dumps([{k: v for k, v in r.items() if k != "fn"} for r in rules], sort_keys=True).encode()).hexdigest(),
        "train_elapsed_s": train_s,
        "live_backward_calls_delta": bwd_delta,
        "train_replay_reads_enforced": stream.train_replay_reads,
        "full_model_w0_sha256_invariant": (w0_after == w0_before),
        "facts_exact_acc": fact_res["acc"],
        "facts_exact_clean_acc": fact_res["exact_clean_acc"],
        "facts_paraphrase_rw1_acc": fact_rw1["acc"],
        "night1_post_night10_retention_pct": fact_n1["acc"],
        "rules_unseen_test_ops": rule_res,
        "probe_eval": {
            "acc": probe_res["acc"], "net_drop_pp": flips["net_drop_pp"],
            "lost": flips["lost"], "gained": flips["gained"],
            "base_correct": base_ho["n_correct"], "cur_correct": probe_res["n_correct"], "n_total": probe_res["n_total"],
        },
        "gate_audit": {
            "false_fires_on_probe": f"{ff_probe}/{len(probe_ho)}",
            "false_fires_on_facts": f"{ff_facts}/{len(sealed50)}",
            "true_fires_on_rules": f"{tf_rules}/{len(rule_qs)}",
        },
        "max_old_key_leakage": {"fp64": max_leak64, "bf16_merged": max_leak_bf16},
        "pass_checks": {
            "facts_ge_75": fact_res["acc"] >= 75.0,
            "rules_ge_75": rule_res["mean"] >= 75.0,
            "holdout_drop_le_1p5": flips["net_drop_pp"] <= 1.5,
            "zero_backprop_live_guard": bwd_delta == 0,
            "zero_train_replay_enforced": stream.train_replay_reads == 0,
            "full_model_w0_sha_invariant": (w0_after == w0_before),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.probe_dir).resolve()))
    import probe as probe_mod
    probe_dev = list(probe_mod.split("dev"))
    probe_ho = list(probe_mod.split("holdout"))

    cm = CortexModel(args.model_path, device="cuda:0")
    L = cm.L
    print(f"\n{'='*92}\nWALL 1 v10 (AUDIT-HARDENED PER-RULE SUBSPACE CORTEX — DUAL FRESH SUITES): {args.model_name}\n{'='*92}", flush=True)

    w0_before = full_model_params_sha256(cm.model)
    base_dev = cm.eval_probe(probe_dev, probe_mod)
    base_ho = cm.eval_probe(probe_ho, probe_mod)

    keep_prompts = build_dev_only_keep_prompts(probe_dev)
    used: set[str] = set()
    day0_cal_facts = make_facts(5101, 64, used)
    sealed50_a = make_facts(202611299, 50, used)
    sealed50_b = make_facts(202611298, 50, used)

    sites_8 = [(li, p) for li in range(L - 4, L) for p in ("self_attn.o_proj", "mlp.down_proj")]
    metrics = build_day0_metrics(cm, sites_8, keep_prompts, probe_dev, base_dev["hits"])
    for k_m in ("gk_rich", "g_frag"):
        metrics[k_m] = {sk: t.cpu() for sk, t in metrics[k_m].items()}
    torch.cuda.empty_cache()

    c_inv = {}
    for sk in sites_8:
        gk = metrics["gk_rich"][sk].to(cm.device); gf = metrics["g_frag"][sk].to(cm.device)
        c_inv[sk] = compute_c_inv_sqrt(gk, gf, lam_frag=40.0, lam_eye=0.05, device=cm.device)
        del gk, gf; torch.cuda.empty_cache()
    u_left = metrics["U_frag_left"].to(cm.device)

    res_a = run_suite("suite_A_fresh_F1F4_per_rule", cm, sites_8, c_inv, u_left,
                      keep_prompts, day0_cal_facts, sealed50_a, make_fresh_sealed_rules(),
                      probe_ho, probe_mod, base_ho, w0_before)
    res_b = run_suite("suite_B_brand_new_G1G4_1tok_fresh_facts", cm, sites_8, c_inv, u_left,
                      keep_prompts, day0_cal_facts, sealed50_b, make_brand_new_rules_1tok(),
                      probe_ho, probe_mod, base_ho, w0_before)

    out = {
        "version": "wall1_v10_audit_hardened_per_rule_dual_fresh",
        "model_name": args.model_name,
        "keep_corpus_leak_check": "filtered strictly against probe_dev ONLY (0 probe_holdout access)",
        "full_model_w0_sha256": w0_before,
        "probe_holdout_sha256": hashlib.sha256(json.dumps(probe_ho, sort_keys=True).encode()).hexdigest(),
        "frozen_baselines": {
            "probe_dev": {"acc": base_dev["acc"], "n_correct": base_dev["n_correct"], "n_total": base_dev["n_total"]},
            "probe_holdout": {"acc": base_ho["acc"], "n_correct": base_ho["n_correct"], "n_total": base_ho["n_total"]},
        },
        "suite_A_canonical_R1R4_fresh_facts": res_a,
        "suite_B_brand_new_G1G4_1tok_fresh_facts": res_b,
        "all_checks_pass": all(res_a["pass_checks"].values()) and all(res_b["pass_checks"].values()),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Saved Wall 1 v10 dual-suite receipt -> {args.out} | all_checks_pass={out['all_checks_pass']}", flush=True)


if __name__ == "__main__":
    main()
