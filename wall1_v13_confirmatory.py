#!/usr/bin/env python3
"""Wall 1 v13 — FINAL ONE-SHOT CONFIRMATORY EVALUATION of Nearest-Prototype Per-Rule Subspace Cortex
with `include_eos=True` on Rules (clean single-word termination!) on 100% BRAND-NEW UNTOUCHED `E1..E4` + `seed=2026113002`!

Fixes the v12 `include_eos=False` concatenation bug (`"REDBLUEBLUE..."` where token 0 was exact `"RED"` but
no EOS was supervised) cleanly by setting `include_eos=True` on rule writes (matching fact writes!) and
scoring BOTH `exact_full_string_acc` (`raw.strip() == gold`) AND `exact_first_token_acc` (`gen_tok0 == gold_tok0`)
on a 100% BRAND-NEW UNTOUCHED confirmatory suite `E1..E4` (programmatically asserted ZERO overlap with v8..v12!).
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
)
from wall1_v11_confirmatory import eval_fresh_gk, make_fresh_gk100_probe
from wall1_v12_confirmatory import (
    ALL_PRIOR_NUM,
    ALL_PRIOR_STR,
    NearestProtoPerRuleCortex,
    serve_live_l3_http,
)

V12_NUM = {
    16, 21, 28, 35, 46, 53, 68, 75, 86, 93, 104, 119, 126, 141, 148, 155, 166, 173, 184, 199, 206, 213, 224, 239,
    118, 144, 174, 202, 238, 276, 318, 352, 388, 424, 456, 488, 518, 552, 594, 634, 672, 724, 764, 812, 862, 916, 944, 978,
    410, 412, 570, 422, 580, 433, 440, 443, 450, 453, 460, 463, 590, 473, 480, 483, 490, 493, 535, 538, 545, 547, 565, 568,
}
V12_STR = {
    "albatross", "alcazar", "alkali", "amethyst", "antler", "earwig", "eclair", "eggnog", "elmwood", "ibis", "indigo", "impala",
    "balcony", "barley", "calico", "canopy", "domino", "ferret", "garland", "hammock", "jigsaw", "kennel", "locket", "marmot",
}
PRIOR_V8_V12_NUM = ALL_PRIOR_NUM | V12_NUM
PRIOR_V8_V12_STR = ALL_PRIOR_STR | V12_STR


def make_confirmatory_rules_e1e4() -> list[dict[str, Any]]:
    # 100% BRAND-NEW disjoint operands & verified 1-token answers (ZERO overlap with v8..v12!)
    tr1 = [18, 23, 30, 37, 48, 57, 70, 77, 88, 95, 106, 121, 128, 143, 152, 159, 168, 177, 186, 201]
    te1 = [20, 25, 32, 39, 50, 59, 72, 79, 90, 97, 108, 123,
           132, 145, 154, 161, 170, 179, 188, 203, 212, 219, 228, 241]

    tr2 = [116, 142, 172, 200, 236, 274, 316, 350, 386, 422,
           516, 550, 592, 632, 670, 722, 762, 810, 860, 914]
    te2 = [122, 146, 176, 207, 242, 278, 326, 358, 392, 428, 458, 492,
           522, 558, 598, 638, 678, 726, 766, 818, 866, 922, 952, 982]

    tr3 = ["abacus", "accent", "agenda", "alpine", "amaze", "earl", "edible", "effort", "iceman", "ignite",
           "baboon", "ballad", "cactus", "carpet", "dancer", "fabric", "gadget", "harbor", "jargon", "kernel"]
    te3 = ["abalone", "acacia", "adverb", "alibi", "amnesty", "eardrum", "ecology", "effigy", "iceberg", "idyll", "imprint", "incense",
           "baffle", "ballot", "camber", "canteen", "dapper", "fathom", "gasket", "harrow", "jester", "kimono", "lagoon", "magnet"]

    tr4 = [615, 617, 625, 628, 635, 637, 645, 648, 655, 659, 665, 667, 675, 678, 685, 689, 695, 697, 705, 708]
    te4 = [610, 612, 620, 622, 630, 633, 640, 643, 660, 663, 670, 673,
           680, 683, 690, 692, 700, 703, 715, 718, 730, 733, 745, 748]

    assert not (set(te1) & PRIOR_V8_V12_NUM), f"overlap te1: {set(te1) & PRIOR_V8_V12_NUM}"
    assert not (set(te2) & PRIOR_V8_V12_NUM), f"overlap te2: {set(te2) & PRIOR_V8_V12_NUM}"
    assert not (set(te3) & PRIOR_V8_V12_STR), f"overlap te3: {set(te3) & PRIOR_V8_V12_STR}"
    assert not (set(te4) & PRIOR_V8_V12_NUM), f"overlap te4: {set(te4) & PRIOR_V8_V12_NUM}"
    assert not (set(tr1) & set(te1)) and not (set(tr2) & set(te2))
    assert not (set(tr3) & set(te3)) and not (set(tr4) & set(te4))

    return [
        {"name": "E1_KAZM_PARITY", "prompt_tpl": "Under the KAZM parity rule, what single token maps to {x}?",
         "train_ops": tr1, "test_ops": te1, "fn": lambda x: "RED" if int(x) % 2 == 0 else "BLUE"},
        {"name": "E2_BREN_LEVEL", "prompt_tpl": "Under the BREN level rule, what single token maps to {x}?",
         "train_ops": tr2, "test_ops": te2, "fn": lambda x: "HIGH" if int(x) >= 500 else "LOW"},
        {"name": "E3_SOLV_LETTER", "prompt_tpl": "Under the SOLV letter rule, what single token maps to {x}?",
         "train_ops": tr3, "test_ops": te3, "fn": lambda x: "LEFT" if str(x)[0].lower() in "aeiou" else "RIGHT"},
        {"name": "E4_MELD_MOD5", "prompt_tpl": "Under the MELD fivefold rule, what single token maps to {x}?",
         "train_ops": tr4, "test_ops": te4, "fn": lambda x: "OPEN" if int(x) % 5 == 0 else "CLOSE"},
    ]


@torch.no_grad()
def eval_rules_exact_both(cm: CortexModel, rules: list[dict[str, Any]]) -> dict[str, Any]:
    """Reports BOTH exact full-string match (`raw.strip().upper() == gold`) AND exact first-token ID match!"""
    full_out: dict[str, Any] = {}
    tok0_out: dict[str, Any] = {}
    all_full, all_tok0 = [], []
    for r in rules:
        hf, ht = 0, 0
        for x in r["test_ops"]:
            q = r["prompt_tpl"].format(x=x)
            gold = r["fn"](x).upper()
            gold_ids = cm.tokenizer.encode(gold, add_special_tokens=False)
            assert len(gold_ids) == 1, f"{gold} not 1 token!"
            ids = torch.tensor([cm.prompt_ids(q)], dtype=torch.long, device=cm.device)
            g = cm.model.generate(input_ids=ids, max_new_tokens=6, do_sample=False, pad_token_id=cm.tokenizer.eos_token_id)
            gen_ids = g[0, ids.shape[1]:].tolist()
            raw = cm.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            ok_tok0 = (len(gen_ids) > 0 and gen_ids[0] == gold_ids[0])
            ok_full = (raw.strip(".,!?:;\"'() ").upper() == gold)
            ht += int(ok_tok0); hf += int(ok_full)
            all_tok0.append(int(ok_tok0)); all_full.append(int(ok_full))
        full_out[r["name"]] = round(100.0 * hf / len(r["test_ops"]), 2)
        tok0_out[r["name"]] = round(100.0 * ht / len(r["test_ops"]), 2)
    full_out["mean"] = round(100.0 * sum(all_full) / len(all_full), 2)
    tok0_out["mean"] = round(100.0 * sum(all_tok0) / len(all_tok0), 2)
    return {"exact_full_string": full_out, "exact_first_token_id": tok0_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--serve-l3-port", type=int, default=0)
    ap.add_argument("--serve-secs", type=int, default=600)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.probe_dir).resolve()))
    import probe as probe_mod
    probe_dev = list(probe_mod.split("dev"))
    probe_ho = list(probe_mod.split("holdout"))
    fresh_gk100 = make_fresh_gk100_probe()

    cm = CortexModel(args.model_path, device="cuda:0")
    L = cm.L
    print(f"\n{'='*92}\nWALL 1 v13 — FINAL CONFIRMATORY (include_eos=True + Nearest-Proto + BRAND-NEW E1..E4): {args.model_name}\n{'='*92}", flush=True)

    w0_before = full_model_params_sha256(cm.model)
    base_dev = cm.eval_probe(probe_dev, probe_mod)

    keep_prompts = build_dev_only_keep_prompts(probe_dev)
    used: set[str] = set()
    day0_cal_facts = make_facts(5101, 64, used)
    conf_sealed50 = make_facts(2026113002, 50, used)  # BRAND-NEW UNTOUCHED SEED!
    conf_rules = make_confirmatory_rules_e1e4()       # BRAND-NEW UNTOUCHED E1..E4 (0 overlap with v8..v12!)

    sealed50_sha = hashlib.sha256(json.dumps(conf_sealed50, sort_keys=True).encode()).hexdigest()
    rules_sha = hashlib.sha256(json.dumps([{k: v for k, v in r.items() if k != "fn"} for r in conf_rules], sort_keys=True).encode()).hexdigest()
    gk100_sha = hashlib.sha256(json.dumps(fresh_gk100, sort_keys=True).encode()).hexdigest()

    sites_8 = [(li, p) for li in range(L - 4, L) for p in ("self_attn.o_proj", "mlp.down_proj")]
    site_last = (L - 1, "mlp.down_proj")
    rule_mid_sites = [sk for sk in sites_8 if sk != site_last]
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

    fact_banks = {sk: WhitenedNullspaceBank(cm.get_linear(*sk).in_features, cm.get_linear(*sk).out_features, c_inv[sk], u_left) for sk in sites_8}
    cortex = NearestProtoPerRuleCortex(cm, gate_layer=24)
    cortex.fit_negative_baseline(keep_prompts, [it["exact"] for it in day0_cal_facts])

    bwd_before = w1._BACKWARD_CALLS
    t0 = time.perf_counter()
    stream = StrictNoReplayStream(conf_sealed50, conf_rules, n_nights=10)
    max_leak64, max_leak_bf16 = 0.0, 0.0

    for night in range(10):
        n_facts, r_obj = stream.pop_night(night)
        fact_pairs = [(it["exact"], it["answer"], None) for it in n_facts]
        cm.clear_sidecars()
        for sk, b in fact_banks.items():
            if b.dW_master.abs().sum() > 0: cm.install_sidecar(sk[0], sk[1], b.dW_master.float())
        rf = commit_distributed_night(
            cm, fact_banks, sites_8, fact_pairs,
            gamma=5.5, max_rel_site=0.013, base_mu=0.02, n_passes=2,
            svd_rel_tol=1e-2, use_left_proj=True, include_eos=True,
            protect_pos_mode="tail8", protect_tol=1e-2, tag=f"v13_n{night+1}_f",
        )
        max_leak64 = max(max_leak64, rf["max_leak64"]); max_leak_bf16 = max(max_leak_bf16, rf["max_leak_bf16"])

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
                        use_left_proj=True, tag=f"v13_n{night+1}_r",
                    )
            # include_eos=True so single-token rule answers terminate cleanly with <|im_end|>!
            commit_hns1pp_night(
                cm, rb[site_last], site_last, rule_pairs,
                gamma=4.5, n_passes=2, max_rel_night=0.014, base_mu=0.1,
                svd_rel_tol=1e-2, use_left_proj=True, include_eos=True, tag=f"v13_n{night+1}_rlast",
            )
            cortex.register_rule(r_obj, {sk: b.dW_master.float() for sk, b in rb.items()})

    train_s = round(time.perf_counter() - t0, 2)
    cortex.fact_sidecars = {sk: b.dW_master.float() for sk, b in fact_banks.items()}

    # Score frozen baselines & post-Night-10 cortex ONCE strictly AFTER training!
    cm.clear_sidecars()
    base_facts_zero = cm.eval_facts(conf_sealed50)["acc"]
    base_ho = cm.eval_probe(probe_ho, probe_mod)
    base_gk = eval_fresh_gk(cm, fresh_gk100)

    cortex.install()
    fact_res = cm.eval_facts(conf_sealed50, key="exact")
    fact_n1 = cm.eval_facts(conf_sealed50[:5], key="exact")
    fact_rw1 = cm.eval_facts(conf_sealed50, key="rw1")
    rule_both = eval_rules_exact_both(cm, conf_rules)
    probe_res = cm.eval_probe(probe_ho, probe_mod)
    gk_res = eval_fresh_gk(cm, fresh_gk100)
    flips_ho = flip_report(base_ho["hits"], probe_res["hits"])
    flips_gk = flip_report(base_gk["hits"], gk_res["hits"])

    ff_probe = cortex.count_gate_fires([q for q, _ in probe_ho])
    ff_gk100 = cortex.count_gate_fires([q for q, _ in fresh_gk100])
    ff_facts = cortex.count_gate_fires([it["exact"] for it in conf_sealed50])
    bank_audit = cortex.audit_exact_bank(conf_rules)

    cortex.remove(); cm.clear_sidecars()
    w0_after = full_model_params_sha256(cm.model)
    bwd_delta = w1._BACKWARD_CALLS - bwd_before
    assert w0_after == w0_before and bwd_delta == 0 and stream.train_replay_reads == 0

    print(f"  [CONFIRMATORY v13] base_facts={base_facts_zero}% -> facts={fact_res['acc']}% (clean={fact_res['exact_clean_acc']}%, rw1={fact_rw1['acc']}%, N1={fact_n1['acc']}%)", flush=True)
    print(f"  [CONFIRMATORY v13] rules_EXACT_FULL={rule_both['exact_full_string']} | rules_EXACT_TOK0={rule_both['exact_first_token_id']}", flush=True)
    print(f"  [CONFIRMATORY v13] fresh_gk100={gk_res['acc']}% (drop={flips_gk['net_drop_pp']:+.2f}pp, L={flips_gk['lost']},G={flips_gk['gained']}) | probe_ho={probe_res['acc']}% (drop={flips_ho['net_drop_pp']:+.2f}pp, L={flips_ho['lost']},G={flips_ho['gained']})", flush=True)
    print(f"  [CONFIRMATORY v13] gate: probe={ff_probe}/144, fresh_gk100={ff_gk100}/100, facts={ff_facts}/50, rules_EXACT_BANK={bank_audit['exact_correct_bank']}/{bank_audit['total']}", flush=True)

    out = {
        "version": "wall1_v13_confirmatory_eos_nearest_proto_zero_overlap",
        "model_name": args.model_name,
        "confirmatory_guarantees": {
            "fix_over_v12": "include_eos=True on rule last-layer HNS write (clean single-word termination)",
            "zero_probe_holdout_or_gk100_access_before_post_training_eval": True,
            "zero_test_operand_overlap_with_v8_to_v12_asserted": True,
            "rule_scorers": ["exact_full_string_match", "exact_first_token_id_match"],
            "zero_replay_scope": "strict single-pass pop_night for prior nights (train_replay_reads==0); multi-pass within current night",
        },
        "hashes": {
            "conf_sealed50_seed": 2026113002,
            "conf_sealed50_sha256": sealed50_sha,
            "conf_rules_e1e4_sha256": rules_sha,
            "fresh_gk100_sha256": gk100_sha,
            "full_model_w0_sha256": w0_before,
        },
        "train_elapsed_s": train_s,
        "live_backward_calls_delta": bwd_delta,
        "train_replay_reads_enforced": stream.train_replay_reads,
        "full_model_w0_sha256_invariant": (w0_after == w0_before),
        "frozen_baselines_scored_post_train": {
            "conf_sealed50_acc": base_facts_zero,
            "fresh_gk100": {"acc": base_gk["acc"], "n_correct": base_gk["n_correct"], "n_total": 100},
            "probe_holdout_144": {"acc": base_ho["acc"], "n_correct": base_ho["n_correct"], "n_total": 144},
        },
        "post_night10_results": {
            "facts_exact_acc": fact_res["acc"],
            "facts_exact_clean_acc": fact_res["exact_clean_acc"],
            "facts_paraphrase_rw1_acc": fact_rw1["acc"],
            "night1_post_night10_retention_pct": fact_n1["acc"],
            "rules_exact_full_string_unseen_ops": rule_both["exact_full_string"],
            "rules_exact_first_token_id_unseen_ops": rule_both["exact_first_token_id"],
            "fresh_gk100_eval": {"acc": gk_res["acc"], "net_drop_pp": flips_gk["net_drop_pp"], "lost": flips_gk["lost"], "gained": flips_gk["gained"]},
            "probe_holdout_144_eval": {"acc": probe_res["acc"], "net_drop_pp": flips_ho["net_drop_pp"], "lost": flips_ho["lost"], "gained": flips_ho["gained"]},
            "gate_audit": {
                "false_fires_on_probe144": f"{ff_probe}/144",
                "false_fires_on_fresh_gk100": f"{ff_gk100}/100",
                "false_fires_on_facts50": f"{ff_facts}/50",
                "rules_any_fire": f"{bank_audit['any_fire']}/{bank_audit['total']}",
                "rules_exact_correct_bank": f"{bank_audit['exact_correct_bank']}/{bank_audit['total']}",
            },
            "max_old_key_leakage": {"fp64": max_leak64, "bf16_merged": max_leak_bf16},
        },
        "pass_checks": {
            "facts_ge_75": fact_res["acc"] >= 75.0,
            "rules_exact_full_string_ge_75": rule_both["exact_full_string"]["mean"] >= 75.0,
            "rules_exact_first_token_ge_75": rule_both["exact_first_token_id"]["mean"] >= 75.0,
            "fresh_gk100_drop_le_1p5": flips_gk["net_drop_pp"] <= 1.5,
            "probe_holdout_drop_le_1p5": flips_ho["net_drop_pp"] <= 1.5,
            "exact_correct_bank_100pct": bank_audit["exact_correct_bank"] == bank_audit["total"],
            "zero_backprop_live_guard": bwd_delta == 0,
            "zero_train_replay_enforced": stream.train_replay_reads == 0,
            "full_model_w0_sha_invariant": (w0_after == w0_before),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Saved Wall 1 v13 confirmatory receipt -> {args.out} | all_pass={all(out['pass_checks'].values())}", flush=True)

    if args.serve_l3_port > 0:
        serve_live_l3_http(cm, cortex, args.serve_l3_port, args.serve_secs)


if __name__ == "__main__":
    main()
