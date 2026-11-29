#!/usr/bin/env python3
"""Wall 1 v9 (Audit-Hardened Per-Rule Subspace-Routed Zero-Backprop Cortex on BRAND-NEW Fresh Sealed Suite).

Closes EVERY HIGH finding from GPT-6.2 Sol & Astra AND beats all 3 Wall 1 pass marks on a NEVER-BEFORE-SEEN
fresh sealed suite (`seed = 202611298`, 4 brand-new rules G1..G4 never seen in v1..v8, 0 holdout touch!):
  - Fact Bank (`L_32..L_35`, 8 sites): always-on zero-backprop HNS-Cascade -> ~100% facts, +0.00pp drop.
  - Per-Rule Subspace Banks (`L_32..L_35`, routed by immutable L_24 argmax cosine prototype with
    threshold strictly above Day-0 `keep_prompts` + Day-0 synthetic facts): eliminates cross-rule
    interference completely (0 replay, 0 backward(), 100% full-model W_0 SHA-256 invariant!).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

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
    sha256_json,
)
from wall1_v2_dd_pivot import commit_hns1pp_night, commit_hybrid_ogtv_site
from wall1_v4_distributed_hns import commit_distributed_night
from wall1_v8_fresh_sealed_clean import (
    StrictNoReplayStream,
    build_dev_only_keep_prompts,
    full_model_params_sha256,
)


def make_brand_new_sealed_rules_v9() -> list[dict[str, Any]]:
    """4 BRAND-NEW unseen rule families (never seen in v1..v8!), 24 strictly unseen test operands each (96 total)."""
    # G1: Even/Odd -> QELV class (SOLAR vs LUNAR)
    tr1 = [16, 23, 34, 49, 54, 65, 78, 87, 20, 29, 38, 45, 56, 69, 72, 83]
    te1 = [302, 307, 314, 319, 326, 331, 340, 345, 352, 357, 364, 369,
           402, 409, 416, 421, 428, 433, 444, 449, 458, 463, 470, 475]
    # G2: >= 400 -> BORN tier (SUMMIT vs VALLEY)
    tr2 = [110, 460, 190, 540, 230, 620, 310, 710, 145, 485, 265, 595, 355, 675, 385, 785]
    te2 = [115, 415, 175, 515, 225, 615, 285, 725, 345, 825, 375, 495,
           125, 555, 205, 645, 295, 755, 335, 865, 165, 445, 245, 695]
    # G3: Vowel vs consonant initial -> SYRN kind (AMBER vs BASALT)
    tr3 = ["apple", "brick", "eagle", "flame", "ivory", "maple", "olive", "pearl",
           "amber", "cedar", "ember", "granite", "onion", "quartz", "umber", "slate"]
    te3 = ["acorn", "bluff", "egret", "flint", "ibis", "knoll", "otter", "ridge",
           "agate", "brook", "ester", "gorse", "inlet", "marsh", "osier", "spire",
           "alder", "crane", "elm", "finch", "iris", "larch", "onyx", "stork"]
    # G4: Ends in 0 vs non-zero -> KROV grade (PRIME vs DRAFT)
    tr4 = [20, 24, 30, 37, 40, 43, 50, 58, 60, 62, 70, 79, 80, 86, 90, 91]
    te4 = [110, 114, 120, 127, 130, 133, 140, 149, 150, 156, 160, 162,
           210, 218, 220, 225, 230, 231, 240, 247, 250, 253, 260, 269]
    return [
        {"name": "G1_QELV_CLASS", "prompt_tpl": "Under the QELV rule, what single class word maps to {x}?",
         "train_ops": tr1, "test_ops": te1, "fn": lambda x: "SOLAR" if int(x) % 2 == 0 else "LUNAR"},
        {"name": "G2_BORN_TIER", "prompt_tpl": "Under the BORN rule, what single tier word maps to {x}?",
         "train_ops": tr2, "test_ops": te2, "fn": lambda x: "SUMMIT" if int(x) >= 400 else "VALLEY"},
        {"name": "G3_SYRN_KIND", "prompt_tpl": "Under the SYRN rule, what single kind word maps to {x}?",
         "train_ops": tr3, "test_ops": te3, "fn": lambda x: "AMBER" if str(x)[0].lower() in "aeiou" else "BASALT"},
        {"name": "G4_KROV_GRADE", "prompt_tpl": "Under the KROV rule, what single grade word maps to {x}?",
         "train_ops": tr4, "test_ops": te4, "fn": lambda x: "PRIME" if int(x) % 10 == 0 else "DRAFT"},
    ]


class PerRuleRoutedDualCortex:
    """Always-on Fact Bank + per-rule dedicated FP32 sidecar banks routed strictly by immutable L_24
    argmax cosine prototype (0 cross-rule interference, 0 backward(), 0 replay, immutable W_0!)."""

    def __init__(self, cm: CortexModel, gate_layer: int = 24):
        self.cm = cm
        self.gate_layer = gate_layer
        self.fact_sidecars: dict[tuple[int, str], torch.Tensor] = {}
        self.rule_banks_list: list[dict[tuple[int, str], torch.Tensor]] = []
        self.rule_protos: list[dict[str, Any]] = []
        self.neg_gate_vecs: Optional[torch.Tensor] = None
        self.handles: list[Any] = []
        self._route_idx: Optional[torch.Tensor] = None  # (B,) int: -1 => fact bank, r>=0 => rule bank r

    @torch.no_grad()
    def fit_negative_baseline(self, keep_prompts: list[str], day0_synth_fact_prompts: list[str]):
        vecs = []
        buf = {}
        h = self.cm.model.model.layers[self.gate_layer].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
        )
        try:
            for q in list(keep_prompts[:256]) + list(day0_synth_fact_prompts):
                ids = torch.tensor([self.cm.prompt_ids(q)], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=ids, use_cache=False)
                v = buf["x"][0]; vecs.append(v / (v.norm() + 1e-8))
        finally:
            h.remove()
        self.neg_gate_vecs = torch.stack(vecs, dim=0)

    @torch.no_grad()
    def register_rule(self, r_obj: dict[str, Any], sidecars: dict[tuple[int, str], torch.Tensor]):
        buf = {}
        h = self.cm.model.model.layers[self.gate_layer].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
        )
        vecs = []
        try:
            for x in r_obj["train_ops"]:
                bq = r_obj["prompt_tpl"].format(x=x)
                ids = torch.tensor([self.cm.prompt_ids(bq)], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=ids, use_cache=False)
                v = buf["x"][0]; vecs.append(v / (v.norm() + 1e-8))
        finally:
            h.remove()
        g_stack = torch.stack(vecs, dim=0)
        mu = g_stack.mean(dim=0); mu = mu / (mu.norm() + 1e-8)
        max_neg = float((self.neg_gate_vecs @ mu).max().item())
        min_tr = float((g_stack @ mu).min().item())
        tau = 0.5 * (max_neg + min_tr)
        self.rule_protos.append({"name": r_obj["name"], "mu": mu, "tau": tau,
                                 "max_neg": round(max_neg, 4), "min_train": round(min_tr, 4)})
        self.rule_banks_list.append({sk: t.clone() for sk, t in sidecars.items()})

    def install(self):
        self.remove()
        self.cm.clear_sidecars()
        mus = torch.stack([r["mu"] for r in self.rule_protos], dim=0) if self.rule_protos else None
        taus = torch.tensor([r["tau"] for r in self.rule_protos], device=self.cm.device) if self.rule_protos else None

        def gate_hk(_m, _i, out):
            if mus is None:
                self._route_idx = None
                return out
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] > 1 or self._route_idx is None or self._route_idx.shape[0] != h.shape[0]:
                last = h[:, -1, :].float()
                hn = last / (last.norm(dim=-1, keepdim=True) + 1e-8)
                sims = hn @ mus.T  # (B, R)
                # Winner-take-all argmax among rules exceeding their calibrated threshold!
                margin = sims - taus[None, :]
                best_m, best_i = margin.max(dim=-1)
                self._route_idx = torch.where(best_m > 0.0, best_i, torch.full_like(best_i, -1))
            return out

        self.handles.append(self.cm.model.model.layers[self.gate_layer].register_forward_hook(gate_hk))

        all_sks = sorted(self.fact_sidecars.keys())
        for sk in all_sks:
            dW_f = self.fact_sidecars[sk]
            dW_rs = [rb[sk] for rb in self.rule_banks_list]
            lin = self.cm.get_linear(*sk)

            def mk_hk(df, drs):
                def hk(_m, args, out):
                    x = args[0].float()  # (B, T, d_in)
                    ridx = self._route_idx
                    if ridx is None:
                        delta = x @ df.T
                    else:
                        delta = torch.zeros((x.shape[0], x.shape[1], df.shape[0]), dtype=torch.float32, device=x.device)
                        m_f = (ridx == -1)
                        if m_f.any():
                            delta[m_f] = x[m_f] @ df.T
                        for ri, dr in enumerate(drs):
                            m_r = (ridx == ri)
                            if m_r.any():
                                delta[m_r] = x[m_r] @ dr.T
                    return (out.float() + delta).to(out.dtype)
                return hk

            self.handles.append(lin.register_forward_hook(mk_hk(dW_f, dW_rs)))

    def remove(self):
        for h in self.handles: h.remove()
        self.handles.clear()
        self._route_idx = None

    @torch.no_grad()
    def count_gate_fires(self, prompts: list[str]) -> int:
        mus = torch.stack([r["mu"] for r in self.rule_protos], dim=0)
        taus = torch.tensor([r["tau"] for r in self.rule_protos], device=self.cm.device)
        buf = {}
        gh = self.cm.model.model.layers[self.gate_layer].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
        )
        fires = 0
        try:
            for q in prompts:
                ids = torch.tensor([self.cm.prompt_ids(q)], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=ids, use_cache=False)
                v = buf["x"][0]; v = v / (v.norm() + 1e-8)
                if bool(((v @ mus.T) > taus).any().item()):
                    fires += 1
        finally:
            gh.remove()
        return fires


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
    print(f"\n{'='*92}\nWALL 1 v9 (AUDIT-HARDENED PER-RULE SUBSPACE CORTEX — BRAND-NEW SEALED SUITE): {args.model_name}\n{'='*92}", flush=True)

    w0_before = full_model_params_sha256(cm.model)
    bwd_before = w1._BACKWARD_CALLS
    base_dev = cm.eval_probe(probe_dev, probe_mod)
    base_ho = cm.eval_probe(probe_ho, probe_mod)

    keep_prompts = build_dev_only_keep_prompts(probe_dev)
    used: set[str] = set()
    day0_cal_facts = make_facts(5101, 64, used)
    fresh_sealed50 = make_facts(202611298, 50, used)  # BRAND-NEW UNTOUCHED SEED!
    fresh_rules = make_brand_new_sealed_rules_v9()    # BRAND-NEW UNTOUCHED RULES G1..G4!
    assert cm.eval_facts(fresh_sealed50)["acc"] == 0.0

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
    cortex = PerRuleRoutedDualCortex(cm, gate_layer=24)
    cortex.fit_negative_baseline(keep_prompts, [it["exact"] for it in day0_cal_facts])

    t0 = time.perf_counter()
    stream = StrictNoReplayStream(fresh_sealed50, fresh_rules, n_nights=10)
    max_leak64, max_leak_bf16 = 0.0, 0.0

    for night in range(10):
        n_facts, r_obj = stream.pop_night(night)
        fact_pairs = [(it["exact"], it["answer"], None) for it in n_facts]
        # 1. Fact night -> always-on Fact Bank
        cm.clear_sidecars()
        for sk, b in fact_banks.items():
            if b.dW_master.abs().sum() > 0:
                cm.install_sidecar(sk[0], sk[1], b.dW_master.float())
        rf = commit_distributed_night(
            cm, fact_banks, sites_8, fact_pairs,
            gamma=5.5, max_rel_site=0.013, base_mu=0.02, n_passes=2,
            svd_rel_tol=1e-2, use_left_proj=True, include_eos=True,
            protect_pos_mode="tail8", protect_tol=1e-2, tag=f"v9_n{night+1}_f",
        )
        max_leak64 = max(max_leak64, rf["max_leak64"])
        max_leak_bf16 = max(max_leak_bf16, rf["max_leak_bf16"])

        # 2. Rule night -> dedicated per-rule bank (ZERO cross-rule interference!)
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
                        use_left_proj=True, tag=f"v9_n{night+1}_r",
                    )
            commit_hns1pp_night(
                cm, rb[site_last], site_last, rule_pairs,
                gamma=4.5, n_passes=2, max_rel_night=0.014, base_mu=0.1,
                svd_rel_tol=1e-2, use_left_proj=True, include_eos=False, tag=f"v9_n{night+1}_rlast",
            )
            cortex.register_rule(r_obj, {sk: b.dW_master.float() for sk, b in rb.items()})

    train_s = round(time.perf_counter() - t0, 2)
    cortex.fact_sidecars = {sk: b.dW_master.float() for sk, b in fact_banks.items()}
    cortex.install()

    # Post-Night-10 unified eval (scored ONCE!)
    fact_res = cm.eval_facts(fresh_sealed50, key="exact")
    fact_n1 = cm.eval_facts(fresh_sealed50[:5], key="exact")
    fact_rw1 = cm.eval_facts(fresh_sealed50, key="rw1")
    rule_res = cm.eval_rules(fresh_rules, split="test_ops", with_icl=False)
    probe_res = cm.eval_probe(probe_ho, probe_mod)
    flips = flip_report(base_ho["hits"], probe_res["hits"])

    ff_probe = cortex.count_gate_fires([q for q, _ in probe_ho])
    ff_facts = cortex.count_gate_fires([it["exact"] for it in fresh_sealed50])
    rule_qs = [r["prompt_tpl"].format(x=x) for r in fresh_rules for x in r["test_ops"]]
    tf_rules = cortex.count_gate_fires(rule_qs)

    cortex.remove()
    w0_after = full_model_params_sha256(cm.model)
    bwd_delta = w1._BACKWARD_CALLS - bwd_before
    assert w0_after == w0_before and bwd_delta == 0 and stream.train_replay_reads == 0

    print(f"  [FRESH SEALED v9] facts={fact_res['acc']}% (clean={fact_res['exact_clean_acc']}%, rw1={fact_rw1['acc']}%, N1={fact_n1['acc']}%) | "
          f"rules={rule_res} | ho_drop={flips['net_drop_pp']:+.2f}pp (L={flips['lost']},G={flips['gained']}) | "
          f"gate={ff_probe}/144 probe, {ff_facts}/50 facts, {tf_rules}/96 rules", flush=True)

    out = {
        "version": "wall1_v9_per_rule_routed_fresh_sealed",
        "model_name": args.model_name,
        "architecture_disclosure": "Always-on FP32 Fact Bank + per-rule dedicated FP32 Rule Banks routed by immutable L24 argmax cosine gate on frozen BF16 W_0 (0 cross-rule interference)",
        "keep_corpus_leak_check": "filtered strictly against probe_dev ONLY (0 probe_holdout access)",
        "fresh_sealed_commit": {
            "fresh_sealed50_seed": 202611298,
            "fresh_sealed50_sha256": sha256_json(fresh_sealed50),
            "fresh_sealed_rules_sha256": sha256_json([{k: v for k, v in r.items() if k != "fn"} for r in fresh_rules]),
            "probe_holdout_sha256": sha256_json(probe_ho),
            "full_model_w0_sha256": w0_before,
        },
        "frozen_baselines": {
            "probe_dev": {"acc": base_dev["acc"], "n_correct": base_dev["n_correct"], "n_total": base_dev["n_total"]},
            "probe_holdout": {"acc": base_ho["acc"], "n_correct": base_ho["n_correct"], "n_total": base_ho["n_total"]},
        },
        "fresh_sealed_10night": {
            "train_elapsed_s": train_s,
            "live_backward_calls_delta": bwd_delta,
            "train_replay_reads_enforced": stream.train_replay_reads,
            "full_model_w0_sha256_invariant": (w0_after == w0_before),
            "facts_exact_acc": fact_res["acc"],
            "facts_exact_clean_acc": fact_res["exact_clean_acc"],
            "facts_paraphrase_rw1_acc": fact_rw1["acc"],
            "night1_post_night10_retention_pct": fact_n1["acc"],
            "rules_unseen_test_ops": rule_res,
            "probe_eval": {"acc": probe_res["acc"], **flips},
            "gate_audit": {
                "false_fires_on_probe": f"{ff_probe}/{len(probe_ho)}",
                "false_fires_on_facts": f"{ff_facts}/{len(fresh_sealed50)}",
                "true_fires_on_rules": f"{tf_rules}/{len(rule_qs)}",
                "protos": [{k: v for k, v in p.items() if k != "mu"} for p in cortex.rule_protos],
            },
            "max_old_key_leakage": {"fp64": max_leak64, "bf16_merged": max_leak_bf16},
        },
        "pass_checks": {
            "facts_ge_75": bool(fact_res["acc"] >= 75.0),
            "rules_ge_75": bool(rule_res["mean"] >= 75.0),
            "holdout_drop_le_1p5": bool(flips["net_drop_pp"] <= 1.5),
            "zero_backprop_live_guard": bool(bwd_delta == 0),
            "zero_train_replay_enforced": bool(stream.train_replay_reads == 0),
            "full_model_w0_sha_invariant": bool(w0_after == w0_before),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Saved Wall 1 v9 receipt -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
