#!/usr/bin/env python3
"""Wall 1 v12 — ONE-SHOT CONFIRMATORY EVALUATION of Frozen Nearest-Prototype Per-Rule Subspace Cortex
on 100% BRAND-NEW UNTOUCHED Facts (seed=2026113001), Rules (D1..D4), Disjoint Test Operands, and Fresh GK100 Probe!

Fix vs exploratory v11 (`48.96%` bug):
  - v11 routed via `argmax(sims - taus)`, which gave lower-tau rules an unfair +0.03 head-start and
    misrouted C4_GRIM into C2_VOND. v12 routes strictly by raw nearest-prototype cosine `argmax(sims)`
    and gates rule-vs-fact via `best_sim > tau[best_i]`.
  - Confirmatory discipline: because v11 touched C1..C4, v12 draws a BRAND-NEW UNTOUCHED suite
    `D1..D4` (0 operand overlap with v8/v9/v10/v11, asserted programmatically!) + brand-new seed `2026113001`
    facts + exact normalized first-word rule scoring + exact-correct-bank audit!
"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import sys
import threading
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
)
from wall1_v2_dd_pivot import commit_hns1pp_night, commit_hybrid_ogtv_site
from wall1_v4_distributed_hns import commit_distributed_night
from wall1_v8_fresh_sealed_clean import (
    StrictNoReplayStream,
    build_dev_only_keep_prompts,
    full_model_params_sha256,
)
from wall1_v11_confirmatory import (
    PRIOR_TEST_OPS_NUM,
    PRIOR_TEST_OPS_STR,
    eval_fresh_gk,
    eval_rules_exact_word,
    make_fresh_gk100_probe,
)

# Add v11's C1..C4 test operands to forbidden set so v12 has ZERO overlap with v8, v9, v10, AND v11!
V11_NUM = {
    662, 667, 674, 681, 688, 693, 702, 709, 716, 721, 728, 735,
    742, 747, 754, 761, 768, 773, 782, 789, 796, 801, 808, 815,
    1115, 1155, 1205, 1255, 1305, 1345, 1395, 1435, 1455, 1475, 1485, 1495,
    1515, 1545, 1585, 1625, 1675, 1725, 1775, 1825, 1875, 1925, 1955, 1985,
    825, 827, 835, 838, 845, 849, 855, 857, 865, 868, 875, 879,
    895, 898, 905, 907, 915, 919, 925, 928, 935, 937, 945, 948,
}
V11_STR = {
    "abbey", "agate", "alcove", "amber", "anvil", "easel", "eclipse", "ermine", "estuary", "icicle", "iguana", "index",
    "banner", "belfry", "brazier", "cairn", "citadel", "corsair", "dolmen", "fjord", "galleon", "harbour", "monolith", "rampart",
}
ALL_PRIOR_NUM = PRIOR_TEST_OPS_NUM | V11_NUM
ALL_PRIOR_STR = PRIOR_TEST_OPS_STR | V11_STR


def make_confirmatory_rules_d1d4() -> list[dict[str, Any]]:
    # Interleaved unseen test operands with programmatically verified ZERO overlap with v8/v9/v10/v11!
    tr1 = [14, 19, 26, 33, 44, 51, 66, 73, 84, 91, 102, 117, 124, 139, 146, 153, 164, 171, 182, 197]
    te1 = [16, 21, 28, 35, 46, 53, 68, 75, 86, 93, 104, 119,
           126, 141, 148, 155, 166, 173, 184, 199, 206, 213, 224, 239]

    tr2 = [112, 138, 168, 196, 232, 272, 312, 348, 382, 418,
           512, 548, 588, 628, 668, 718, 758, 808, 858, 912]
    te2 = [118, 144, 174, 202, 238, 276, 318, 352, 388, 424, 456, 488,
           518, 552, 594, 634, 672, 724, 764, 812, 862, 916, 944, 978]

    tr3 = ["almond", "apron", "arbor", "ascent", "eagle", "ebony", "edifice", "elixer", "ibex", "idol",
           "badger", "barrel", "candle", "castle", "donkey", "fennel", "goblin", "helmet", "jacket", "kettle"]
    te3 = ["albatross", "alcazar", "alkali", "amethyst", "antler", "earwig", "eclair", "eggnog", "elmwood", "ibis", "iguana2", "impala",
           "balcony", "barley", "calico", "canopy", "domino", "ferret", "garland", "hammock", "jigsaw", "kennel", "locket", "marmot"]
    # Replace iguana2 with clean English word 'indigo'
    te3 = [w if w != "iguana2" else "indigo" for w in te3]

    tr4 = [415, 417, 425, 428, 435, 437, 445, 448, 455, 459, 465, 467, 475, 478, 485, 489, 495, 497, 500, 503]
    te4 = [410, 412, 570, 422, 580, 433, 440, 443, 450, 453, 460, 463,
           590, 473, 480, 483, 490, 493, 535, 538, 545, 547, 565, 568]

    assert not (set(te1) & ALL_PRIOR_NUM), f"overlap te1: {set(te1) & ALL_PRIOR_NUM}"
    assert not (set(te2) & ALL_PRIOR_NUM), f"overlap te2: {set(te2) & ALL_PRIOR_NUM}"
    assert not (set(te3) & ALL_PRIOR_STR), f"overlap te3: {set(te3) & ALL_PRIOR_STR}"
    assert not (set(te4) & ALL_PRIOR_NUM), f"overlap te4: {set(te4) & ALL_PRIOR_NUM}"
    assert not (set(tr1) & set(te1)) and not (set(tr2) & set(te2))
    assert not (set(tr3) & set(te3)) and not (set(tr4) & set(te4))

    return [
        {"name": "D1_NORK_PARITY", "prompt_tpl": "Under the NORK parity rule, what single colour maps to {x}?",
         "train_ops": tr1, "test_ops": te1, "fn": lambda x: "RED" if int(x) % 2 == 0 else "BLUE"},
        {"name": "D2_VELD_RANGE", "prompt_tpl": "Under the VELD range rule, what single level maps to {x}?",
         "train_ops": tr2, "test_ops": te2, "fn": lambda x: "HIGH" if int(x) >= 500 else "LOW"},
        {"name": "D3_QUIL_LETTER", "prompt_tpl": "Under the QUIL letter rule, what single side maps to {x}?",
         "train_ops": tr3, "test_ops": te3, "fn": lambda x: "LEFT" if str(x)[0].lower() in "aeiou" else "RIGHT"},
        {"name": "D4_THOR_DIV5", "prompt_tpl": "Under the THOR fivefold rule, what single state maps to {x}?",
         "train_ops": tr4, "test_ops": te4, "fn": lambda x: "OPEN" if int(x) % 5 == 0 else "CLOSE"},
    ]


class NearestProtoPerRuleCortex:
    """Routes strictly by raw nearest-prototype cosine `argmax(sims)`, gated by `best_sim > taus[best_i]`."""

    def __init__(self, cm: CortexModel, gate_layer: int = 24):
        self.cm = cm
        self.gate_layer = gate_layer
        self.fact_sidecars: dict[tuple[int, str], torch.Tensor] = {}
        self.rule_banks_list: list[dict[tuple[int, str], torch.Tensor]] = []
        self.rule_protos: list[dict[str, Any]] = []
        self.neg_gate_vecs: Optional[torch.Tensor] = None
        self.handles: list[Any] = []
        self._route_idx: Optional[torch.Tensor] = None

    @torch.no_grad()
    def fit_negative_baseline(self, keep_prompts: list[str], day0_synth_fact_prompts: list[str]):
        vecs, buf = [], {}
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
        vecs, buf = [], {}
        h = self.cm.model.model.layers[self.gate_layer].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
        )
        try:
            for x in r_obj["train_ops"]:
                ids = torch.tensor([self.cm.prompt_ids(r_obj["prompt_tpl"].format(x=x))], dtype=torch.long, device=self.cm.device)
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
                # FIX: Pick nearest rule by RAW cosine `sims.max`, THEN threshold `best_s > taus[best_i]`!
                best_s, best_i = sims.max(dim=-1)
                self._route_idx = torch.where(best_s > taus[best_i], best_i, torch.full_like(best_i, -1))
            return out

        self.handles.append(self.cm.model.model.layers[self.gate_layer].register_forward_hook(gate_hk))
        for sk in sorted(self.fact_sidecars.keys()):
            dW_f = self.fact_sidecars[sk]
            dW_rs = [rb[sk] for rb in self.rule_banks_list]
            lin = self.cm.get_linear(*sk)
            def mk_hk(df, drs):
                def hk(_m, args, out):
                    x = args[0].float()
                    ridx = self._route_idx
                    if ridx is None:
                        delta = x @ df.T
                    else:
                        delta = torch.zeros((x.shape[0], x.shape[1], df.shape[0]), dtype=torch.float32, device=x.device)
                        m_f = (ridx == -1)
                        if m_f.any(): delta[m_f] = x[m_f] @ df.T
                        for ri, dr in enumerate(drs):
                            m_r = (ridx == ri)
                            if m_r.any(): delta[m_r] = x[m_r] @ dr.T
                    return (out.float() + delta).to(out.dtype)
                return hk
            self.handles.append(lin.register_forward_hook(mk_hk(dW_f, dW_rs)))

    def remove(self):
        for h in self.handles: h.remove()
        self.handles.clear(); self._route_idx = None

    @torch.no_grad()
    def count_gate_fires(self, prompts: list[str]) -> int:
        mus = torch.stack([r["mu"] for r in self.rule_protos], dim=0)
        taus = torch.tensor([r["tau"] for r in self.rule_protos], device=self.cm.device)
        buf, fires = {}, 0
        gh = self.cm.model.model.layers[self.gate_layer].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
        )
        try:
            for q in prompts:
                ids = torch.tensor([self.cm.prompt_ids(q)], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=ids, use_cache=False)
                v = buf["x"][0]; v = v / (v.norm() + 1e-8)
                sims = v @ mus.T
                best_s, best_i = sims.max(dim=-1)
                if float(best_s.item()) > float(taus[best_i].item()):
                    fires += 1
        finally:
            gh.remove()
        return fires

    @torch.no_grad()
    def audit_exact_bank(self, rules: list[dict[str, Any]]) -> dict[str, int]:
        mus = torch.stack([r["mu"] for r in self.rule_protos], dim=0)
        taus = torch.tensor([r["tau"] for r in self.rule_protos], device=self.cm.device)
        buf, any_f, exact_b, total = {}, 0, 0, 0
        gh = self.cm.model.model.layers[self.gate_layer].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
        )
        try:
            for ri, r in enumerate(rules):
                for x in r["test_ops"]:
                    total += 1
                    ids = torch.tensor([self.cm.prompt_ids(r["prompt_tpl"].format(x=x))], dtype=torch.long, device=self.cm.device)
                    _ = self.cm.model(input_ids=ids, use_cache=False)
                    v = buf["x"][0]; v = v / (v.norm() + 1e-8)
                    sims = v @ mus.T
                    best_s, best_i = sims.max(dim=-1)
                    if float(best_s.item()) > float(taus[best_i].item()):
                        any_f += 1
                        if int(best_i.item()) == ri: exact_b += 1
        finally:
            gh.remove()
        return {"any_fire": any_f, "exact_correct_bank": exact_b, "total": total}


def serve_live_l3_http(cm: CortexModel, cortex: NearestProtoPerRuleCortex, port: int, max_secs: int):
    cortex.install()
    lock = threading.Lock()
    state = {"queries": 0, "stop": False}

    class L3Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args): pass
        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            if self.path == "/health":
                self._send({"ok": True, "device": "3090-1", "version": "wall1_v12", "queries": state["queries"], "rules_installed": len(cortex.rule_protos)})
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode() or "{}")
            if self.path == "/quit":
                state["stop"] = True; self._send({"ok": True, "queries": state["queries"]}); return
            if self.path == "/query_l3":
                t0 = time.perf_counter(); q = body["prompt"]
                with lock, torch.no_grad():
                    ids = torch.tensor([cm.prompt_ids(q)], dtype=torch.long, device=cm.device)
                    g = cm.model.generate(input_ids=ids, max_new_tokens=6, do_sample=False, pad_token_id=cm.tokenizer.eos_token_id)
                    raw = cm.tokenizer.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
                    first = raw.split()[0].strip(".,!?:;\"'()").upper() if raw else ""
                    state["queries"] += 1
                self._send({"ok": True, "answer": first, "raw": raw, "ms": round((time.perf_counter() - t0) * 1000.0, 2)})

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), L3Handler)
    srv.timeout = 0.5; t_end = time.time() + max_secs
    print(f"L3_CORTEX_3090_V12_HTTP_READY port={port} max_secs={max_secs}", flush=True)
    try:
        while not state["stop"] and time.time() < t_end:
            srv.handle_request()
    finally:
        srv.server_close(); cortex.remove()
        print(f"L3_CORTEX_3090_V12_HTTP_DONE queries={state['queries']}", flush=True)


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
    print(f"\n{'='*92}\nWALL 1 v12 — CONFIRMATORY NEAREST-PROTOTYPE PER-RULE CORTEX (BRAND-NEW D1..D4): {args.model_name}\n{'='*92}", flush=True)

    w0_before = full_model_params_sha256(cm.model)
    base_dev = cm.eval_probe(probe_dev, probe_mod)

    keep_prompts = build_dev_only_keep_prompts(probe_dev)
    used: set[str] = set()
    day0_cal_facts = make_facts(5101, 64, used)
    conf_sealed50 = make_facts(2026113001, 50, used)  # BRAND-NEW UNTOUCHED SEED!
    conf_rules = make_confirmatory_rules_d1d4()       # BRAND-NEW UNTOUCHED D1..D4 (0 overlap with v8..v11!)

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
            protect_pos_mode="tail8", protect_tol=1e-2, tag=f"v12_n{night+1}_f",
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
                        use_left_proj=True, tag=f"v12_n{night+1}_r",
                    )
            commit_hns1pp_night(
                cm, rb[site_last], site_last, rule_pairs,
                gamma=4.5, n_passes=2, max_rel_night=0.014, base_mu=0.1,
                svd_rel_tol=1e-2, use_left_proj=True, include_eos=False, tag=f"v12_n{night+1}_rlast",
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
    rule_exact_res = eval_rules_exact_word(cm, conf_rules)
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

    print(f"  [CONFIRMATORY v12] base_facts={base_facts_zero}% -> facts={fact_res['acc']}% (clean={fact_res['exact_clean_acc']}%, rw1={fact_rw1['acc']}%, N1={fact_n1['acc']}%)", flush=True)
    print(f"  [CONFIRMATORY v12] rules_EXACT_1WORD={rule_exact_res}", flush=True)
    print(f"  [CONFIRMATORY v12] fresh_gk100={gk_res['acc']}% (drop={flips_gk['net_drop_pp']:+.2f}pp, L={flips_gk['lost']},G={flips_gk['gained']}) | probe_ho={probe_res['acc']}% (drop={flips_ho['net_drop_pp']:+.2f}pp, L={flips_ho['lost']},G={flips_ho['gained']})", flush=True)
    print(f"  [CONFIRMATORY v12] gate: probe={ff_probe}/144, fresh_gk100={ff_gk100}/100, facts={ff_facts}/50, rules_EXACT_BANK={bank_audit['exact_correct_bank']}/{bank_audit['total']}", flush=True)

    out = {
        "version": "wall1_v12_confirmatory_nearest_proto_zero_overlap",
        "model_name": args.model_name,
        "confirmatory_guarantees": {
            "routing_fix_over_v11": "raw nearest-prototype cosine argmax(sims) before thresholding best_sim > tau[best_i]",
            "zero_probe_holdout_or_gk100_access_before_post_training_eval": True,
            "zero_test_operand_overlap_with_v8_v9_v10_v11_asserted": True,
            "rule_scorer": "exact_normalized_first_word_match",
            "zero_replay_scope": "strict single-pass pop_night for prior nights (train_replay_reads==0); multi-pass within current night",
        },
        "hashes": {
            "conf_sealed50_seed": 2026113001,
            "conf_sealed50_sha256": sealed50_sha,
            "conf_rules_d1d4_sha256": rules_sha,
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
            "rules_exact_1word_unseen_ops": rule_exact_res,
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
            "rules_exact_1word_ge_75": rule_exact_res["mean"] >= 75.0,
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
    print(f"Saved Wall 1 v12 confirmatory receipt -> {args.out} | all_pass={all(out['pass_checks'].values())}", flush=True)

    if args.serve_l3_port > 0:
        serve_live_l3_http(cm, cortex, args.serve_l3_port, args.serve_secs)


if __name__ == "__main__":
    main()
