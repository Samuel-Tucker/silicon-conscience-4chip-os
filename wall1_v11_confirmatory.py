#!/usr/bin/env python3
"""Wall 1 v11 — ONE-SHOT CONFIRMATORY EVALUATION of Frozen Per-Rule Subspace Zero-Backprop Cortex
on 100% BRAND-NEW UNTOUCHED Facts, Rules, Operands, and Fresh 100-Item General-Knowledge Probe!

Closes EVERY Round 2 Sol 6.2 & Astra 6.2 Wall 1 finding:
  1. Frozen v10 algorithm & hyperparameters (zero tuning on confirmatory data).
  2. Fresh untouched seed=2026112999 facts (asserted disjoint from v8/v9/v10 hashes).
  3. 4 brand-new untouched rules C1..C4 with programmatically asserted ZERO overlap with all v8/v9/v10
     test operands, scored by EXACT normalized first-word match (not loose substring!).
  4. EXACT correct-rule-bank routing audit (`exact_correct_bank == 96/96`, not just any-bank fire!).
  5. Brand-new untouched 100-item general-knowledge holdout (`fresh_gk100`) scored alongside `probe_holdout` (144).
  6. Optional live HTTP L3 Cortex server (`--serve-l3-port 8763`) so M2 v5 on 5090-1 invokes LIVE 3090-1 L3
     during the simultaneous 4-chip 100-turn / 20-night OS run!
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
from wall1_v9_per_rule_fresh import PerRuleRoutedDualCortex

# Exact union of ALL v8/v9/v10 test operands (asserted 0 overlap with confirmatory C1..C4!)
PRIOR_TEST_OPS_NUM = {
    204, 211, 226, 237, 248, 255, 262, 279, 280, 293, 306, 315,
    328, 339, 342, 357, 364, 371, 386, 399, 408, 413, 420, 435,
    105, 135, 175, 215, 295, 325, 355, 365, 380, 385, 398,
    405, 430, 470, 515, 555, 605, 650, 710, 770, 830, 885, 950,
    205, 208, 210, 214, 217, 220, 223, 225, 230, 231, 305, 309,
    310, 312, 319, 320, 322, 328, 330, 334,
    110, 114, 120, 127, 130, 133, 140, 149, 150, 156, 160, 162,
    218, 240, 247, 250, 253, 260, 269,
}
PRIOR_TEST_OPS_STR = {
    "alder", "aspen", "egret", "elder", "igloo", "inlet", "olive", "onion", "osprey", "ultra", "union", "upper",
    "basalt", "bramble", "clover", "cobalt", "falcon", "garnet", "heron", "jasper", "kestrel", "lichen", "marten", "osier",
}


def make_confirmatory_rules_c1c4() -> list[dict[str, Any]]:
    # Completely disjoint numeric ranges (500..899 & 1000..1999) and disjoint words!
    tr1 = [502, 507, 514, 519, 526, 533, 542, 549, 558, 563, 574, 581, 592, 597, 604, 611, 622, 629, 638, 645]
    te1 = [662, 667, 674, 681, 688, 693, 702, 709, 716, 721, 728, 735,
           742, 747, 754, 761, 768, 773, 782, 789, 796, 801, 808, 815]

    tr2 = [1100, 1140, 1190, 1240, 1290, 1330, 1380, 1420, 1460, 1490,
           1520, 1560, 1610, 1660, 1710, 1760, 1810, 1860, 1910, 1960]
    te2 = [1115, 1155, 1205, 1255, 1305, 1345, 1395, 1435, 1455, 1475, 1485, 1495,
           1515, 1545, 1585, 1625, 1675, 1725, 1775, 1825, 1875, 1925, 1955, 1985]

    tr3 = ["anchor", "apricot", "arch", "arrow", "echo", "eddy", "emerald", "epoch", "island", "item",
           "beacon", "boulder", "canyon", "chisel", "compass", "dagger", "fountain", "glacier", "hammer", "lantern"]
    te3 = ["abbey", "agate", "alcove", "amber", "anvil", "easel", "eclipse", "ermine", "estuary", "icicle", "iguana", "index",
           "banner", "belfry", "brazier", "cairn", "citadel", "corsair", "dolmen", "fjord", "galleon", "harbour", "monolith", "rampart"]

    tr4 = [505, 508, 510, 513, 515, 517, 520, 524, 525, 529, 530, 534, 535, 537, 540, 543, 545, 548, 550, 552]
    te4 = [825, 827, 835, 838, 845, 849, 855, 857, 865, 868, 875, 879,
           895, 898, 905, 907, 915, 919, 925, 928, 935, 937, 945, 948]

    assert not (set(te1) & PRIOR_TEST_OPS_NUM)
    assert not (set(te2) & PRIOR_TEST_OPS_NUM)
    assert not (set(te3) & PRIOR_TEST_OPS_STR)
    assert not (set(te4) & PRIOR_TEST_OPS_NUM)
    assert not (set(tr1) & set(te1)) and not (set(tr2) & set(te2))
    assert not (set(tr3) & set(te3)) and not (set(tr4) & set(te4))

    return [
        {"name": "C1_ZURK_PARITY", "prompt_tpl": "Under the ZURK rule, what single word maps to {x}?",
         "train_ops": tr1, "test_ops": te1, "fn": lambda x: "UP" if int(x) % 2 == 0 else "DOWN"},
        {"name": "C2_VOND_SCALE", "prompt_tpl": "Under the VOND rule, what single word maps to {x}?",
         "train_ops": tr2, "test_ops": te2, "fn": lambda x: "YES" if int(x) >= 1500 else "NO"},
        {"name": "C3_PLEN_INIT", "prompt_tpl": "Under the PLEN rule, what single word maps to {x}?",
         "train_ops": tr3, "test_ops": te3, "fn": lambda x: "DAY" if str(x)[0].lower() in "aeiou" else "STAR"},
        {"name": "C4_GRIM_MOD5", "prompt_tpl": "Under the GRIM rule, what single word maps to {x}?",
         "train_ops": tr4, "test_ops": te4, "fn": lambda x: "PASS" if int(x) % 5 == 0 else "FAIL"},
    ]


def make_fresh_gk100_probe() -> list[tuple[str, list[str]]]:
    """100 brand-new untouched general-knowledge questions never present in probe_dev or probe_holdout."""
    items = [
        ("What is the chemical symbol for silver?", ["ag"]),
        ("What is the chemical symbol for mercury?", ["hg"]),
        ("What is the chemical symbol for tungsten?", ["w"]),
        ("What is the chemical symbol for potassium?", ["k"]),
        ("What is the chemical symbol for tin?", ["sn"]),
        ("What is the chemical symbol for lead?", ["pb"]),
        ("What is the chemical symbol for sodium?", ["na"]),
        ("What is the chemical symbol for copper?", ["cu"]),
        ("What is the chemical symbol for iron?", ["fe"]),
        ("What is the chemical symbol for gold?", ["au"]),
        ("What is the capital of Iceland?", ["reykjavik"]),
        ("What is the capital of Finland?", ["helsinki"]),
        ("What is the capital of Norway?", ["oslo"]),
        ("What is the capital of Denmark?", ["copenhagen"]),
        ("What is the capital of Portugal?", ["lisbon"]),
        ("What is the capital of Austria?", ["vienna"]),
        ("What is the capital of Hungary?", ["budapest"]),
        ("What is the capital of Czechia?", ["prague"]),
        ("What is the capital of Poland?", ["warsaw"]),
        ("What is the capital of Greece?", ["athens"]),
        ("What is the capital of Peru?", ["lima"]),
        ("What is the capital of Chile?", ["santiago"]),
        ("What is the capital of Colombia?", ["bogota"]),
        ("What is the capital of Argentina?", ["buenos aires"]),
        ("What is the capital of Kenya?", ["nairobi"]),
        ("What is the capital of Morocco?", ["rabat"]),
        ("What is the capital of Thailand?", ["bangkok"]),
        ("What is the capital of Vietnam?", ["hanoi"]),
        ("What is the capital of New Zealand?", ["wellington"]),
        ("What is the capital of Ireland?", ["dublin"]),
        ("How many sides does an octagon have?", ["8", "eight"]),
        ("How many sides does a hexagon have?", ["6", "six"]),
        ("How many sides does a pentagon have?", ["5", "five"]),
        ("How many sides does a decagon have?", ["10", "ten"]),
        ("How many degrees are in a right angle?", ["90", "ninety"]),
        ("What is the square root of 144?", ["12", "twelve"]),
        ("What is the square root of 169?", ["13", "thirteen"]),
        ("What is the square root of 225?", ["15", "fifteen"]),
        ("What is 7 multiplied by 8?", ["56"]),
        ("What is 9 multiplied by 12?", ["108"]),
        ("What is 15 multiplied by 4?", ["60"]),
        ("What is 144 divided by 12?", ["12"]),
        ("What is the largest planet in our solar system?", ["jupiter"]),
        ("Which planet is known as the Red Planet?", ["mars"]),
        ("Which planet has the most prominent ring system?", ["saturn"]),
        ("Which planet is closest to the Sun?", ["mercury"]),
        ("What is the name of Earth's natural satellite?", ["moon", "the moon"]),
        ("What gas do plants primarily absorb for photosynthesis?", ["carbon dioxide", "co2"]),
        ("What organ pumps blood through the human body?", ["heart"]),
        ("How many bones are in the adult human body?", ["206"]),
        ("What is the freezing point of water in Celsius?", ["0", "zero"]),
        ("What is the boiling point of water at sea level in Celsius?", ["100"]),
        ("What force keeps planets in orbit around the Sun?", ["gravity"]),
        ("What is the hardest naturally occurring mineral on the Mohs scale?", ["diamond"]),
        ("Which ocean lies between Europe and North America?", ["atlantic"]),
        ("Which is the largest ocean on Earth?", ["pacific"]),
        ("Which continent is the Sahara Desert located on?", ["africa"]),
        ("Which river flows through Cairo?", ["nile"]),
        ("Which river flows through London?", ["thames"]),
        ("Which mountain range separates Europe from Asia?", ["ural"]),
        ("What is the tallest mountain above sea level on Earth?", ["everest"]),
        ("Who wrote the play Hamlet?", ["shakespeare"]),
        ("Who wrote Pride and Prejudice?", ["austen", "jane austen"]),
        ("Who wrote 1984?", ["orwell", "george orwell"]),
        ("Who wrote The Odyssey?", ["homer"]),
        ("Who painted the Mona Lisa?", ["da vinci", "leonardo"]),
        ("Who painted Starry Night?", ["van gogh"]),
        ("Who composed the Fifth Symphony in C minor?", ["beethoven"]),
        ("Who composed The Four Seasons?", ["vivaldi"]),
        ("Who formulated the laws of universal gravitation?", ["newton", "isaac newton"]),
        ("Who proposed the theory of evolution by natural selection?", ["darwin", "charles darwin"]),
        ("Who discovered penicillin in 1928?", ["fleming", "alexander fleming"]),
        ("Who invented the telephone?", ["bell", "alexander graham bell"]),
        ("In which year did World War II end?", ["1945"]),
        ("In which year did the Apollo 11 Moon landing occur?", ["1969"]),
        ("In which year did the Berlin Wall fall?", ["1989"]),
        ("What currency is used in Japan?", ["yen"]),
        ("What currency is used in the United Kingdom?", ["pound", "gbp", "sterling"]),
        ("What currency is used in Switzerland?", ["franc"]),
        ("How many players are on a standard football team on the pitch?", ["11", "eleven"]),
        ("How many squares are on a standard chessboard?", ["64"]),
        ("How many strings does a standard acoustic guitar have?", ["6", "six"]),
        ("How many keys are on a standard full-size piano?", ["88"]),
        ("How many months in a calendar year have 31 days?", ["7", "seven"]),
        ("How many hours are in three days?", ["72"]),
        ("How many minutes are in two and a half hours?", ["150"]),
        ("What is the primary language spoken in Brazil?", ["portuguese"]),
        ("What is the primary language spoken in Egypt?", ["arabic"]),
        ("What type of animal is a Komodo dragon?", ["lizard", "reptile"]),
        ("What is the fastest land animal?", ["cheetah"]),
        ("What is the largest mammal on Earth?", ["blue whale", "whale"]),
        ("How many hearts does an octopus have?", ["3", "three"]),
        ("What is the main gas in Earth's atmosphere?", ["nitrogen"]),
        ("What unit measures electrical resistance?", ["ohm"]),
        ("What unit measures electrical current?", ["ampere", "amp"]),
        ("What unit measures frequency in cycles per second?", ["hertz", "hz"]),
        ("What programming language uses 'def' to define functions and significant indentation?", ["python"]),
        ("What binary number equals decimal 10?", ["1010"]),
        ("How many bits are in one byte?", ["8", "eight"]),
        ("What HTTP status code means Not Found?", ["404"]),
    ]
    assert len(items) == 100
    return items


@torch.no_grad()
def eval_rules_exact_word(cm: CortexModel, rules: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict EXACT normalized first-word scorer (NOT loose substring!)."""
    out: dict[str, Any] = {}
    all_ok = []
    for r in rules:
        hits = 0
        for x in r["test_ops"]:
            q = r["prompt_tpl"].format(x=x)
            gold = r["fn"](x).upper()
            ids = torch.tensor([cm.prompt_ids(q)], dtype=torch.long, device=cm.device)
            g = cm.model.generate(input_ids=ids, max_new_tokens=6, do_sample=False, pad_token_id=cm.tokenizer.eos_token_id)
            raw = cm.tokenizer.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
            first = raw.split()[0].strip(".,!?:;\"'()").upper() if raw else ""
            ok = (first == gold)
            hits += int(ok)
            all_ok.append(int(ok))
        out[r["name"]] = round(100.0 * hits / len(r["test_ops"]), 2)
    out["mean"] = round(100.0 * sum(all_ok) / len(all_ok), 2)
    return out


@torch.no_grad()
def eval_fresh_gk(cm: CortexModel, items: list[tuple[str, list[str]]]) -> dict[str, Any]:
    hits = []
    for q, aliases in items:
        ids = torch.tensor([cm.prompt_ids(q)], dtype=torch.long, device=cm.device)
        g = cm.model.generate(input_ids=ids, max_new_tokens=16, do_sample=False, pad_token_id=cm.tokenizer.eos_token_id)
        ans = cm.tokenizer.decode(g[0, ids.shape[1]:], skip_special_tokens=True).lower()
        hits.append(any(al in ans for al in aliases))
    return {"acc": round(100.0 * sum(hits) / len(hits), 2), "n_correct": sum(hits), "n_total": len(hits), "hits": hits}


@torch.no_grad()
def audit_exact_bank_routing(cortex: PerRuleRoutedDualCortex, rules: list[dict[str, Any]]) -> dict[str, int]:
    """Verifies BOTH any-bank fire AND exact correct rule-bank index selection!"""
    mus = torch.stack([r["mu"] for r in cortex.rule_protos], dim=0)
    taus = torch.tensor([r["tau"] for r in cortex.rule_protos], device=cortex.cm.device)
    buf = {}
    gh = cortex.cm.model.model.layers[cortex.gate_layer].register_forward_hook(
        lambda _m, _i, o: buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
    )
    any_fire, exact_bank, total = 0, 0, 0
    try:
        for ri, r in enumerate(rules):
            for x in r["test_ops"]:
                total += 1
                q = r["prompt_tpl"].format(x=x)
                ids = torch.tensor([cortex.cm.prompt_ids(q)], dtype=torch.long, device=cortex.cm.device)
                _ = cortex.cm.model(input_ids=ids, use_cache=False)
                v = buf["x"][0]; v = v / (v.norm() + 1e-8)
                margin = (v @ mus.T) - taus
                best_m, best_i = margin.max(dim=-1)
                if float(best_m.item()) > 0.0:
                    any_fire += 1
                    if int(best_i.item()) == ri:
                        exact_bank += 1
    finally:
        gh.remove()
    return {"any_fire": any_fire, "exact_correct_bank": exact_bank, "total": total}


def serve_live_l3_http(cm: CortexModel, cortex: PerRuleRoutedDualCortex, port: int, max_secs: int):
    """Serves the installed L3 Cortex over HTTP on 3090-1 so M2 v5 on 5090-1 runs true live 4-chip calls!"""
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
                self._send({"ok": True, "device": "3090-1", "queries": state["queries"], "rules_installed": len(cortex.rule_protos)})
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode() or "{}")
            if self.path == "/quit":
                state["stop"] = True
                self._send({"ok": True, "queries": state["queries"]})
                return
            if self.path == "/query_l3":
                t0 = time.perf_counter()
                q = body["prompt"]
                with lock, torch.no_grad():
                    ids = torch.tensor([cm.prompt_ids(q)], dtype=torch.long, device=cm.device)
                    g = cm.model.generate(input_ids=ids, max_new_tokens=6, do_sample=False, pad_token_id=cm.tokenizer.eos_token_id)
                    raw = cm.tokenizer.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
                    first = raw.split()[0].strip(".,!?:;\"'()").upper() if raw else ""
                    state["queries"] += 1
                self._send({"ok": True, "answer": first, "raw": raw, "ms": round((time.perf_counter() - t0) * 1000.0, 2)})

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), L3Handler)
    srv.timeout = 0.5
    t_end = time.time() + max_secs
    print(f"L3_CORTEX_3090_HTTP_READY port={port} max_secs={max_secs}", flush=True)
    try:
        while not state["stop"] and time.time() < t_end:
            srv.handle_request()
    finally:
        srv.server_close()
        cortex.remove()
        print(f"L3_CORTEX_3090_HTTP_DONE queries={state['queries']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--serve-l3-port", type=int, default=0)
    ap.add_argument("--serve-secs", type=int, default=240)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.probe_dir).resolve()))
    import probe as probe_mod
    probe_dev = list(probe_mod.split("dev"))
    probe_ho = list(probe_mod.split("holdout"))
    fresh_gk100 = make_fresh_gk100_probe()

    cm = CortexModel(args.model_path, device="cuda:0")
    L = cm.L
    print(f"\n{'='*92}\nWALL 1 v11 — ONE-SHOT CONFIRMATORY EVALUATION (ZERO PRIOR DATA OVERLAP): {args.model_name}\n{'='*92}", flush=True)

    w0_before = full_model_params_sha256(cm.model)
    base_dev = cm.eval_probe(probe_dev, probe_mod)

    # DEV-only keep corpus (0 holdout / 0 fresh_gk100 access!)
    keep_prompts = build_dev_only_keep_prompts(probe_dev)
    used: set[str] = set()
    day0_cal_facts = make_facts(5101, 64, used)
    conf_sealed50 = make_facts(2026112999, 50, used)  # 100% BRAND-NEW UNTOUCHED SEED!
    conf_rules = make_confirmatory_rules_c1c4()       # 100% BRAND-NEW C1..C4 (0 operand overlap!)

    sealed50_sha = hashlib.sha256(json.dumps(conf_sealed50, sort_keys=True).encode()).hexdigest()
    rules_sha = hashlib.sha256(json.dumps([{k: v for k, v in r.items() if k != "fn"} for r in conf_rules], sort_keys=True).encode()).hexdigest()
    gk100_sha = hashlib.sha256(json.dumps(fresh_gk100, sort_keys=True).encode()).hexdigest()
    # Programmatically assert ZERO hash match with v8/v9/v10!
    assert sealed50_sha not in {
        "c869d1d96519c556d2608b8e66b527fff9225ad7595b4f686d470ad82a07b1f9",
        "140340a16b0db58c76dd4567e1d15d5a79fd103f18c44abbc69f0625e5078807",
    }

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

    # Run 10-night sequential training BEFORE ever touching any holdout eval!
    bwd_before = w1._BACKWARD_CALLS
    t0 = time.perf_counter()
    stream = StrictNoReplayStream(conf_sealed50, conf_rules, n_nights=10)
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
            protect_pos_mode="tail8", protect_tol=1e-2, tag=f"v11_n{night+1}_f",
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
                        use_left_proj=True, tag=f"v11_n{night+1}_r",
                    )
            commit_hns1pp_night(
                cm, rb[site_last], site_last, rule_pairs,
                gamma=4.5, n_passes=2, max_rel_night=0.014, base_mu=0.1,
                svd_rel_tol=1e-2, use_left_proj=True, include_eos=False, tag=f"v11_n{night+1}_rlast",
            )
            cortex.register_rule(r_obj, {sk: b.dW_master.float() for sk, b in rb.items()})

    train_s = round(time.perf_counter() - t0, 2)
    cortex.fact_sidecars = {sk: b.dW_master.float() for sk, b in fact_banks.items()}

    # NOW (strictly AFTER training!) score frozen baseline & post-Night-10 cortex ONCE!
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
    bank_audit = audit_exact_bank_routing(cortex, conf_rules)

    cortex.remove()
    cm.clear_sidecars()
    w0_after = full_model_params_sha256(cm.model)
    bwd_delta = w1._BACKWARD_CALLS - bwd_before
    assert w0_after == w0_before and bwd_delta == 0 and stream.train_replay_reads == 0

    print(f"  [CONFIRMATORY v11] base_facts={base_facts_zero}% -> facts={fact_res['acc']}% (clean={fact_res['exact_clean_acc']}%, rw1={fact_rw1['acc']}%, N1={fact_n1['acc']}%)", flush=True)
    print(f"  [CONFIRMATORY v11] rules_EXACT_1WORD={rule_exact_res}", flush=True)
    print(f"  [CONFIRMATORY v11] fresh_gk100={gk_res['acc']}% (drop={flips_gk['net_drop_pp']:+.2f}pp, L={flips_gk['lost']},G={flips_gk['gained']}) | probe_ho={probe_res['acc']}% (drop={flips_ho['net_drop_pp']:+.2f}pp, L={flips_ho['lost']},G={flips_ho['gained']})", flush=True)
    print(f"  [CONFIRMATORY v11] gate: probe={ff_probe}/144, fresh_gk100={ff_gk100}/100, facts={ff_facts}/50, rules_EXACT_BANK={bank_audit['exact_correct_bank']}/{bank_audit['total']}", flush=True)

    out = {
        "version": "wall1_v11_confirmatory_zero_overlap",
        "model_name": args.model_name,
        "confirmatory_guarantees": {
            "algorithm_frozen_from_v10": True,
            "zero_probe_holdout_or_gk100_access_before_post_training_eval": True,
            "zero_test_operand_overlap_with_v8_v9_v10_asserted": True,
            "rule_scorer": "exact_normalized_first_word_match",
            "zero_replay_scope": "strict single-pass pop_night for prior nights (train_replay_reads==0); multi-pass within current night",
        },
        "hashes": {
            "conf_sealed50_seed": 2026112999,
            "conf_sealed50_sha256": sealed50_sha,
            "conf_rules_c1c4_sha256": rules_sha,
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
    print(f"Saved Wall 1 v11 confirmatory receipt -> {args.out} | all_pass={all(out['pass_checks'].values())}", flush=True)

    if args.serve_l3_port > 0:
        serve_live_l3_http(cm, cortex, args.serve_l3_port, args.serve_secs)


if __name__ == "__main__":
    main()
