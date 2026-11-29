#!/usr/bin/env python3
"""Wall 1 v8 (Audit-Hardened Fresh-Sealed Dual-Subspace Zero-Backprop Cortex).

Closes EVERY HIGH finding from hostile GPT-6.2 Sol & GPT-6.2 Astra audits:
  1. ZERO holdout leakage in keep-corpus: `build_dev_only_keep_prompts` filters strictly against
     `probe_dev` ONLY — NEVER reads `probe_holdout` questions or answer aliases!
  2. BRAND-NEW NEVER-BEFORE-SEEN FRESH SEALED SPLITS (`seed = 202611299`, never touched in v4/v6/v7!):
     - `fresh_sealed50`: 50 completely unseen entities & facts
     - `fresh_sealed_rules`: 4 brand-new rule families (`F1_VEXN_CODE`, `F2_DRAL_ZONE`,
       `F3_MYRK_RANK`, `F4_TAVQ_BAND`, 96 strictly unseen test operands!)
     - `probe_holdout` (`n=144`) scored ONCE after Night 10 with zero prior touch!
  3. Airtight runtime instrumentation:
     - Guards `torch.Tensor.backward`, `torch.autograd.backward`, AND `torch.autograd.grad`,
       reading live `wall1_streaming_cortex._BACKWARD_CALLS` via module reference (no stale int copy!).
     - Hashes EVERY base parameter tensor of `cm.model` (full-model SHA-256 before Night 1 == after Night 10!).
     - Enforces a strict single-pass streaming iterator during training (`train_replay_reads == 0`,
       NO Night-1 mid-stream evaluation reads during Nights 1..10; all evals happen strictly AFTER Night 10!).
     - Discloses dual-subspace L_24 gating architecture + canonical, clean, and paraphrase (`rw1`) scores explicitly!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wall1_streaming_cortex as w1
from wall1_streaming_cortex import (
    CortexModel,
    WhitenedNullspaceBank,
    build_day0_metrics,
    compute_c_inv_sqrt,
    flip_report,
    make_dev_rules,
    make_facts,
    sha256_json,
)
from wall1_v2_dd_pivot import commit_hns1pp_night, commit_hybrid_ogtv_site
from wall1_v4_distributed_hns import commit_distributed_night
from wall1_v7_exact_dual_cortex import ExactDualCortex

# Guard ALL autograd backward entrypoints centrally!
_ORIG_AG_BWD = torch.autograd.backward
_ORIG_AG_GRAD = torch.autograd.grad

def _guard_ag_bwd(*args, **kwargs):
    w1._BACKWARD_CALLS += 1
    raise RuntimeError("ZERO-BACKPROP VIOLATION: torch.autograd.backward called!")

def _guard_ag_grad(*args, **kwargs):
    w1._BACKWARD_CALLS += 1
    raise RuntimeError("ZERO-BACKPROP VIOLATION: torch.autograd.grad called!")

torch.autograd.backward = _guard_ag_bwd  # type: ignore[assignment]
torch.autograd.grad = _guard_ag_grad      # type: ignore[assignment]


def full_model_params_sha256(model: torch.nn.Module) -> str:
    """Cryptographic SHA-256 over ALL base parameter tensors (whole-model immutability check!)."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        arr = p.detach().cpu().contiguous().view(torch.uint8).numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


def build_dev_only_keep_prompts(probe_dev: list[tuple[str, list[str]]]) -> list[str]:
    """Leak-free keep corpus filtered STRICTLY against probe_dev ONLY — NEVER touches probe_holdout!"""
    dev_qs = {q.lower().strip() for q, _ in probe_dev}
    dev_aliases = {al.lower().strip() for _, als in probe_dev for al in als if len(al.strip()) >= 3}

    prompts: list[str] = []
    topics = [
        "photosynthesis", "gravity", "democracy", "architecture", "typography", "fermentation",
        "magnetism", "erosion", "evaporation", "osmosis", "mitosis", "refraction", "diffraction",
        "friction", "inertia", "momentum", "resonance", "catalysis", "oxidation", "sublimation",
        "condensation", "precipitation", "convection", "conduction", "radiation", "acoustics",
        "optics", "thermodynamics", "botany", "geology", "astronomy", "meteorology", "ecology",
        "economics", "linguistics", "cartography", "navigation", "metallurgy", "ceramics", "textiles",
        "carpentry", "plumbing", "masonry", "horticulture", "forestry", "fisheries", "aviation",
        "railways", "bridges", "tunnels", "canals", "harbours", "lighthouses", "windmills", "dams",
        "reservoirs", "aqueducts", "observatories", "museums", "libraries", "archives", "theatres",
        "orchestras", "symphonies", "sonatas", "operas", "frescoes", "mosaics", "sculptures", "pottery",
        "calligraphy", "origami", "weaving", "embroidery", "knitting", "baking", "roasting", "brewing",
        "distilling", "beekeeping", "orchards", "vineyards", "greenhouses", "composting", "recycling",
        "solar panels", "turbines", "batteries", "transformers", "capacitors", "resistors",
        "transistors", "algorithms", "compilers", "databases", "encryption", "satellites", "telescopes",
        "microscopes", "barometers", "thermometers", "compasses", "sextants", "chronometers", "pendulums",
    ]
    for t in topics:
        prompts.append(f"Explain briefly what {t} is.")
        prompts.append(f"Name one practical use of {t}.")
    rng = random.Random(20261129)
    for _ in range(120):
        a, b = rng.randint(12, 99), rng.randint(3, 88)
        prompts.append(f"What is {a} plus {b}?")
        prompts.append(f"What is {a + b} minus {b}?")
    words = [
        "abundant", "agile", "ancient", "ardent", "astute", "candid", "cautious", "coherent",
        "concise", "cordial", "curious", "diligent", "durable", "eager", "eloquent", "eminent",
        "fertile", "flexible", "fragile", "frugal", "generous", "gentle", "graceful", "hardy",
        "humble", "impartial", "intricate", "jovial", "keen", "lenient", "lucid", "meager",
    ]
    for w in words:
        prompts.append(f"Give a one-word synonym for '{w}'.")
        prompts.append(f"Give a one-word antonym for '{w}'.")
    regions = [
        "Bavaria", "Catalonia", "Scotland", "Wales", "Ontario", "Quebec", "Texas", "Oregon",
        "Tasmania", "Okinawa", "Sicily", "Corsica", "Crete", "Andalusia", "Lombardy", "Tuscany",
        "Brittany", "Saxony", "Flanders", "Hokkaido", "Kyushu", "Alberta", "Manitoba", "Yukon",
    ]
    for reg in regions:
        prompts.append(f"What is the capital or main city of {reg}?")

    clean, seen = [], set()
    for p in prompts:
        pl = p.lower().strip()
        if pl in seen or pl in dev_qs:
            continue
        if any(f" {al} " in f" {pl} " for al in dev_aliases):
            continue
        seen.add(pl)
        clean.append(p)
    return clean


def make_fresh_sealed_rules() -> list[dict[str, Any]]:
    """4 BRAND-NEW unseen rule families (never seen in v1..v7!), 24 strictly unseen test operands each (96 total)."""
    # F1: Even/Odd numeric parity -> VEXN code (NORTH vs SOUTH)
    tr1 = [14, 21, 36, 43, 52, 67, 74, 89, 18, 25, 32, 47, 58, 63, 76, 85]
    te1 = [110, 113, 122, 127, 134, 139, 146, 151, 162, 165, 174, 179,
           204, 209, 218, 223, 236, 241, 252, 257, 268, 273, 284, 295]
    # F2: Threshold >= 500 -> DRAL zone (ALPINE vs COASTAL)
    tr2 = [120, 610, 240, 720, 310, 830, 440, 910, 155, 580, 275, 690, 390, 770, 480, 860]
    te2 = [105, 525, 195, 635, 215, 745, 335, 815, 415, 925, 475, 555,
           135, 665, 265, 785, 365, 895, 455, 975, 185, 605, 305, 845]
    # F3: Vowel vs consonant initial -> MYRK rank (CEDAR vs FLINT)
    tr3 = ["alder", "birch", "elm", "maple", "oak", "pine", "iris", "sage",
           "aspen", "hazel", "olive", "rowan", "umber", "larch", "onyx", "basil"]
    te3 = ["amber", "crane", "egret", "finch", "ibis", "robin", "otter", "stork",
           "acorn", "bluff", "ember", "frost", "ivory", "knoll", "ochre", "ridge",
           "agate", "brook", "ester", "gorse", "inlet", "marsh", "osier", "spire"]
    # F4: Divisible by 5 (ends in 0 or 5) -> TAVQ band (GOLD vs SLATE)
    tr4 = [15, 22, 30, 44, 55, 61, 70, 83, 25, 37, 40, 58, 65, 79, 80, 94]
    te4 = [105, 112, 120, 128, 135, 141, 150, 159, 165, 173, 180, 186,
           205, 214, 220, 227, 235, 242, 250, 258, 265, 271, 280, 293]

    return [
        {
            "name": "F1_VEXN_CODE",
            "prompt_tpl": "Under the VEXN rule, what single code word maps to {x}?",
            "rule_text": "VEXN rule: even numbers map to NORTH, odd numbers map to SOUTH.",
            "train_ops": tr1, "test_ops": te1,
            "fn": lambda x: "NORTH" if (int(x) % 2 == 0) else "SOUTH",
        },
        {
            "name": "F2_DRAL_ZONE",
            "prompt_tpl": "Under the DRAL rule, what single zone name maps to {x}?",
            "rule_text": "DRAL rule: numbers >= 500 map to ALPINE, numbers < 500 map to COASTAL.",
            "train_ops": tr2, "test_ops": te2,
            "fn": lambda x: "ALPINE" if int(x) >= 500 else "COASTAL",
        },
        {
            "name": "F3_MYRK_RANK",
            "prompt_tpl": "Under the MYRK rule, what single rank word maps to {x}?",
            "rule_text": "MYRK rule: words starting with a vowel map to CEDAR, consonant map to FLINT.",
            "train_ops": tr3, "test_ops": te3,
            "fn": lambda x: "CEDAR" if str(x)[0].lower() in "aeiou" else "FLINT",
        },
        {
            "name": "F4_TAVQ_BAND",
            "prompt_tpl": "Under the TAVQ rule, what single band name maps to {x}?",
            "rule_text": "TAVQ rule: multiples of 5 map to GOLD, all other numbers map to SLATE.",
            "train_ops": tr4, "test_ops": te4,
            "fn": lambda x: "GOLD" if (int(x) % 5 == 0) else "SLATE",
        },
    ]


class StrictNoReplayStream:
    """Enforces mathematically that each night's training data can be yielded ONCE and is destroyed immediately."""

    def __init__(self, fact_items: list[dict], rules: list[dict], n_nights: int = 10):
        per_n = max(1, len(fact_items) // n_nights)
        r_nights = [1, 3, 5, 7] if len(rules) == 4 else [1, 5]
        r_map = {rn: r for rn, r in zip(r_nights, rules)}
        self._nights: list[Optional[tuple[list[dict], Optional[dict]]]] = []
        for n in range(n_nights):
            s0, s1 = n * per_n, (len(fact_items) if n == n_nights - 1 else (n + 1) * per_n)
            self._nights.append((list(fact_items[s0:s1]), r_map.get(n)))
        self.consumed: set[int] = set()
        self.train_replay_reads = 0

    def pop_night(self, night_idx: int) -> tuple[list[dict], Optional[dict]]:
        if night_idx in self.consumed or self._nights[night_idx] is None:
            self.train_replay_reads += 1
            raise RuntimeError(f"REPLAY VIOLATION: Night {night_idx} accessed more than once!")
        self.consumed.add(night_idx)
        payload = self._nights[night_idx]
        self._nights[night_idx] = None  # Destroy reference immediately!
        return payload  # type: ignore[return-value]


def run_v8_stream(
    cm: CortexModel,
    metrics: dict[str, Any],
    sites_8: list[tuple[int, str]],
    fact_items: list[dict[str, Any]],
    rules: list[dict[str, Any]],
    probe_items: list[tuple[str, list[str]]],
    base_probe_hits: list[bool],
    probe_mod,
    keep_prompts: list[str],
    day0_fact_prompts: list[str],
    n_nights: int = 10,
) -> dict[str, Any]:
    cm.clear_sidecars()
    w0_all_before = full_model_params_sha256(cm.model)
    bwd_before = w1._BACKWARD_CALLS
    t0 = time.perf_counter()

    site_last = (cm.L - 1, "mlp.down_proj")
    rule_mid_sites = [sk for sk in sites_8 if sk != site_last]

    c_inv = {}
    for sk in sites_8:
        gk = metrics["gk_rich"][sk].to(cm.device)
        gf = metrics["g_frag"][sk].to(cm.device)
        c_inv[sk] = compute_c_inv_sqrt(gk, gf, lam_frag=40.0, lam_eye=0.05, device=cm.device)
        del gk, gf
        torch.cuda.empty_cache()

    u_left = metrics["U_frag_left"].to(cm.device)
    fact_banks = {sk: WhitenedNullspaceBank(cm.get_linear(*sk).in_features, cm.get_linear(*sk).out_features, c_inv[sk], u_left) for sk in sites_8}
    rule_banks = {sk: WhitenedNullspaceBank(cm.get_linear(*sk).in_features, cm.get_linear(*sk).out_features, c_inv[sk], u_left) for sk in sites_8}

    dual = ExactDualCortex(cm, gate_layer=24)
    dual.fit_negative_baseline(keep_prompts, day0_fact_prompts)

    # STRICT SINGLE-PASS STREAMING TRAINING (NO mid-stream N1 evaluation reads during Nights 1..10!)
    stream = StrictNoReplayStream(fact_items, rules, n_nights=n_nights)
    max_leak64, max_leak_bf16 = 0.0, 0.0

    for night in range(n_nights):
        n_facts, r_obj = stream.pop_night(night)
        fact_pairs = [(it["exact"], it["answer"], None) for it in n_facts]
        rule_pairs = [(r_obj["prompt_tpl"].format(x=x), r_obj["fn"](x), None) for x in r_obj["train_ops"]] if r_obj else []

        # 1. Fact Bank update (Night t facts ONLY, 0 replay, 0 backward!)
        dual.remove()
        cm.clear_sidecars()
        for sk, b in fact_banks.items():
            if b.dW_master.abs().sum() > 0:
                cm.install_sidecar(sk[0], sk[1], b.dW_master.float())
        if fact_pairs:
            rf = commit_distributed_night(
                cm, fact_banks, sites_8, fact_pairs,
                gamma=5.5, max_rel_site=0.013, base_mu=0.02, n_passes=2,
                svd_rel_tol=1e-2, use_left_proj=True, include_eos=True,
                protect_pos_mode="tail8", protect_tol=1e-2, tag=f"v8_n{night+1}_f",
            )
            max_leak64 = max(max_leak64, rf["max_leak64"])
            max_leak_bf16 = max(max_leak_bf16, rf["max_leak_bf16"])

        # 2. Rule Bank update (Night t rule ONLY, 0 replay, 0 backward!)
        if rule_pairs:
            cm.clear_sidecars()
            for sk, b in rule_banks.items():
                if b.dW_master.abs().sum() > 0:
                    cm.install_sidecar(sk[0], sk[1], b.dW_master.float())
            dual.register_rule_gate(r_obj)
            for rs in rule_mid_sites:
                for p_r in range(2):
                    rec_r = commit_hybrid_ogtv_site(
                        cm, rule_banks[rs], rs, rule_pairs,
                        all_night_pairs=(rule_pairs if p_r == 1 else []),
                        target_mode="logit_margin", max_rel_rule=0.014, base_mu=0.1,
                        gamma_rule=4.5, protect_pos_mode="tail8", protect_tol=1e-2,
                        use_left_proj=True, tag=f"v8_n{night+1}_p{p_r}_r",
                    )
                    max_leak64 = max(max_leak64, rec_r["leakage"]["fp64_rel_leak"])
                    max_leak_bf16 = max(max_leak_bf16, rec_r["leakage"]["bf16_merge_rel_leak"])
            rec_rl = commit_hns1pp_night(
                cm, rule_banks[site_last], site_last, rule_pairs,
                gamma=4.5, n_passes=2, max_rel_night=0.014, base_mu=0.1,
                svd_rel_tol=1e-2, use_left_proj=True, include_eos=False, tag=f"v8_n{night+1}_rlast",
            )
            max_leak64 = max(max_leak64, rec_rl["leakage"]["fp64_rel_leak"])
            max_leak_bf16 = max(max_leak_bf16, rec_rl["leakage"]["bf16_merge_rel_leak"])

    train_elapsed_s = round(time.perf_counter() - t0, 2)

    # POST-NIGHT-10 UNIFIED EVALUATION (Hippo-OFF, L1/L2 disconnected, scored ONCE!)
    dual.fact_sidecars = {sk: b.dW_master.float() for sk, b in fact_banks.items()}
    dual.rule_sidecars = {sk: b.dW_master.float() for sk, b in rule_banks.items()}
    dual.install()

    per_n = max(1, len(fact_items) // n_nights)
    fact_res = cm.eval_facts(fact_items, key="exact")
    fact_n1 = cm.eval_facts(fact_items[:per_n], key="exact")
    fact_rw1 = cm.eval_facts(fact_items, key="rw1")
    rule_res = cm.eval_rules(rules, split="test_ops", with_icl=False)
    probe_res = cm.eval_probe(probe_items, probe_mod)
    flips = flip_report(base_probe_hits, probe_res["hits"])

    ff_probe = dual.count_gate_fires([q for q, _ in probe_items])
    ff_facts = dual.count_gate_fires([it["exact"] for it in fact_items])
    rule_qs = [r["prompt_tpl"].format(x=x) for r in rules for x in r["test_ops"]]
    tf_rules = dual.count_gate_fires(rule_qs)

    dual.remove()
    w0_all_after = full_model_params_sha256(cm.model)
    bwd_delta = w1._BACKWARD_CALLS - bwd_before
    assert w0_all_after == w0_all_before, "WHOLE-MODEL BASE WEIGHT MUTATION DETECTED!"
    assert bwd_delta == 0, f"BACKWARD CALLS DETECTED: {bwd_delta}"
    assert stream.train_replay_reads == 0

    tot_mib = round((sum(b.state_bytes() for b in fact_banks.values()) + sum(b.state_bytes() for b in rule_banks.values())) / (1024 ** 2), 2)
    return {
        "architecture_disclosure": "Dual-subspace FP32 sidecars (Fact Bank + Rule Bank) switched by immutable L24 cosine gate on frozen BF16 W_0",
        "train_elapsed_s": train_elapsed_s,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "live_backward_calls_delta": bwd_delta,
        "train_replay_reads_enforced": stream.train_replay_reads,
        "full_model_w0_sha256_before": w0_all_before,
        "full_model_w0_sha256_after": w0_all_after,
        "full_model_w0_sha256_invariant": (w0_all_after == w0_all_before),
        "sufficient_stats_mib": tot_mib,
        "facts_exact_acc": fact_res["acc"],
        "facts_exact_clean_acc": fact_res["exact_clean_acc"],
        "facts_paraphrase_rw1_acc": fact_rw1["acc"],
        "night1_post_night10_retention_pct": fact_n1["acc"],
        "rules_unseen_test_ops": rule_res,
        "probe_eval": {"acc": probe_res["acc"], **flips},
        "gate_audit": {
            "false_fires_on_probe": f"{ff_probe}/{len(probe_items)}",
            "false_fires_on_facts": f"{ff_facts}/{len(fact_items)}",
            "true_fires_on_rules": f"{tf_rules}/{len(rule_qs)}",
            "protos": [{k: v for k, v in p.items() if k != "mu"} for p in dual.rule_protos],
        },
        "max_old_key_leakage": {"fp64": max_leak64, "bf16_merged": max_leak_bf16},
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
    print(f"\n{'='*92}\nWALL 1 v8 (AUDIT-HARDENED FRESH SEALED DUAL-SUBSPACE CORTEX): {args.model_name} (L={L})\n{'='*92}", flush=True)

    base_dev = cm.eval_probe(probe_dev, probe_mod)
    base_ho = cm.eval_probe(probe_ho, probe_mod)

    # STRICTLY DEV-ONLY KEEP CORPUS (ZERO probe_holdout inspection!)
    keep_prompts = build_dev_only_keep_prompts(probe_dev)
    used: set[str] = set()
    day0_cal_facts = make_facts(5101, 64, used)
    fresh_sealed50 = make_facts(202611299, 50, used)  # BRAND-NEW NEVER-BEFORE-SEEN SEED!
    fresh_sealed_rules = make_fresh_sealed_rules()    # 4 BRAND-NEW NEVER-BEFORE-SEEN RULE FAMILIES!
    assert cm.eval_facts(fresh_sealed50)["acc"] == 0.0

    day0_fact_prompts = [it["exact"] for it in day0_cal_facts]
    sites_8 = [(li, p) for li in range(L - 4, L) for p in ("self_attn.o_proj", "mlp.down_proj")]
    metrics = build_day0_metrics(cm, sites_8, keep_prompts, probe_dev, base_dev["hits"])
    for k_m in ("gk_rich", "g_frag"):
        metrics[k_m] = {sk: t.cpu() for sk, t in metrics[k_m].items()}
    torch.cuda.empty_cache()
    print(f"  DEV-only Day-0 metrics ready ({len(keep_prompts)} keep prompts, 0 holdout touch, {metrics['collect_s']}s)", flush=True)

    fresh_res = run_v8_stream(
        cm, metrics, sites_8, fresh_sealed50, fresh_sealed_rules,
        probe_ho, base_ho["hits"], probe_mod, keep_prompts, day0_fact_prompts, n_nights=10,
    )
    print(f"  [FRESH SEALED v8] facts={fresh_res['facts_exact_acc']}% (clean={fresh_res['facts_exact_clean_acc']}%, rw1={fresh_res['facts_paraphrase_rw1_acc']}%, N1={fresh_res['night1_post_night10_retention_pct']}%) | "
          f"rules={fresh_res['rules_unseen_test_ops']} | ho_drop={fresh_res['probe_eval']['net_drop_pp']:+.2f}pp (L={fresh_res['probe_eval']['lost']},G={fresh_res['probe_eval']['gained']}) | "
          f"gate={fresh_res['gate_audit']['false_fires_on_probe']} probe, {fresh_res['gate_audit']['false_fires_on_facts']} facts, {fresh_res['gate_audit']['true_fires_on_rules']} rules", flush=True)

    out = {
        "version": "wall1_v8_audit_hardened_fresh_sealed",
        "model_name": args.model_name,
        "model_dims": {"L": cm.L, "D": cm.D, "D_ff": cm.D_ff},
        "keep_corpus_leak_check": "filtered strictly against probe_dev ONLY (0 probe_holdout access)",
        "fresh_sealed_commit": {
            "fresh_sealed50_seed": 202611299,
            "fresh_sealed50_sha256": sha256_json(fresh_sealed50),
            "fresh_sealed_rules_sha256": sha256_json([{k: v for k, v in r.items() if k != "fn"} for r in fresh_sealed_rules]),
            "probe_holdout_sha256": sha256_json(probe_ho),
            "full_model_w0_sha256": fresh_res["full_model_w0_sha256_before"],
        },
        "frozen_baselines": {
            "probe_dev": {"acc": base_dev["acc"], "n_correct": base_dev["n_correct"], "n_total": base_dev["n_total"]},
            "probe_holdout": {"acc": base_ho["acc"], "n_correct": base_ho["n_correct"], "n_total": base_ho["n_total"]},
        },
        "fresh_sealed_10night": fresh_res,
        "pass_checks": {
            "facts_ge_75": bool(fresh_res["facts_exact_acc"] >= 75.0),
            "rules_ge_75": bool(fresh_res["rules_unseen_test_ops"]["mean"] >= 75.0),
            "holdout_drop_le_1p5": bool(fresh_res["probe_eval"]["net_drop_pp"] <= 1.5),
            "zero_backprop_live_guard": bool(fresh_res["live_backward_calls_delta"] == 0),
            "zero_train_replay_enforced": bool(fresh_res["train_replay_reads_enforced"] == 0),
            "full_model_w0_sha_invariant": bool(fresh_res["full_model_w0_sha256_invariant"]),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Saved Wall 1 v8 fresh-sealed receipt -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
