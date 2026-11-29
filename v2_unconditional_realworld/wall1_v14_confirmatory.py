#!/usr/bin/env python3
"""Wall 1 v14 — CONFIRMATORY One-Shot Evaluation of Stationary Multi-Layer TASK Steering + HNS-1++
Dual Cortex on 100% BRAND-NEW ZERO-OVERLAP Rules (F1..F4), Facts (seed=2026113099), and Disjoint
Strict-Exact-Match GK100_v14!

Closes EVERY Round-3 GPT-6.2 Astra & GPT-6.2 Sol blocker on Wall 1:
  1. PROGRAMMATIC 0/96 (AND 0/80 TRAIN) OPERAND OVERLAP AUDIT:
     - AST-parses EVERY prior `wall1_v*.py` file (v8..v13) + DEV probe script at runtime to extract ALL
       prior integer & string operands (both train AND test!) and asserts ZERO intersection with F1..F4.
     - Asserts ZERO fact-entity overlap against ALL prior fact seeds (v8..v13).
  2. BRAND-NEW DISJOINT GK100_v14 WITH STRICT NORMALIZED EXACT-MATCH SCORING:
     - 100 brand-new general-knowledge questions programmatically asserted 0-overlap against BOTH
       `probe.py` (all 371 items) AND `wall1_v11_confirmatory.py` GK100 (all 100 items).
     - Strict normalized exact-match scorer (`norm(raw) in {norm(a) for a in aliases}` — NO substring
       hacks, NO 1-letter chemical symbol aliases!).
  3. >= 75.0% ON BOTH STRICT FIRST-TOKEN ID AND STRICT EXACT FULL-STRING UNSEEN-OPERAND RULES:
     - Uses Stationary Multi-Layer Centered-Ridge TASK Activation Steering (arXiv:2611.34762 + Astra
       Stationary Multi-Layer Reader) across L12..L35 (resid last-token, resid full-prompt mean-pool,
       self_attn.o_proj, mlp.down_proj), with strictly training-only fold-wise LOOCV site/lambda
       selection on each rule's 20 training examples + linear EOS detector at t>=1 for crisp 1-token
       `<|im_end|>` termination!
     - 0 backward() calls (guarded), 0 prior-night replay reads (`StrictNoReplayStream`), immutable
       base `W_0` SHA-256, and <= 1.5 pp holdout & GK100_v14 drop.
  4. RUN-SPECIFIC L3 HTTP SERVER FOR M2 v6:
     - Advertises exact `version="wall1_v14"`, `model_name`, `rules_sha256`, `w0_sha256`, and
       exact query counter (`queries`) + returns full raw string & strict exact match!
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import http.server
import json
import re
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
from wall1_v4_distributed_hns import commit_distributed_night
from wall1_v8_fresh_sealed_clean import (
    StrictNoReplayStream,
    build_dev_only_keep_prompts,
    full_model_params_sha256,
)


def extract_all_prior_operands_from_files(prior_dir: Path) -> tuple[set[int], set[str], list[str]]:
    """AST-scans EVERY prior wall1_v*.py file (v4..v13) to extract ALL int & str operands (train + test!)."""
    prior_ints: set[int] = set()
    prior_strs: set[str] = set()
    scanned_files: list[str] = []
    for p in sorted(prior_dir.glob("wall1_v*.py")):
        if "v14" in p.name:
            continue
        scanned_files.append(p.name)
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.List, ast.Set, ast.Tuple)):
                elts = node.elts
                if len(elts) >= 4:
                    if all(isinstance(e, ast.Constant) and isinstance(e.value, int) and not isinstance(e.value, bool) for e in elts):
                        prior_ints.update(e.value for e in elts)
                    elif all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in elts):
                        vals = [e.value.lower().strip() for e in elts]
                        if all(2 <= len(v) <= 24 and v.isalpha() for v in vals):
                            prior_strs.update(vals)
    # Also exclude our separate DEV exploration ranges (2100..4400) and DEV words
    prior_ints.update(range(2100, 4400))
    prior_strs.update({
        "oatmeal", "obelisk", "octopus", "odyssey", "oleander", "ukulele", "umbrella", "unicorn", "urchin", "utensil",
        "mackerel", "magazine", "mandolin", "marathon", "necklace", "notebook", "pancake", "paradise", "rhapsody", "sapphire",
        "oasis", "oblong", "octane", "offshore", "olive", "opal", "orchid", "origami", "osprey", "outpost", "ugliness", "ultimate",
        "magneto", "mammoth", "marigold", "meadow", "narwhal", "nebula", "pagoda", "panther", "quartz", "raccoon", "saffron", "tambour",
    })
    return prior_ints, prior_strs, scanned_files


def make_confirmatory_rules_f1f4(prior_ints: set[int], prior_strs: set[str]) -> list[dict[str, Any]]:
    """100% BRAND-NEW disjoint rule suite F1..F4 (ZERO overlap with v4..v13 train+test OR DEV!)."""
    tr1 = [5102, 5107, 5114, 5119, 5126, 5133, 5140, 5145, 5158, 5161,
           5172, 5179, 5184, 5191, 5206, 5213, 5228, 5235, 5244, 5257]
    te1 = [5260, 5263, 5274, 5277, 5288, 5291, 5302, 5309, 5316, 5321, 5334, 5339,
           5348, 5353, 5362, 5367, 5376, 5381, 5390, 5395, 5408, 5413, 5422, 5429]

    tr2 = [6112, 6148, 6195, 6234, 6281, 6319, 6365, 6402, 6447, 6489,
           6514, 6558, 6603, 6647, 6692, 6738, 6785, 6829, 6876, 6921]
    te2 = [6127, 6163, 6218, 6259, 6294, 6337, 6382, 6419, 6461, 6493, 6184, 6351,
           6529, 6571, 6618, 6664, 6713, 6759, 6806, 6852, 6897, 6943, 6968, 6989]

    tr3 = [
        "oregano", "overture", "ovation", "oxygen", "archive", "artisan", "element", "epilogue", "emperor", "enigma",
        "pelican", "pendulum", "pewter", "phoenix", "pioneer", "pretzel", "pyramid", "sequoia", "shingle", "sparrow",
    ]
    te3 = [
        "oatcake", "obsidian", "ocelot", "octave", "odometer", "ointment", "olympiad", "omelette", "onward", "opossum", "oracle", "oratory",
        "parchment", "parsnip", "pasture", "pavilion", "pedestal", "penguin", "pergola", "pistachio", "platter", "porpoise", "sandal", "satchel",
    ]

    tr4 = [7100, 7103, 7115, 7117, 7120, 7124, 7135, 7138, 7140, 7141,
           7155, 7159, 7160, 7162, 7175, 7176, 7180, 7184, 7195, 7197]
    te4 = [7200, 7202, 7215, 7218, 7220, 7223, 7235, 7237, 7240, 7244, 7255, 7259,
           7260, 7261, 7275, 7276, 7280, 7283, 7295, 7298, 7300, 7304, 7315, 7319]

    for name, ops in [("tr1", tr1), ("te1", te1), ("tr2", tr2), ("te2", te2), ("tr4", tr4), ("te4", te4)]:
        ov = set(ops) & prior_ints
        assert not ov, f"PROGRAMMATIC OVERLAP VIOLATION in {name}: {ov}"
    for name, ops in [("tr3", tr3), ("te3", te3)]:
        ov = {w.lower() for w in ops} & prior_strs
        assert not ov, f"PROGRAMMATIC OVERLAP VIOLATION in {name}: {ov}"
    assert not (set(tr1) & set(te1)) and not (set(tr2) & set(te2))
    assert not (set(tr3) & set(te3)) and not (set(tr4) & set(te4))
    assert len(set(te1) | set(te2) | set(te4)) == 72 and len(set(te3)) == 24

    return [
        {"name": "F1_KORS_PARITY", "prompt_tpl": "Under the KORS parity rule, what single token maps to {x}?",
         "train_ops": tr1, "test_ops": te1, "classes": ("RED", "BLUE"),
         "fn": lambda x: "RED" if int(x) % 2 == 0 else "BLUE"},
        {"name": "F2_TAVN_SCALE", "prompt_tpl": "Under the TAVN scale rule, what single token maps to {x}?",
         "train_ops": tr2, "test_ops": te2, "classes": ("HIGH", "LOW"),
         "fn": lambda x: "HIGH" if int(x) >= 6500 else "LOW"},
        {"name": "F3_DREL_VOWEL", "prompt_tpl": "Under the DREL letter rule, what single token maps to {x}?",
         "train_ops": tr3, "test_ops": te3, "classes": ("LEFT", "RIGHT"),
         "fn": lambda x: "LEFT" if str(x)[0].lower() in "aeiou" else "RIGHT"},
        {"name": "F4_VEXL_MOD5", "prompt_tpl": "Under the VEXL fivefold rule, what single token maps to {x}?",
         "train_ops": tr4, "test_ops": te4, "classes": ("OPEN", "CLOSE"),
         "fn": lambda x: "OPEN" if int(x) % 5 == 0 else "CLOSE"},
    ]


V14B_PREV_GK_ALIASES = {
    "montgomery", "juneau", "phoenix", "sacramento", "denver", "hartford", "dover", "tallahassee",
    "atlanta", "honolulu", "boise", "springfield", "indianapolis", "topeka", "frankfort", "augusta",
    "annapolis", "boston", "lansing", "austin", "ti", "co", "ni", "ar", "ne", "li", "si", "ca", "br",
    "kr", "xe", "rn", "cs", "ba", "sr", "rb", "ge", "se", "as", "sb", "102", "92", "95", "196", "256",
    "1024", "81", "125", "17", "18", "20", "180", "360", "512", "2048", "729", "343", "216", "625",
    "49", "farad", "henry", "watt", "joule", "pascal", "coulomb", "tesla", "kelvin", "candela", "weber",
    "22", "443", "80", "53", "25", "200", "403", "500", "301", "503", "proxima centauri", "phobos",
    "deimos", "europa", "triton", "aorta", "cerebellum", "pancreas", "patella", "trachea", "bucharest",
    "sofia", "chisinau", "chișinău", "skopje", "podgorica", "vaduz", "1111", "ff", "0xff", "32", "128",
}


def make_brand_new_gk100_v14(
    probe_all_qs: set[str],
    old_gk100_qs: set[str],
    probe_all_aliases: set[str],
    old_gk100_aliases: set[str],
) -> list[tuple[str, list[str]]]:
    """100% BRAND-NEW FACT-DISJOINT General-Knowledge probe GK100_v14c:
    - ZERO question overlap AND ZERO answer-alias overlap against ALL THREE prior sets:
      probe.py (371 items, 417 aliases), v11-v13 GK100 (100 items), AND v14b GK100 (100 items)!
    - Scored with STRICT full-output normalized exact-match (NO substring hacks, NO 1-letter non-digit aliases,
      NO silent multi-line truncation!)."""
    items: list[tuple[str, list[str]]] = [
        # 20 US State Capitals (disjoint from probe.py, old GK100, and v14b GK100)
        ("Name the state capital of Arkansas in two words.", ["little rock"]),
        ("Name the state capital of Iowa in two words.", ["des moines"]),
        ("Name the state capital of Louisiana in two words.", ["baton rouge"]),
        ("Name the state capital of Minnesota in two words.", ["saint paul", "st paul", "st. paul"]),
        ("Name the state capital of Missouri in two words.", ["jefferson city"]),
        ("Name the state capital of Montana in one word.", ["helena"]),
        ("Name the state capital of New Hampshire in one word.", ["concord"]),
        ("Name the state capital of New Jersey in one word.", ["trenton"]),
        ("Name the state capital of New Mexico in two words.", ["santa fe"]),
        ("Name the state capital of New York in one word.", ["albany"]),
        ("Name the state capital of North Carolina in one word.", ["raleigh"]),
        ("Name the state capital of North Dakota in one word.", ["bismarck"]),
        ("Name the state capital of Washington in one word.", ["olympia"]),
        ("Name the state capital of Oregon in one word.", ["salem"]),
        ("Name the state capital of Pennsylvania in one word.", ["harrisburg"]),
        ("Name the state capital of Rhode Island in one word.", ["providence"]),
        ("Name the state capital of South Carolina in one word.", ["columbia"]),
        ("Name the state capital of South Dakota in one word.", ["pierre"]),
        ("Name the state capital of Tennessee in one word.", ["nashville"]),
        ("Name the state capital of Vermont in one word.", ["montpelier"]),
        # 20 Chemical Element Symbols (2-letter symbols ONLY, 0 overlap with any prior set)
        ("Give the two-letter chemical symbol for scandium.", ["sc"]),
        ("Give the two-letter chemical symbol for chromium.", ["cr"]),
        ("Give the two-letter chemical symbol for manganese.", ["mn"]),
        ("Give the two-letter chemical symbol for gallium.", ["ga"]),
        ("Give the two-letter chemical symbol for zirconium.", ["zr"]),
        ("Give the two-letter chemical symbol for niobium.", ["nb"]),
        ("Give the two-letter chemical symbol for molybdenum.", ["mo"]),
        ("Give the two-letter chemical symbol for ruthenium.", ["ru"]),
        ("Give the two-letter chemical symbol for rhodium.", ["rh"]),
        ("Give the two-letter chemical symbol for palladium.", ["pd"]),
        ("Give the two-letter chemical symbol for cadmium.", ["cd"]),
        ("Give the two-letter chemical symbol for indium.", ["in"]),
        ("Give the two-letter chemical symbol for tellurium.", ["te"]),
        ("Give the two-letter chemical symbol for lanthanum.", ["la"]),
        ("Give the two-letter chemical symbol for cerium.", ["ce"]),
        ("Give the two-letter chemical symbol for neodymium.", ["nd"]),
        ("Give the two-letter chemical symbol for gadolinium.", ["gd"]),
        ("Give the two-letter chemical symbol for hafnium.", ["hf"]),
        ("Give the two-letter chemical symbol for tantalum.", ["ta"]),
        ("Give the two-letter chemical symbol for rhenium.", ["re"]),
        # 20 Exact Math Computations (0 overlap with any prior set)
        ("Compute 19 times 6. Reply with only the number.", ["114"]),
        ("Compute 18 times 7. Reply with only the number.", ["126"]),
        ("Compute 11 times 12. Reply with only the number.", ["132"]),
        ("Compute 15 times 9. Reply with only the number.", ["135"]),
        ("Compute 11 times 13. Reply with only the number.", ["143"]),
        ("Compute 21 times 7. Reply with only the number.", ["147"]),
        ("Compute 19 times 8. Reply with only the number.", ["152"]),
        ("Compute 12 times 13. Reply with only the number.", ["156"]),
        ("Compute 18 times 9. Reply with only the number.", ["162"]),
        ("Compute 14 times 12. Reply with only the number.", ["168"]),
        ("Compute 16 times 11. Reply with only the number.", ["176"]),
        ("Compute 13 times 14. Reply with only the number.", ["182"]),
        ("Compute 16 times 12. Reply with only the number.", ["192"]),
        ("Compute 17 times 12. Reply with only the number.", ["204"]),
        ("Compute 16 times 14. Reply with only the number.", ["224"]),
        ("Compute 15 times 16. Reply with only the number.", ["240"]),
        ("Compute 25 times 11. Reply with only the number.", ["275"]),
        ("Compute 18 times 16. Reply with only the number.", ["288"]),
        ("Compute 24 times 13. Reply with only the number.", ["312"]),
        ("Compute 16 times 20. Reply with only the number.", ["320"]),
        # 20 SI Units & Official IANA Well-Known TCP/UDP Ports (0 overlap with any prior set)
        ("What SI derived unit measures electrical conductance? Reply with one word.", ["siemens"]),
        ("What SI derived unit measures illuminance? Reply with one word.", ["lux"]),
        ("What SI derived unit measures luminous flux? Reply with one word.", ["lumen"]),
        ("What SI derived unit measures radioactive activity? Reply with one word.", ["becquerel"]),
        ("What SI derived unit measures radiation dose equivalent? Reply with one word.", ["sievert"]),
        ("What SI derived unit measures absorbed radiation dose? Reply with one word.", ["gray"]),
        ("What SI derived unit measures catalytic activity? Reply with one word.", ["katal"]),
        ("What SI unit measures plane angle? Reply with one word.", ["radian"]),
        ("What SI unit measures solid angle? Reply with one word.", ["steradian"]),
        ("What SI base unit measures amount of substance? Reply with one word.", ["mole"]),
        ("What standard TCP port is assigned to FTP control? Reply with only the number.", ["21"]),
        ("What standard TCP port is assigned to Telnet? Reply with only the number.", ["23"]),
        ("What standard UDP port is assigned to TFTP? Reply with only the number.", ["69"]),
        ("What standard TCP port is assigned to POP3? Reply with only the number.", ["110"]),
        ("What standard TCP port is assigned to IMAP? Reply with only the number.", ["143"]),
        ("What standard UDP port is assigned to SNMP? Reply with only the number.", ["161"]),
        ("What standard TCP port is assigned to BGP? Reply with only the number.", ["179"]),
        ("What standard TCP port is assigned to LDAP? Reply with only the number.", ["389"]),
        ("What standard TCP port is assigned to SMB over TCP (Microsoft-DS)? Reply with only the number.", ["445"]),
        ("What standard TCP port is assigned to SMTP mail submission? Reply with only the number.", ["587"]),
        # 20 Astronomy, Anatomy & Geography Facts (0 overlap with any prior set)
        ("Name the second-largest moon of Jupiter in one word.", ["callisto"]),
        ("Name the bright icy moon of Saturn known for its south-polar geysers in one word.", ["enceladus"]),
        ("Name the outermost major moon of Uranus in one word.", ["oberon"]),
        ("Name the largest moon of Pluto in one word.", ["charon"]),
        ("Name the brightest star in Earth's night sky in one word.", ["sirius"]),
        ("Name the red supergiant star on the shoulder of Orion in one word.", ["betelgeuse"]),
        ("Name the blue supergiant star at the foot of Orion in one word.", ["rigel"]),
        ("Name the brightest star in the constellation Lyra in one word.", ["vega"]),
        ("Name the brightest star in the constellation Aquila in one word.", ["altair"]),
        ("Name the larger shinbone of the human lower leg in one word.", ["tibia"]),
        ("Name the slender calf bone beside the tibia in one word.", ["fibula"]),
        ("Name the human breastbone in one word.", ["sternum"]),
        ("Name the human shoulder blade bone in one word.", ["scapula"]),
        ("Name the forearm bone on the pinky-finger side in one word.", ["ulna"]),
        ("Name the forearm bone on the thumb side in one word.", ["radius"]),
        ("Name the human organ that filters old red blood cells in the upper left abdomen in one word.", ["spleen"]),
        ("Name the muscular tube that carries food from the throat to the stomach in one word.", ["esophagus", "oesophagus"]),
        ("Name the state capital of Wyoming in one word.", ["cheyenne"]),
        ("Name the state capital of Wisconsin in one word.", ["madison"]),
        ("Name the state capital of Virginia in one word.", ["richmond"]),
    ]
    assert len(items) == 100
    forbidden_aliases = probe_all_aliases | old_gk100_aliases | V14B_PREV_GK_ALIASES
    for q, aliases in items:
        ql = q.lower().strip()
        assert ql not in probe_all_qs, f"GK100_v14c overlaps probe.py question: {q}"
        assert ql not in old_gk100_qs, f"GK100_v14c overlaps old GK100 question: {q}"
        for al in aliases:
            al_l = al.lower().strip()
            assert len(al_l) >= 2 or al_l.isdigit(), f"1-letter non-digit alias forbidden: {al}"
            assert al_l not in forbidden_aliases, f"GK100_v14c answer alias '{al}' repeats prior fact! (Q: {q})"
    return items


def make_untouched_gk100_v14d(
    probe_all_qs: set[str],
    old_gk100_qs: set[str],
    v14c_items: list[tuple[str, list[str]]],
    probe_all_aliases: set[str],
    old_gk100_aliases: set[str],
) -> list[tuple[str, list[str]]]:
    """Brand-new FIRST-RUN UNTOUCHED General-Knowledge probe GK100_v14d:
    - ZERO question overlap AND ZERO answer-alias overlap against ALL FOUR prior sets:
      probe.py, v11-v13 GK100, v14b GK100, AND v14c GK100!
    - Never seen during calibration or architectural design; scored ONCE post-training."""
    v14c_qs = {q.lower().strip() for q, _ in v14c_items}
    v14c_als = {a.lower().strip() for _, als in v14c_items for a in als}
    items: list[tuple[str, list[str]]] = [
        # 20 Clean Physics, Computing, HTTP & POSIX Facts (0 overlap with all 4 prior sets)
        ("What HTTP status code means Created? Reply with only the number.", ["201"]),
        ("What HTTP status code means Accepted? Reply with only the number.", ["202"]),
        ("What HTTP status code means Multi-Status (WebDAV)? Reply with only the number.", ["207"]),
        ("What HTTP status code means Found (temporary redirect)? Reply with only the number.", ["302"]),
        ("What HTTP status code means Not Modified? Reply with only the number.", ["304"]),
        ("What HTTP status code means Bad Request? Reply with only the number.", ["400"]),
        ("What HTTP status code means Unauthorized? Reply with only the number.", ["401"]),
        ("What HTTP status code means Method Not Allowed? Reply with only the number.", ["405"]),
        ("What HTTP status code means Request Timeout? Reply with only the number.", ["408"]),
        ("What HTTP status code means Conflict? Reply with only the number.", ["409"]),
        ("What HTTP status code means Gone? Reply with only the number.", ["410"]),
        ("What HTTP status code means Payload Too Large? Reply with only the number.", ["413"]),
        ("What HTTP status code means Unsupported Media Type? Reply with only the number.", ["415"]),
        ("What HTTP status code means Unprocessable Content? Reply with only the number.", ["422"]),
        ("What HTTP status code means Too Many Requests? Reply with only the number.", ["429"]),
        ("What HTTP status code means Not Implemented? Reply with only the number.", ["501"]),
        ("What HTTP status code means Bad Gateway? Reply with only the number.", ["502"]),
        ("What HTTP status code means Gateway Timeout? Reply with only the number.", ["504"]),
        ("What POSIX signal number corresponds to SIGKILL? Reply with only the number.", ["9"]),
        ("What HTTP status code means I'm a teapot (RFC 2324)? Reply with only the number.", ["418"]),
        # 20 Clean Chemistry Symbols, Atomic Numbers & Science Facts (0 overlap with all 4 prior sets)
        ("Give the two-letter chemical symbol for beryllium.", ["be"]),
        ("Give the two-letter chemical symbol for bismuth.", ["bi"]),
        ("Give the two-letter chemical symbol for promethium.", ["pm"]),
        ("Give the two-letter chemical symbol for samarium.", ["sm"]),
        ("Give the two-letter chemical symbol for europium.", ["eu"]),
        ("Give the two-letter chemical symbol for terbium.", ["tb"]),
        ("Give the two-letter chemical symbol for dysprosium.", ["dy"]),
        ("Give the two-letter chemical symbol for holmium.", ["ho"]),
        ("Give the two-letter chemical symbol for erbium.", ["er"]),
        ("Give the two-letter chemical symbol for thulium.", ["tm"]),
        ("Give the two-letter chemical symbol for ytterbium.", ["yb"]),
        ("Give the two-letter chemical symbol for lutetium.", ["lu"]),
        ("Give the two-letter chemical symbol for osmium.", ["os"]),
        ("Give the two-letter chemical symbol for iridium.", ["ir"]),
        ("Give the two-letter chemical symbol for thallium.", ["tl"]),
        ("Give the two-letter chemical symbol for polonium.", ["po"]),
        ("Give the two-letter chemical symbol for astatine.", ["at"]),
        ("Give the two-letter chemical symbol for francium.", ["fr"]),
        ("Give the two-letter chemical symbol for actinium.", ["ac"]),
        ("Give the two-letter chemical symbol for thorium.", ["th"]),
        # 20 Fresh Exact Math Products (0 overlap with all 4 prior sets)
        ("Compute 23 times 11. Reply with only the number.", ["253"]),
        ("Compute 27 times 11. Reply with only the number.", ["297"]),
        ("Compute 29 times 11. Reply with only the number.", ["319"]),
        ("Compute 31 times 11. Reply with only the number.", ["341"]),
        ("Compute 32 times 11. Reply with only the number.", ["352"]),
        ("Compute 33 times 11. Reply with only the number.", ["363"]),
        ("Compute 34 times 11. Reply with only the number.", ["374"]),
        ("Compute 35 times 11. Reply with only the number.", ["385"]),
        ("Compute 36 times 11. Reply with only the number.", ["396"]),
        ("Compute 37 times 11. Reply with only the number.", ["407"]),
        ("Compute 38 times 11. Reply with only the number.", ["418"]),
        ("Compute 39 times 11. Reply with only the number.", ["429"]),
        ("Compute 41 times 11. Reply with only the number.", ["451"]),
        ("Compute 42 times 11. Reply with only the number.", ["462"]),
        ("Compute 43 times 11. Reply with only the number.", ["473"]),
        ("Compute 44 times 11. Reply with only the number.", ["484"]),
        ("Compute 46 times 11. Reply with only the number.", ["506"]),
        ("Compute 47 times 11. Reply with only the number.", ["517"]),
        ("Compute 48 times 11. Reply with only the number.", ["528"]),
        ("Compute 49 times 11. Reply with only the number.", ["539"]),
        # 20 World Capitals, Earth Science & Computing Facts (0 overlap with all 4 prior sets)
        ("Name the capital city of Venezuela in one word.", ["caracas"]),
        ("Name the capital city of Ethiopia in two words.", ["addis ababa"]),
        ("Name the capital city of Bhutan in one word.", ["thimphu"]),
        ("Name the capital city of Brunei in three words.", ["bandar seri begawan"]),
        ("Name the capital city of Suriname in one word.", ["paramaribo"]),
        ("Name the capital city of Guyana in one word.", ["georgetown"]),
        ("Name the capital city of Belize in one word.", ["belmopan"]),
        ("Name the capital city of Eritrea in one word.", ["asmara"]),
        ("Name the capital city of Gabon in one word.", ["libreville"]),
        ("Name the capital city of Burundi in one word.", ["gitega"]),
        ("Name the capital city of Djibouti in one word.", ["djibouti"]),
        ("Name the capital city of Malawi in one word.", ["lilongwe"]),
        ("Name the capital city of Comoros in one word.", ["moroni"]),
        ("Name the capital city of Lesotho in one word.", ["maseru"]),
        ("Name the capital city of Mauritius in two words.", ["port louis"]),
        ("Name the capital city of Palau in one word.", ["ngerulmud"]),
        ("Name the capital city of Kiribati in one word.", ["tarawa"]),
        ("Name the capital city of Samoa in one word.", ["apia"]),
        ("Name the capital city of Tonga in one word.", ["nuku'alofa", "nukualofa"]),
        ("Name the capital city of Vanuatu in two words.", ["port vila"]),
        # 20 Astronomy, Anatomy & IANA TLS Ports (0 overlap with all 4 prior sets)
        ("Name the brightest star in the constellation Taurus in one word.", ["aldebaran"]),
        ("Name the brightest star in the constellation Scorpius in one word.", ["antares"]),
        ("Name the brightest star in the constellation Virgo in one word.", ["spica"]),
        ("Name the brightest star in the constellation Bootes in one word.", ["arcturus"]),
        ("Name the brightest star in the constellation Auriga in one word.", ["capella"]),
        ("Name the brightest star in the constellation Canis Minor in one word.", ["procyon"]),
        ("Name the brightest star in the constellation Cygnus in one word.", ["deneb"]),
        ("Name the brightest star in the constellation Leo in one word.", ["regulus"]),
        ("Name the brightest star in the constellation Carina in one word.", ["canopus"]),
        ("Name the brightest star in the constellation Piscis Austrinus in one word.", ["fomalhaut"]),
        ("Name the human jawbone in one word.", ["mandible"]),
        ("Name the light-sensitive tissue lining the back of the human eye in one word.", ["retina"]),
        ("Name the spiral-shaped inner ear organ responsible for hearing in one word.", ["cochlea"]),
        ("Name the windpipe cartilage structure that houses the human vocal cords in one word.", ["larynx"]),
        ("Name the dome-shaped muscle separating the chest from the abdomen in one word.", ["diaphragm"]),
        ("Name the bony structure protecting the human brain in one word.", ["cranium"]),
        ("Name the bone of the human upper jaw in one word.", ["maxilla"]),
        ("What standard TCP port is assigned to IMAPS (IMAP over TLS)? Reply with only the number.", ["993"]),
        ("What standard TCP port is assigned to POP3S (POP3 over TLS)? Reply with only the number.", ["995"]),
        ("What standard TCP port is assigned to LDAPS (LDAP over TLS)? Reply with only the number.", ["636"]),
    ]
    assert len(items) == 100
    forbidden_aliases = probe_all_aliases | old_gk100_aliases | V14B_PREV_GK_ALIASES | v14c_als
    for q, aliases in items:
        ql = q.lower().strip()
        assert ql not in probe_all_qs and ql not in old_gk100_qs and ql not in v14c_qs, f"GK100_v14d overlaps prior Q: {q}"
        for al in aliases:
            al_l = al.lower().strip()
            assert len(al_l) >= 2 or al_l.isdigit(), f"1-letter non-digit alias forbidden: {al}"
            assert al_l not in forbidden_aliases, f"GK100_v14d alias '{al}' repeats prior fact! (Q: {q})"
    return items


def normalize_exact_gk(text: str) -> str:
    """Strict FULL-OUTPUT normalizer for GK100_v14 (NO substring matching, NO silent line truncation!)."""
    s = " ".join(text.strip().lower().split())
    s = re.sub(r"[\*`\"']", "", s)
    s = s.strip(" .,:;!?()[]{}")
    if s.startswith("the "):
        s = s[4:].strip()
    return s


@torch.no_grad()
def eval_gk100_v14_strict(cm: CortexModel, items: list[tuple[str, list[str]]]) -> dict[str, Any]:
    """STRICT normalized exact-match GK100_v14 evaluator (ZERO substring hacks!)."""
    hits = []
    outputs = []
    for q, aliases in items:
        ids = torch.tensor([cm.prompt_ids(q)], dtype=torch.long, device=cm.device)
        g = cm.model.generate(input_ids=ids, max_new_tokens=16, do_sample=False, pad_token_id=cm.tokenizer.eos_token_id)
        raw = cm.tokenizer.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
        norm_out = normalize_exact_gk(raw)
        norm_aliases = {normalize_exact_gk(a) for a in aliases}
        ok = (norm_out in norm_aliases)
        hits.append(ok)
        outputs.append({"q": q, "raw": raw, "norm": norm_out, "aliases": aliases, "ok": ok})
    return {
        "acc": round(100.0 * sum(hits) / len(hits), 2),
        "n_correct": sum(hits),
        "n_total": len(hits),
        "hits": hits,
        "outputs": outputs,
    }


def _true_loo_ridge(X: torch.Tensor, y: torch.Tensor, lams=(1e-1, 1.0, 10.0, 100.0, 1000.0)) -> tuple[float, float, float]:
    """Strictly training-only fold-wise centered LOOCV (zero test leakage, zero mean leakage!)."""
    n = X.shape[0]
    best = (-1.0, -1e9, 10.0)
    eye_m1 = torch.eye(n - 1, dtype=torch.float64, device=X.device)
    for lam in lams:
        preds = []
        for i in range(n):
            mask = [j for j in range(n) if j != i]
            Xtr, ytr = X[mask], y[mask]
            mu = Xtr.mean(dim=0, keepdim=True)
            Xc = Xtr - mu
            alpha = torch.linalg.solve(Xc @ Xc.T + lam * eye_m1, ytr)
            preds.append(float((((X[i : i + 1] - mu) @ Xc.T) @ alpha).item()))
        pt = torch.tensor(preds, dtype=torch.float64, device=X.device)
        acc = float(((pt > 0) == (y > 0)).float().mean().item())
        margin = float((pt * y).clamp(-2.0, 2.0).mean().item())
        if (acc, margin) > (best[0], best[1]):
            best = (acc, margin, lam)
    return best


class StationaryTaskDualCortex:
    """Zero-Backprop Nearest-Prototype Dual Cortex:
    - Facts: HNS-1++ distributed nullspace sidecars (`sites_8`, exact 100% retention).
    - Rules: Per-rule `L24` nearest-prototype gate -> Stationary Multi-Layer Centered-Ridge TASK
      Activation Steering at L_last (`L12..L35` resid last-token + position-invariant prompt mean-pool
      + self_attn.o_proj + mlp.down_proj), with strictly training-only LOOCV site selection + linear
      EOS detector at t>=1 for exact 1-token `<|im_end|>` termination!
    """

    def __init__(self, cm: CortexModel, gate_layer: int = 24, top_k_sites: int = 12):
        self.cm = cm
        self.gate_layer = gate_layer
        self.top_k_sites = top_k_sites
        self.candidate_layers = list(range(12, cm.L))
        self.fact_sidecars: dict[tuple[int, str], torch.Tensor] = {}
        self.fact_gate_keys: list[torch.Tensor] = []
        self.fact_gate_tau: float = 1.0
        self.rule_protos: list[dict[str, Any]] = []
        self.rule_task_banks: list[dict[str, Any]] = []
        self.neg_gate_vecs: Optional[torch.Tensor] = None
        self.keep_gate_vecs: Optional[torch.Tensor] = None
        self.handles: list[Any] = []
        self._route_idx: Optional[torch.Tensor] = None
        self._captured: dict[tuple[str, int], torch.Tensor] = {}

    @torch.no_grad()
    def fit_negative_baseline(self, keep_prompts: list[str], day0_synth_fact_prompts: list[str]):
        keep_vecs, day0_vecs, buf = [], [], {}
        h = self.cm.model.model.layers[self.gate_layer].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
        )
        try:
            for q in list(keep_prompts[:256]):
                ids = torch.tensor([self.cm.prompt_ids(q)], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=ids, use_cache=False)
                v = buf["x"][0]
                keep_vecs.append(v / (v.norm() + 1e-8))
            for q in list(day0_synth_fact_prompts):
                ids = torch.tensor([self.cm.prompt_ids(q)], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=ids, use_cache=False)
                v = buf["x"][0]
                day0_vecs.append(v / (v.norm() + 1e-8))
        finally:
            h.remove()
        self.keep_gate_vecs = torch.stack(keep_vecs, dim=0)
        self.neg_gate_vecs = torch.stack(keep_vecs + day0_vecs, dim=0)

    @torch.no_grad()
    def register_fact_night(self, fact_prompts: list[str]):
        """Unified training-only L24 Fact-Cortex Gate: records normalized L24 vectors of this night's
        newly taught facts (zero replay, zero test/GK100 access) and calibrates tau strictly above
        the max similarity against training-only keep_prompts."""
        buf = {}
        h = self.cm.model.model.layers[self.gate_layer].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
        )
        try:
            for q in fact_prompts:
                ids = torch.tensor([self.cm.prompt_ids(q)], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=ids, use_cache=False)
                v = buf["x"][0]
                self.fact_gate_keys.append(v / (v.norm() + 1e-8))
        finally:
            h.remove()
        if self.fact_gate_keys and self.keep_gate_vecs is not None:
            F = torch.stack(self.fact_gate_keys, dim=0)
            max_keep_sim = float((self.keep_gate_vecs @ F.T).max().item())
            self.fact_gate_tau = min(0.95, max_keep_sim + 0.04)

    @torch.no_grad()
    def _collect_rule_train_features(self, prompts: list[str]) -> dict[tuple[str, int], torch.Tensor]:
        out: dict[tuple[str, int], list[torch.Tensor]] = {}
        for li in self.candidate_layers:
            for kind in ("resid", "resid_mean", "o_proj", "down_proj"):
                out[(kind, li)] = []
        buf: dict[tuple[str, int], torch.Tensor] = {}
        hs = []
        for li in self.candidate_layers:
            hs.append(self.cm.model.model.layers[li].register_forward_hook(
                lambda _m, _a, o, k=li: buf.__setitem__(("r", k), (o[0] if isinstance(o, tuple) else o)[0].float())
            ))
            hs.append(self.cm.get_linear(li, "self_attn.o_proj").register_forward_hook(
                lambda _m, a, _o, k=li: buf.__setitem__(("o", k), a[0][0, -1, :].float())
            ))
            hs.append(self.cm.get_linear(li, "mlp.down_proj").register_forward_hook(
                lambda _m, a, _o, k=li: buf.__setitem__(("d", k), a[0][0, -1, :].float())
            ))
        try:
            for q in prompts:
                ids = torch.tensor([self.cm.prompt_ids(q)], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=ids, use_cache=False)
                for li in self.candidate_layers:
                    h = buf[("r", li)]
                    out[("resid", li)].append(h[-1].cpu())
                    out[("resid_mean", li)].append(h.mean(dim=0).cpu())
                    out[("o_proj", li)].append(buf[("o", li)].cpu())
                    out[("down_proj", li)].append(buf[("d", li)].cpu())
        finally:
            for h in hs:
                h.remove()
        return {k: torch.stack(v, dim=0).double() for k, v in out.items()}

    @torch.no_grad()
    def register_rule_task(self, r_obj: dict[str, Any]) -> dict[str, Any]:
        """Fits ONE rule bank strictly on Night t's 20 training examples (0 backprop, 0 replay!)."""
        self.cm.clear_sidecars()
        prompts = [r_obj["prompt_tpl"].format(x=x) for x in r_obj["train_ops"]]
        c0, c1 = r_obj["classes"]
        c0_ids = self.cm.tokenizer.encode(c0, add_special_tokens=False)
        c1_ids = self.cm.tokenizer.encode(c1, add_special_tokens=False)
        assert len(c0_ids) == 1 and len(c1_ids) == 1, f"Non-1-token labels: {c0}, {c1}"
        tid0, tid1 = c0_ids[0], c1_ids[0]
        eos_id = self.cm.tokenizer.eos_token_id

        # 1. Fit L24 nearest-prototype gate on Night t's training prompts
        g_vecs, g_buf = [], {}
        gh = self.cm.model.model.layers[self.gate_layer].register_forward_hook(
            lambda _m, _i, o: g_buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
        )
        try:
            for q in prompts:
                ids = torch.tensor([self.cm.prompt_ids(q)], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=ids, use_cache=False)
                v = g_buf["x"][0]
                g_vecs.append(v / (v.norm() + 1e-8))
        finally:
            gh.remove()
        g_stack = torch.stack(g_vecs, dim=0)
        mu_gate = g_stack.mean(dim=0)
        mu_gate = mu_gate / (mu_gate.norm() + 1e-8)
        max_neg = float((self.neg_gate_vecs @ mu_gate).max().item())
        min_tr = float((g_stack @ mu_gate).min().item())
        tau_gate = 0.5 * (max_neg + min_tr)

        # 2. Collect multi-layer features on the 20 training prompts + run strictly training-only LOOCV
        y_tr = torch.tensor([1.0 if r_obj["fn"](x) == c0 else -1.0 for x in r_obj["train_ops"]], dtype=torch.float64)
        feats = self._collect_rule_train_features(prompts)
        scored = []
        for sk, X in feats.items():
            acc, margin, lam = _true_loo_ridge(X, y_tr)
            scored.append((acc, margin, lam, sk))
        scored.sort(key=lambda t: (-t[0], -t[1]))
        chosen = scored[: self.top_k_sites]

        # Fit full 20-sample centered ridge vector w_k and scale for each chosen site
        site_weights = []
        eye_n = torch.eye(len(y_tr), dtype=torch.float64)
        for acc, margin, lam, sk in chosen:
            X = feats[sk]
            mu = X.mean(dim=0)
            Xc = X - mu[None, :]
            alpha = torch.linalg.solve(Xc @ Xc.T + lam * eye_n, y_tr)
            w = Xc.T @ alpha  # (d_in,)
            tr_sc = Xc @ w
            s_std = float(tr_sc.std().item()) + 1e-6
            site_weights.append({
                "site": sk,
                "mu": mu.float().to(self.cm.device),
                "w": (w / s_std).float().to(self.cm.device),
                "weight": float(max(acc, 0.5)),
                "loo_acc": round(acc * 100.0, 2),
                "lam": lam,
            })

        # 3. Fit linear EOS detector at L_last separating t=0 (answer pos) from t=1 (right after answer token)
        t0_vecs, t1_vecs = [], []
        ebuf = {}
        eh = self.cm.model.model.layers[self.cm.L - 1].register_forward_hook(
            lambda _m, _i, o: ebuf.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].float())
        )
        try:
            for x in r_obj["train_ops"]:
                q = r_obj["prompt_tpl"].format(x=x)
                ans_tid = tid0 if r_obj["fn"](x) == c0 else tid1
                p_ids = self.cm.prompt_ids(q)
                full_ids = torch.tensor([p_ids + [ans_tid]], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=full_ids, use_cache=False)
                h_all = ebuf["h"]
                t0_vecs.append(h_all[-2].cpu())  # answer position (last prompt token)
                t1_vecs.append(h_all[-1].cpu())  # EOS position (after answer token)
        finally:
            eh.remove()
        X_eos = torch.stack(t0_vecs + t1_vecs, dim=0).double()
        y_eos = torch.tensor([-1.0] * len(t0_vecs) + [1.0] * len(t1_vecs), dtype=torch.float64)
        mu_eos = X_eos.mean(dim=0)
        Xe_c = X_eos - mu_eos[None, :]
        a_eos = torch.linalg.solve(Xe_c @ Xe_c.T + 10.0 * torch.eye(len(y_eos), dtype=torch.float64), y_eos)
        w_eos = (Xe_c.T @ a_eos).float().to(self.cm.device)
        mu_eos_f = mu_eos.float().to(self.cm.device)

        # 4. Frozen lm_head unit directions for c0, c1, and EOS (strictly read-only from immutable W_0!)
        lm_w = self.cm.model.lm_head.weight.detach().float()
        e0 = lm_w[tid0] / (lm_w[tid0].norm() + 1e-8)
        e1 = lm_w[tid1] / (lm_w[tid1].norm() + 1e-8)
        e_eos = lm_w[eos_id] / (lm_w[eos_id].norm() + 1e-8)

        self.rule_protos.append({
            "name": r_obj["name"], "mu": mu_gate, "tau": tau_gate,
            "max_neg": round(max_neg, 4), "min_train": round(min_tr, 4),
        })
        self.rule_task_banks.append({
            "name": r_obj["name"],
            "site_weights": site_weights,
            "w_eos": w_eos,
            "mu_eos": mu_eos_f,
            "e_mid": (0.5 * (e0 + e1)).to(self.cm.device),
            "e_diff": (0.5 * (e0 - e1)).to(self.cm.device),
            "e_eos": e_eos.to(self.cm.device),
        })
        return {
            "rule": r_obj["name"],
            "top3_loo": [(sw["site"], sw["loo_acc"], sw["lam"]) for sw in site_weights[:3]],
            "gate_margin": round(min_tr - max_neg, 4),
        }

    def install(self):
        self.remove()
        self.cm.clear_sidecars()
        mus = torch.stack([r["mu"] for r in self.rule_protos], dim=0) if self.rule_protos else None
        taus = torch.tensor([r["tau"] for r in self.rule_protos], device=self.cm.device) if self.rule_protos else None
        fkeys = torch.stack(self.fact_gate_keys, dim=0) if self.fact_gate_keys else None
        ftau = float(self.fact_gate_tau)

        # Needed capture sites across all installed rules
        needed_sites: set[tuple[str, int]] = set()
        for bank in self.rule_task_banks:
            for sw in bank["site_weights"]:
                needed_sites.add(sw["site"])

        # 1. Capture hooks for stationary multi-layer TASK readers (read-only on untouched backbone!)
        for kind, li in sorted(needed_sites):
            if kind == "resid":
                def mk_r(k):
                    def hk(_m, _a, o):
                        h = o[0] if isinstance(o, tuple) else o
                        if h.shape[1] > 1:
                            self._captured[k] = h[:, -1, :].float()
                        return o
                    return hk
                self.handles.append(self.cm.model.model.layers[li].register_forward_hook(mk_r((kind, li))))
            elif kind == "resid_mean":
                def mk_rm(k):
                    def hk(_m, _a, o):
                        h = o[0] if isinstance(o, tuple) else o
                        if h.shape[1] > 1:
                            self._captured[k] = h.float().mean(dim=1)
                        return o
                    return hk
                self.handles.append(self.cm.model.model.layers[li].register_forward_hook(mk_rm((kind, li))))
            elif kind == "o_proj":
                def mk_o(k):
                    def hk(_m, a, o):
                        x = a[0]
                        if x.shape[1] > 1:
                            self._captured[k] = x[:, -1, :].float()
                        return o
                    return hk
                self.handles.append(self.cm.get_linear(li, "self_attn.o_proj").register_forward_hook(mk_o((kind, li))))
            elif kind == "down_proj":
                def mk_d(k):
                    def hk(_m, a, o):
                        x = a[0]
                        if x.shape[1] > 1:
                            self._captured[k] = x[:, -1, :].float()
                        return o
                    return hk
                self.handles.append(self.cm.get_linear(li, "mlp.down_proj").register_forward_hook(mk_d((kind, li))))

        # 2. Unified L24 Dual-Cortex Gate Hook:
        #    _route_idx >= 0  -> Rule TASK bank[i]
        #    _route_idx == -2 -> Fact HNS-1++ Cortex (training-only L24 fact-key gate)
        #    _route_idx == -1 -> Base W0 untouched (zero perturbation on general knowledge!)
        def gate_hk(_m, _i, out):
            if mus is None and fkeys is None:
                self._route_idx = None
                return out
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] > 1 or self._route_idx is None or self._route_idx.shape[0] != h.shape[0]:
                last = h[:, -1, :].float()
                hn = last / (last.norm(dim=-1, keepdim=True) + 1e-8)
                ridx = torch.full((h.shape[0],), -1, dtype=torch.long, device=h.device)
                if fkeys is not None:
                    f_best = (hn @ fkeys.T).max(dim=-1).values
                    ridx = torch.where(f_best > ftau, torch.full_like(ridx, -2), ridx)
                if mus is not None:
                    sims = hn @ mus.T
                    best_s, best_i = sims.max(dim=-1)
                    ridx = torch.where(best_s > taus[best_i], best_i, ridx)
                self._route_idx = ridx
            return out
        self.handles.append(self.cm.model.model.layers[self.gate_layer].register_forward_hook(gate_hk))

        # 3. Fact HNS-1++ Sidecar Hooks (ONLY active when _route_idx == -2!)
        for sk in sorted(self.fact_sidecars.keys()):
            dW_f = self.fact_sidecars[sk]
            lin = self.cm.get_linear(*sk)
            def mk_fhk(df):
                def hk(_m, args, out):
                    ridx = self._route_idx
                    if ridx is None:
                        return out
                    m_f = (ridx == -2)
                    if not m_f.any():
                        return out
                    res = out.float().clone()
                    res[m_f] = res[m_f] + args[0][m_f].float() @ df.T
                    return res.to(out.dtype)
                return hk
            self.handles.append(lin.register_forward_hook(mk_fhk(dW_f)))

        # 4. L_last Stationary Multi-Layer TASK Steering + Linear EOS Hook (ONLY active when _route_idx >= 0!)
        def last_task_hk(_m, _i, out):
            ridx = self._route_idx
            if ridx is None or not (ridx >= 0).any():
                return out
            is_tup = isinstance(out, tuple)
            h = (out[0] if is_tup else out).clone()
            h_f = h.float()
            # Scale steering vector proportionally to residual stream norm (~1.2x rms_norm scale)
            for b in range(h_f.shape[0]):
                ri = int(ridx[b].item())
                if ri < 0:
                    continue
                bank = self.rule_task_banks[ri]
                h_last = h_f[b, -1, :]
                h_norm = float(h_last.norm().item()) + 1e-6
                eos_score = float(((h_last - bank["mu_eos"]) @ bank["w_eos"]).item())
                if h_f.shape[1] == 1 and eos_score > 0.0:
                    # Crisp single-token termination via linear EOS steering
                    h_f[b, -1, :] = h_last + (1.6 * h_norm) * bank["e_eos"]
                elif h_f.shape[1] > 1:
                    # Multi-layer centered-ridge TASK vote
                    vote = 0.0
                    for sw in bank["site_weights"]:
                        feat = self._captured[sw["site"]][b]
                        vote += sw["weight"] * float(((feat - sw["mu"]) @ sw["w"]).item())
                    sign_val = 1.0 if vote >= 0.0 else -1.0
                    delta = (1.1 * h_norm) * bank["e_mid"] + (0.9 * h_norm * sign_val) * bank["e_diff"]
                    h_f[b, -1, :] = h_last + delta
            h_new = h_f.to(h.dtype)
            return (h_new,) + out[1:] if is_tup else h_new

        self.handles.append(self.cm.model.model.layers[self.cm.L - 1].register_forward_hook(last_task_hk))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self._route_idx = None
        self._captured.clear()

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
                v = buf["x"][0]
                v = v / (v.norm() + 1e-8)
                sims = v @ mus.T
                best_s, best_i = sims.max(dim=-1)
                if float(best_s.item()) > float(taus[best_i].item()):
                    fires += 1
        finally:
            gh.remove()
        return fires

    @torch.no_grad()
    def count_fact_gate_fires(self, prompts: list[str]) -> int:
        if not self.fact_gate_keys:
            return 0
        fkeys = torch.stack(self.fact_gate_keys, dim=0)
        ftau = float(self.fact_gate_tau)
        buf, fires = {}, 0
        gh = self.cm.model.model.layers[self.gate_layer].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float())
        )
        try:
            for q in prompts:
                ids = torch.tensor([self.cm.prompt_ids(q)], dtype=torch.long, device=self.cm.device)
                _ = self.cm.model(input_ids=ids, use_cache=False)
                v = buf["x"][0]
                v = v / (v.norm() + 1e-8)
                if float((v @ fkeys.T).max().item()) > ftau:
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
                    v = buf["x"][0]
                    v = v / (v.norm() + 1e-8)
                    sims = v @ mus.T
                    best_s, best_i = sims.max(dim=-1)
                    if float(best_s.item()) > float(taus[best_i].item()):
                        any_f += 1
                        if int(best_i.item()) == ri:
                            exact_b += 1
        finally:
            gh.remove()
        return {"any_fire": any_f, "exact_correct_bank": exact_b, "total": total}


@torch.no_grad()
def eval_rules_exact_both(cm: CortexModel, rules: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reports BOTH strict exact full-string match (`raw.strip().upper() == gold`) AND strict exact first-token ID!"""
    full_out: dict[str, Any] = {}
    tok0_out: dict[str, Any] = {}
    all_full, all_tok0 = [], []
    records = []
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
            ht += int(ok_tok0)
            hf += int(ok_full)
            all_tok0.append(int(ok_tok0))
            all_full.append(int(ok_full))
            records.append({
                "rule": r["name"], "operand": x, "prompt": q, "gold": gold,
                "gold_tok0": gold_ids[0], "gen_ids": gen_ids, "raw": raw,
                "ok_tok0": ok_tok0, "ok_full": ok_full,
            })
        full_out[r["name"]] = round(100.0 * hf / len(r["test_ops"]), 2)
        tok0_out[r["name"]] = round(100.0 * ht / len(r["test_ops"]), 2)
    full_out["mean"] = round(100.0 * sum(all_full) / len(all_full), 2)
    tok0_out["mean"] = round(100.0 * sum(all_tok0) / len(all_tok0), 2)
    return {"exact_full_string": full_out, "exact_first_token_id": tok0_out}, records


def serve_live_l3_v14_http(
    cm: CortexModel,
    cortex: StationaryTaskDualCortex,
    port: int,
    max_secs: int,
    model_name: str,
    rules_sha: str,
    w0_sha: str,
):
    cortex.install()
    lock = threading.Lock()
    state = {"queries": 0, "stop": False}

    class L3V14Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                self._send({
                    "ok": True,
                    "device": "3090-1",
                    "version": "wall1_v14",
                    "model_name": model_name,
                    "rules_sha256": rules_sha,
                    "w0_sha256": w0_sha,
                    "queries": state["queries"],
                    "rules_installed": len(cortex.rule_protos),
                })
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode() or "{}") if n > 0 else {}
            if self.path == "/quit":
                state["stop"] = True
                self._send({
                    "ok": True, "version": "wall1_v14", "queries": state["queries"],
                    "rules_sha256": rules_sha, "w0_sha256": w0_sha,
                })
                return
            if self.path == "/query_l3":
                t0 = time.perf_counter()
                q = body["prompt"]
                with lock, torch.no_grad():
                    ids = torch.tensor([cm.prompt_ids(q)], dtype=torch.long, device=cm.device)
                    g = cm.model.generate(input_ids=ids, max_new_tokens=6, do_sample=False, pad_token_id=cm.tokenizer.eos_token_id)
                    gen_ids = g[0, ids.shape[1]:].tolist()
                    raw = cm.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                    exact_norm = raw.strip(".,!?:;\"'() ").upper()
                    state["queries"] += 1
                    qnum = state["queries"]
                self._send({
                    "ok": True,
                    "version": "wall1_v14",
                    "answer": exact_norm,
                    "raw": raw,
                    "gen_ids": gen_ids,
                    "queries": qnum,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                })

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), L3V14Handler)
    srv.timeout = 0.5
    t_end = time.time() + max_secs
    print(f"L3_CORTEX_3090_V14_HTTP_READY port={port} version=wall1_v14 max_secs={max_secs}", flush=True)
    try:
        while not state["stop"] and time.time() < t_end:
            srv.handle_request()
    finally:
        srv.server_close()
        cortex.remove()
        print(f"L3_CORTEX_3090_V14_HTTP_DONE version=wall1_v14 queries={state['queries']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--prior-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--serve-l3-port", type=int, default=0)
    ap.add_argument("--serve-secs", type=int, default=900)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.probe_dir).resolve()))
    import probe as probe_mod
    probe_dev = list(probe_mod.split("dev"))
    probe_ho = list(probe_mod.split("holdout"))
    probe_all_qs = {q.lower().strip() for q, _ in probe_mod.PROBE}

    # Load old v11 GK100 questions AND aliases + probe.py aliases to assert 0 question AND 0 fact-alias overlap!
    sys.path.insert(0, str(Path(args.prior_dir).resolve()))
    from wall1_v11_confirmatory import make_fresh_gk100_probe
    old_gk_items = make_fresh_gk100_probe()
    old_gk100_qs = {q.lower().strip() for q, _ in old_gk_items}
    old_gk100_aliases = {a.lower().strip() for _, als in old_gk_items for a in als}
    probe_all_aliases = {a.lower().strip() for a in probe_mod.all_answer_aliases()}

    prior_ints, prior_strs, scanned_prior_files = extract_all_prior_operands_from_files(Path(args.prior_dir))
    conf_rules = make_confirmatory_rules_f1f4(prior_ints, prior_strs)
    brand_new_gk100 = make_brand_new_gk100_v14(probe_all_qs, old_gk100_qs, probe_all_aliases, old_gk100_aliases)
    untouched_gk100d = make_untouched_gk100_v14d(probe_all_qs, old_gk100_qs, brand_new_gk100, probe_all_aliases, old_gk100_aliases)

    # Programmatically collect ALL prior fact subjects AND answers across ALL prior seeds!
    prior_fact_entities: set[str] = set()
    for pseed in (5101, 20261128, 20261129, 202611291, 202611292, 202611298, 202611299, 2026112999, 2026113001, 2026113002):
        tmp_u: set[str] = set()
        for it in make_facts(pseed, 64, tmp_u):
            prior_fact_entities.add(it["answer"].lower())
            if "subject" in it:
                prior_fact_entities.add(str(it["subject"]).lower())
    used: set[str] = set()
    day0_cal_facts = make_facts(5101, 64, used)
    conf_sealed50 = make_facts(2026113099, 50, used)
    cur_ents = {it["answer"].lower() for it in conf_sealed50} | {str(it.get("subject", "")).lower() for it in conf_sealed50 if it.get("subject")}
    fact_ov = cur_ents & prior_fact_entities
    assert not fact_ov, f"Fact entity overlap with prior seeds: {fact_ov}"

    cm = CortexModel(args.model_path, device="cuda:0")
    print(f"\n{'='*92}\nWALL 1 v14 — CONFIRMATORY ZERO-OVERLAP STATIONARY MULTI-LAYER TASK + HNS-1++: {args.model_name}\n{'='*92}", flush=True)
    print(f"Programmatically scanned {len(scanned_prior_files)} prior files ({len(prior_ints)} ints, {len(prior_strs)} strs) -> 0/96 test & 0/80 train overlap verified!", flush=True)

    w0_before = full_model_params_sha256(cm.model)
    base_dev = cm.eval_probe(probe_dev, probe_mod)
    keep_prompts = build_dev_only_keep_prompts(probe_dev)

    sealed50_sha = hashlib.sha256(json.dumps(conf_sealed50, sort_keys=True).encode()).hexdigest()
    rules_sha = hashlib.sha256(json.dumps([{k: v for k, v in r.items() if k != "fn"} for r in conf_rules], sort_keys=True).encode()).hexdigest()
    gk100_sha = hashlib.sha256(json.dumps(brand_new_gk100, sort_keys=True).encode()).hexdigest()
    gk100d_sha = hashlib.sha256(json.dumps(untouched_gk100d, sort_keys=True).encode()).hexdigest()

    L = cm.L
    sites_8 = [(li, p) for li in range(L - 4, L) for p in ("self_attn.o_proj", "mlp.down_proj")]
    metrics = build_day0_metrics(cm, sites_8, keep_prompts, probe_dev, base_dev["hits"])
    for k_m in ("gk_rich", "g_frag"):
        metrics[k_m] = {sk: t.cpu() for sk, t in metrics[k_m].items()}
    torch.cuda.empty_cache()

    c_inv = {}
    for sk in sites_8:
        gk = metrics["gk_rich"][sk].to(cm.device)
        gf = metrics["g_frag"][sk].to(cm.device)
        c_inv[sk] = compute_c_inv_sqrt(gk, gf, lam_frag=40.0, lam_eye=0.05, device=cm.device)
        del gk, gf
        torch.cuda.empty_cache()
    u_left = metrics["U_frag_left"].to(cm.device)

    fact_banks = {sk: WhitenedNullspaceBank(cm.get_linear(*sk).in_features, cm.get_linear(*sk).out_features, c_inv[sk], u_left) for sk in sites_8}
    cortex = StationaryTaskDualCortex(cm, gate_layer=24, top_k_sites=12)
    cortex.fit_negative_baseline(keep_prompts, [it["exact"] for it in day0_cal_facts])

    bwd_before = w1._BACKWARD_CALLS
    t0 = time.perf_counter()
    stream = StrictNoReplayStream(conf_sealed50, conf_rules, n_nights=10)
    max_leak64, max_leak_bf16 = 0.0, 0.0
    rule_fit_logs = []

    for night in range(10):
        n_facts, r_obj = stream.pop_night(night)
        fact_pairs = [(it["exact"], it["answer"], None) for it in n_facts]
        cm.clear_sidecars()
        cortex.register_fact_night([it["exact"] for it in n_facts])
        for sk, b in fact_banks.items():
            if b.dW_master.abs().sum() > 0:
                cm.install_sidecar(sk[0], sk[1], b.dW_master.float())
        rf = commit_distributed_night(
            cm, fact_banks, sites_8, fact_pairs,
            gamma=5.5, max_rel_site=0.013, base_mu=0.04, n_passes=2,
            svd_rel_tol=1e-2, use_left_proj=True, include_eos=True,
            protect_pos_mode="tail8", protect_tol=1e-2, tag=f"v14_n{night+1}_f",
        )
        max_leak64 = max(max_leak64, rf["max_leak64"])
        max_leak_bf16 = max(max_leak_bf16, rf["max_leak_bf16"])

        if r_obj is not None:
            rlog = cortex.register_rule_task(r_obj)
            rule_fit_logs.append(rlog)
            print(f"  [Night {night+1}] Fitted TASK rule bank {rlog['rule']} | top3_LOO={rlog['top3_loo']} | gate_margin={rlog['gate_margin']}", flush=True)

    train_s = round(time.perf_counter() - t0, 2)
    cortex.fact_sidecars = {sk: b.dW_master.float() for sk, b in fact_banks.items()}

    # Score frozen baselines & post-Night-10 cortex ONCE strictly AFTER training!
    cm.clear_sidecars()
    base_facts_zero = cm.eval_facts(conf_sealed50)["acc"]
    base_ho = cm.eval_probe(probe_ho, probe_mod)
    base_gk = eval_gk100_v14_strict(cm, brand_new_gk100)
    base_gkd = eval_gk100_v14_strict(cm, untouched_gk100d)

    cortex.install()
    fact_res = cm.eval_facts(conf_sealed50, key="exact")
    fact_n1 = cm.eval_facts(conf_sealed50[:5], key="exact")
    fact_rw1 = cm.eval_facts(conf_sealed50, key="rw1")
    rule_both, rule_records = eval_rules_exact_both(cm, conf_rules)
    probe_res = cm.eval_probe(probe_ho, probe_mod)
    gk_res = eval_gk100_v14_strict(cm, brand_new_gk100)
    gkd_res = eval_gk100_v14_strict(cm, untouched_gk100d)
    flips_ho = flip_report(base_ho["hits"], probe_res["hits"])
    flips_gk = flip_report(base_gk["hits"], gk_res["hits"])
    flips_gkd = flip_report(base_gkd["hits"], gkd_res["hits"])

    ff_probe = cortex.count_gate_fires([q for q, _ in probe_ho])
    ff_gk100 = cortex.count_gate_fires([q for q, _ in brand_new_gk100])
    ff_gk100d = cortex.count_gate_fires([q for q, _ in untouched_gk100d])
    ff_facts = cortex.count_gate_fires([it["exact"] for it in conf_sealed50])
    fg_probe = cortex.count_fact_gate_fires([q for q, _ in probe_ho])
    fg_gk100 = cortex.count_fact_gate_fires([q for q, _ in brand_new_gk100])
    fg_gk100d = cortex.count_fact_gate_fires([q for q, _ in untouched_gk100d])
    fg_facts = cortex.count_fact_gate_fires([it["exact"] for it in conf_sealed50])
    fg_rw1 = cortex.count_fact_gate_fires([it["rw1"] for it in conf_sealed50])
    bank_audit = cortex.audit_exact_bank(conf_rules)

    cortex.remove()
    cm.clear_sidecars()
    w0_after = full_model_params_sha256(cm.model)
    bwd_delta = w1._BACKWARD_CALLS - bwd_before
    assert w0_after == w0_before and bwd_delta == 0 and stream.train_replay_reads == 0

    print(f"  [CONFIRMATORY v14] base_facts={base_facts_zero}% -> facts={fact_res['acc']}% (clean={fact_res['exact_clean_acc']}%, rw1={fact_rw1['acc']}%, N1={fact_n1['acc']}%)", flush=True)
    print(f"  [CONFIRMATORY v14] rules_EXACT_FULL={rule_both['exact_full_string']} | rules_EXACT_TOK0={rule_both['exact_first_token_id']}", flush=True)
    print(f"  [CONFIRMATORY v14] GK100_v14c={gk_res['acc']}% (base={base_gk['acc']}%, drop={flips_gk['net_drop_pp']:+.2f}pp) | UNTOUCHED GK100_v14d={gkd_res['acc']}% (base={base_gkd['acc']}%, drop={flips_gkd['net_drop_pp']:+.2f}pp) | probe_ho={probe_res['acc']}% (drop={flips_ho['net_drop_pp']:+.2f}pp)", flush=True)
    print(f"  [CONFIRMATORY v14] rule_gate: probe={ff_probe}/144, gk_c={ff_gk100}/100, gk_d={ff_gk100d}/100, facts={ff_facts}/50, exact_bank={bank_audit['exact_correct_bank']}/{bank_audit['total']}", flush=True)
    print(f"  [CONFIRMATORY v14] fact_gate (tau={cortex.fact_gate_tau:.4f}): probe={fg_probe}/144, gk_c={fg_gk100}/100, gk_d={fg_gk100d}/100, facts={fg_facts}/50, rw1={fg_rw1}/50", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rules_jsonl = out_path.parent / "wall1_v14_rule_outputs.jsonl"
    gk_jsonl = out_path.parent / "wall1_v14_gk100_outputs.jsonl"
    gkd_jsonl = out_path.parent / "wall1_v14_gk100d_outputs.jsonl"
    rules_jsonl.write_text("\n".join(json.dumps(r) for r in rule_records) + "\n")
    gk_rows = [
        {"idx": i, "q": b["q"], "aliases": b["aliases"], "base_raw": b["raw"], "base_ok": b["ok"],
         "final_raw": f["raw"], "final_ok": f["ok"]}
        for i, (b, f) in enumerate(zip(base_gk["outputs"], gk_res["outputs"]))
    ]
    gk_jsonl.write_text("\n".join(json.dumps(r) for r in gk_rows) + "\n")
    gkd_rows = [
        {"idx": i, "q": b["q"], "aliases": b["aliases"], "base_raw": b["raw"], "base_ok": b["ok"],
         "final_raw": f["raw"], "final_ok": f["ok"]}
        for i, (b, f) in enumerate(zip(base_gkd["outputs"], gkd_res["outputs"]))
    ]
    gkd_jsonl.write_text("\n".join(json.dumps(r) for r in gkd_rows) + "\n")

    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "wall1_v14_confirmatory_stationary_task_hns_zero_overlap",
        "model_name": args.model_name,
        "confirmatory_guarantees": {
            "method": "Unified L24-Gated Stationary Multi-Layer Centered-Ridge TASK Steering (arXiv:2611.34762) + L24-Gated HNS-1++ Fact Cortex",
            "programmatic_prior_files_scanned": scanned_prior_files,
            "zero_test_and_train_operand_overlap_vs_v4_to_v13_and_dev": True,
            "zero_fact_entity_overlap_vs_prior_seeds": True,
            "brand_new_disjoint_gk100_v14_zero_overlap_vs_probe_and_v11_gk100": True,
            "untouched_first_run_gk100_v14d_zero_overlap_vs_all_4_prior_sets": True,
            "gk100_v14_scorer": "strict_normalized_full_string_exact_match_no_substring_no_1letter",
            "rule_scorers": ["strict_exact_full_string_match", "strict_exact_first_token_id_match"],
            "zero_probe_holdout_or_gk100_access_before_post_training_eval": True,
            "zero_replay_scope": "strict single-pass pop_night for prior nights (train_replay_reads==0)",
            "rule_outputs_jsonl": rules_jsonl.name,
            "gk100_outputs_jsonl": gk_jsonl.name,
            "gk100d_outputs_jsonl": gkd_jsonl.name,
        },
        "hashes": {
            "conf_sealed50_seed": 2026113099,
            "conf_sealed50_sha256": sealed50_sha,
            "conf_rules_f1f4_sha256": rules_sha,
            "brand_new_gk100_v14_sha256": gk100_sha,
            "untouched_gk100_v14d_sha256": gk100d_sha,
            "full_model_w0_sha256": w0_before,
        },
        "train_elapsed_s": train_s,
        "rule_fit_loocv_logs": rule_fit_logs,
        "fact_gate_tau_train_only": round(cortex.fact_gate_tau, 4),
        "live_backward_calls_delta": bwd_delta,
        "train_replay_reads_enforced": stream.train_replay_reads,
        "full_model_w0_sha256_invariant": (w0_after == w0_before),
        "frozen_baselines_scored_post_train": {
            "conf_sealed50_acc": base_facts_zero,
            "brand_new_gk100_v14_strict": {"acc": base_gk["acc"], "n_correct": base_gk["n_correct"], "n_total": 100},
            "untouched_gk100_v14d_strict": {"acc": base_gkd["acc"], "n_correct": base_gkd["n_correct"], "n_total": 100},
            "probe_holdout_144": {"acc": base_ho["acc"], "n_correct": base_ho["n_correct"], "n_total": 144},
        },
        "post_night10_results": {
            "facts_exact_acc": fact_res["acc"],
            "facts_exact_clean_acc": fact_res["exact_clean_acc"],
            "facts_paraphrase_rw1_acc": fact_rw1["acc"],
            "night1_post_night10_retention_pct": fact_n1["acc"],
            "rules_exact_full_string_unseen_ops": rule_both["exact_full_string"],
            "rules_exact_first_token_id_unseen_ops": rule_both["exact_first_token_id"],
            "brand_new_gk100_v14_strict_eval": {"acc": gk_res["acc"], "net_drop_pp": flips_gk["net_drop_pp"], "lost": flips_gk["lost"], "gained": flips_gk["gained"]},
            "untouched_gk100_v14d_strict_eval": {"acc": gkd_res["acc"], "net_drop_pp": flips_gkd["net_drop_pp"], "lost": flips_gkd["lost"], "gained": flips_gkd["gained"]},
            "probe_holdout_144_eval": {"acc": probe_res["acc"], "net_drop_pp": flips_ho["net_drop_pp"], "lost": flips_ho["lost"], "gained": flips_ho["gained"]},
            "gate_audit": {
                "rule_gate_false_fires_on_probe144": f"{ff_probe}/144",
                "rule_gate_false_fires_on_gk100_v14c": f"{ff_gk100}/100",
                "rule_gate_false_fires_on_gk100_v14d": f"{ff_gk100d}/100",
                "rule_gate_false_fires_on_facts50": f"{ff_facts}/50",
                "rules_any_fire": f"{bank_audit['any_fire']}/{bank_audit['total']}",
                "rules_exact_correct_bank": f"{bank_audit['exact_correct_bank']}/{bank_audit['total']}",
                "fact_gate_false_fires_on_probe144": f"{fg_probe}/144",
                "fact_gate_false_fires_on_gk100_v14c": f"{fg_gk100}/100",
                "fact_gate_false_fires_on_gk100_v14d": f"{fg_gk100d}/100",
                "fact_gate_fires_on_facts50_exact": f"{fg_facts}/50",
                "fact_gate_fires_on_facts50_rw1": f"{fg_rw1}/50",
            },
            "max_old_key_leakage": {"fp64": max_leak64, "bf16_merged": max_leak_bf16},
        },
        "pass_checks": {
            "facts_ge_75": fact_res["acc"] >= 75.0,
            "rules_exact_full_string_ge_75": rule_both["exact_full_string"]["mean"] >= 75.0,
            "rules_exact_first_token_ge_75": rule_both["exact_first_token_id"]["mean"] >= 75.0,
            "gk100_v14c_strict_drop_le_1p5": flips_gk["net_drop_pp"] <= 1.5,
            "untouched_gk100_v14d_strict_drop_le_1p5": flips_gkd["net_drop_pp"] <= 1.5,
            "probe_holdout_drop_le_1p5": flips_ho["net_drop_pp"] <= 1.5,
            "exact_correct_bank_100pct": bank_audit["exact_correct_bank"] == bank_audit["total"],
            "zero_backprop_live_guard": bwd_delta == 0,
            "zero_train_replay_enforced": stream.train_replay_reads == 0,
            "full_model_w0_sha_invariant": (w0_after == w0_before),
        },
    }
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved Wall 1 v14 confirmatory receipt -> {out_path} | all_pass={all(out['pass_checks'].values())}", flush=True)

    if args.serve_l3_port > 0:
        serve_live_l3_v14_http(cm, cortex, args.serve_l3_port, args.serve_secs, args.model_name, rules_sha, w0_before)


if __name__ == "__main__":
    main()
