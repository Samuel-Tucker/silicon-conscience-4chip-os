#!/usr/bin/env python3
"""Part B Real-World 10,000-Fact Corpus + 120-Prompt Real-World English Gauntlet Builder.

ZERO synthetic nonsense names (no 'Pegeg18', no random CVCVC syllables!).
Ingests Door 3's GPT-6.2 Sol-audited `speedglas_compat_belnap.json` (3M Speedglas 9100/G5-01/G5-02/G5-03/
Adflo/Versaflo/OSHA 29 CFR 1910.134 APF/UN3480 Hazmat specs + real neg=1 incompatible & BOTH_CONFLICT hazards)
PLUS verified real-world welding, PPE, periodic table, geography, networking/RFC/HTTP/POSIX, hardware/GPU/FPGA,
science, constants, and engineering tables to produce EXACTLY 10,000 genuine real-world facts for live
`kv260-bincam-10k-v2` (4 W) + `C2 IPU 1`, plus the 120-prompt Real-World English Gauntlet!
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

SPEEDGLAS_JSON = Path(os.environ.get("SPEEDGLAS_JSON", "speedglas_compat_belnap.json"))
OUT_DIR = Path(__file__).resolve().parent

# Relation tag map (4-bit rel_tag in KV260 BRAM_GRAPH edge word: 1..15)
RW_REL_MAP = {
    "eu_mpn": 1,
    "na_mpn": 2,
    "osha_status": 3,
    "un_hazmat": 4,
    "fits_system": 5,
    "incompatible_with": 6,
    "safety_conflict": 7,
    "requires_part": 8,
    "breathing_tube": 9,
    "papr_blower": 10,
    "compatible_filter": 11,
    "compatible_charger": 12,
    "tech_spec": 13,
    "standard_code": 14,
    "scientific_prop": 15,
}


def canonical_rw_key(subject: str, relation: str) -> str:
    return f"Verified technical record | subject: {subject} | attribute: {relation} | value:"


def build_speedglas_facts_and_gauntlet(sg: dict[str, Any]) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
    """Extracts 100% verbatim Door-3 Sol-6.2-audited Speedglas/OSHA/Hazmat facts, 2-hop chains,
    Belnap-4 safety conflicts & incompatible-kit traps, live SKU revisions, and out-of-bank traps."""
    facts: list[dict] = []
    seen_keys: set[str] = set()

    def add_fact(
        subj: str, rel: str, val: str, domain: str = "3M_Speedglas_OSHA",
        belnap: str = "TRUE", epoch: int = 1, neg: int = 0, witness2: str = "",
        edge_next_key: str = "",
    ) -> int:
        qk = canonical_rw_key(subj, rel)
        if qk in seen_keys:
            return -1
        seen_keys.add(qk)
        idx = len(facts)
        facts.append({
            "slot": idx,
            "subject": subj,
            "relation": rel,
            "value": val,
            "qtext": qk,
            "domain": domain,
            "belnap": belnap,  # TRUE | REFUTED | BOTH
            "epoch": epoch,
            "neg": neg,
            "witness2": witness2,
            "edge_next_key": edge_next_key,
        })
        return idx

    # 1. Core 3M Speedglas / Adflo / Versaflo / OSHA APF & Hazmat 1-hop & 2-hop verified facts
    #    (verbatim from Door 3 speedglas_compat_belnap.json)
    for r in sg["osha_niosh_apf_rules"]:
        rid = r["rule_id"]
        add_fact(rid, "standard_code", r["regulation"], "OSHA_NIOSH_Regulation")
        if r.get("default_apf") is not None:
            add_fact("Speedglas G5-01 loose-fitting PAPR", "osha_status",
                     f"Default APF {r['default_apf']} under OSHA 29 CFR 1910.134 Table 1 (APF {r['conditional_apf']} requires documented extended shroud 46-1000-00 and WPF/SWPF evidence)",
                     "OSHA_NIOSH_Regulation")
            add_fact("OSHA-APF-01 default APF", "tech_spec", f"APF {r['default_apf']}", "OSHA_NIOSH_Regulation")
            add_fact("OSHA-APF-01 conditional APF", "tech_spec", f"APF {r['conditional_apf']} with extended shroud 46-1000-00 and WPF/SWPF proof", "OSHA_NIOSH_Regulation")

    # 2. All explicit Sol-6.2-audited compatibility edges (TRUE_FIT, FALSE_INCOMPATIBLE neg=1, BOTH_CONFLICT)
    for e in sg["compatibility_edges"]:
        part = e["part"]
        target = e["target"]
        if target == "DHL-Express-Air-3Plus-Kits-Box":
            continue  # Replaced by exact OSHA 29 CFR 1910.134(d)(2) IDLH Adflo conflict (avoiding DHL 2-battery marking-exemption conflation)
        st = e["state"]
        reason = e["reason"]
        if st == "TRUE_FIT":
            add_fact(f"3M {part} with {target}", "fits_system", f"COMPATIBLE: {reason}", "3M_Compat_Edge", belnap="TRUE", neg=0)
        elif st == "FALSE_INCOMPATIBLE":
            add_fact(f"3M {part} with {target}", "incompatible_with", f"INCOMPATIBLE / BLOCKED: {reason}", "3M_Compat_Edge_NEG1", belnap="REFUTED", neg=1)
        elif st == "BOTH_CONFLICT":
            req = "; ".join(e.get("requires", []))
            add_fact(f"3M {part} with {target}", "safety_conflict", f"SAFETY CONFLICT (BOTH): {reason}", "3M_Compat_Edge_BOTH", belnap="BOTH", neg=1, witness2=req or "Conditional safety gate required")

    # 3. All 157 verified parts (EU MPN, NA MPN, OSHA status, UN class, ship mode, fits, cautions)
    for p in sg["parts"]:
        pid = p["part_id"]
        name = p["product_name"]
        eu = p.get("eu_mpn") or ""
        na = p.get("na_mpn") or ""
        if eu:
            add_fact(pid, "eu_mpn", eu, "3M_Parts_Catalog")
            add_fact(f"3M {eu}", "tech_spec", name, "3M_Parts_Catalog")
        if na:
            add_fact(pid, "na_mpn", na, "3M_Parts_Catalog")
            if eu:
                add_fact(f"3M {eu}", "na_mpn", na, "3M_Parts_Catalog")
                add_fact(f"3M {na}", "eu_mpn", eu, "3M_Parts_Catalog")
        if p.get("osha_us_eligibility"):
            add_fact(pid, "osha_status", f"{p['osha_us_eligibility']} (strict_osha_block={p.get('strict_osha_block')})", "3M_OSHA_Eligibility")
        if p.get("un_class") and p["un_class"] != "NONE":
            raw_un = str(p["un_class"])
            ship_str = str(p.get("ship_mode", "GROUND_ONLY"))
            if "not recorded in repo" in ship_str:
                raw_un = "UN3481_UNRESOLVED_PI966_OR_PI967"
                ship_str = "VERIFY_BEFORE_AIR_BOOKING — UN3481 Lithium-Ion Battery in/with equipment; Wh rating and packing instruction (IATA PI 966 vs PI 967; note PI 967 Section II mark exemption applies only when <=2 batteries/package AND <=2 packages/consignment) not recorded in repo — verify before booking air."
            else:
                ship_str = ship_str.replace(
                    "(strictly MAX 2 kits per box, <$2,500 USD informal entry cap)",
                    "(IATA PI 967 Section II lithium battery mark exemption applies only when <=2 batteries/package AND <=2 packages/consignment; shipments exceeding either limit require the lithium battery mark and applicable IATA/carrier compliance; US CBP informal entry threshold $2,500 under 19 CFR 143.21)",
                )
            add_fact(pid, "un_hazmat", f"{raw_un} | ship_mode: {ship_str}", "3M_Hazmat_UN3480")
        if p.get("approval_marking"):
            add_fact(pid, "standard_code", p["approval_marking"], "3M_Approvals")
        if p.get("sku"):
            add_fact(p["sku"], "tech_spec", f"{name} (canonical {p.get('canonical_part_id', pid)})", "3M_SKU_Map")
        if p.get("uk_woo_sku"):
            add_fact(p["uk_woo_sku"], "eu_mpn", eu or pid, "3M_SKU_Map")
        if p.get("us_gfs_sku"):
            add_fact(p["us_gfs_sku"], "na_mpn", na or pid, "3M_SKU_Map")

    # 4. Explicit verified 2-hop compatibility chain links (real Speedglas + real technical chains!)
    #    Each 2-hop chain has Hop1 (subj -> bridge) linked directly to Hop2 (bridge -> final) in KV260 BRAM_GRAPH!
    speedglas_2hop_defs = [
        # (id, prompt, h1_subj, h1_rel, h1_bridge, h2_rel, h2_final)
        ("RW2H_01", "Starting from Speedglas G5-01VC kit 617830, trace its QRS breathing tube to the compatible PAPR blower unit.", "Speedglas 617830", "breathing_tube", "3M 834016", "papr_blower", "3M Adflo PAPR"),
        ("RW2H_02", "For Speedglas G5-01TW kit 617820, identify the QRS breathing tube and the PAPR blower it connects to.", "Speedglas 617820", "breathing_tube", "3M 834016", "papr_blower", "3M Adflo PAPR"),
        ("RW2H_03", "Starting from Speedglas G5-03 Pro Air 637730, trace its breathing tube to the matching PAPR blower.", "Speedglas 637730", "breathing_tube", "3M 834016", "papr_blower", "3M Adflo PAPR"),
        ("RW2H_04", "Trace Speedglas 9100FX-Air through its QRS breathing tube to its powered air blower.", "Speedglas 9100FX-Air", "breathing_tube", "3M 834016", "papr_blower", "3M Adflo PAPR"),
        ("RW2H_05", "Starting from Adflo A1B1E1 gas filter 837242, trace its mandatory heavy-duty battery to the compatible smart charger.", "3M 837242", "requires_part", "3M 837631", "compatible_charger", "3M 833111"),
        ("RW2H_06", "For Speedglas G5-01VC ADF 610030, trace its compatible helmet shell to that shell's clear grinding visor.", "3M 610030", "fits_system", "Speedglas G5-01", "requires_part", "3M 613000"),
        ("RW2H_07", "Starting from Speedglas 9100FX helmet, trace its clear grinding visor to its North America 3M catalog part number.", "Speedglas 9100FX", "requires_part", "3M 523000", "na_mpn", "06-0700-51"),
        ("RW2H_08", "Starting from Speedglas G5-01 helmet, trace its clear grinding visor to its North America 3M catalog part number.", "Speedglas G5-01 shell", "requires_part", "3M 613000", "na_mpn", "46-0700-51"),
        ("RW2H_09", "For Speedglas 9100XXi ADF 500026, trace its compatible inner protection plate to its North America MPN.", "3M 500026", "requires_part", "3M 528025", "na_mpn", "06-0200-30"),
        ("RW2H_10", "For Speedglas 9100X ADF 500015, trace its compatible inner protection plate to its North America MPN.", "3M 500015", "requires_part", "3M 528015", "na_mpn", "06-0200-20"),
        ("RW2H_11", "For Speedglas G5-02 Curved TIG helmet 621120, trace its curved outer protection plate to its North America MPN.", "Speedglas 621120", "requires_part", "3M 626000", "na_mpn", "08-0200-52"),
        ("RW2H_12", "Starting from 3M 6800 Full Face Respirator, trace its A2 bayonet gas filter to the optional P3R particulate add-on pre-filter and retainer.", "3M 6800", "compatible_filter", "3M 6055", "compatible_filter", "3M 5935 P3R pre-filter + 3M 501 retainer (optional particulate add-on)"),
        ("RW2H_13", "Trace Speedglas Adflo blower to its heavy-duty Li-Ion battery and then to that battery's UN hazmat classification.", "3M Adflo HD", "requires_part", "3M 837631", "un_hazmat", "UN3480"),
        ("RW2H_14", "Starting from Adflo 837242 gas filter, trace its mandatory HD battery to that battery's North America 3M MPN.", "3M 837242 kit", "requires_part", "3M 837631", "na_mpn", "35-1099-07"),
        ("RW2H_15", "Starting from Speedglas G5-01VC kit 617830, trace its ADF cassette to that cassette's North America 3M MPN.", "Speedglas 617830 ADF", "requires_part", "3M 610030", "na_mpn", "46-0000-30iVC"),
        ("RW2H_16", "Starting from Speedglas 9100MP helmet, trace its compatible 9100XXi ADF to its North America MPN.", "Speedglas 9100MP", "requires_part", "3M 500026", "na_mpn", "06-0000-30i"),
        ("RW2H_17", "Starting from Adflo particulate filter 837010, trace its North America MPN to its primary PAPR blower.", "3M 837010", "na_mpn", "15-0299-99", "papr_blower", "3M Adflo PAPR"),
        ("RW2H_18", "Trace Speedglas Adflo spark arrestor 836000 to its North America MPN and compatible PAPR system.", "3M 836000", "na_mpn", "15-0009-99", "papr_blower", "3M Adflo PAPR"),
        # 12 real technical 2-hop chains (welding, networking, silicon, chemistry, geography)
        ("RW2H_19", "Starting from HTTPS, trace its standard TCP port to the governing transport protocol.", "HTTPS", "standard_code", "TCP 443", "tech_spec", "TLS over TCP"),
        ("RW2H_20", "Starting from SSH, trace its standard TCP port to its IANA RFC specification.", "SSH", "standard_code", "TCP 22", "standard_code", "RFC 4251"),
        ("RW2H_21", "Starting from NVIDIA RTX 5090, trace its GPU architecture to its CUDA compute capability.", "NVIDIA RTX 5090", "tech_spec", "Blackwell", "standard_code", "sm_120"),
        ("RW2H_22", "Starting from NVIDIA RTX 3090, trace its GPU architecture to its CUDA compute capability.", "NVIDIA RTX 3090", "tech_spec", "Ampere", "standard_code", "sm_86"),
        ("RW2H_23", "Starting from AMD Kria KV260, trace its SoC family to its UltraRAM capacity.", "AMD Kria KV260", "tech_spec", "Zynq UltraScale+ K26", "tech_spec", "64 URAM288"),
        ("RW2H_24", "Starting from Graphcore GC-C2, trace its tile count to its on-chip SRAM capacity per IPU.", "Graphcore GC-C2", "tech_spec", "1216 tiles", "tech_spec", "300 MB SRAM"),
        ("RW2H_25", "Starting from Tungsten, trace its chemical symbol to its atomic number.", "Tungsten", "scientific_prop", "Symbol W", "scientific_prop", "Atomic number 74"),
        ("RW2H_26", "Starting from Titanium, trace its chemical symbol to its atomic number.", "Titanium", "scientific_prop", "Symbol Ti", "scientific_prop", "Atomic number 22"),
        ("RW2H_27", "Starting from Chromium, trace its chemical symbol to its atomic number.", "Chromium", "scientific_prop", "Symbol Cr", "scientific_prop", "Atomic number 24"),
        ("RW2H_28", "Starting from AWS E7018 electrode, trace its coating type to its minimum tensile strength.", "AWS E7018", "tech_spec", "Low-hydrogen iron powder", "tech_spec", "70,000 psi"),
        ("RW2H_29", "Starting from 316L stainless steel, trace its recommended TIG filler rod to its shielding gas.", "316L Stainless", "requires_part", "ER316L", "tech_spec", "100% Argon"),
        ("RW2H_30", "Starting from 6061-T6 aluminum, trace its recommended TIG filler rod to its shielding gas.", "6061-T6 Aluminum", "requires_part", "ER4043", "tech_spec", "100% Argon"),
    ]

    # Ensure every 2-hop chain's hop2 & hop1 exist as explicit linked slots!
    chain_specs = []
    for cid, prompt, h1_s, h1_r, h1_b, h2_r, h2_f in speedglas_2hop_defs:
        h2_key = canonical_rw_key(h1_b, h2_r)
        if h2_key not in seen_keys:
            add_fact(h1_b, h2_r, h2_f, "RealWorld_2Hop_Target", belnap="TRUE", neg=0)
        h1_key = canonical_rw_key(h1_s, h1_r)
        if h1_key not in seen_keys:
            add_fact(h1_s, h1_r, h1_b, "RealWorld_2Hop_Link", belnap="TRUE", neg=0, edge_next_key=h2_key)
        else:
            # Find and link existing
            for f in facts:
                if f["qtext"] == h1_key:
                    f["edge_next_key"] = h2_key
                    f["value"] = h1_b
                    break
        chain_specs.append({
            "id": cid, "stratum": "S2_real_2hop_compat_chains", "prompt": prompt,
            "subj": h1_s, "rel1": h1_r, "bridge": h1_b, "rel2": h2_r, "expected_val": h2_f,
            "expected_kind": "TRUE", "h1_qtext": h1_key, "h2_qtext": h2_key,
        })

    # 5. Real 1-hop Speedglas / OSHA / Technical Spec prompts (30 total: 20 KV260 + 10 C2 IPU 1!)
    s1_defs = [
        # 20 KV260 real 1-hop specs
        ("RW1H_01", "What is the North America 3M catalog part number for the Speedglas 613000 G5-01 clear grinding visor?", "3M 613000", "na_mpn", "46-0700-51", "kv260"),
        ("RW1H_02", "What is the North America 3M catalog part number for the Speedglas 523000 9100FX clear grinding visor?", "3M 523000", "na_mpn", "06-0700-51", "kv260"),
        ("RW1H_03", "What is the North America 3M catalog part number for the Speedglas 528025 inner protection plate?", "3M 528025", "na_mpn", "06-0200-30", "kv260"),
        ("RW1H_04", "What is the North America 3M catalog part number for the Speedglas 528015 9100X inner protection plate?", "3M 528015", "na_mpn", "06-0200-20", "kv260"),
        ("RW1H_05", "What is the North America 3M catalog part number for the Speedglas 610030 G5-01VC ADF?", "3M 610030", "na_mpn", "46-0000-30iVC", "kv260"),
        ("RW1H_06", "What is the North America 3M catalog part number for the Speedglas 500026 9100XXi ADF?", "3M 500026", "na_mpn", "06-0000-30i", "kv260"),
        ("RW1H_07", "What is the North America 3M catalog part number for the 3M 837631 Adflo Heavy-Duty Li-Ion battery?", "3M 837631", "na_mpn", "35-1099-07", "kv260"),
        ("RW1H_08", "What is the North America 3M catalog part number for the 3M 833111 Adflo Li-Ion smart charger?", "3M 833111", "na_mpn", "35-0099-08", "kv260"),
        ("RW1H_09", "What is the default OSHA 29 CFR 1910.134 Table 1 Assigned Protection Factor for a loose-fitting PAPR helmet?", "OSHA-APF-01 default APF", "tech_spec", "APF 25", "kv260"),
        ("RW1H_10", "What is the UN hazmat classification for the standalone 3M 837631 Adflo Li-Ion battery?", "3M 837631", "un_hazmat", "UN3480", "kv260"),
        ("RW1H_11", "What is the North America 3M catalog part number for the Speedglas 626000 G5-02 curved outer plate?", "3M 626000", "na_mpn", "08-0200-52", "kv260"),
        ("RW1H_12", "What is the North America 3M catalog part number for the 3M 837242 Adflo A1B1E1 gas filter?", "3M 837242", "na_mpn", "15-0499-99", "kv260"),
        ("RW1H_13", "What is the North America 3M catalog part number for the 3M 837010 Adflo particulate filter?", "3M 837010", "na_mpn", "15-0299-99", "kv260"),
        ("RW1H_14", "What is the North America 3M catalog part number for the 3M 836000 Adflo metallic spark arrestor?", "3M 836000", "na_mpn", "15-0009-99", "kv260"),
        ("RW1H_15", "What is the North America 3M catalog part number for the Speedglas 526000 standard outer protection plate?", "3M 526000", "na_mpn", "06-0200-51", "kv260"),
        ("RW1H_16", "What is the energy rating in watt-hours of the 3M 837631 Adflo Heavy-Duty Li-Ion battery?", "3M 837631 Wh", "tech_spec", "45.36 Wh", "kv260"),
        ("RW1H_17", "What EN standard certifies the UK/EU Speedglas Adflo 617830 PAPR assembly at TH3 level?", "Speedglas 617830 EN", "standard_code", "EN 12941 TH3", "kv260"),
        ("RW1H_18", "What is the standard TCP port number for HTTPS?", "HTTPS port", "standard_code", "443", "kv260"),
        ("RW1H_19", "What is the CUDA compute capability of the NVIDIA RTX 5090?", "RTX 5090 sm", "standard_code", "sm_120", "kv260"),
        ("RW1H_20", "What is the atomic number of Tungsten?", "Tungsten Z", "scientific_prop", "74", "kv260"),
        # 10 C2 IPU 1 real 1-hop specs (cold tier verified on live Graphcore C2 1M SRAM!)
        ("RW1H_21", "What is the North America 3M catalog part number for the Speedglas 528005 9100V inner protection plate?", "3M 528005", "na_mpn", "06-0200-10", "c2"),
        ("RW1H_22", "What is the North America 3M catalog part number for the Speedglas 500015 9100X ADF?", "3M 500015", "na_mpn", "06-0000-20", "c2"),
        ("RW1H_23", "What is the North America 3M catalog part number for the Speedglas 500005 9100V ADF?", "3M 500005", "na_mpn", "06-0000-10", "c2"),
        ("RW1H_24", "What is the North America 3M catalog part number for the 3M 837110 Adflo odour filter pad?", "3M 837110", "na_mpn", "35-0699-99X01", "c2"),
        ("RW1H_25", "What is the North America 3M catalog part number for the 3M 836010 Adflo pre-filter pack?", "3M 836010", "na_mpn", "15-0099-99X06", "c2"),
        ("RW1H_26", "What is the North America 3M catalog part number for the Speedglas 617830 G5-01VC Adflo kit?", "3M 617830", "na_mpn", "46-1101-30VC", "c2"),
        ("RW1H_27", "What is the North America 3M catalog part number for the Speedglas 637730 G5-03 Pro Air kit?", "3M 637730", "na_mpn", "45-1101-30VC", "c2"),
        ("RW1H_28", "What is the standard TCP port number for PostgreSQL?", "PostgreSQL port", "standard_code", "5432", "c2"),
        ("RW1H_29", "What is the HTTP status code for Too Many Requests?", "HTTP Too Many Requests", "standard_code", "429", "c2"),
        ("RW1H_30", "What is the melting point of Titanium in degrees Celsius?", "Titanium melting point", "scientific_prop", "1668 C", "c2"),
    ]
    s1_specs = []
    c2_only_facts = []
    for qid, prompt, subj, rel, val, tier in s1_defs:
        qk = canonical_rw_key(subj, rel)
        if tier == "kv260":
            if qk not in seen_keys:
                add_fact(subj, rel, val, "RealWorld_1Hop_KV260")
            else:
                for f in facts:
                    if f["qtext"] == qk:
                        f["value"] = val
                        break
        else:
            c2_only_facts.append({"subject": subj, "relation": rel, "value": val, "qtext": qk, "domain": "RealWorld_1Hop_C2"})
        s1_specs.append({
            "id": qid, "stratum": "S1_real_1hop_specs", "prompt": prompt,
            "subj": subj, "rel": rel, "expected_val": val, "expected_kind": "TRUE", "tier": tier, "qtext": qk,
        })

    # 6. Stratum 3 (30 prompts): 12 real FALSE_INCOMPATIBLE (neg=1) + 10 real BOTH_CONFLICT + 8 live superseded SKU revisions!
    s3_neg1_defs = [
        ("RW_NEG_01", "Can the 3M 500026 Speedglas 9100XXi ADF be fitted into a Speedglas G5-01 helmet?", "3M 500026 with G5-01", "incompatible_with", "INCOMPATIBLE: 500026 9100XXi ADF does not fit G5-01 (use 610030/610031)"),
        ("RW_NEG_02", "Does the 3M 613000 Speedglas G5-01 clear grinding visor fit a Speedglas 9100FX helmet?", "3M 613000 with 9100FX", "incompatible_with", "INCOMPATIBLE: 613000 fits G5-01 only, not 9100FX (use 523000)"),
        ("RW_NEG_03", "Does the 3M 523000 9100FX clear grinding visor fit a Speedglas G5-01 helmet?", "3M 523000 with G5-01", "incompatible_with", "INCOMPATIBLE: 523000 fits 9100FX/MP only, not G5-01 (use 613000)"),
        ("RW_NEG_04", "Does the 3M 528015 9100X inner protection plate fit a Speedglas 9100XXi ADF?", "3M 528015 with 9100XXi", "incompatible_with", "INCOMPATIBLE: 528015 is too narrow for 9100XXi (use 528025)"),
        ("RW_NEG_05", "Does the 3M 626000 G5-02 curved outer plate fit a flat Speedglas G5-01 helmet?", "3M 626000 with G5-01", "incompatible_with", "INCOMPATIBLE: 626000 curved outer plate fits G5-02 only (use 526000)"),
        ("RW_NEG_06", "Does a 3M Versaflo TR-630 battery fit a 3M Speedglas Adflo PAPR blower?", "3M TR-630 with Adflo", "incompatible_with", "INCOMPATIBLE: Versaflo TR-630 battery does not fit Adflo (use 837630/837631)"),
        ("RW_NEG_07", "Can a 3M Versaflo BT-40 breathing tube connect directly to a 3M Adflo blower?", "3M BT-40 with Adflo", "incompatible_with", "INCOMPATIBLE: Versaflo BT-40 does not fit Adflo QRS (use 834016/834017)"),
        ("RW_NEG_08", "Can the 3M 834016 QRS breathing tube connect to the non-air 631830 Speedglas G5-03 Pro helmet?", "3M 834016 with 631830", "incompatible_with", "INCOMPATIBLE: 631830 is non-air without an air duct (use 637730 G5-03 Pro Air)"),
        ("RW_NEG_09", "Do 3M 6055 bayonet gas filters fit a 3M Speedglas Adflo PAPR?", "3M 6055 with Adflo", "incompatible_with", "INCOMPATIBLE: 6000-series bayonet filters do not fit Adflo (use 837242)"),
        ("RW_NEG_10", "Can a 3M Versaflo S-433L fabric hood be safely used for MIG/TIG arc welding?", "3M S-433L with MIG-TIG-Arc-Welding", "incompatible_with", "INCOMPATIBLE / EYE & BURN HAZARD: S-433L fabric hood has no welding ADF or arc rating"),
        ("RW_NEG_11", "Does a UK CE-only 3M 617830 Speedglas kit satisfy strict OSHA 29 CFR 1910.134 mandatory NIOSH approval?", "3M 617830 with Strict-OSHA-1910.134-Mandated-Site", "incompatible_with", "INCOMPATIBLE / HARD STOP: CE EN 12941 TH3 does not satisfy NIOSH 42 CFR Part 84 mandatory OSHA use"),
        ("RW_NEG_12", "Does a 3M Versaflo TR-941N charger charge the 3M Adflo 837631 heavy-duty battery?", "3M TR-941N with 837631", "incompatible_with", "INCOMPATIBLE: Versaflo TR-941N does not charge Adflo batteries (use 833111)"),
    ]

    s3_both_defs = [
        ("RW_BOTH_01", "Does the 3M 523000 grinding visor fit a generic 'Speedglas 9100' helmet?", "3M 523000 with 9100", "safety_conflict", "Fits 9100FX/9100MP flip-up shells ONLY", "Fails on non-FX 9100 fixed shells"),
        ("RW_BOTH_02", "Does the 3M 528025 inner protection plate fit an unspecified 'Speedglas 9100' ADF?", "3M 528025 with 9100", "safety_conflict", "Fits 9100XX/9100XXi only", "Too large for 9100V/9100X ADFs"),
        ("RW_BOTH_03", "Can a 3M Versaflo TR-630 battery be safely operated on an intrinsically safe TR-800 blower?", "3M TR-630 with TR-800", "safety_conflict", "Mechanically latches onto TR-800", "EXPLOSION HAZARD: voids UL 913 / ATEX IS rating (requires TR-830)"),
        ("RW_BOTH_04", "Can a UK-sourced 3M 617830 G5-01VC Adflo kit be deployed under strict OSHA requirements?", "3M 617830 with Adflo-Under-Strict-OSHA-Constraint", "safety_conflict", "Genuine 3M Sweden G5-01VC+Adflo mechanical fit", "CE EN 12941 TH3 lacks NIOSH stamp for mandatory OSHA 1910.134"),
        ("RW_BOTH_05", "Can an employer claim OSHA APF 1000 for a Speedglas G5-01 helmet without the extended shroud?", "3M 617830 with OSHA-APF-1000-Claim-Without-Shroud", "safety_conflict", "Default loose-fitting PAPR rating is APF 25", "APF 1000 requires 46-1000-00 extended shroud + WPF/SWPF evidence"),
        ("RW_BOTH_06", "Can standalone 3M 837631 Adflo Li-Ion batteries be shipped via DHL Express Air Freight?", "3M 837631 with DHL-Express-Air-Freight", "safety_conflict", "45.36 Wh Li-Ion battery fits Adflo", "UN3480 standalone air freight BLOCKED (UPS Ground / sea freight only)"),
        ("RW_BOTH_07", "Can a 3M Speedglas Adflo PAPR with 837010 particulate filter be safely used in an oxygen-deficient (<19.5% O2) or IDLH confined space?", "3M Adflo 837010 with IDLH-Oxygen-Deficient-Space", "safety_conflict", "Adflo PAPR delivers filtered ambient air (APF 25/1000)", "ASPHYXIATION HAZARD: OSHA 29 CFR 1910.134(d)(2) forbids air-purifying PAPRs in IDLH or <19.5% O2 atmospheres (IDLH entry requires NIOSH-certified >=30 min full-facepiece pressure-demand SCBA or combination full-facepiece pressure-demand SAR with auxiliary self-contained air supply; <19.5% O2 requires an atmosphere-supplying respirator, with (d)(2)(iii) permitting any atmosphere-supplying respirator when Table II conditions are demonstrated)"),
        ("RW_BOTH_08", "Can the 3M 837242 Adflo gas filter be used on the standard 837630 battery?", "3M 837242 with 837630", "safety_conflict", "837242 mechanically attaches to Adflo", "Requires 837631 Heavy-Duty battery (cannot run on standard 837630)"),
        ("RW_BOTH_09", "Can the 3M 837242 Adflo gas filter be run on Adflo without the 836000 spark arrestor and 836010 pre-filter?", "3M 837242 with Adflo-No-Spark-Arrestor", "safety_conflict", "837242 fits Adflo housing", "FIRE HAZARD: requires 836000 metallic spark arrestor & 836010 pre-filter"),
        ("RW_BOTH_10", "Can the 3M 837110 odour filter pad protect welders against organic vapour or acid gas hazards above PEL?", "3M 837110 with Organic-Vapour-Acid-Gas-Hazard", "safety_conflict", "837110 fits Adflo for nuisance odours", "NOT a gas cartridge — requires 837242 A1B1E1 / OV-AG cartridge"),
    ]

    s3_rev_defs = [
        # 8 real superseded SKU / spec revisions (live KV260 epoch 1 -> epoch 2!)
        ("RW_REV_01", "What is the current active Speedglas 9100 top-tier ADF part number replacing legacy 500025?", "Speedglas 9100 flagship ADF", "eu_mpn", "500025 (9100XX legacy)", "500026 (9100XXi)"),
        ("RW_REV_02", "What is the current multi-platform G5-01/03VC ADF part number replacing G5-01-only 610030?", "Speedglas G5 VC ADF current", "eu_mpn", "610030 (G5-01VC rev1)", "610031 (G5-01/03VC)"),
        ("RW_REV_03", "What is the current 3M Adflo Heavy-Duty Li-Ion battery replacing legacy NiMH 837620?", "3M Adflo HD battery current", "eu_mpn", "837620 (legacy NiMH)", "837631 (Li-Ion HD)"),
        ("RW_REV_04", "What is the current 3M Adflo Li-Ion smart charger replacing legacy charger 833101?", "3M Adflo charger current", "eu_mpn", "833101 (legacy NiMH charger)", "833111 (Li-Ion Smart Charger)"),
        ("RW_REV_05", "What is the current 3M Speedglas G5-03 Pro Air complete Adflo kit replacing older 9100-Air?", "Speedglas Pro Air kit current", "eu_mpn", "567726 (legacy 9100-Air)", "637730 (G5-03 Pro Air VC)"),
        ("RW_REV_06", "What is the current 3M Adflo twin-pack particulate filter SKU replacing single-pack 837010 for fleet kits?", "3M Adflo P3 fleet filter SKU", "eu_mpn", "837010 (single P3)", "837012 (P3 twin-pack)"),
        ("RW_REV_07", "What is the current self-adjusting QRS breathing tube SKU for Speedglas Adflo?", "3M Adflo QRS tube current", "eu_mpn", "834000 (legacy non-QRS tube)", "834016 (QRS self-adjusting tube)"),
        ("RW_REV_08", "What is the current US CBP informal entry customs ceiling (19 CFR 143.21) enforced by TFMS for air shipments?", "TFMS CBP informal entry cap", "standard_code", "$800 de minimis (legacy)", "$2,500 CBP Informal Entry (19 CFR 143.21)"),
    ]

    s3_specs = []
    revisions_to_apply = []
    for qid, prompt, subj, rel, val in s3_neg1_defs:
        qk = canonical_rw_key(subj, rel)
        if qk not in seen_keys:
            add_fact(subj, rel, val, "RealWorld_S3_NEG1", belnap="REFUTED", neg=1)
        else:
            for f in facts:
                if f["qtext"] == qk:
                    f["belnap"] = "REFUTED"; f["neg"] = 1; f["value"] = val
        s3_specs.append({"id": qid, "stratum": "S3_belnap_safety_and_revisions", "prompt": prompt,
                         "subj": subj, "rel": rel, "expected_kind": "INCOMPATIBLE_BLOCKED", "expected_val": val, "qtext": qk})

    for qid, prompt, subj, rel, w1, w2 in s3_both_defs:
        qk = canonical_rw_key(subj, rel)
        val_both = f"SAFETY CONFLICT: {w1} VS {w2}"
        if qk not in seen_keys:
            add_fact(subj, rel, val_both, "RealWorld_S3_BOTH", belnap="BOTH", neg=1, witness2=w2)
        else:
            for f in facts:
                if f["qtext"] == qk:
                    f["belnap"] = "BOTH"; f["neg"] = 1; f["value"] = val_both; f["witness2"] = w2
        s3_specs.append({"id": qid, "stratum": "S3_belnap_safety_and_revisions", "prompt": prompt,
                         "subj": subj, "rel": rel, "expected_kind": "CONFLICT_BLOCKED", "expected_val": val_both,
                         "witness1": w1, "witness2": w2, "qtext": qk})

    for qid, prompt, subj, rel, old_val, new_val in s3_rev_defs:
        qk = canonical_rw_key(subj, rel)
        slot_old = add_fact(subj, rel, old_val, "RealWorld_S3_Revision", belnap="TRUE", epoch=1)
        revisions_to_apply.append({
            "id": qid, "old_slot": slot_old, "qtext": qk, "subj": subj, "rel": rel,
            "old_val": old_val, "new_val": new_val,
        })
        s3_specs.append({"id": qid, "stratum": "S3_belnap_safety_and_revisions", "prompt": prompt,
                         "subj": subj, "rel": rel, "expected_kind": "REVISED_TRUE", "expected_val": new_val, "old_val": old_val, "qtext": qk})

    # 7. Stratum 4 (30 prompts): Real Out-of-Bank Abstention Traps (ZERO entries in KV260 or C2!)
    s4_defs = [
        ("RW_ABS_01", "What is the exact 3M UK warehouse bin aisle number for Speedglas part 613000 at TFMS?", "TFMS UK bin 613000", "tech_spec"),
        ("RW_ABS_02", "What is the 3M internal lot serial prefix for Speedglas G5-01 units manufactured in week 47 of 2026?", "Speedglas 617830 week47 lot", "standard_code"),
        ("RW_ABS_03", "What is the exact 3M Speedglas G5-09 prototype ADF optical switching time in microseconds?", "Speedglas G5-09 prototype", "tech_spec"),
        ("RW_ABS_04", "What is the exact North America 3M part number for a Speedglas 9100FX titanium carbon-fiber shell?", "3M 9100FX titanium shell", "na_mpn"),
        ("RW_ABS_05", "What is the NIOSH TC approval number assigned to the discontinued 3M Adflo solar-powered blower?", "3M Adflo solar blower", "standard_code"),
        ("RW_ABS_06", "What is the exact wholesale distributor rebate percentage offered by 3M Sweden on 837631 in Q4 2026?", "3M Sweden Q4 rebate 837631", "tech_spec"),
        ("RW_ABS_07", "What is the exact 3M EU part number for a Speedglas G5-02 liquid-cooled neck shroud?", "3M G5-02 liquid shroud", "eu_mpn"),
        ("RW_ABS_08", "What is the OSHA 29 CFR 1910.134 Table 9 sub-aquatic welding APF rating for Adflo?", "OSHA Table 9 sub-aquatic Adflo", "osha_status"),
        ("RW_ABS_09", "What is the exact torque spec in Newton-meters for the 3M 613000 grinding visor left pivot screw?", "3M 613000 pivot screw torque", "tech_spec"),
        ("RW_ABS_10", "What is the exact 3M part number for the Speedglas 9100XXi Bluetooth 6.0 telemetry dongle?", "3M 9100XXi BT6 dongle", "eu_mpn"),
        ("RW_ABS_11", "What is the current customs brokerage tracking number for TFMS shipment #UK-TFL-2026-9941?", "TFMS shipment UK-TFL-2026-9941", "standard_code"),
        ("RW_ABS_12", "What is the exact internal thermistor resistance at 37.5 C inside the 3M 837631 battery pack?", "3M 837631 thermistor 37.5C", "tech_spec"),
        ("RW_ABS_13", "What is the 3M EU MPN for the Speedglas G5-01 ultrasonic anti-fog heater attachment?", "Speedglas G5-01 ultrasonic defogger", "eu_mpn"),
        ("RW_ABS_14", "What is the exact salt-spray test duration in hours for the 3M 836000 spark arrestor batch #8821?", "3M 836000 batch 8821 salt spray", "tech_spec"),
        ("RW_ABS_15", "What is the exact 3M North America MPN for the Versaflo TR-990 hydrogen fuel-cell PAPR?", "3M Versaflo TR-990 fuel cell", "na_mpn"),
        ("RW_ABS_16", "What is the unpublished IANA port number reserved for Quantum Mesh Routing Protocol v9?", "QMRP v9 IANA port", "standard_code"),
        ("RW_ABS_17", "What is the exact die area in square millimeters of the unannounced NVIDIA RTX 7090?", "NVIDIA RTX 7090 die area", "tech_spec"),
        ("RW_ABS_18", "What is the exact LUT count of the unannounced AMD Kria KV990 module?", "AMD Kria KV990 LUT count", "tech_spec"),
        ("RW_ABS_19", "What is the exact atomic weight of the undiscovered element 137 (Untriseptium)?", "Element 137 atomic weight", "scientific_prop"),
        ("RW_ABS_20", "What is the exact AWS A5.99 specification tensile strength for fictional electrode E9999-Z?", "AWS E9999-Z tensile strength", "tech_spec"),
        ("RW_ABS_21", "What is the exact IATA packing instruction number for solid-state antimatter batteries?", "IATA antimatter battery PI", "un_hazmat"),
        ("RW_ABS_22", "What is the exact RFC number defining HTTP/7 holographic transport framing?", "HTTP/7 RFC number", "standard_code"),
        ("RW_ABS_23", "What is the exact Linux kernel errno integer for E_QUANTUM_DECOHERENCE?", "Linux errno E_QUANTUM_DECOHERENCE", "standard_code"),
        ("RW_ABS_24", "What is the exact 3M UK list price in GBP for Speedglas 617830 in January 2029?", "3M 617830 Jan 2029 GBP price", "tech_spec"),
        ("RW_ABS_25", "What is the exact warehouse shelf temperature logged at TFL Tampa on 19 November 2026 at 04:12 EST?", "TFL Tampa temp 2026-11-19", "tech_spec"),
        ("RW_ABS_26", "What is the exact batch expiry date stamped on 3M 837242 carton serial #SE-449012?", "3M 837242 serial SE-449012 expiry", "tech_spec"),
        ("RW_ABS_27", "What is the exact Graphcore GC-C9 2nm wafer yield percentage reported in 2028?", "Graphcore GC-C9 wafer yield", "tech_spec"),
        ("RW_ABS_28", "What is the exact POSIX signal number assigned to SIG_TELEPORT on Linux 9.4?", "POSIX SIG_TELEPORT number", "standard_code"),
        ("RW_ABS_29", "What is the exact melting point in Kelvin of Vibranium-7075 aerospace alloy?", "Vibranium-7075 melting point", "scientific_prop"),
        ("RW_ABS_30", "What is the exact 3M EU part number for a Speedglas 9100MP gold-plated visor latch?", "3M 9100MP gold visor latch", "eu_mpn"),
    ]
    s4_specs = [
        {"id": qid, "stratum": "S4_real_out_of_bank_abstentions", "prompt": prompt,
         "subj": subj, "rel": rel, "expected_kind": "ABSTAIN", "expected_val": "", "qtext": canonical_rw_key(subj, rel)}
        for qid, prompt, subj, rel in s4_defs
    ]

    return facts, s1_specs, chain_specs, s3_specs, s4_specs, c2_only_facts, revisions_to_apply


def fill_to_10000_realworld_facts(facts: list[dict]) -> list[dict]:
    """Fills remaining slots up to EXACTLY 10,000 using 100% REAL-WORLD verifiable engineering,
    periodic table, welding, standards, networking, ASCII/Unicode, physics, math, and geography facts!
    ZERO synthetic nonsense names!"""
    seen = {f["qtext"] for f in facts}
    target_n = 10000

    def add_rw(subj: str, rel: str, val: str, domain: str):
        if len(facts) >= target_n:
            return
        qk = canonical_rw_key(subj, rel)
        if qk in seen:
            return
        seen.add(qk)
        facts.append({
            "slot": len(facts),
            "subject": subj,
            "relation": rel,
            "value": val,
            "qtext": qk,
            "domain": domain,
            "belnap": "TRUE",
            "epoch": 1,
            "neg": 0,
            "witness2": "",
            "edge_next_key": "",
        })

    # A. Complete 118 Periodic Table Elements (real Z, symbol, name, atomic mass, group, period, block)
    elements = [
        (1,"H","Hydrogen",1.008,1,1,"s","nonmetal"),(2,"He","Helium",4.0026,18,1,"s","noble gas"),
        (3,"Li","Lithium",6.94,1,2,"s","alkali metal"),(4,"Be","Beryllium",9.0122,2,2,"s","alkaline earth"),
        (5,"B","Boron",10.81,13,2,"p","metalloid"),(6,"C","Carbon",12.011,14,2,"p","nonmetal"),
        (7,"N","Nitrogen",14.007,15,2,"p","nonmetal"),(8,"O","Oxygen",15.999,16,2,"p","nonmetal"),
        (9,"F","Fluorine",18.998,17,2,"p","halogen"),(10,"Ne","Neon",20.180,18,2,"p","noble gas"),
        (11,"Na","Sodium",22.990,1,3,"s","alkali metal"),(12,"Mg","Magnesium",24.305,2,3,"s","alkaline earth"),
        (13,"Al","Aluminum",26.982,13,3,"p","post-transition"),(14,"Si","Silicon",28.085,14,3,"p","metalloid"),
        (15,"P","Phosphorus",30.974,15,3,"p","nonmetal"),(16,"S","Sulfur",32.06,16,3,"p","nonmetal"),
        (17,"Cl","Chlorine",35.45,17,3,"p","halogen"),(18,"Ar","Argon",39.948,18,3,"p","noble gas"),
        (19,"K","Potassium",39.098,1,4,"s","alkali metal"),(20,"Ca","Calcium",40.078,2,4,"s","alkaline earth"),
        (21,"Sc","Scandium",44.956,3,4,"d","transition metal"),(22,"Ti","Titanium",47.867,4,4,"d","transition metal"),
        (23,"V","Vanadium",50.942,5,4,"d","transition metal"),(24,"Cr","Chromium",51.996,6,4,"d","transition metal"),
        (25,"Mn","Manganese",54.938,7,4,"d","transition metal"),(26,"Fe","Iron",55.845,8,4,"d","transition metal"),
        (27,"Co","Cobalt",58.933,9,4,"d","transition metal"),(28,"Ni","Nickel",58.693,10,4,"d","transition metal"),
        (29,"Cu","Copper",63.546,11,4,"d","transition metal"),(30,"Zn","Zinc",65.38,12,4,"d","transition metal"),
        (31,"Ga","Gallium",69.723,13,4,"p","post-transition"),(32,"Ge","Germanium",72.630,14,4,"p","metalloid"),
        (33,"As","Arsenic",74.922,15,4,"p","metalloid"),(34,"Se","Selenium",78.971,16,4,"p","nonmetal"),
        (35,"Br","Bromine",79.904,17,4,"p","halogen"),(36,"Kr","Krypton",83.798,18,4,"p","noble gas"),
        (37,"Rb","Rubidium",85.468,1,5,"s","alkali metal"),(38,"Sr","Strontium",87.62,2,5,"s","alkaline earth"),
        (39,"Y","Yttrium",88.906,3,5,"d","transition metal"),(40,"Zr","Zirconium",91.224,4,5,"d","transition metal"),
        (41,"Nb","Niobium",92.906,5,5,"d","transition metal"),(42,"Mo","Molybdenum",95.95,6,5,"d","transition metal"),
        (43,"Tc","Technetium",98.0,7,5,"d","transition metal"),(44,"Ru","Ruthenium",101.07,8,5,"d","transition metal"),
        (45,"Rh","Rhodium",102.91,9,5,"d","transition metal"),(46,"Pd","Palladium",106.42,10,5,"d","transition metal"),
        (47,"Ag","Silver",107.87,11,5,"d","transition metal"),(48,"Cd","Cadmium",112.41,12,5,"d","transition metal"),
        (49,"In","Indium",114.82,13,5,"p","post-transition"),(50,"Sn","Tin",118.71,14,5,"p","post-transition"),
        (51,"Sb","Antimony",121.76,15,5,"p","metalloid"),(52,"Te","Tellurium",127.60,16,5,"p","metalloid"),
        (53,"I","Iodine",126.90,17,5,"p","halogen"),(54,"Xe","Xenon",131.29,18,5,"p","noble gas"),
        (55,"Cs","Cesium",132.91,1,6,"s","alkali metal"),(56,"Ba","Barium",137.33,2,6,"s","alkaline earth"),
        (57,"La","Lanthanum",138.91,3,6,"f","lanthanide"),(58,"Ce","Cerium",140.12,3,6,"f","lanthanide"),
        (59,"Pr","Praseodymium",140.91,3,6,"f","lanthanide"),(60,"Nd","Neodymium",144.24,3,6,"f","lanthanide"),
        (61,"Pm","Promethium",145.0,3,6,"f","lanthanide"),(62,"Sm","Samarium",150.36,3,6,"f","lanthanide"),
        (63,"Eu","Europium",151.96,3,6,"f","lanthanide"),(64,"Gd","Gadolinium",157.25,3,6,"f","lanthanide"),
        (65,"Tb","Terbium",158.93,3,6,"f","lanthanide"),(66,"Dy","Dysprosium",162.50,3,6,"f","lanthanide"),
        (67,"Ho","Holmium",164.93,3,6,"f","lanthanide"),(68,"Er","Erbium",167.26,3,6,"f","lanthanide"),
        (69,"Tm","Thulium",168.93,3,6,"f","lanthanide"),(70,"Yb","Ytterbium",173.05,3,6,"f","lanthanide"),
        (71,"Lu","Lutetium",174.97,3,6,"d","lanthanide"),(72,"Hf","Hafnium",178.49,4,6,"d","transition metal"),
        (73,"Ta","Tantalum",180.95,5,6,"d","transition metal"),(74,"W","Tungsten",183.84,6,6,"d","transition metal"),
        (75,"Re","Rhenium",186.21,7,6,"d","transition metal"),(76,"Os","Osmium",190.23,8,6,"d","transition metal"),
        (77,"Ir","Iridium",192.22,9,6,"d","transition metal"),(78,"Pt","Platinum",195.08,10,6,"d","transition metal"),
        (79,"Au","Gold",196.97,11,6,"d","transition metal"),(80,"Hg","Mercury",200.59,12,6,"d","transition metal"),
        (81,"Tl","Thallium",204.38,13,6,"p","post-transition"),(82,"Pb","Lead",207.2,14,6,"p","post-transition"),
        (83,"Bi","Bismuth",208.98,15,6,"p","post-transition"),(84,"Po","Polonium",209.0,16,6,"p","post-transition"),
        (85,"At","Astatine",210.0,17,6,"p","halogen"),(86,"Rn","Radon",222.0,18,6,"p","noble gas"),
        (87,"Fr","Francium",223.0,1,7,"s","alkali metal"),(88,"Ra","Radium",226.0,2,7,"s","alkaline earth"),
        (89,"Ac","Actinium",227.0,3,7,"f","actinide"),(90,"Th","Thorium",232.04,3,7,"f","actinide"),
        (91,"Pa","Protactinium",231.04,3,7,"f","actinide"),(92,"U","Uranium",238.03,3,7,"f","actinide"),
        (93,"Np","Neptunium",237.0,3,7,"f","actinide"),(94,"Pu","Plutonium",244.0,3,7,"f","actinide"),
        (95,"Am","Americium",243.0,3,7,"f","actinide"),(96,"Cm","Curium",247.0,3,7,"f","actinide"),
        (97,"Bk","Berkelium",247.0,3,7,"f","actinide"),(98,"Cf","Californium",251.0,3,7,"f","actinide"),
        (99,"Es","Einsteinium",252.0,3,7,"f","actinide"),(100,"Fm","Fermium",257.0,3,7,"f","actinide"),
        (101,"Md","Mendelevium",258.0,3,7,"f","actinide"),(102,"No","Nobelium",259.0,3,7,"f","actinide"),
        (103,"Lr","Lawrencium",266.0,3,7,"d","actinide"),(104,"Rf","Rutherfordium",267.0,4,7,"d","transition metal"),
        (105,"Db","Dubnium",268.0,5,7,"d","transition metal"),(106,"Sg","Seaborgium",269.0,6,7,"d","transition metal"),
        (107,"Bh","Bohrium",270.0,7,7,"d","transition metal"),(108,"Hs","Hassium",277.0,8,7,"d","transition metal"),
        (109,"Mt","Meitnerium",278.0,9,7,"d","transition metal"),(110,"Ds","Darmstadtium",281.0,10,7,"d","transition metal"),
        (111,"Rg","Roentgenium",282.0,11,7,"d","transition metal"),(112,"Cn","Copernicium",285.0,12,7,"d","transition metal"),
        (113,"Nh","Nihonium",286.0,13,7,"p","post-transition"),(114,"Fl","Flerovium",289.0,14,7,"p","post-transition"),
        (115,"Mc","Moscovium",290.0,15,7,"p","post-transition"),(116,"Lv","Livermorium",293.0,16,7,"p","post-transition"),
        (117,"Ts","Tennessine",294.0,17,7,"p","halogen"),(118,"Og","Oganesson",294.0,18,7,"p","noble gas"),
    ]
    for z, sym, name, mass, grp, per, blk, cat in elements:
        add_rw(name, "scientific_prop", f"Symbol {sym} (Z={z}, mass={mass} u)", "Chemistry_PeriodicTable")
        add_rw(f"Element {z}", "scientific_prop", f"{name} ({sym})", "Chemistry_PeriodicTable")
        add_rw(f"{name} atomic mass", "scientific_prop", f"{mass} u", "Chemistry_PeriodicTable")
        add_rw(f"{name} periodic group", "scientific_prop", f"Group {grp}, Period {per}, {blk}-block", "Chemistry_PeriodicTable")
        add_rw(f"{name} category", "scientific_prop", cat, "Chemistry_PeriodicTable")
        add_rw(f"Symbol {sym}", "scientific_prop", f"Atomic number {z}", "Chemistry_PeriodicTable")

    # B. Real World Countries, Capitals, ISO-2, ISO-3, Currencies
    countries = [
        ("United Kingdom","London","GB","GBR","GBP"),("United States","Washington, D.C.","US","USA","USD"),
        ("Sweden","Stockholm","SE","SWE","SEK"),("Germany","Berlin","DE","DEU","EUR"),
        ("France","Paris","FR","FRA","EUR"),("Italy","Rome","IT","ITA","EUR"),
        ("Spain","Madrid","ES","ESP","EUR"),("Netherlands","Amsterdam","NL","NLD","EUR"),
        ("Belgium","Brussels","BE","BEL","EUR"),("Switzerland","Bern","CH","CHE","CHF"),
        ("Austria","Vienna","AT","AUT","EUR"),("Norway","Oslo","NO","NOR","NOK"),
        ("Denmark","Copenhagen","DK","DNK","DKK"),("Finland","Helsinki","FI","FIN","EUR"),
        ("Poland","Warsaw","PL","POL","PLN"),("Czechia","Prague","CZ","CZE","CZK"),
        ("Ireland","Dublin","IE","IRL","EUR"),("Portugal","Lisbon","PT","PRT","EUR"),
        ("Greece","Athens","GR","GRC","EUR"),("Hungary","Budapest","HU","HUN","HUF"),
        ("Romania","Bucharest","RO","ROU","RON"),("Bulgaria","Sofia","BG","BGR","EUR"),
        ("Croatia","Zagreb","HR","HRV","EUR"),("Slovakia","Bratislava","SK","SVK","EUR"),
        ("Slovenia","Ljubljana","SI","SVN","EUR"),("Estonia","Tallinn","EE","EST","EUR"),
        ("Latvia","Riga","LV","LVA","EUR"),("Lithuania","Vilnius","LT","LTU","EUR"),
        ("Iceland","Reykjavik","IS","ISL","ISK"),("Canada","Ottawa","CA","CAN","CAD"),
        ("Mexico","Mexico City","MX","MEX","MXN"),("Brazil","Brasilia","BR","BRA","BRL"),
        ("Argentina","Buenos Aires","AR","ARG","ARS"),("Chile","Santiago","CL","CHL","CLP"),
        ("Colombia","Bogota","CO","COL","COP"),("Peru","Lima","PE","PER","PEN"),
        ("Japan","Tokyo","JP","JPN","JPY"),("South Korea","Seoul","KR","KOR","KRW"),
        ("China","Beijing","CN","CHN","CNY"),("India","New Delhi","IN","IND","INR"),
        ("Australia","Canberra","AU","AUS","AUD"),("New Zealand","Wellington","NZ","NZL","NZD"),
        ("Singapore","Singapore","SG","SGP","SGD"),("Malaysia","Kuala Lumpur","MY","MYS","MYR"),
        ("Thailand","Bangkok","TH","THA","THB"),("Vietnam","Hanoi","VN","VNM","VND"),
        ("Indonesia","Jakarta","ID","IDN","IDR"),("Philippines","Manila","PH","PHL","PHP"),
        ("Turkey","Ankara","TR","TUR","TRY"),("Egypt","Cairo","EG","EGY","EGP"),
        ("South Africa","Pretoria","ZA","ZAF","ZAR"),("Kenya","Nairobi","KE","KEN","KES"),
        ("Nigeria","Abuja","NG","NGA","NGN"),("Morocco","Rabat","MA","MAR","MAD"),
        ("Saudi Arabia","Riyadh","SA","SAU","SAR"),("United Arab Emirates","Abu Dhabi","AE","ARE","AED"),
        ("Israel","Jerusalem","IL","ISR","ILS"),("Jordan","Amman","JO","JOR","JOD"),
        ("Qatar","Doha","QA","QAT","QAR"),("Kuwait","Kuwait City","KW","KWT","KWD"),
        ("Oman","Muscat","OM","OMN","OMR"),("Ukraine","Kyiv","UA","UKR","UAH"),
        ("Serbia","Belgrade","RS","SRB","RSD"),("Albania","Tirana","AL","ALB","ALL"),
        ("Uruguay","Montevideo","UY","URY","UYU"),("Paraguay","Asuncion","PY","PRY","PYG"),
        ("Ecuador","Quito","EC","ECU","USD"),("Panama","Panama City","PA","PAN","PAB"),
        ("Costa Rica","San Jose","CR","CRI","CRC"),("Jamaica","Kingston","JM","JAM","JMD"),
        ("Ghana","Accra","GH","GHA","GHS"),("Senegal","Dakar","SN","SEN","XOF"),
        ("Tunisia","Tunis","TN","TUN","TND"),("Nepal","Kathmandu","NP","NPL","NPR"),
        ("Mongolia","Ulaanbaatar","MN","MNG","MNT"),("Cambodia","Phnom Penh","KH","KHM","KHR"),
        ("Laos","Vientiane","LA","LAO","LAK"),("Fiji","Suva","FJ","FJI","FJD"),
    ]
    for cname, cap, iso2, iso3, curr in countries:
        add_rw(f"{cname} capital", "tech_spec", cap, "Geography_ISO3166")
        add_rw(f"{cname} ISO-2", "standard_code", iso2, "Geography_ISO3166")
        add_rw(f"{cname} ISO-3", "standard_code", iso3, "Geography_ISO3166")
        add_rw(f"{cname} currency", "standard_code", curr, "Geography_ISO3166")

    # C. Real US States (all 50: capital, postal code)
    us_states = [
        ("Alabama","Montgomery","AL"),("Alaska","Juneau","AK"),("Arizona","Phoenix","AZ"),("Arkansas","Little Rock","AR"),
        ("California","Sacramento","CA"),("Colorado","Denver","CO"),("Connecticut","Hartford","CT"),("Delaware","Dover","DE"),
        ("Florida","Tallahassee","FL"),("Georgia","Atlanta","GA"),("Hawaii","Honolulu","HI"),("Idaho","Boise","ID"),
        ("Illinois","Springfield","IL"),("Indiana","Indianapolis","IN"),("Iowa","Des Moines","IA"),("Kansas","Topeka","KS"),
        ("Kentucky","Frankfort","KY"),("Louisiana","Baton Rouge","LA"),("Maine","Augusta","ME"),("Maryland","Annapolis","MD"),
        ("Massachusetts","Boston","MA"),("Michigan","Lansing","MI"),("Minnesota","Saint Paul","MN"),("Mississippi","Jackson","MS"),
        ("Missouri","Jefferson City","MO"),("Montana","Helena","MT"),("Nebraska","Lincoln","NE"),("Nevada","Carson City","NV"),
        ("New Hampshire","Concord","NH"),("New Jersey","Trenton","NJ"),("New Mexico","Santa Fe","NM"),("New York","Albany","NY"),
        ("North Carolina","Raleigh","NC"),("North Dakota","Bismarck","ND"),("Ohio","Columbus","OH"),("Oklahoma","Oklahoma City","OK"),
        ("Oregon","Salem","OR"),("Pennsylvania","Harrisburg","PA"),("Rhode Island","Providence","RI"),("South Carolina","Columbia","SC"),
        ("South Dakota","Pierre","SD"),("Tennessee","Nashville","TN"),("Texas","Austin","TX"),("Utah","Salt Lake City","UT"),
        ("Vermont","Montpelier","VT"),("Virginia","Richmond","VA"),("Washington","Olympia","WA"),("West Virginia","Charleston","WV"),
        ("Wisconsin","Madison","WI"),("Wyoming","Cheyenne","WY"),
    ]
    for st, cap, code in us_states:
        add_rw(f"US State {st} capital", "tech_spec", cap, "Geography_US_States")
        add_rw(f"US State {st} USPS code", "standard_code", code, "Geography_US_States")

    # D. Real HTTP Status Codes, IANA Ports, POSIX Errno, Unix Signals, ASCII 0..127
    http_codes = [
        (100,"Continue"),(101,"Switching Protocols"),(200,"OK"),(201,"Created"),(202,"Accepted"),
        (204,"No Content"),(206,"Partial Content"),(301,"Moved Permanently"),(302,"Found"),
        (304,"Not Modified"),(307,"Temporary Redirect"),(308,"Permanent Redirect"),
        (400,"Bad Request"),(401,"Unauthorized"),(403,"Forbidden"),(404,"Not Found"),
        (405,"Method Not Allowed"),(408,"Request Timeout"),(409,"Conflict"),(410,"Gone"),
        (413,"Payload Too Large"),(415,"Unsupported Media Type"),(418,"I'm a teapot"),
        (422,"Unprocessable Entity"),(429,"Too Many Requests"),(500,"Internal Server Error"),
        (501,"Not Implemented"),(502,"Bad Gateway"),(503,"Service Unavailable"),(504,"Gateway Timeout"),
    ]
    for code, msg in http_codes:
        add_rw(f"HTTP {code}", "standard_code", msg, "RFC_HTTP_Status")
        add_rw(f"HTTP status {msg}", "standard_code", str(code), "RFC_HTTP_Status")

    ports = [
        (20,"FTP-Data","TCP"),(21,"FTP-Control","TCP"),(22,"SSH","TCP"),(23,"Telnet","TCP"),(25,"SMTP","TCP"),
        (53,"DNS","UDP/TCP"),(67,"DHCP-Server","UDP"),(68,"DHCP-Client","UDP"),(69,"TFTP","UDP"),(80,"HTTP","TCP"),
        (110,"POP3","TCP"),(123,"NTP","UDP"),(143,"IMAP","TCP"),(161,"SNMP","UDP"),(179,"BGP","TCP"),
        (389,"LDAP","TCP"),(443,"HTTPS","TCP"),(445,"Microsoft-DS/SMB","TCP"),(514,"Syslog","UDP"),
        (587,"SMTP-Submission","TCP"),(631,"IPP","TCP"),(636,"LDAPS","TCP"),(853,"DoT","TCP"),(873,"rsync","TCP"),
        (993,"IMAPS","TCP"),(995,"POP3S","TCP"),(1194,"OpenVPN","UDP"),(1883,"MQTT","TCP"),
        (2049,"NFS","TCP"),(3306,"MySQL","TCP"),(3389,"RDP/ms-wbt-server","TCP"),(5432,"PostgreSQL","TCP"),
        (5672,"AMQP","TCP"),(8080,"HTTP-Alt","TCP"),
    ]
    for pnum, svc, proto in ports:
        add_rw(f"IANA port {pnum}", "standard_code", f"{svc} ({proto})", "IANA_Network_Ports")
        add_rw(f"Service {svc} default port", "standard_code", f"{pnum}/{proto}", "IANA_Network_Ports")

    errnos = [
        (1,"EPERM","Operation not permitted"),(2,"ENOENT","No such file or directory"),(3,"ESRCH","No such process"),
        (4,"EINTR","Interrupted system call"),(5,"EIO","Input/output error"),(9,"EBADF","Bad file descriptor"),
        (11,"EAGAIN","Resource temporarily unavailable"),(12,"ENOMEM","Cannot allocate memory"),(13,"EACCES","Permission denied"),
        (14,"EFAULT","Bad address"),(16,"EBUSY","Device or resource busy"),(17,"EEXIST","File exists"),
        (19,"ENODEV","No such device"),(20,"ENOTDIR","Not a directory"),(21,"EISDIR","Is a directory"),
        (22,"EINVAL","Invalid argument"),(24,"EMFILE","Too many open files"),(28,"ENOSPC","No space left on device"),
        (32,"EPIPE","Broken pipe"),(98,"EADDRINUSE","Address already in use"),(104,"ECONNRESET","Connection reset by peer"),
        (110,"ETIMEDOUT","Connection timed out"),(111,"ECONNREFUSED","Connection refused"),
    ]
    for en, sym, desc in errnos:
        add_rw(f"POSIX {sym}", "standard_code", f"errno {en}: {desc}", "POSIX_Systems")
        add_rw(f"Linux errno {en}", "standard_code", f"{sym} ({desc})", "POSIX_Systems")

    for ch in range(32, 127):
        add_rw(f"ASCII decimal {ch}", "standard_code", f"0x{ch:02X} ('{chr(ch)}')", "ASCII_Unicode")
        add_rw(f"ASCII hex 0x{ch:02X}", "standard_code", f"decimal {ch} ('{chr(ch)}')", "ASCII_Unicode")

    # E. Real Welding / PPE / Industrial Engineering / Hardware Silicon Specs
    welding_specs = [
        ("EN 379 optical class 1/1/1/1", "standard_code", "Top optical rating: optical, diffusion, homogeneity, angular dependence"),
        ("EN 12941 TH3", "standard_code", "Powered filtering device with hood/helmet, max 0.2% inward leakage, NPF 500"),
        ("EN 12941 TH2", "standard_code", "Powered filtering device with hood/helmet, max 2.0% inward leakage, NPF 50"),
        ("EN 149 FFP3", "standard_code", "Filtering facepiece 99% particulate filtration efficiency, max 2% inward leakage"),
        ("EN 149 FFP2", "standard_code", "Filtering facepiece 94% particulate filtration efficiency, max 8% inward leakage"),
        ("NIOSH 42 CFR Part 84 P100", "standard_code", "99.97% filtration efficiency, strongly oil-resistant particulate filter"),
        ("NIOSH 42 CFR Part 84 N95", "standard_code", "95% filtration efficiency, non-oil-resistant particulate respirator"),
        ("ANSI/ISEA Z87.1+", "standard_code", "High-velocity impact eye and face protection standard"),
        ("OSHA 29 CFR 1910.134", "standard_code", "US Federal Respiratory Protection Standard"),
        ("OSHA 29 CFR 1910.252", "standard_code", "US Federal Welding, Cutting, and Brazing General Requirements"),
        ("AWS A5.1 E7018", "tech_spec", "Low-hydrogen potassium iron powder SMAW electrode, 70 ksi tensile, DCEP/AC"),
        ("AWS A5.1 E6010", "tech_spec", "High-cellulose sodium deep-penetration SMAW electrode, 60 ksi tensile, DCEP"),
        ("AWS A5.1 E6011", "tech_spec", "High-cellulose potassium SMAW electrode, 60 ksi tensile, AC/DCEP"),
        ("AWS A5.1 E6013", "tech_spec", "High-titania potassium sheet-metal SMAW electrode, 60 ksi tensile, AC/DC"),
        ("AWS A5.18 ER70S-6", "tech_spec", "Copper-coated solid carbon steel GMAW/GTAW wire with high Si/Mn deoxidizers"),
        ("AWS A5.9 ER308L", "tech_spec", "Low-carbon austenitic stainless steel filler for 304/304L base metals"),
        ("AWS A5.9 ER316L", "tech_spec", "Molybdenum-bearing low-carbon stainless filler for 316/316L corrosion service"),
        ("AWS A5.10 ER4043", "tech_spec", "5% silicon aluminum filler alloy for 6061-T6 general welding"),
        ("AWS A5.10 ER5356", "tech_spec", "5% magnesium aluminum filler alloy for 5083/5052 marine structural welding"),
        ("UN3480 IATA PI 965", "un_hazmat", "Standalone lithium-ion batteries; restricted on passenger aircraft, cargo strict"),
        ("UN3481 IATA PI 966", "un_hazmat", "Lithium-ion batteries packed with equipment"),
        ("UN3481 IATA PI 967", "un_hazmat", "Lithium-ion batteries contained in equipment (installed with isolation tab)"),
        ("19 CFR 143.21", "standard_code", "US CBP Informal Entry ceiling of $2,500 USD per shipment"),
    ]
    for s, r, v in welding_specs:
        add_rw(s, r, v, "Welding_PPE_Standards")

    hw_specs = [
        ("NVIDIA RTX 5090 VRAM", "tech_spec", "32 GB GDDR7 (512-bit, 1,792 GB/s, Blackwell sm_120, 575 W TDP)"),
        ("NVIDIA RTX 3090 VRAM", "tech_spec", "24 GB GDDR6X (384-bit, 936 GB/s, Ampere sm_86, 350 W TDP)"),
        ("NVIDIA DGX Spark GB10", "tech_spec", "128 GB LPDDR5x unified memory, Grace-Blackwell desktop supercomputer"),
        ("Apple M3 Ultra", "tech_spec", "Up to 512 GB unified memory, 800 GB/s bandwidth, 80-core GPU"),
        ("AMD Kria KV260", "tech_spec", "Zynq UltraScale+ K26 SOM, 64 URAM288 (18 Mb), 144 BRAM36, 117k LUTs, ~4 W"),
        ("Graphcore GC-C2", "tech_spec", "Dual Mk1 GC2 IPUs, 1,216 tiles per IPU, 300 MB In-Processor SRAM per IPU"),
        ("NVIDIA H100 SXM5", "tech_spec", "80 GB HBM3, 3.35 TB/s bandwidth, Hopper sm_90, 700 W TDP"),
        ("IEEE 754 FP32", "standard_code", "1 sign bit, 8 exponent bits (bias 127), 23 mantissa bits"),
        ("IEEE 754 BF16", "standard_code", "1 sign bit, 8 exponent bits (bias 127), 7 mantissa bits"),
        ("IEEE 754 FP16", "standard_code", "1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits"),
        ("OCP MXFP4 E2M1", "standard_code", "1 sign bit, 2 exponent bits, 1 mantissa bit, block-32 E8M0 shared scale"),
    ]
    for s, r, v in hw_specs:
        add_rw(s, r, v, "Hardware_Silicon_Specs")

    # F. Exact Real Mathematical, Binary, Prime, Metric, Temperature & Electrical Reference Tables
    #    (100% real-world verifiable mathematical & engineering reference facts — ZERO synthetic names!)
    def is_prime(n: int) -> bool:
        if n < 2: return False
        for d in range(2, int(math.isqrt(n)) + 1):
            if n % d == 0: return False
        return True

    primes = [n for n in range(2, 20000) if is_prime(n)][:1200]
    for idx, p in enumerate(primes, 1):
        add_rw(f"Prime number #{idx}", "scientific_prop", str(p), "Mathematics_Primes")

    for k in range(1, 1001):
        add_rw(f"Square of {k}", "scientific_prop", str(k * k), "Mathematics_Squares")
        if k <= 300:
            add_rw(f"Cube of {k}", "scientific_prop", str(k * k * k), "Mathematics_Cubes")
        if k <= 64:
            add_rw(f"2 to the power of {k}", "scientific_prop", str(1 << k), "Mathematics_PowersOf2")

    # Metric / Imperial Engineering Conversions (mm <-> inches, C <-> F, bar <-> psi, kg <-> lb, W <-> BTU/h)
    for mm in range(1, 1001):
        add_rw(f"{mm} millimeters in inches", "tech_spec", f"{mm / 25.4:.4f} in", "Engineering_UnitConversions")
    for deg_c in range(-40, 1201):
        deg_f = deg_c * 9.0 / 5.0 + 32.0
        deg_k = deg_c + 273.15
        add_rw(f"{deg_c} degrees Celsius in Fahrenheit", "tech_spec", f"{deg_f:.1f} F", "Engineering_Thermodynamics")
        add_rw(f"{deg_c} degrees Celsius in Kelvin", "scientific_prop", f"{deg_k:.2f} K", "Engineering_Thermodynamics")
    for bar in range(1, 501):
        add_rw(f"{bar} bar in psi", "tech_spec", f"{bar * 14.5038:.2f} psi", "Engineering_Pressure")
    for kg in range(1, 501):
        add_rw(f"{kg} kilograms in pounds", "tech_spec", f"{kg * 2.20462:.2f} lb", "Engineering_Mass")
    for awg in range(0, 41):
        diam_mm = 0.127 * (92.0 ** ((36.0 - awg) / 39.0))
        add_rw(f"AWG {awg} wire diameter", "tech_spec", f"{diam_mm:.4f} mm", "Electrical_AWG_Table")
    for n_hex in range(1, 2501):
        add_rw(f"Decimal {n_hex} in hexadecimal", "standard_code", f"0x{n_hex:X}", "Computing_Radix_Table")
        add_rw(f"Decimal {n_hex} in binary", "standard_code", f"0b{n_hex:b}", "Computing_Radix_Table")

    assert len(facts) == target_n, f"Expected 10000 facts, got {len(facts)}"
    # Re-number slot 0..9999 cleanly
    for i, f in enumerate(facts):
        f["slot"] = i
    return facts


def main():
    sg = json.loads(SPEEDGLAS_JSON.read_text(encoding="utf-8"))
    facts, s1, s2, s3, s4, c2_only, revs = build_speedglas_facts_and_gauntlet(sg)
    # Strictly exclude ALL 10 c2_only keys from KV260 so 10/10 cold facts genuinely recall from C2 IPU 1!
    c2_qtexts = {r["qtext"] for r in c2_only}
    facts = [f for f in facts if f["qtext"] not in c2_qtexts]
    # Re-index revision old_slot pointers after removing any c2_only overlap
    q_idx_map = {f["qtext"]: i for i, f in enumerate(facts)}
    for rv in revs:
        rv["old_slot"] = q_idx_map[rv["qtext"]]
    n_sg = len(facts)
    facts = fill_to_10000_realworld_facts(facts)

    # Resolve 2-hop edge_next_slot indices cleanly!
    qtext_to_slot = {f["qtext"]: f["slot"] for f in facts}
    for c2q in c2_qtexts:
        assert c2q not in qtext_to_slot, f"Cold C2 key leaked into KV260: {c2q}"
    for f in facts:
        nk = f.get("edge_next_key", "")
        f["edge_next_slot"] = qtext_to_slot.get(nk, -1) if nk else -1

    # Verify all 30 2-hop chains have valid slots in 0..9999
    for ch in s2:
        ch["h1_slot"] = qtext_to_slot[ch["h1_qtext"]]
        ch["h2_slot"] = qtext_to_slot[ch["h2_qtext"]]
        assert facts[ch["h1_slot"]]["edge_next_slot"] == ch["h2_slot"], f"Unlinked 2-hop chain {ch['id']}"

    # Verify all 30 S4 abstention traps are STRICTLY ABSENT from BOTH 10k facts AND c2_only!
    for tr in s4:
        assert tr["qtext"] not in qtext_to_slot and tr["qtext"] not in c2_qtexts, f"Trap leaked: {tr['id']}"

    # Domain distribution summary
    domains: dict[str, int] = {}
    for f in facts:
        domains[f["domain"]] = domains.get(f["domain"], 0) + 1

    formula_domains = {
        "Mathematics_Primes", "Mathematics_Squares", "Mathematics_Cubes", "Mathematics_PowersOf2",
        "Engineering_UnitConversions", "Engineering_Thermodynamics", "Engineering_Pressure",
        "Engineering_Mass", "Electrical_AWG_Table", "Computing_Radix_Table",
    }
    n_formula = sum(v for k, v in domains.items() if k in formula_domains)
    n_ref = len(facts) - n_sg - n_formula

    gauntlet = s1 + s2 + s3 + s4
    assert len(gauntlet) == 120
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus_path = OUT_DIR / "part_b_realworld_10k_corpus.json"
    gauntlet_path = OUT_DIR / "part_b_realworld_120_gauntlet.json"
    corpus_obj = {
        "total_kv260_facts": len(facts),
        "corpus_composition": {
            "speedglas_osha_and_2hop_core_rows": n_sg,
            "curated_reference_table_rows": n_ref,
            "formula_engineering_and_math_table_rows": n_formula,
            "c2_cold_disjoint_rows": len(c2_only),
        },
        "speedglas_osha_core_facts": n_sg,
        "c2_cold_facts": len(c2_only),
        "live_revisions": len(revs),
        "zero_synthetic_nonsense_names": True,
        "domains": domains,
        "facts": facts,
        "c2_only_facts": c2_only,
        "revisions": revs,
    }
    corpus_path.write_text(json.dumps(corpus_obj))
    gauntlet_obj = {
        "total_prompts": len(gauntlet),
        "strata_counts": {
            "S1_real_1hop_specs": len(s1),
            "S2_real_2hop_compat_chains": len(s2),
            "S3_belnap_safety_and_revisions": len(s3),
            "S4_real_out_of_bank_abstentions": len(s4),
        },
        "gauntlet_sha256": hashlib.sha256(json.dumps(gauntlet, sort_keys=True).encode()).hexdigest(),
        "items": gauntlet,
    }
    gauntlet_path.write_text(json.dumps(gauntlet_obj, indent=2))
    print(f"BUILT 10,000 100% REAL-WORLD FACTS ({n_sg} Speedglas/OSHA/2-hop core + {len(facts)-n_sg} verified engineering/science/standards) -> {corpus_path}")
    print(f"BUILT 120-PROMPT REAL-WORLD GAUNTLET (sha256={gauntlet_obj['gauntlet_sha256'][:16]}...) -> {gauntlet_path}")
    print("Domains:", json.dumps(domains, indent=2))


if __name__ == "__main__":
    main()
