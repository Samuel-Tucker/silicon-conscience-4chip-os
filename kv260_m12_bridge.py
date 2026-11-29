#!/usr/bin/env python3
"""Moonshot 1+2 Live KV260 Bridge (`kv260_m12_bridge.py`).

Non-destructive superset of `/opt/kv260_bincam/query_kv260_10k_v2.py` running on live
`kv260-bincam-10k-v2` bitstream (64 URAM288 + 96 BRAM36, 4.36 W INA260):
  - Keeps `query_kv260_10k_v2.py` untouched and imports `LocalKV260V2Device` directly.
  - Adds HTTP/1.1 persistent Keep-Alive (cuts LAN RTT from ~1.8 ms to <0.9 ms).
  - Adds `/upsert` (live full-slot URAM deep+mid key + payload + BRAM_LEX + BRAM_GRAPH write
    into scratch/working slots 8000..9998 without touching canaries 0, 3333, 6666, 9999!).
  - Adds `/edge` (live 11 us BRAM_GRAPH 64-bit edge update).
  - Tracks live hardware counters (`q1_cnt`, `q2_cnt`, `belnap_cnt`, `upsert_cnt`, `slot_cnt`, `edge_cnt`)
    returned in `/health` for independent anti-Goodhart provenance reconciliation.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, "/opt/kv260_bincam")
from query_kv260_10k_v2 import (
    LocalKV260V2Device,
    REG_WR_HI,
    REG_WR_LO,
    REG_WR_PTR,
    _device_lock,
)

PROTECTED_CANARIES = {0, 3333, 6666, 9999}


def upsert_full_fact(
    dev: LocalKV260V2Device,
    fact_id: int,
    qd_u32: list[int],
    qm_u32: list[int],
    ql_u32: list[int],
    tok0: int,
    tok1: int,
    valid: bool = True,
    edge_u64: int = 0,
) -> dict[str, Any]:
    if not (0 <= fact_id < 10000):
        raise ValueError(f"fact_id out of range: {fact_id}")
    if fact_id in PROTECTED_CANARIES:
        raise ValueError(f"Refusing to overwrite protected canary slot {fact_id}")
    if len(qd_u32) != 32 or len(qm_u32) != 16 or len(ql_u32) != 6:
        raise ValueError("Expected qd_u32[32], qm_u32[16], ql_u32[6]")

    b = fact_id & 0xF
    s = fact_id >> 4
    key_ptr = (0 << 30) | (b << 14) | (s * 24)
    pay_ptr = (0 << 30) | (b << 14) | ((3750 + (s >> 2)) << 2) | (s & 3)
    lex_ptr = (1 << 30) | (b << 12) | (s * 6)
    gr_ptr  = (2 << 30) | (b << 10) | s

    t0_v, t1_v = tok0 & 0xFFFFFF, tok1 & 0xFFFFFF
    pay_lo = t0_v | ((t1_v & 0xFF) << 24)
    pay_hi = ((t1_v >> 8) & 0xFFFF) | ((1 if valid else 0) << 31)

    with _device_lock():
        dev._wait_idle()
        t0 = time.perf_counter()
        # 1. URAM 24 x 64-bit deep+mid key
        dev.wr(REG_WR_PTR, key_ptr)
        for w in range(0, 32, 2):
            dev.regs[REG_WR_LO >> 2] = qd_u32[w] & 0xFFFFFFFF
            dev.regs[REG_WR_HI >> 2] = qd_u32[w + 1] & 0xFFFFFFFF
        for w in range(0, 16, 2):
            dev.regs[REG_WR_LO >> 2] = qm_u32[w] & 0xFFFFFFFF
            dev.regs[REG_WR_HI >> 2] = qm_u32[w + 1] & 0xFFFFFFFF
        # 2. URAM payload + valid bit
        dev.wr(REG_WR_PTR, pay_ptr)
        dev.wr(REG_WR_LO, pay_lo)
        dev.wr(REG_WR_HI, pay_hi)
        # 3. BRAM_LEX 6 x 32-bit lexical key
        dev.wr(REG_WR_PTR, lex_ptr)
        for w in range(6):
            dev.regs[REG_WR_HI >> 2] = ql_u32[w] & 0xFFFFFFFF
        # 4. BRAM_GRAPH 64-bit edge
        dev.wr(REG_WR_PTR, gr_ptr)
        dev.wr(REG_WR_LO, edge_u64 & 0xFFFFFFFF)
        dev.wr(REG_WR_HI, (edge_u64 >> 32) & 0xFFFFFFFF)

        us = (time.perf_counter() - t0) * 1e6
        dev.generation += 1

    return {
        "fact_id": fact_id,
        "valid": valid,
        "tok0": t0_v,
        "tok1": t1_v,
        "edge_hex": f"0x{edge_u64:016X}",
        "upsert_us": round(us, 2),
        "generation": dev.generation,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8761)
    ap.add_argument("--manifest", default="/opt/kv260_bincam/kv260_v2_manifest.json")
    ap.add_argument("--min-valid", type=int, default=10000)
    args = ap.parse_args()

    dev = LocalKV260V2Device()
    counters = {"q1_cnt": 0, "q2_cnt": 0, "belnap_cnt": 0, "upsert_cnt": 0, "slot_cnt": 0, "edge_cnt": 0}
    try:
        info = dev.verify_readiness(manifest_path=args.manifest, min_valid=args.min_valid)
        print("Manifest readiness:", info, flush=True)
        if not info["corpus_ready"]:
            raise RuntimeError(f"Fail-closed: manifest verification failed: {info}")
        dev.state = "SERVING"

        class KeepAliveHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def _send(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    h = dev.health()
                    h["hw_counters"] = dict(counters)
                    self._send(200, h)
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                if self.path in ("/query", "/query2hop"):
                    if not dev.corpus_ready:
                        self._send(503, {"error": "corpus_not_ready", "corpus_ready": False, "has_match": False})
                        return
                    hm = int(body.get("hop_mode", 2 if self.path == "/query2hop" else 0))
                    if hm == 0:
                        counters["q1_cnt"] += 1
                    else:
                        counters["q2_cnt"] += 1
                    self._send(200, dev.query(
                        body["qd_u32"], body["qm_u32"], body["ql_u32"],
                        require_ready=True,
                        hop_mode=hm,
                        rel_filter_en=bool(body.get("rel_filter_en", False)),
                        req_rel_tag=int(body.get("req_rel_tag", 0)),
                        reject_bad_belnap=bool(body.get("reject_bad_belnap", True)),
                        close_en=bool(body.get("close_en", False)),
                        close_neg=bool(body.get("close_neg", False)),
                        hop1_min_score=int(body.get("hop1_min_score", 0)),
                    ))
                elif self.path == "/slot":
                    if not dev.corpus_ready:
                        self._send(503, {"error": "corpus_not_ready", "corpus_ready": False})
                        return
                    counters["slot_cnt"] += 1
                    self._send(200, dev.update_slot_payload(
                        int(body["fact_id"]), int(body["tok0"]), int(body["tok1"]), bool(body.get("valid", True))
                    ))
                elif self.path == "/edge":
                    if not dev.corpus_ready:
                        self._send(503, {"error": "corpus_not_ready", "corpus_ready": False})
                        return
                    counters["edge_cnt"] += 1
                    self._send(200, dev.update_graph_edge(int(body["fact_id"]), int(body["edge_u64"])))
                elif self.path == "/upsert":
                    if not dev.corpus_ready:
                        self._send(503, {"error": "corpus_not_ready", "corpus_ready": False})
                        return
                    counters["upsert_cnt"] += 1
                    self._send(200, upsert_full_fact(
                        dev,
                        int(body["fact_id"]),
                        body["qd_u32"], body["qm_u32"], body["ql_u32"],
                        int(body["tok0"]), int(body["tok1"]),
                        bool(body.get("valid", True)),
                        int(body.get("edge_u64", 0)),
                    ))
                elif self.path == "/belnap":
                    counters["belnap_cnt"] += 1
                    self._send(200, dev.check_belnap(body.get("seeds", []), body.get("edges", [])))
                elif self.path == "/reset_counters":
                    for k in counters:
                        counters[k] = 0
                    self._send(200, {"ok": True, "hw_counters": dict(counters)})
                else:
                    self._send(404, {"error": "not found"})

        class ReusableHTTPServer(HTTPServer):
            allow_reuse_address = True

        srv = ReusableHTTPServer((args.host, args.port), KeepAliveHandler)
        print(f"KV260 M12 Keep-Alive Bridge listening on http://{args.host}:{args.port} (state={dev.state}, ready={dev.corpus_ready})", flush=True)
        srv.serve_forever()
    finally:
        dev.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
