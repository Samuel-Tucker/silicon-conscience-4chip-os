#!/usr/bin/env bash
# Polite <=90s Graphcore GC-C2 IPU 1 (dev=1 ONLY) burst server wrapper via cardlock.sh
set -euo pipefail
source ~/c2/cardlock.sh
MAX_SECS="${1:-85}"
PORT="${2:-8762}"
cd ~/c2/c2_1m_facts

# Locate Poplar SDK enable.sh
for f in /opt/poplar*/enable.sh ~/poplar*/enable.sh /usr/local/poplar*/enable.sh /opt/gc/poplar*/enable.sh; do
  if [ -f "$f" ]; then source "$f"; break; fi
done

card_claim moonshot12 1500
trap 'card_release' EXIT
./c2_bincam_1m_burst_srv 1 "$PORT" "$MAX_SECS" c2_bincam_1m_d1.popef bincam_1m_bank.bin
