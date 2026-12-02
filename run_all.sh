#!/usr/bin/env bash
# Full pipeline. Needs data/raw/posts_raw.csv (see README). Intermediate files go to work/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work outputs/figures
cd work
for s in b0_prep b1_actors b2_rq1 b3_rq2 c1_episodic c2_decay_figs c4_anchor_net d1_robust d2_fig2; do
  echo "== $s"; python ../code/$s.py
done
cd ../code && echo "== c3_validation" && python c3_validation.py
