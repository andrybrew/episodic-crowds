#!/usr/bin/env bash
# Analyses for "Broadcast from the Silos" (Social Movement Studies submission). Needs only data/post_ids.csv.
set -e
cd "$(dirname "$0")/code/silos"
for s in f0_load f1_segregation f1b_null_comparison f1c_replies_add f2_stratum_authorship f2b_stratum_attention \
         f3_stratum_nulls f3b_stratum_pools f4_network_position f4b_network_figure f5_uptake f5b_audience_lockin f6_figures; do
  echo "== $s"; python3 "$s.py"
done
