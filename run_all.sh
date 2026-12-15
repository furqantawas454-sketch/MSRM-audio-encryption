#!/bin/sh
# Runs every script in order. Raw downloads must be in ../audio_raw (see README) for step 01;
# the processed test set is already included in audio/.
set -e
python 00_quick_check.py
[ -d ../audio_raw ] && python 01_prepare_audio.py || echo "skipping 01 (audio/ already prepared)"
for s in 02_dynamics 03_bifurcation 04_lyapunov 05_complexity 06_butterfly 07_encrypt_and_plots 08_statistics 09_differential_key 10_attacks_robustness 11_speed 12_testset_table 13_numbers; do
  echo "== $s"; python $s.py
done
