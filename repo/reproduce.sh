#!/usr/bin/env bash
# Reproduces every result and figure (~5 minutes on one CPU core). Run from the repo root.
set -e
python experiments.py all     # -> results/*.json and models/*.json
python make_figures.py        # -> results/fig_*.png
python demo.py --episodes 3   # live demo using the freshly trained agents
