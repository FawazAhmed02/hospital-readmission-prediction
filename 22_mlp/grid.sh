#!/bin/zsh
# MLP tuning grid (each config ~3-5 min on the M4 GPU). Results land in 22_mlp/features_<tag>/results.json
cd "$(dirname $0)/.."
run() { env MLP_TAG=$1 MLP_H1=$2 MLP_H2=$3 MLP_DROP=$4 MLP_LR=$5 MLP_WD=$6 MLP_SEEDS=$7 .venv/bin/python -W ignore 22_mlp/train.py > 22_mlp/log_$1.txt 2>&1; tail -1 22_mlp/log_$1.txt; }
run _wide     512 256 0.3 1e-3 1e-4 3
run _drop50   256 128 0.5 1e-3 1e-4 3
run _lr3e4    256 128 0.3 3e-4 1e-4 3
run _wd1e3    256 128 0.3 1e-3 1e-3 3
run _small    128  64 0.3 1e-3 1e-4 3
