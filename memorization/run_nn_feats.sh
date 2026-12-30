#!/usr/bin/env bash
# Features for the memorization analysis: synthetic photographs on one GPU, training photographs in two halves on two more.
# usage: run_nn_feats.sh <gpu_syn> <gpu_train_a> <gpu_train_b>
source "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"; cd "$WORK/downstream/addexp" || exit 1; mkdir -p logs; export OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=$1 $PY "$REPO/memorization/nn_feats.py" syn > logs/feat_syn.log 2>&1 &
CUDA_VISIBLE_DEVICES=$2 $PY "$REPO/memorization/nn_feats.py" train 0 2 > logs/feat_train_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=$3 $PY "$REPO/memorization/nn_feats.py" train 1 2 > logs/feat_train_1.log 2>&1 &
wait; grep -h FEATS_DONE logs/feat_*.log
