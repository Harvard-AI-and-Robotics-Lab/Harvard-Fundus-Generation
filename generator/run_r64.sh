#!/usr/bin/env bash
# run_r64.sh : replacement for SimpleTuner st_r64 with the new trainer. 256 px latents, LoRA rank 64, arm both, 106k steps x global batch 24 (same as st_r64).
# Phase 1: GPU 1 only, batch 24. Phase 2 (after both_r32 finishes): resume at the next save on GPUs 1,2 with batch 12 each (same global batch and data order).
. "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
cd $REPO/generator; mkdir -p $WORK/logs; LD=$WORK/logs; L=$LD/full_both_r64_256; O=$WORK/runs/fc_full/both_r64_256/
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=1 nice -n 19 $PY prep_full.py latents 256 > $LD/full_latents_256.log 2>&1; grep -q LATENTS_DONE $LD/full_latents_256.log || { echo "latents256 failed $(date)" >> $L.pipe.log; exit 1; }
ARGS="--rank 64 --latents latents_256.npy --steps 106000 --out $O"
echo "phase1 start GPU1 bs24 $(date)" >> $L.pipe.log
CUDA_VISIBLE_DEVICES=1 nice -n 19 $TORCHRUN --nproc_per_node 1 --master_port 29614 train_full.py $ARGS --bs 24 >> $L.train.log 2>&1 &
TP=$!
until grep -q "^train rc=" $LD/full_both_r32.pipe.log 2>/dev/null; do kill -0 $TP 2>/dev/null || { echo "phase1 ended rc? $(date)" >> $L.pipe.log; exit 0; }; sleep 120; done
n0=$(grep -c "^saved" $L.train.log); until [ $(grep -c "^saved" $L.train.log) -gt $n0 ]; do kill -0 $TP 2>/dev/null || exit 0; sleep 30; done; sleep 20
kill -TERM $TP; while pgrep -f "master_port 29614" >/dev/null; do sleep 5; done
echo "phase2 resume GPUs 1,2 bs12 after $(grep "^saved" $L.train.log | tail -1) $(date)" >> $L.pipe.log
CUDA_VISIBLE_DEVICES=1,2 nice -n 19 $TORCHRUN --nproc_per_node 2 --master_port 29614 train_full.py $ARGS --bs 12 >> $L.train.log 2>&1
echo "train rc=$? $(date)" >> $L.pipe.log
