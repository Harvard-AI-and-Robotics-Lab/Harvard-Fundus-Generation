#!/usr/bin/env bash
# shard_gpu.sh K N GPU : generate shard K of N of syn300k.parquet with both_r64_256 on the given GPU; retries after failures; resumable; stops if STOP exists.
. "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
mkdir -p $WORK/downstream/clip_fc/logs; cd $WORK/downstream/clip_fc; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q GEN_DONE logs/gen_$1.log 2>/dev/null; do [ -f STOP ] && exit
  CUDA_VISIBLE_DEVICES=$3 nice -n 19 $PY $REPO/synthesis/gen_syn.py --run both_r64_256 --step 106000 --shard $1 --nshards $2 --bs 16 > logs/gen_$1.log 2>&1 || sleep 300
done; echo "shard $1 done $(date)" >> logs/pipe.log
