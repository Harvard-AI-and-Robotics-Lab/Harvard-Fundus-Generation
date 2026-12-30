#!/usr/bin/env bash
# shard.sh K N : generate shard K of N of syn300k.parquet with both_r64_256; waits for a GPU with 24 GB free, retries after failures. Resumable.
. "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
mkdir -p $WORK/downstream/clip_fc/logs; cd $WORK/downstream/clip_fc; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
free_gpu(){ nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>24000{print $2, $1}' | sort -rn | head -1 | cut -d' ' -f2; }
until grep -q GEN_DONE logs/gen_$1.log 2>/dev/null; do [ -f STOP ] && exit; G=$(free_gpu); if [ -z "$G" ]; then sleep 300; continue; fi
  CUDA_VISIBLE_DEVICES=$G nice -n 19 $PY $REPO/synthesis/gen_syn.py --run both_r64_256 --step 106000 --shard $1 --nshards $2 --bs 16 > logs/gen_$1.log 2>&1 || sleep 120
done; echo "shard $1 done $(date)" >> logs/pipe.log
