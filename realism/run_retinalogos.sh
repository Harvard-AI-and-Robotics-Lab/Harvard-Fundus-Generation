#!/bin/bash
# RetinaLogos (released checkpoint, repo inference settings: 50 steps, cfg 4, 512x512) on the 9,318 test captions, then the realism panel.
# One single-GPU process per caption shard (the repo's multi-GPU mode puts the text encoder on cuda:0 in every rank and fails).
. "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
cd $WORK/eval/ext_baselines/retina-text2cfp/codes  # clone of the RetinaLogos repository (see README, External code)
for s in 0 1 2 3 4 5 6; do
  PYTHONPATH=../../pydeps CUDA_VISIBLE_DEVICES=$((s+1)) $PY sample_from_seeds_multigpus.py --id s$s --ckpt ../../retinalogos_ckpt/stage3_checkpoints7 --image_save_path ../../gen_retinalogos/shard$s/ --caption_path ../../shards/cap_$s --seeds $((42+s*10000)) --num_sampling_steps 50 --samples_per_caption 1 --resolution 512:512x512 --time_shifting_factor 1.0 --num_gpus 1 > ../../shards/log_$s 2>&1 &
done; wait
cd ../..; n=$(ls gen_retinalogos/shard*/*/images/*.png | wc -l); echo "images $n"; [ "$n" = 9318 ] || exit 1
CUDA_VISIBLE_DEVICES=1 $PY $REPO/realism/score_ext.py retinalogos "gen_retinalogos/shard*/*/images/*.png" && echo ALL_DONE
