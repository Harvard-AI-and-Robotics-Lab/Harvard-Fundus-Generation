#!/usr/bin/env bash
# launch_ckpt.sh : launch_clip_arm.sh with the gradient-checkpointing copy of the training code (clip_fc/code_ckpt; identical maths, ~14 GB per
# GPU instead of ~45 GB) so that ranks fit on cards shared with other users. Env: R, CSV, EP, WU, EV, GPUS, MASTER_PORT.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
O=$WORK/downstream/fm_syn_outputs/$R; mkdir -p $O $WORK/downstream/fm_syn/tmp
cd $WORK/external/harvard_eye_fm  # training code with gradient checkpointing (see README, External code)
export TMPDIR=$WORK/downstream/fm_syn/tmp TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=$GPUS GRAD_CKPT=1
N=$(echo $CUDA_VISIBLE_DEVICES | tr , "\n" | wc -l)
RES=""; [ -f $O/last.pt ] && RES="--resume auto"
$TORCHRUN --nproc_per_node=$N --master_port=${MASTER_PORT:-29751} \
  scripts/train.py --config configs/clip/harvard_eye_clip_note_demo_domain.yaml $RES \
  experiment.name=$R experiment.output_dir=$O training.epochs=$EP training.scheduler.warmup_epochs=${WU:-2} training.eval_every=${EV:-1} \
  data.image_dir=$WORK/data/real_images data.metadata_csv=$CSV distributed.find_unused_parameters=false \
  training.batch_size=32 logging.use_wandb=false distributed.timeout_minutes=120 >> $O/nohup.out 2>&1
