#!/usr/bin/env bash
# after_r10.sh : CLIP arm 'Real 59K + 300k HFG synthetic' (C10_real.csv + syn300k; same recipe and number of steps as harvard-eye-clip-real10:
# 21 epochs x 359k images = 130 epochs x 59k) on 4 GPUs -> snapshots -> linear probe on 9 public datasets. Stops if STOP exists.
. "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
W=$WORK/downstream/clip_fc; mkdir -p $W/logs $W/enc; cd $W; P=$WORK/downstream/fm_syn/post; E=$REPO/encoder; L=$W/logs/pipe_r10.log
export R=harvard-eye-clip-real10-fcsyn CSV=$W/B10fc_real_plus_syn.csv EP=21 WU=3 EV=7 MASTER_PORT=29773; SNAP="5 11 16 21"; O=$WORK/downstream/fm_syn_outputs/$R
[ -f $CSV ] || $PY $E/build_csv.py >> $L 2>&1 || exit 1
pick(){ nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>50000{print $2, $1}' | sort -rn | head -4 | cut -d' ' -f2 | sort -n | paste -sd,; }
for try in $(seq 40); do [ -f STOP ] && exit
  until G=$(pick); [ "$(echo $G | tr , '\n' | grep -c .)" -eq 4 ]; do [ -f STOP ] && exit; sleep 300; done
  export GPUS=$G; echo "$(date) start $R on GPU $G (try $try)" >> $L
  ps -u $USER -o args= | grep -q "[s]nap_encoders.sh $R" || setsid nohup bash $P/snap_encoders.sh $R $SNAP > $W/logs/snap_r10.log 2>&1 < /dev/null &
  bash $P/launch_clip_arm.sh; rc=$?; echo "$(date) end $R rc=$rc" >> $L; grep -q "Epoch $EP/$EP" $O/train*.log 2>/dev/null && break; sleep 600
done
sleep 400
for e in $SNAP; do ln -sf $O/enc_ep$e.pth enc/$R-ep$e.pth; done
for e in 21 16 11 5; do G1=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -rn | head -1 | cut -d, -f1)
  CUDA_VISIBLE_DEVICES=$G1 FM_ENC_DIR=$W/enc FM_RESULTS=$W/results $PY $E/run_eval.py linprobe.py --model $R-ep$e --datasets APTOS2019,DDR,IDRID,MESSIDOR2,Glaucoma_fundus,PAPILA,LAG,JSIEC,Retina > logs/lp_r10fc_ep$e.log 2>&1; echo "$(date) LP ep$e rc=$?" >> $L; done
echo "ALL_DONE $(date)" >> $L
