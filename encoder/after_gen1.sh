#!/usr/bin/env bash
# after_gen1.sh : when the 6 generation shards are done -> training table -> CLIP arm 'real 1% + 300k synthetic' on 4 GPUs (same recipe as the
# real-1% control harvard-eye-clip-real1; 25 epochs x 2,388 batches = 59,700 steps vs 58,500 for the control) -> linear probe of the 4 snapshots
# (epochs 6/12/19/25, i.e. the same fractions of training as 325/650/975/1300) on 9 public datasets. Stops if STOP exists.
. "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
W=$WORK/downstream/clip_fc; mkdir -p $W/logs $W/enc; cd $W; P=$WORK/downstream/fm_syn/post; E=$REPO/encoder; L=$W/logs/pipe.log
export R=harvard-eye-clip-real1-fcsyn CSV=$W/B1fc_real_plus_syn.csv EP=25 WU=3 EV=5 MASTER_PORT=29771; SNAP="6 12 19 25"; O=$WORK/downstream/fm_syn_outputs/$R
until [ "$(grep -l GEN_DONE logs/gen_?.log 2>/dev/null | wc -l)" -ge 6 ]; do [ -f STOP ] && exit; sleep 300; done; echo "GEN_ALL_DONE $(ls both_r64_256 | wc -l) $(date)" >> $L
$PY $E/build_csv1.py >> $L 2>&1 || exit 1
pick(){ nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>50000{print $2, $1}' | sort -rn | head -4 | cut -d' ' -f2 | sort -n | paste -sd,; }
for try in $(seq 40); do [ -f STOP ] && exit
  until G=$(pick); [ "$(echo $G | tr , '\n' | grep -c .)" -eq 4 ]; do [ -f STOP ] && exit; sleep 300; done
  export GPUS=$G; echo "$(date) start $R on GPU $G (try $try)" >> $L
  ps -u $USER -o args= | grep -q "[s]nap_encoders.sh $R" || setsid nohup bash $P/snap_encoders.sh $R $SNAP > $W/logs/snap1.log 2>&1 < /dev/null &
  bash $P/launch_clip_arm.sh; rc=$?; echo "$(date) end $R rc=$rc" >> $L; grep -q "Epoch $EP/$EP" $O/train.log 2>/dev/null && break; sleep 600
done
sleep 400
for e in $SNAP; do ln -sf $O/enc_ep$e.pth enc/$R-ep$e.pth; done
for e in 6 12 19 25; do G1=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -rn | head -1 | cut -d, -f1)
  CUDA_VISIBLE_DEVICES=$G1 FM_ENC_DIR=$W/enc FM_RESULTS=$W/results $PY $E/run_eval.py linprobe.py --model $R-ep$e --datasets APTOS2019,DDR,IDRID,MESSIDOR2,Glaucoma_fundus,PAPILA,LAG,JSIEC,Retina > logs/lp_fcsyn_ep$e.log 2>&1; echo "$(date) LP ep$e rc=$?" >> $L; done
echo "ALL_DONE $(date)" >> $L
