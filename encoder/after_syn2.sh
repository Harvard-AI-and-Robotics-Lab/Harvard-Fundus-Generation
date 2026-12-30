#!/usr/bin/env bash
# after_syn.sh : CLIP trained on the 300,000 r64 synthetic images only (table B1fc_synonly.csv; no real training image; the 2,000 real
# validation rows are kept for the val-loss curve only). Same recipe and step budget as the other arms: 25 epochs x 2,343 batches = 58,575 steps,
# snapshots after epochs 6/12/19/25. Then linear probes: the 9 public datasets, RFMiD and OUWFD. Honours clip_fc/STOP. Log logs/pipe_synonly.log.
. "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
W=$WORK/downstream/clip_fc; mkdir -p $W/logs $W/enc; cd $W; P=$WORK/downstream/fm_syn/post; E=$REPO/encoder; L=$W/logs/pipe_synonly.log
export R=harvard-eye-clip-fcsyn-only CSV=$W/B1fc_synonly.csv EP=25 WU=3 EV=5 MASTER_PORT=29773; SNAP="6 12 19 25"; O=$WORK/downstream/fm_syn_outputs/$R
FIX=${FIXGPU:-3,5,6,7}
for try in $(seq 40); do [ -f STOP ] && exit
  G=$FIX
  export GPUS=$G; echo "$(date) start $R on GPU $G (try $try)" >> $L
  ps -u $USER -o args= | grep -q "[s]nap_encoders.sh $R " || setsid nohup bash $P/snap_encoders.sh $R $SNAP > $W/logs/snap_synonly.log 2>&1 < /dev/null &
  bash $E/launch_ckpt.sh; rc=$?; echo "$(date) end $R rc=$rc" >> $L; grep -q "Epoch $EP/$EP" $O/train.log 2>/dev/null && break; sleep 600
done
sleep 400
N=$WORK/downstream/newpub; mkdir -p $N/enc
for e in $SNAP; do ln -sf $O/enc_ep$e.pth enc/$R-ep$e.pth; ln -sf $O/enc_ep$e.pth $N/enc/$R-ep$e.pth; done
for e in $SNAP; do G1=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -rn | head -1 | cut -d, -f1)
  CUDA_VISIBLE_DEVICES=$G1 FM_ENC_DIR=$W/enc FM_RESULTS=$W/results $PY $E/run_eval.py linprobe.py --model $R-ep$e --datasets APTOS2019,DDR,IDRID,MESSIDOR2,Glaucoma_fundus,PAPILA,LAG,JSIEC,Retina > logs/lp_synonly_ep$e.log 2>&1; echo "$(date) LP ep$e rc=$?" >> $L
  (cd $N && CUDA_VISIBLE_DEVICES=$G1 FM_ENC_DIR=$N/enc HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 $PY $E/probe.py $R-ep$e >> $N/synonly.log 2>&1); echo "$(date) newpub ep$e rc=$?" >> $L; done
echo "ALL_DONE $(date)" >> $L
