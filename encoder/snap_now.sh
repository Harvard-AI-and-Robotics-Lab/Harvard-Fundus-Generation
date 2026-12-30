#!/usr/bin/env bash
# snap_now.sh <run> <epoch...> : as soon as "epoch N train done" is logged, strip last.pt -> enc_epN.pth (vision backbone); refuses a checkpoint of another epoch.
. "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
R=$1; shift; O=$WORK/downstream/fm_syn_outputs/$R
for e in "$@"; do until grep -q "epoch $e train done" $O/train*.log 2>/dev/null; do sleep 3; done
  $PY -c "
import torch
ck=torch.load('$O/last.pt',map_location='cpu',weights_only=False); assert ck['epoch'] in ($e-1,$e), ck['epoch']; sd=ck['model']; p='vision_encoder.backbone.'
sd={k[len(p):]:v for k,v in sd.items() if k.startswith(p)}; torch.save(sd,'$O/enc_ep$e.pth.tmp'); print('ep$e', len(sd), 'ckpt epoch', ck['epoch'])" && mv $O/enc_ep$e.pth.tmp $O/enc_ep$e.pth; done
