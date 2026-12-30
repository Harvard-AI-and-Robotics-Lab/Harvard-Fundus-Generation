#!/usr/bin/env bash
# Finding extraction for all unique one-eye notes: one process, lowest CPU priority.
. "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
W=$WORK/labels/find_extract; mkdir -p $W/logs; cd $W
P=$PY
[ -f all_notes.jsonl ] || $P - <<'PY'
import pandas as pd, json, os
d = pd.read_parquet("unique_notes.parquet").reset_index(drop=True)
with open("all_notes.jsonl", "w") as f:
    for i, r in enumerate(d.itertuples(index=False)):
        f.write(json.dumps({"id": i, "disc": r.disc, "macula": r.macula, "vessels": r.vessels, "periph": r.periph, "n_images": int(r.n_images)}) + "\n")
os.chmod("all_notes.jsonl", 0o600); print("notes", len(d))
PY
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | head -3 | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
D=${QWEN_DIR:-$WORK/models/Qwen3-8B}  # local copy of Qwen3-8B; run in the vLLM environment
echo "gpu $G $(date)" >> logs/full.log
nice -n 19 $PY $REPO/extraction/extract_final.py --mem 0.27 --model $D --inp all_notes.jsonl --out findings_all.jsonl >> logs/full.log 2>&1; echo "rc=$? $(date)" >> logs/full.log
