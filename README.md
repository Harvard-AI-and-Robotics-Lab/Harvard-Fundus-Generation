# Harvard Fundus Generation

Stable Diffusion 3.5 Medium with a LoRA, conditioned on a text prompt and on the status of 22 findings extracted from examination notes, released in two versions: 256 x 256 px and 512 x 512 px; evaluation of realism and finding fidelity (256 px version); and pretraining of an EVA02-CLIP vision encoder on 300,000 synthetic photographs.

This repository contains the code for every step, the aggregate results, and 50 example synthetic photographs with their prompts (`examples/`).

## Model weights

The weights are at https://huggingface.co/harvardairobotics/Harvard-Fundus-Generation in two versions. Each folder holds the checkpoint as read by the code and the same tensors in safetensors format.

| Version | Folder | Checkpoint | LoRA rank | Steps | Trained with | Generate with |
|---|---|---|---|---|---|---|
| 256 x 256 px (evaluated in the paper) | `256px/` | `ckpt_106000.pt` | 64 | 106,000 | `generator/run_r64.sh` | `synthesis/gen_syn.py --run both_r64_256 --step 106000` |
| 512 x 512 px | `512px/` | `ckpt_34000.pt` | 32 | 34,000 | `generator/train_full.py` with its defaults, after `prep_full.py latents` | `synthesis/gen_syn.py --run both_r32 --step 34000 --rank 32 --res 512` |

Place each checkpoint under `WORK/runs/fc_full/<run>/`, that is `both_r64_256/` or `both_r32/`. All results in this repository are for the 256 px version.

## Layout

| Folder | Step | Files |
|---|---|---|
| `extraction/` | Status of the 22 findings from examination notes with a local language model (two passes, per note field) | `extract_final.py` (instructions and worked examples), `run_full.sh`, `image_labels.py` (note status to photograph), `summ_all.py` |
| `generator/` | Training table, prompts and latents; LoRA training; paired sampling | `prep_full.py`, `train_full.py`, `run_r64.sh` (the run used), `sample_full.py`, `common.py` |
| `synthesis/` | The 300,000 synthetic photographs | `build_list.py`, `gen_syn.py`, `shard.sh`, `shard_gpu.sh` |
| `realism/` | One image per held-out test record from our model, the original SD 3.5 and RetinaLogos; samples from SynFundus-1M and Medfusion; FID, KID, precision and recall, overall and by camera type | `build_test.py`, `gen_test.py`, `resd_gen.py`, `run_retinalogos.sh`, `synfundus_sample.py`, `medfusion/`, `score_ext.py`, `score_split.py` |
| `fidelity/` | Finding classifier (22 logistic heads on frozen features of the Real 60K encoder) on real test photographs and on the synthetic photographs | `build2.py`, `feats2.py`, `score2.py`, `classify.py` |
| `encoder/` | Training tables and launchers for the EVA02-CLIP pretraining arms, linear probing on RFMiD and OUWFD, bootstrap intervals | `build_csv.py`, `build_csv1.py`, `after_gen1.sh`, `after_syn2.sh`, `after_r10.sh`, `launch_ckpt.sh`, `snap_now.sh`, `run_eval.py`, `probe.py`, `boot_r10.py` |
| `figures/` | Scripts for Figures 1 to 4 | `make_v9_fig1.py`, `make_fig2_v3.py` with `pub_sheets.py`, `make_v6_fig3.py`, `make_v4_fig4.py` |
| `memorization/` | Nearest-neighbour analysis of all synthetic photographs against all training photographs | `nn_feats.py`, `run_nn_feats.sh`, `nn_full.py` |
| `release/` | Assembly of the internal release folder (weights, figures, manifest with checksums) and selection of the example set | `build_release.py`, `build_examples.py` |
| `examples/` | 50 synthetic photographs with prompts and finding statuses | `examples.csv`, `images/`, `README.md` |
| `lib/` | Helpers shared by several steps (FID, per-camera FID, label tables, display names) | |
| `results/` | Aggregate metrics | see below |

## Running

Every script resolves two locations through `hfg_paths.py` (Python) or `hfg_paths.sh` (shell):

- `REPO`: this repository.
- `WORK`: the working directory that holds data, weights and outputs. Default `<repo>/work`; set `HFG_WORK` to use another location.

Scripts are run from anywhere, for example `HFG_WORK=/data/hfg python figures/make_v6_fig3.py`. Other variables: `PYTHON` and `TORCHRUN` (interpreter and launcher used by the shell scripts), `QWEN_DIR` (local copy of Qwen3-8B; default `$WORK/models/Qwen3-8B`).

Expected under `WORK`:

| Path | Content |
|---|---|
| `models/stable-diffusion-3.5-medium`, `models/Qwen3-8B` | Base models |
| `data/` | Training table, latents, manifests, real photographs |
| `labels/find_extract/` | Output of the finding extraction |
| `runs/` | Generator checkpoints |
| `downstream/` | Synthetic photographs, features, encoder checkpoints, evaluation outputs |
| `external/fm-embedding`, `external/harvard_eye_fm`, `external/RetinaLogos` | External code (see below) |

## External code

The contrastive training code (`harvard_eye_fm`) and the linear probe for nine of the public datasets (`fm-embedding`) are separate lab repositories; the launchers here call them under `$WORK/external/` and do not copy them. RetinaLogos is the public release of its authors.

## Where the reported numbers come from

| Result | Value | File |
|---|---|---|
| FID, our model vs. original SD 3.5 (9,318 test records) | 25.6 vs. 102.3 | `results/realism_split.json` (`hfg_test|all`, `sd35|all`) |
| FID by camera type and for RetinaLogos, SynFundus-1M, Medfusion | | `results/realism_split.json` |
| Mean AUROC of the finding classifier, synthetic vs. real | 0.696 vs. 0.807 | `results/finding_fidelity.json` (`syn_macro`, `real_test_macro`; per finding under `findings`) |
| Memorization: cosine similarity to the nearest training photograph, synthetic vs. held-out real (median) | 0.946 vs. 0.958 | `results/memorization.json` |
| Classifier thresholds used for the "detected" labels in Figure 2 | | `results/thresholds.json` |
| Mean linear-probe AUROC on 11 public datasets: original EVA02-CLIP, Real 6K, synthetic only | 0.882, 0.875, 0.891 | `results/linear_probe/boot_r10.json` (`mean11`: `orig`, `real1`, `syn-only`) |
| Real 6K + synthetic, Real 60K, Real 60K + synthetic | 0.885, 0.906, 0.908 | same file (`real1+syn`, `real10`, `real10+syn`) |

Intervals in `boot_r10.json` are 95% percentile intervals from 1,000 resamples of the test images, shared across encoders.

## Notes

- SynFundus-1M and Medfusion contain conventional photographs only and take no record-level prompt. Their `all` and `ultra_widefield` entries in `realism_split.json` are kept for completeness and are not reported.
- The real reference photographs in Figure 2 come from public datasets (RFMiD; He et al. ultra-widefield), not from the test records.

## Example synthetic photographs

![Example synthetic photographs](examples/overview.jpg)

`examples/` contains 50 synthetic photographs from the 256 x 256 px version with the prompt and the 22 finding statuses given to the generator (`examples.csv`). The prompts use the fixed vocabulary of the 22 findings. The set is built by `release/build_examples.py`.

## Environment

Python 3.11. Generator training and sampling use plain `diffusers` (no SimpleTuner); versions are in `requirements.txt`. Finding extraction runs Qwen3-8B under vLLM in a separate environment.
