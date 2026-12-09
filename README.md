# ME–StO2 and PODF reproducibility package

`README.md` gives setup and commands. `PROTOCOL.md` describes how data, model selection and metrics were handled. `CHECKPOINTS.md` provides official starting weights. `SOURCE_INDEX.json` maps adapted source files to their historical experiment paths and records the SHA-256 of each original file. The downloaded source snapshots are under `historical/`; the scripts at the ZIP root are the portable evaluation entry points.

## Setup

Use Linux or WSL2 with an NVIDIA GPU for `historical/` training. The historical workers use CUDA, POSIX file locks and SQLite. The decision fusion, GAP analysis and replay scripts run on CPU from already exported inputs. Python 3.12 and PyTorch 2.5.1 are the reference versions. The pip pins below provide a reconstructed environment; exact reproducibility can depend on CUDA/cuDNN and the GPU.

```bash
cd PODF_reproducibility
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
export PODF_ROOT="$(pwd)/historical"
export PYTHONDONTWRITEBYTECODE=1
python smoke_test.py
```

For CPU-only evaluation, use the same PyTorch versions with `https://download.pytorch.org/whl/cpu`. `python smoke_test.py --scipy-only` runs an alternative optimizer check requiring only NumPy and SciPy. Keep the default optimizer for manuscript replay.

## Data placement

Request the paired data and fixed subject splits from the corresponding author under the data-use agreement. The code expects these local inputs.

| Path under `historical/` | Required format |
| --- | --- |
| `prepared.npz` | Aligned `ids`, `groups`, `y`, `labels`, `me` and, for the older resized-input backbone source, `StO2`. ME is a float array of shape 149 × 2 × 96 × 96. `groups` gives anonymized subject IDs. Labels are integers 0–5 in the order anger, disgust, fear, happiness, sadness, surprise. |
| `manifest.csv` | One row per trial in exactly the same order as `ids`. The native StO2 reader needs `id`, `StO2_path`, `mat_key`. Point each path at the local MATLAB v7.3/HDF5 file. Use the author-provided encoding. |
| `unimodal_baselines_tuned_v1/splits.json` | JSON array of 86 objects. Each object has integer `fold` and zero-based index lists `train`, `val` and `test`. |
| `pretrianed.zip` | Prepared, approved external ME source datasets for secondary pretraining. |
| `ME_APEX.zip` | The approved apex archive, with the trial-ID mapping expected by the Appendix B apex readers. |

The release contains source and protocol only. The paper's trial files, split assignments, model checkpoints and per-trial predictions are provided separately where authorized. Do not derive a replacement split if exact manuscript comparison is the goal. (The resources are available by contacting the corresponding author c_tong@swu.edu.cn and signing a data-use agreement.)

## Train the final unimodal pair, freeze it, and fit PODF

Run from the ZIP root. The sequences below use the original fold/seed loops. For a scoped LoRA run, pass both `--fold 0 --seed 17` to the corresponding training commands. Use a clean output directory when changing upstream inputs.

```bash
python "$PODF_ROOT/resnet18_intermediate_me/source_pretrain.py"
python "$PODF_ROOT/me_frozen_adaptation/train_lora_baseline.py"
python "$PODF_ROOT/me_frozen_adaptation/train_selective_margin_lora.py" --arm SMP_S2
python "$PODF_ROOT/StO2_common_grid_old_two/train.py" --init pretrained --arch resnet18_pretrained
python "$PODF_ROOT/multimodal_fusion_loso_20261105/features.py"
python "$PODF_ROOT/multimodal_fusion_loso_20261105/train.py" --group adapted --method concat_linear
python export_evidence.py --root "$PODF_ROOT" --output evidence
python run_podf.py --meta "$PODF_ROOT/prepared.npz" \
  --splits "$PODF_ROOT/unimodal_baselines_tuned_v1/splits.json" \
  --evidence evidence --output results/podf
python analyze_gap.py --meta "$PODF_ROOT/prepared.npz" \
  --splits "$PODF_ROOT/unimodal_baselines_tuned_v1/splits.json" \
  --gap "$PODF_ROOT/multimodal_fusion_loso_20261105/features/adapted" \
  --evidence evidence --output results/gap.json
```

Skip source pretraining if the approved intermediate checkpoint is already in place. For each seed and fold, the ME encoder freezes the core convolutions and batch-normalization state, trains the ConvLoRA factors and classifier, and restores the validation-selected state. StO2 fully fine-tunes its ResNet18 under its own fold splits. At fusion time, both selected encoders and the three selected classifier heads are fixed. The feature exporter merges the rank-four ME updates into the frozen convolutions and checks the exported outputs against selected predictions. The auxiliary head consumes concatenated T-standardized GAP and has 6,150 weights including biases.

To replay PODF without CUDA or training files, provide `evidence/seed17_fold00.npz` and analogous files for every seed and fold. Each file contains full aligned `ids`, the `train`, `val`, `test` index lists, and `val_me`, `val_StO2`, `val_aux`, `test_me`, `test_StO2`, `test_aux`. Each prediction array is split-size × 6, with positive unrounded softmax probabilities in the order of that split's indices. `run_podf.py` writes seedwise out-of-fold probabilities, metric summaries and fold parameters.

## Other reported experiments

| Manuscript experiment | Source and command |
| --- | --- |
| MobileNetV3 Small and ResNet18, ImageNet ME | `unimodal_baselines_tuned_v1/prepare.py`, then `train.py --slots 1` in the same directory. Run the StO2 comparison through the native-input sources below. |
| Native StO2 MobileNetV3 Small / ResNet18 | `StO2_common_grid_old_two/train.py --init pretrained --arch ARCH`. See its `--help` for architecture keys. |
| ConvNeXt V2-Atto, RepViT-M0.9, MobileNetV4-Conv-Small, pretrained | `modern_native_backbones/train.py --modality me --arch ARCH`; repeat with `--modality StO2`. |
| The five preceding backbone architectures, random initialization | `random_init_six_backbones/train.py --modality me --arch ARCH`; repeat with `--modality StO2`. |
| StarNet-S1, EfficientMod-XXS and LSNet-T | `additional_backbones/train.py --modality me --initialization pretrained --arch ARCH`; repeat with `random` and then with `--modality StO2`. |
| Secondary ME pretraining + full fine-tuning | Run `resnet18_intermediate_me/source_pretrain.py`, then `target_train.py` in the same directory. |
| ME frozen backbone and adapters | `me_frozen_adaptation/run.py --method dipa_last --start intermediate`, and `peft_compare.py --method METHOD --start intermediate`; see `--help`. `train_lora_baseline.py` is the matched plain-LoRA run for SMP. `frozen_gap_ncc.py --start intermediate` runs the frozen NCC readout. After their plain baselines, use `train_smp_peft_transfer.py --method dipa_last` and `train_smp_peft_extended.py --method gps` or `--method metapeft`. `train_lora_variants_smp.py --method loraplus --mode BASE` or `--mode SMP`; use `dora` for DoRA. |
| StO2 frozen readouts, PEFT and SMP | `StO2_peft_smp/train_StO2_peft_smp.py --method METHOD --mode BASE`; use `SMP` for the adapter arms. `--firstfold` limits the run for setup checks. |
| Concat MLP, QMF, I²MoE-MLP | `multimodal_fusion_loso_20261105/train.py --group adapted --method METHOD` with `concat_mlp`, `qmf` or `i2moe_mlp`. The PODF runner computes Equal Logit from the original heads. |
| Concat Channel Gate | `concat_channel_gate_loso_20261105/train.py --group adapted --method concat_channel_gate` on the same frozen adapted GAP cache. |
| TMC, DBF, PDF, FUML on fixed GAP | `modern_decision_baselines_loso_20261117/prepare.py`, then `worker.py --shard 0`, `1`, `2` in the same directory. |
| CoMM on fixed GAP | Run the preceding GAP preparation, then `comm_gap_grid6_loso_20261118/prepare.py` and `train.py --shard 0`, `1`, `2`. The candidates are stored in separate SQLite databases; choose each winner on V in UAR, CE, update and candidate order. |
| Appendix B Joint Concat Linear ± SMP, QMF, I²MoE | `joint_adaptation_loso_20261106/train.py` uses the included execution configuration. |
| Appendix B Joint TMC, DBF, PDF, FUML | Run the native `tmc_joint_native_loso_20261117/prepare.py`, then the corresponding `prepare.py` where applicable, and `train.py --shard 0`, `1`, `2` in the experiment directory. DBF, PDF and FUML are the corresponding subdirectories of `modern_joint_native_followups_20261117/`. |
| Appendix B IBFNet and MSFNet | After the native TMC preparation, run the IBFNet and then MSFNet `prepare.py` scripts. Use `train.py --shard 0`, `1`, `2` in each directory. |

