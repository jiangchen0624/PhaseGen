# PhaseGen

Deep learning model with StickerAttention pooling for phase-separating protein prediction.

**Paper:** *PhaseGen: A Deep Learning Model with Sticker-Attention Pooling for Phase-Separating Protein Prediction Reveals Cross-Dataset Generalization Barriers*  
**Author:** Jianglong Zhu  
**Venue:** Briefings in Bioinformatics (2026)  
**Contact:** jianglong_0624@163.com

---

## Overview

PhaseGen is a 32.5M-parameter (32,527,461 trainable parameters) deep learning model that predicts phase-separating (PS) proteins from amino acid sequences. It combines:

- **ProtT5-XL** (frozen, ~3B params) — per-residue protein language model embeddings (1024-d)
- **Multi-kernel Conv1D** (k=3,5,7,9; 256 filters each) — multi-scale local motif extraction
- **Performer Encoder** (2 layers, 8 heads, 256 random features, FAVOR+) — linear-complexity self-attention
- **StickerAttention Pooling** (512-d output) — learned per-residue importance, motivated by the sticker-and-spacer model of LLPS
- **6 biophysical features** embedded to 96-d — aromatic fraction, net charge, SCD, Lys-Arg asymmetry κ_KR = (K−R)/(K+R), FCR, log-length (concatenated with the 512-d pooled representation to form a 608-d vector)
- **Multi-task training** — binary focal loss (α=0.75, γ=2.0) + ternary focal loss (α=0.33; weight 0.5 for Combined models, 0 for PPMC-only) + supervised contrastive loss (temperature 0.1; weight 0.05 for PPMC-only, 0.1 for Combined; ramped over 5 epochs)
- **Domain-adversarial training (DANN)** — optional domain discriminator with gradient reversal for the Combined-DANN configuration (λ_max=1.0, warmup fraction 0.3, domain loss weight 0.1)

Stochastic weight averaging (SWA) is not used for any reported result.

## Key Results

Primary evaluation (overlap-excluded test populations; 3-seed ensembles for PPMC-only, Combined-ERM, and Combined-DANN; PhaSePred-only is the mean of two independently trained models, v2 and v3; F1 at the validation-derived Youden threshold):

| Training strategy | PPMC AUROC | PPMC AUPRC | PPMC F1 | PhaSePred AUROC | PhaSePred AUPRC | PhaSePred F1 |
|-------------------|-----------|-----------|---------|-----------------|-----------------|--------------|
| PPMC-only | 0.922 | 0.749 | 0.685 | 0.761 | 0.037 | 0.044 |
| PhaSePred-only | 0.750 | 0.362 | 0.467 | 0.802 | 0.059 | 0.072 |
| Combined-ERM | 0.874 | 0.661 | 0.619 | 0.789 | 0.087 | 0.054 |
| Combined-DANN | 0.894 | 0.625 | 0.655 | 0.798 | 0.054 | 0.058 |

The overlap-excluded test populations contain 270 PPMC test proteins (46 PS-positive, 17.0%) and 12,069 evaluable PhaSePred test proteins (152 PS-positive, 1.26%); see *Datasets and evaluation protocol* below. Full-test-set values are retained as a sensitivity analysis (Supplementary Table S10): PPMC-only 0.930/0.826/0.738 (PPMC) and 0.799/0.065/0.070 (PhaSePred); PhaSePred-only 0.805/0.525/0.584 and 0.817/0.115/0.118; Combined-ERM 0.878/0.746/0.685 and 0.819/0.159/0.086; Combined-DANN 0.897/0.706/0.714 and 0.820/0.093/0.090.

On the full PPMC test set (288 proteins), the PPMC-only 3-seed ensemble reaches AUROC 0.930, AUPRC 0.826, F1 0.738, MCC 0.663, sensitivity 0.839, and specificity 0.881 (per-seed AUROC 0.917/0.926/0.914; mean 0.919 ± 0.006). Removing StickerPooling or the biophysical features lowers the 3-seed ensemble AUROC by 0.011 each (0.930 → 0.919; per-seed mean Δ −0.006 and −0.007, about one seed SD).

**Main finding:** Models trained on PPMC perform strongly on the same benchmark but drop on the independent PhaSePred benchmark (PPMC-only full test set: AUROC 0.799, AUPRC 0.065; overlap-excluded: AUROC 0.761, AUPRC 0.037 against a no-skill AUPRC of 0.013). A prevalence-matched re-evaluation shows that much of the low AUPRC reflects the 1.9% positive rate rather than a complete loss of ranking ability (AUPRC 0.545 for PPMC-only against a no-skill value of 0.263), whereas false-positive control remains poor (FPR 0.450). Domain-adversarial training improves source-domain AUROC (0.874 → 0.894) and F1 (0.619 → 0.655), leaves target-domain AUROC essentially unchanged (0.789 → 0.798), and lowers AUPRC on both datasets. Cross-dataset generalization, not single-benchmark performance, should be the standard for evaluating PS predictors.

## Quick Start

### Installation

```bash
git clone https://github.com/jiangchen0624/PhaseGen.git
cd PhaseGen
pip install -r requirements.txt
```

### One-click training (your own data)

```bash
python run_pipeline.py \
    --input data/my_data/sequences.fasta \
    --labels data/my_data/labels.csv \
    --name my_experiment
```

## Reproducing Paper Results

### Option A: From pre-computed data (recommended)

1. **Download pre-computed assets** from Zenodo/Figshare (link to be added upon publication).

   Extract the archive into the project root:
   ```
   PhaseGen/
   ├── data/llps-benchmark/      # PPMC: sequences, labels_official.csv, splits (2,300/288/288),
   │                             #       ProtT5 embeddings (2,868), seq_features
   ├── data/phasepred_benchmark/ # PhaSePred: train+test sequences, labels, embeddings, splits, seq_features
   ├── data/combined/            # Combined training pool: labels.csv (5,707 records), splits
   │                             #       (4,559/1,140), domain_labels.json, embeddings, seq_features
   └── checkpoints/              # Trained model weights
   ```
   The label, split, and `domain_labels.json` files of the combined pool are tracked in this repository under `data/combined/`.

2. **Evaluate pre-trained checkpoints:**
   ```bash
   # PPMC-only model on both test sets
   python scripts/evaluate.py --checkpoint checkpoints/llps_v3_seed42/best_model.pt

   # Combined-ERM model
   python scripts/evaluate.py --checkpoint checkpoints/combined_erm_seed42/best_model.pt

   # Combined-DANN model
   python scripts/evaluate.py --checkpoint checkpoints/combined_dann_seed42/best_model.pt
   ```
   `scripts/evaluate.py` computes full-test-set metrics (AUROC, AUPRC, F1 at 0.5, MCC) on both datasets. Reported paper values use 3-seed ensembles (mean of per-seed predicted probabilities), validation-derived Youden thresholds, and the overlap-excluded primary test sets described below.

### Option B: From scratch (full pipeline)

If you want to reproduce everything from raw sequences:

**Prerequisites:** GPU with ≥8GB VRAM, ~100GB disk space for ProtT5-XL and embeddings.

#### 1. Download ProtT5-XL

The model is downloaded automatically by `transformers` on first use, or you can pre-download:
```bash
python -c "from transformers import T5EncoderModel, T5Tokenizer; \
    T5EncoderModel.from_pretrained('Rostlab/prot_t5_xl_uniref50'); \
    T5Tokenizer.from_pretrained('Rostlab/prot_t5_xl_uniref50')"
```

#### 2. Prepare PPMC dataset

Download the PPMC benchmark from [Pintado-Grima et al. (2025)](https://github.com/cpintado/PPMC) and place files under `data/llps-benchmark/`. Use the official binary labels (`labels_official.csv`: 755 PS-positive = 392 PS-Self/driver + 363 PS-Part/client; 2,121 non-PS = 1,120 NP + 1,001 ND; 26.3% positive) and the standard splits of 2,300/288/288 proteins (CD-HIT 40% identity); 2,868 proteins have ProtT5 embeddings. Note that an earlier label file parsed the ND (non-driver) flag as PS-positive (1,756 positives); all PPMC-only models were retrained on the corrected labels.

#### 3. Prepare PhaSePred dataset

Download PhaSePred from [Chen et al. (2022)](https://github.com/chenzhongxiang/PhaSePred) and place files under `data/phasepred_benchmark/` (training set 3,342 proteins; test set 12,301 proteins, 239 positives, of which 12,278 have ProtT5 embeddings).

#### 4. Extract ProtT5 embeddings

```bash
# PPMC proteins (2,868 proteins, ~2 hours on RTX 4060)
python scripts/extract_prott5.py \
    --fasta data/llps-benchmark/sequences.fasta \
    --labels data/llps-benchmark/labels_official.csv \
    --output_dir data/llps-benchmark/prott5_embeddings

# PhaSePred training proteins (~3,342 proteins)
python scripts/extract_prott5.py \
    --fasta data/phasepred_benchmark/train_sequences.fasta \
    --labels data/phasepred_benchmark/train_labels.csv \
    --output_dir data/phasepred_benchmark/prott5_train_embeddings

# PhaSePred test proteins (~12,301 proteins)
python scripts/extract_prott5.py \
    --fasta data/phasepred_benchmark/test_sequences.fasta \
    --labels data/phasepred_benchmark/test_labels.csv \
    --output_dir data/phasepred_benchmark/prott5_test_embeddings
```

#### 5. Compute biophysical features

```bash
python scripts/precompute_seq_features.py \
    --fasta data/llps-benchmark/sequences.fasta \
    --output_dir data/llps-benchmark/seq_features \
    --split_dir data/llps-benchmark/splits

python scripts/precompute_seq_features.py \
    --fasta data/phasepred_benchmark/test_sequences.fasta \
    --output_dir data/phasepred_benchmark/seq_features \
    --split_dir data/phasepred_benchmark/splits
```

#### 6. Splits

No new splits need to be created for the paper settings: use the standard PPMC splits (2,300/288/288) in `data/llps-benchmark/splits/` and the combined-pool splits (4,559/1,140) in `data/combined/splits/`. For a custom dataset, `scripts/create_splits.py` illustrates a stratified 80/10/10 split.

#### 7. Train models

Hyperparameters follow Supplementary Table S6 of the paper (AdamW, lr 1e-4, weight decay 0.01, gradient clipping 1.0, 200 warmup steps, batch size 32, dropout 0.35, EMA decay 0.999, patience 20, label smoothing 0.0 — fixed in the training code). The `--label-smoothing` CLI flag is ignored by the loss construction.

```bash
# PPMC-only (3 seeds)
for seed in 42 123 456; do
    python scripts/train.py \
        --embedding-dir data/llps-benchmark/prott5_embeddings \
        --label-csv data/llps-benchmark/labels_official.csv \
        --splits-dir data/llps-benchmark/splits \
        --seq-feat-dir data/llps-benchmark/seq_features \
        --output-dir checkpoints/llps_v3_seed${seed} \
        --epochs 30 --batch-size 32 --max-len 1024 --lr 1e-4 --weight-decay 0.01 \
        --warmup-steps 200 --max-grad-norm 1.0 --patience 20 \
        --performer-d-model 1024 --performer-n-layers 2 \
        --use-sticker-pooling --use-ema --ema-decay 0.999 --seq-feat-dim 96 \
        --binary-weight 1.0 --ternary-weight 0.0 \
        --contrastive-weight 0.05 --contrastive-temp 0.1 \
        --focal-alpha 0.75 --focal-gamma 2.0 \
        --use-weighted-sampler --dropout 0.35 \
        --seed ${seed}
done

# Combined-ERM (3 seeds)
for seed in 42 123 456; do
    python scripts/train.py \
        --embedding-dir data/combined/embeddings \
        --label-csv data/combined/labels.csv \
        --splits-dir data/combined/splits \
        --seq-feat-dir data/combined/seq_features \
        --output-dir checkpoints/combined_erm_seed${seed} \
        --epochs 30 --batch-size 32 --max-len 1024 --lr 1e-4 --weight-decay 0.01 \
        --warmup-steps 200 --max-grad-norm 1.0 --patience 20 \
        --performer-d-model 1024 --performer-n-layers 2 \
        --use-sticker-pooling --use-ema --ema-decay 0.999 --seq-feat-dim 96 \
        --binary-weight 1.0 --ternary-weight 0.5 \
        --contrastive-weight 0.1 --contrastive-temp 0.1 \
        --focal-alpha 0.75 --focal-gamma 2.0 \
        --use-weighted-sampler --dropout 0.35 \
        --seed ${seed}
done

# Combined-DANN (3 seeds)
for seed in 42 123 456; do
    python scripts/train.py \
        --embedding-dir data/combined/embeddings \
        --label-csv data/combined/labels.csv \
        --splits-dir data/combined/splits \
        --seq-feat-dir data/combined/seq_features \
        --output-dir checkpoints/combined_dann_seed${seed} \
        --epochs 30 --batch-size 32 --max-len 1024 --lr 1e-4 --weight-decay 0.01 \
        --warmup-steps 200 --max-grad-norm 1.0 --patience 20 \
        --performer-d-model 1024 --performer-n-layers 2 \
        --use-sticker-pooling --use-ema --ema-decay 0.999 --seq-feat-dim 96 \
        --binary-weight 1.0 --ternary-weight 0.5 \
        --contrastive-weight 0.1 --contrastive-temp 0.1 \
        --focal-alpha 0.75 --focal-gamma 2.0 \
        --domain-adapt adversarial --domain-map-path data/combined/domain_labels.json \
        --domain-lambda-max 1.0 --domain-warmup-fraction 0.3 --domain-loss-weight 0.1 \
        --use-weighted-sampler --dropout 0.35 \
        --seed ${seed}
done
```

#### 8. Evaluate

```bash
# Single-model evaluation on both test sets
python scripts/evaluate.py --checkpoint checkpoints/llps_v3_seed42/best_model.pt

# Cross-dataset evaluation (the same script evaluates on both PPMC and PhaSePred test sets)
python scripts/evaluate.py --checkpoint checkpoints/combined_erm_seed42/best_model.pt
```

Ensemble predictions are obtained by averaging the predicted probabilities of the three seed models (seeds 42, 123, 456). The paper reports the overlap-excluded primary evaluation described below.

## Datasets and Evaluation Protocol

**PPMC (official labels).** The PPMC benchmark contains 2,876 proteins: 755 PS-positive (392 PS-Self/driver + 363 PS-Part/client) and 2,121 non-PS (1,120 NP + 1,001 ND; 26.3% positive). Binary labels follow this official convention (ND = negative).

**PhaSePred.** Training set 3,342 proteins (10.2% positive); test set 12,301 proteins (239 positive, 1.9%), of which 12,278 have ProtT5 embeddings (236 positive).

**Combined training pool.** PPMC training + validation proteins (2,300 + 288 = 2,588; PPMC test excluded; 2,580 after removing 8 without ProtT5 embeddings, 691 PS-positive) + PhaSePred training proteins (3,342, minus 215 shared UniProt identifiers for which the PPMC record and label are kept → 3,127) = 5,707 label records (844 PS-positive). Eight records lack ProtT5 embeddings, leaving 5,699 usable records (841 PS-positive, 14.8%). A stratified 80/20 split (random state 42) gives 4,559 training (673 PS-positive) and 1,140 validation (168 PS-positive) proteins. Nine duplicated sequence pairs in the pool were retained (no sequence-level deduplication). `data/combined/domain_labels.json` maps each of the 5,707 identifiers to its domain (0 = PPMC, 2,580; 1 = PhaSePred, 3,127).

**Overlap-excluded evaluation (primary).** For every model family, all test proteins whose identifier or exact sequence occurs in the merged training or validation split of the combined pool are removed. PPMC test: 18 distinct proteins removed (14 identifier and 14 exact-sequence matches to training, 4 and 4 to validation; 16 PS-positive, 2 non-PS) → 270 proteins (46 PS-positive, 17.0%). PhaSePred test: 209 distinct proteins removed (158 identifier and 165 exact-sequence matches to training, 37 and 43 to validation; 84 PS-positive, 125 non-PS) → 12,069 evaluable proteins (152 PS-positive, 1.26%). Full-test-set results are retained as a sensitivity analysis (Supplementary Table S10). A random-removal control (1,000 resamples matched on filtered positive/negative counts) shows that the AUPRC reduction reflects both the prevalence change and the removal of easy duplicated positives, and cannot be attributed to training-set overlap alone.

**Additional analyses reported in the paper.** Prevalence-matched evaluation on PhaSePred (26.3% positive: 236 positives + 663 sampled negatives, 1,000 resamples; no-skill AUPRC 0.263); embedding-distance vs. error analysis; homology-reduced evaluation (224 PhaSePred test proteins are exact sequence duplicates of training proteins, 180 matching PPMC training, and 606 share ≥40% identity at ≥80% coverage; removing them lowers PPMC-only zero-shot AUROC from 0.799 to 0.741); subtype sensitivity analysis (PS / PS-Part / PS-Self).

## Prepare Your Own Dataset

Two files needed under `data/<dataset_name>/`:

**sequences.fasta** — Standard FASTA format:
```
>P12345
MADSKLVG...
>Q67890
KLEGHTY...
```

**labels.csv** — Three columns:
```csv
id,binary_label,ternary_label
P12345,1,1
Q67890,0,0
```
- `binary_label`: 0 = non-PS, 1 = PS
- `ternary_label`: 0 = non-PS, 1 = PS-Self, 2 = PS-Part

## Architecture

```
ProtT5-XL (frozen, ~3B params)
  → Multi-kernel Conv1D (k=3,5,7,9; 256 filters each)
  → Performer Encoder (2 layers, 8 heads, 256 random features)
  → StickerAttention Pooling (512-d)
  → Concatenate with 96-d embedded biophysical features → 608-d
  → MLP Classification Heads (512→256→2 binary, 512→256→3 ternary)
  → [Combined-DANN only] Domain discriminator with gradient reversal
```

## Requirements

- Python 3.10+
- PyTorch 2.0+ with CUDA
- transformers >= 4.30.0
- ProtT5-XL (~12GB disk space)

See `requirements.txt` for full list.

## Citation

```bibtex
@article{zhu2026phasegen,
  title={PhaseGen: A Deep Learning Model with Sticker-Attention Pooling for
         Phase-Separating Protein Prediction Reveals Cross-Dataset Generalization Barriers},
  author={Zhu, Jianglong},
  journal={Briefings in Bioinformatics},
  year={2026},
  note={In press}
}
```

## License

MIT License. See `LICENSE` for details.
