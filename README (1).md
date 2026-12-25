# PokéWar — Deep Learning Matchup Prediction

A semi-supervised computer vision and probabilistic inference pipeline for predicting battle scores from pairs of noisy Pokémon images.

Developed for Cornell University's CS 3780/5780 machine learning competition, PokéWar combines residual convolutional neural networks, iterative self-training, graph-based belief propagation, and low-rank ensemble models to estimate continuous matchup scores under image and identity uncertainty.

**45.2% lower local validation RMSE · 1,025 identity classes · 94.3% validation identity accuracy**

## Results at a glance

| Metric | Reported result |
| --- | ---: |
| Training matchups | 264,000 |
| Test matchups | 80,000 |
| Image resolution | 32 × 32 grayscale |
| Identity classes | 1,025 |
| Validation matchups | 18,480 |
| Unique validation images | 34,377 |
| Baseline validation RMSE (v3) | 2.586 |
| Final validation RMSE (v4) | **1.417** |
| Relative RMSE reduction | **45.2%** |
| Final CNN validation identity accuracy | **94.3%** |
| Matchup-only validation RMSE with true identities | 0.525 |

These are historical measurements from the project’s documented local validation experiments, not official Kaggle leaderboard scores or independently reproduced results. The validation set was used for calibration and model selection, and later training rounds used pseudo-labeled validation images without their ground-truth labels or scores. See [Evaluation protocol](#evaluation-protocol).

## Overview

The task is to predict a battle score between 0 and 10 given two noisy, low-resolution images. The identity of each Pokémon is not always available during training and is unknown at inference time.

The pipeline separates the task into two related learning problems:

1. **Identity recognition:** infer a probability distribution over 1,025 possible Pokémon identities for each image.
2. **Matchup prediction:** learn how different identities interact and estimate the expected battle score under the joint identity distribution.

Instead of discarding uncertainty by committing to a single predicted identity, the final system marginalizes over possible pairs. This allows visually ambiguous images to contribute to a more robust continuous score.

## Key features

- Custom residual CNN trained from scratch on severely corrupted grayscale images.
- Dual-channel image preprocessing with raw and median-filtered inputs.
- Fresh Gaussian and salt-and-pepper noise augmentation, geometric transforms, and random erasing.
- Confidence-weighted semi-supervised learning across multiple pseudo-labeling rounds.
- Loopy belief propagation to infer missing identities using observed training battle scores.
- Ensemble of 36 antisymmetric low-rank models using multiple factorization ranks.
- Temperature scaling, class-prior adjustment, and constrained posterior inference.
- Six-view test-time augmentation and resumable CPU-based model training.
- CSV generation with prediction count, score range, finite-value, and submission-order checks.

## System architecture

```mermaid
flowchart TD
    A[Competition CSVs and images] --> B[Decode and index images]
    B --> C[Residual CNN identity classifier]
    B --> D[Known-identity training matchups]
    D --> E[Low-rank matchup ensemble]
    C --> F[Calibrated identity probabilities]
    F --> G[Belief propagation and pair constraints]
    E --> G
    B --> G
    G --> H[Confidence-weighted pseudo-labels]
    H --> C
    H --> E
    F --> I[Constrained posterior expectation]
    E --> I
    I --> J[Submission CSV]
```

The feedback loop represents successive self-training rounds. Observed battle scores are used to infer missing identities in the training data; test scores are never available to the inference pipeline.

## Methodology

### 1. Data preparation

`prepare.py` reads the competition CSVs, deduplicates image paths, decodes grayscale PNGs, and maps each image to a stable integer index. Missing identity labels are represented by -1.

| Generated artifact | Purpose |
| --- | --- |
| `images.npy` | Flattened uint8 images, 1,024 pixels each |
| `paths.json` | Stable image-path mapping |
| `labels.npy` | Identity labels for unique images |
| `train_pairs.npy` / `test_pairs.npy` | Image-index pairs |
| `train_ids.npy` | Known or missing training identities |
| `train_result.npy` | Observed training battle scores |
| `sample_row_ids.json` | Required submission row order |

Images are standardized individually, with foreground pixels represented as positive values. A 3 × 3 median filter creates a second input channel to suppress impulse noise while preserving the original image.

### 2. Residual CNN identity recognition

The classifier uses a two-channel convolutional stem, seven residual blocks arranged across four channel widths, spatial downsampling, global average pooling, dropout, and a 1,025-class linear classification head.

The final `w40` model uses base width 40.

| Stage | Output shape (excluding batch dimension) |
| --- | --- |
| Input | 2 × 32 × 32 |
| Stem and first residual block | 40 × 32 × 32 |
| Second residual stage | 80 × 16 × 16 |
| Third residual stage | 160 × 8 × 8 |
| Fourth residual stage | 320 × 4 × 4 |
| Global average pooling | 320 |
| Classification head | 1,025 logits |

Training uses stochastic gradient descent with Nesterov momentum, cosine learning-rate decay after warmup, cross-entropy with label smoothing of 0.1, exponential moving average (EMA) model weights, and CPU bfloat16 autocast. Each epoch saves a resumable checkpoint.

Augmentation addresses the specific challenges of the competition: random rotation up to ±18°, mirroring, translation, scaling, random erasing, and newly sampled Gaussian or salt-and-pepper noise.

At inference, the classifier averages logits over six views: original and mirrored images at 0°, −6°, and +6°.

### 3. Semi-supervised identity learning

Unlabeled training matchups contain battle scores but lack identity labels. The model uses both the image classifier and the estimated matchup matrix to infer likely identities.

Loopy belief propagation operates on a factor graph where image identities are latent variables and observed training matchups are factors. Each update combines:

- The CNN's identity probabilities.
- The likelihood of an observed score given a candidate identity pair.
- Allowed-pair constraints.
- Information from other matchups involving the same image.

Inference is restricted to the top 40 candidate identities per image by default. The score likelihood uses a heteroscedastic noise model, and class balancing incorporates the competition's known approximately uniform identity frequencies.

Pseudo-labels above the default confidence threshold of 0.8 are added to the next CNN training round with confidence-based weights. Confidently inferred training pairs are also used to refit the matchup model.

Test images and validation images in `--val-as-test` mode can be pseudo-labeled using image probabilities and pair constraints only.

### 4. Antisymmetric low-rank matchup modeling

For identities a and b, the model learns scalar strengths s and low-dimensional interaction vectors u and v:

```text
logit(a, b) = s[a] - s[b] + dot(u[a], v[b]) - dot(v[a], u[b])
M[a, b] = 10 × sigmoid(logit(a, b))
```

This parameterization captures both individual strength and opponent-dependent interactions. Its antisymmetry implies that M[a, b] + M[b, a] = 10.

Each ensemble member is trained with weighted binary cross-entropy on the normalized score (score / 10). The final model combines 36 members with ranks 24, 32, and 40; the final matchup matrix averages ensembles from multiple pseudo-labeling rounds.

Using true validation identities, the resulting matrix achieves a reported RMSE of 0.525, highlighting the remaining impact of image recognition errors.

### 5. Probabilistic score inference

The CNN logits are temperature-scaled to estimate identity probabilities p₁(a) and p₂(b). When multiple classifiers are used, their calibrated probabilities are combined geometrically.

An allowed-pair mask U encodes the dataset-specific ordering and non-repetition assumptions observed in labeled pairs.

```text
P(a, b | x1, x2) = p1(a) × p2(b) × U[a, b] / Z

Z = sum over a,b of p1(a) × p2(b) × U[a, b]

Predicted score = sum over a,b of P(a, b | x1, x2) × M[a, b]
```

The posterior mean minimizes expected squared error under the estimated distribution. Batch matrix operations calculate this expectation efficiently without requiring explicit identity-pair enumeration for every prediction.

If the constraint mask leaves negligible probability mass, inference falls back to the unconstrained expected score. Predictions are clipped to the valid [0, 10] interval.

## Evaluation and experimental results

The primary metric is root mean squared error (RMSE):

```text
RMSE = sqrt(mean((predicted_score - actual_score)^2))
Local competition score = 100 × (1 - RMSE / 4.3829)
```

| Experiment | Local validation RMSE | Local score |
| --- | ---: | ---: |
| Version 3 baseline | 2.586 | 41.0 |
| Round 0: labeled-only CNN | — | 49.8 |
| Round 0: fresh-noise augmentation and TTA ensemble | — | 58.8 |
| Round 1: initial pseudo-label self-training | 1.635 | 62.7 |
| Round 2: p32 and q32 models | 1.528 | 65.1 |
| Round 3: wider w40 CNN | 1.422 | 67.6 |
| Final: w40 and averaged matchup matrices | **1.417** | **67.7** |

Relative improvement: (2.586 − 1.417) / 2.586 = **45.2%**.

The main gains came from progressively improving identity recognition through noise-resistant training and iterative self-training, then reducing matchup estimation error through ensemble averaging. These sequential experiments are not independent controlled ablations.

### Evaluation protocol

- A fixed set of 18,480 labeled matchups was reserved for local evaluation, covering 34,377 unique images.
- Ground-truth validation identities were excluded from CNN fitting in validation mode; validation battle scores were excluded from matchup-model fitting.
- Validation labels and scores were used for monitoring, temperature calibration, model selection, and reporting. The earlier score-aware belief-propagation validation analysis was diagnostic only.
- Later rounds incorporated pseudo-labels for validation and test images using the dataset's pair constraints, reflecting a **transductive** learning setting.
- No external data, pretrained models, or leaderboard feedback were used in the documented v4 experiments.

Because the same validation split was used throughout development, the results do not constitute an independent held-out test evaluation. The method also depends on structural assumptions specific to this competition.

## Technology stack

| Category | Technologies |
| --- | --- |
| Language | Python |
| Deep learning | PyTorch |
| Numerical computing | NumPy, SciPy |
| Image processing | Pillow |
| Supporting experiments | Pandas, FAISS, CatBoost |
| Modeling | Residual CNNs, semi-supervised learning, matrix factorization, probabilistic inference |
| Execution | CPU training, bfloat16 autocast, NumPy artifacts, CLI scripts |

## Repository structure

```text
.
├── README.md                      # Project overview and usage
├── README_V3.md                   # Original experimental notes and training recipe
├── requirements_v3.txt            # Python dependencies
├── prepare.py                     # Decode and index the dataset
├── train_cnn.py                   # CNN training, checkpoints and TTA
├── predict_scores.py              # Calibration, constraints and posterior expectation
├── canonicalize.py                # Experimental image canonicalization
├── reproduce_submission_v3.py    # Config-driven v4 inference orchestration
└── v3/
    ├── pseudo_labels.py           # Graph-based identity inference and pseudo-labels
    ├── matchups.py                # Antisymmetric low-rank ensemble
    ├── posterior_ensemble.py      # Calibration and validation comparisons
    ├── build_final.py             # Generate and verify final predictions
    ├── vision.py                  # Earlier vision experiments
    ├── templates.py               # Template-based experiments
    ├── preprocess*.py             # Alternative preprocessing experiments
    ├── benchmark_*.py             # Preprocessing benchmarks
    └── ...                        # Additional experimental modules
```

The legacy filenames `v3/`, `README_V3.md`, and `reproduce_submission_v3.py` are retained in the version 4 source code.

## Getting started

### 1. Set up the environment

Use Python 3.10 or later and a recent CPU-compatible PyTorch build. The original requirements file does not pin package versions; exact environment reconstruction may require the original dependency versions.

From the directory containing `prepare.py`:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements_v3.txt
```

### 2. Obtain and prepare the data

Obtain the original competition dataset through authorized course or competition access. The source archive does not include the image data or CSVs.

The extracted data folder should contain:

```text
data/
├── train.csv
├── test.csv
├── sample_submission.csv
├── train/
└── test/
```

Prepare either the extracted folder or the original competition ZIP (with its expected internal `data/data/` layout):

```bash
python prepare.py /path/to/competition/data
# Or:
python prepare.py /path/to/competition.zip
```

### 3. Supply the original validation split

The training and evaluation scripts expect `val_rows.npy` in the repository root. It must contain the original validation row indices to reproduce the reported results.

**Important:** The supplied code-only archive does not include this split, the earlier baseline matrices, trained checkpoints, cached logits, final configuration, or final submission CSV. Data preparation alone does not generate them. Recover the original artifacts from the experiment workspace before attempting exact reproduction. A newly generated validation split would be a new experiment and should be reported separately.

### 4. Train an initial CNN

Once the dataset and validation split are available, train a labeled-only model:

```bash
python train_cnn.py --mode val --tag r32 --epochs 30
```

Continue an interrupted run using the same arguments and the resume flag:

```bash
python train_cnn.py --mode val --tag r32 --epochs 30 --resume
```

Regenerate logits with six-view augmentation using the saved checkpoint:

```bash
python train_cnn.py --mode val --tag r32 --predict-only --rotations=-6,6
```

### 5. Fit the matchup ensemble and self-train

A fresh initial matchup matrix can be trained without the older v3 baseline by disabling its blend:

```bash
python v3/matchups.py --mode val --models 36 --ranks 24,32,40 --blend 1.0
```

Infer confident pseudo-labels using the initial matrix and CNN:

```bash
python v3/pseudo_labels.py --logits v3/cnn4_r32_val_logits.npz --matrix v3/matrix4_val.npy --out v3/pseudo_r32_val.npz
```

Train another CNN on labeled and inferred identities:

```bash
python train_cnn.py --mode val --tag p32_demo --epochs 16 --extra v3/pseudo_r32_val.npz
```

Refit the matchup matrix using inferred training pairs:

```bash
python v3/matchups.py --mode val --extra v3/pseudo_r32_val.npz --tag _demo
```

Evaluate the new classifier and matrix:

```bash
python v3/posterior_ensemble.py --logits v3/cnn4_p32_demo_val_logits.npz --matrix v3/matrix4_demo_val.npy --report v3/demo_report.json
```

These commands illustrate a fresh self-training experiment. They are not the exact historical final configuration. The complete multi-round training lineage, including p32, q32, and w40, is recorded in [README_V3.md](README_V3.md).

### 6. Reproduce the final submission

If the original model artifacts and `v3/final4_config.json` have been restored, run the existing inference orchestrator:

```bash
python reproduce_submission_v3.py /path/to/competition/data
```

To regenerate CNN logits from saved checkpoints:

```bash
python reproduce_submission_v3.py /path/to/competition/data --repredict
```

The orchestrator prepares data, regenerates logits when needed, calibrates predictions, infers missing identities, fits or combines matchup matrices, and writes the submission. The `--force` flag reruns cached steps; it does not train missing CNN checkpoints from scratch.

Expected outputs:

- `deliverables/submission_v4.csv` — 80,000 predictions with header `row_id,result`, in sample-submission order.
- `v3/final4_report.json` — prediction summary, selected calibration settings, local validation metrics, and CSV SHA-256 checksum.

The final builder verifies that all predictions are finite, within [0, 10], and that the CSV has exactly 80,001 lines including the header.

### Compute requirements

The original experiment notes estimate approximately 2.5–4 hours per CNN training round on an eight-core laptop CPU and around 15 minutes for a 36-member matchup ensemble on two CPU threads. Runtime and memory use depend on hardware and dataset size. Use a machine with sufficient memory and storage for image arrays, logits, and checkpoints.

## Limitations and future work

- **Image recognition bottleneck:** the identity classifier remains the dominant source of matchup prediction error.
- **Validation reuse:** a separate untouched holdout is needed to estimate generalization reliably.
- **Dataset dependence:** class balance, ordered pairs, and pair uniqueness are competition-specific assumptions that should be checked before transfer.
- **Pseudo-label bias:** incorrectly inferred identities can propagate through later self-training rounds.
- **Reproducibility:** the code-only archive lacks original artifacts and pinned dependency versions.

Future improvements could include group-aware independent validation, stronger uncertainty calibration, systematic ablation studies, multi-seed evaluation, and more efficient training. These enhancements are proposed, not completed results.

## Credits and data use

This project was developed in the context of Cornell University's CS 3780/5780 PokéWar machine learning competition.

Version 3 was developed with ChatGPT assistance. The version 4 pipeline, training runs, and validation analysis were implemented and executed with Claude Code at the project owner's direction, as documented in the original experiment notes. This README was prepared with AI assistance from the supplied source and recorded results.

Competition data, imagery, and Pokémon-related intellectual property remain subject to their respective owners' rights and the competition's terms. No ownership of Pokémon imagery is claimed. Confirm the applicable course, competition, and code-sharing permissions before publishing coursework or distributing derived artifacts. No software license is asserted by this README.
