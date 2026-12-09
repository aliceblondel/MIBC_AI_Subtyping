# MIBC_Subtyping

Inference pipeline for molecular subtyping of muscle-invasive bladder cancer (MIBC) from H&E whole-slide images. Predicts [consensus molecular subtypes](https://pubmed.ncbi.nlm.nih.gov/31563503/) (Ba/Sq, LumU, LumP, LumNS, Stroma-rich) directly from histology.

Preprint: https://www.biorxiv.org/content/10.1101/2025.10.23.684013v1

![Overview](imgs/overview.png)

## Overview

Four steps:

1. **Encode slides** with [H-optimus-1](https://huggingface.co/bioptimus/H-optimus-1)
2. **Slide-level / patient-level prediction** — subtype probabilities + predicted gene expression
3. **Generate spatial maps** (per-tile subtype classification + gene expression heatmaps)
4. **Survival risk** (ST-Surv on the predicted gene maps: patient risk and High / Low group)

## System requirements

**Tested on**: Linux (Ubuntu 20.04.4, NVIDIA P100 GPU, CUDA 12.4) and macOS (Apple Silicon, MPS).

**Software** (pinned in [`pyproject.toml`](pyproject.toml) / [`uv.lock`](uv.lock)): Python >= 3.10 (3.10 tested), [uv](https://docs.astral.sh/uv/), `torch==2.6.0`, `lightning>=2.6.5`, `scanpy>=1.11.2`, `openslide-python`; optionally R 4.2.1 + [`consensusMIBC`](https://github.com/cit-bioinfo/consensusMIBC) 1.1.0 via `rpy2==3.5.11` (only for `use_learnt_classifier: 0`).

**Hardware**
- Step 1 (H-optimus-1 encoding): a GPU is recommended (NVIDIA CUDA 12.4 or Apple MPS); no other non-standard hardware.
- Steps 2–4: standard CPU desktop (>= 16 GB RAM recommended).
- Disk: a few GB per slide for the raw WSI; embeddings are much smaller.

## Installation

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# or on macOS
brew install uv
```

### 2. Create a virtual environment

```bash
uv venv --python 3.10
```

### 3. Install dependencies

```bash
uv sync
```

### 4. Request access to H-optimus-1

Create an institutional account on [Hugging Face](https://huggingface.co) and request access to [H-optimus-1](https://huggingface.co/bioptimus/H-optimus-1) before running Step 1.

On Linux, `torch` is automatically installed with CUDA 12.4 support. On macOS, the CPU version from PyPI is used.

> `rpy2` requires R with the `consensusMIBC` package installed.

## Demo

[`demo/MIBC_demo.ipynb`](demo/MIBC_demo.ipynb) runs the whole pipeline (Steps 1–4) on two public TCGA-BLCA patients (one diagnostic slide each): `TCGA-4Z-AA87` (expected LumU, low risk) and `TCGA-G2-A3IB` (expected Ba/Sq, high risk). The notebook:

1. downloads the two slides from the [GDC](https://portal.gdc.cancer.gov/) (open access, a few GB, into `demo/data/Slides/`) and encodes them with H-optimus-1 (Step 1);
2. predicts the consensus subtype and its probabilities, and the 848 genes (Step 2);
3. draws the virtual spatial transcriptomics maps (Step 3): MIBC-Detect map (MIBC / NMIBC / Non-Tumor), per-tile subtype map, and the predicted expression of luminal (`UPK1A`, `UPK2`, `GATA3`) and basal (`KRT5`, `KRT6A`, `KRT14`) markers;
4. predicts the ST-Surv risk group (High / Low, Step 4), shown next to the overall survival of each patient (public TCGA-CDR, Liu et al., Cell 2018).

**Reference outputs.** The expected outputs of the demo (predictions, maps, risk groups) are hosted on Zenodo ([10.5281/zenodo.25017161](https://doi.org/10.5281/zenodo.25017161)). The last cells of the notebook download them into `demo/expected_results/` and compare them with your results.

Step 1 needs a GPU and access to H-optimus-1 (see Installation). The model weights of Steps 2–4 are downloaded automatically from the Hugging Face Hub on first use.

**Expected run time** on a normal desktop computer with a GPU: about 10 minutes in total (Step 1 encoding: 8 min; Steps 2–4: 2 min). 

## Usage

### Step 1 — Encode slides

Edit `configs/encoding.yaml` with your paths, then:

```bash
uv run python -m src.encode_tiles.encode_tiles --config_path configs/encoding.yaml
```

Key config parameters:

| Parameter | Description | Default |
|---|---|---|
| `slide_folder` | Folder containing WSI files | — |
| `csv_path` | CSV with slide IDs to encode | — |
| `emb_folder` | Output folder for embeddings | — |
| `encode_by` | `slide_id` or `zone_id` | `slide_id` |
| `slide_id_col` | Column name identifying the slide in `csv_path` | `slide_id` |
| `patient_id_col` | Column name identifying the patient in `csv_path` — saved to `slide_info.csv` | `patient_id` |
| `magnification_tile` | Magnification at which tiles are extracted | `20` |
| `final_tile_size` | Tile size in pixels | `224` |
| `mask_tolerance` | Minimum tissue fraction per tile (0–1) | `0.9` |
| `hes2he` | `1`: apply HES→HE stain augmentation | `1` |
| `num_workers` | DataLoader worker processes for tile reading | `8` |
| `batch_size` | Number of tiles per inference batch | `128` |
| `save_images` | `1`: save individual tile images to disk | `0` |
| `annotation_folder` | GeoJSON annotation folder (required for `zone_id` mode) | — |
| `segmentation_folder` | Pre-computed tile coordinate CSVs (skips segmentation step) | — |

Outputs saved under `emb_folder/`:
- `tiles/<slide_id>.npy` — tile embeddings (H-Optimus-1 features)
- `xy/<slide_id>.npy` — tile coordinates at level 0
- `thumbnails/<slide_id>.png` — WSI thumbnails
- `csv/<slide_id>.csv` — per-slide tile coordinate CSV
- `slide_info.csv` — per-slide metadata (tile size, magnification, dimensions, tile count)
- `tiles_xy.csv` — all tile coordinates across slides

### Step 2 — Slide-level / patient-level prediction

Edit `configs/predict.yaml` with your paths, then:

```bash
uv run python -m src.predict --config_path configs/predict.yaml
```

Key config parameters:

| Parameter | Description |
|---|---|
| `csv_path` | CSV with slide metadata (see format below) |
| `patient_id_col` | Column identifying the patient — used to group results |
| `slide_id_col` | Column identifying the slide — must match `.npy` filenames in `emb_folder` |
| `aggregate_by_patient` | `1`: concatenate all slides of a patient before inference; `0`: run per slide |
| `emb_folder` | Folder containing H-optimus-1 embeddings |
| `save_path` | Output directory |
| `use_mibc_detect` | `1`: first detect NMIBC/Non-Tumor slides and filter to MIBC tiles before subtyping; `0`: run subtype prediction directly on all tiles |
| `use_learnt_classifier` | `1`: use the trained tile-level classifier for subtype prediction; `0`: use consensus classification via R (`consensusMIBC`) |
| `use_tiles` | `1`: If set to 1, each tile votes its argmax class and the prediction is the per-class fraction of tiles ("% of tiles", no attention); `0` (default): attention-pooled slide-level prediction |
| `compute_metrics` | `1`: compute metrics against GT; `0` (default): predictions only, no GT needed |
| `n_bootstrap` | If > 0 (with `compute_metrics: 1`), ROC-AUC mean ± se over this many resamples of the samples, added to `metrics.csv` (default: `0`) |
| `adata_gt_path` | Path to ground-truth `.h5ad` file (required if `compute_metrics: 1`) |

#### CSV format

The CSV must contain at least one column per ID level configured (`patient_id_col`, `slide_id_col`). Slide IDs must match the `.npy` filenames in `emb_folder/tiles/` and `emb_folder/xy/`. When `patient_id_col == slide_id_col`, a single column is sufficient.

#### Ground-truth AnnData format (`adata_gt`)

When `compute_metrics: 1`, `adata_gt_path` must point to an `sc.AnnData` with:
- **`X`**: gene expression in **log2(RPM + 1)** (samples × genes)
- **`obs_names`**: sample IDs matching `patient_id_col` (if `aggregate_by_patient: 1`) or `slide_id_col` (if `0`)
- **`obs["target"]`**: consensus subtype labels (`Ba.Sq`, `LumU`, `LumP`, `LumNS`, `Stroma.rich`) — generate with:

```python
from src.gexpred.consensus_class import pred_consensus_class
labels = pred_consensus_class(df_expression, gene_id="ensembl_gene_id")
adata_gt.obs["target"] = labels.values
```
- **`var_names`**: Ensembl gene IDs.

Outputs saved under `save_path/`, with a `_proba` (default) or `_tiles` (`use_tiles: 1`) suffix so the two modes never overwrite each other:
- `predictions/predicted_subtype_{proba|tiles}.csv` — slide-level predictions and probabilities
- `predictions/predicted_expression_{proba|tiles}.h5ad` — predicted gene expression per slide
- `metrics_{proba|tiles}/gene_corr.csv` + `gene_corr.png` — per-gene Pearson correlation (if `compute_metrics`)
- `metrics_{proba|tiles}/metrics.csv` + `test_conf_matrix.png` — classification metrics (if `compute_metrics`)

### Step 3 — Spatial maps

Edit `configs/maps.yaml` with your paths, then:

```bash
uv run python -m src.save_maps --config_path configs/maps.yaml
```

Key config parameters:

| Parameter | Description |
|---|---|
| `slide_csv` | CSV with slide metadata (same format as Step 2) |
| `slide_emb_folder` | Folder containing H-optimus-1 embeddings |
| `save_path` | Output directory |
| `patient_id_col` | Column identifying the patient |
| `slide_id_col` | Column identifying the slide |
| `use_learnt_classifier` | `1`: use the trained tile-level classifier; `0`: use consensus classification |
| `figure_sigma` | Figures only: Gaussian smoothing of tile embeddings over neighbouring tiles before predicting, in tile units (`0` = off, default). The saved predictions are always computed without it |
| `figure_border_radius` | Figures only: erode the tissue contour by this many tiles (eroded tiles are not drawn) (`0` = off, default). The saved predictions are not eroded |
| `display_gene_exp` | `none` (default): no individual gene maps; `all`: one heatmap per gene; or a list of gene names/Ensembl IDs (e.g. `[GATA3, KRT6A]`). Unknown genes are skipped with a warning. |

Outputs saved under `save_path/maps/`:
- `predictions/<slide_id>_predictions.csv` — per-tile `tile_id, x, y, pred`, subtype probabilities (`proba_<subtype>`) and `proba_MIBC/NMIBC/NT`
- `predictions/<slide_id>_predicted_expression.h5ad` — per-tile predicted gene expression (same columns in `obs`)
- `figures/<slide_id>_classification.png` — per-tile subtype map (colour mask alone)
- `figures/<slide_id>_mibc.png` — MIBC-Detect map: MIBC / NMIBC / Non-Tumor tiles (colour mask alone)
- `figures/<slide_id>_gene_expression.png` — total gene expression heatmap (heatmap alone, colour scale kept)
- `figures/<slide_id>_gene_expression/<gene_name>.png` — per-gene heatmap (only if `display_gene_exp` is set)

### Step 4 — Survival risk (ST-Surv)

Applies the ST-Surv model to the per-tile predicted gene maps of Step 3. Edit `configs/risk.yaml`, then:

```bash
uv run python -m src.predict_risk --config_path configs/risk.yaml
```

| Parameter | Description |
|---|---|
| `slide_csv` | CSV with slide metadata (same format as Step 2) |
| `save_path` | Same `save_path` as Step 3: reads `save_path/maps/predictions`, writes `save_path/risk` |
| `patient_id_col` / `slide_id_col` | Patient and slide identifier columns (all slides of a patient are pooled) |

Outputs saved under `save_path/risk/`:
- `groups.csv` — `patient_id`, `risk` (mean over the 15 models, higher = worse) and `risk2_frozen` (`High` / `Low` at the frozen VESPER cut stored in the model config)
- `models_risk.csv` — risk of each of the 15 models

## Training your own models

The training code is the one used for the paper (`src/gexpred/`), so the models can be retrained on another cohort. Edit the config, then run from the repository root:

```bash
uv run python -m src.gexpred.cv --config_path configs/training/subtyping.yaml                    # MIBC-Subtyping
uv run python -m src.gexpred.tile_classifier.cv --config_path configs/training/detect.yaml      # MIBC-Detect
```

Both run a cross-validation: for each fold, `n_reps` models are trained on the other folds, the best on the validation loss is kept and evaluated on the held-out fold.

| | MIBC-Subtyping (`cv.py`) | MIBC-Detect (`tile_classifier/cv.py`) |
|---|---|---|
| Embeddings | `emb_folder/tiles/<id>.npy` + `xy/<id>.npy` (Step 1) | same, one id per annotated zone |
| `csv_path` | `patient_id` + `split_column` (CV fold of each patient) | `zone_id`, `target` (MIBC / NMIBC / Non-Tumor) + `split_column` |
| `adata_path` | Bulk `.h5ad`: `X` = log2(RPM + 1), `obs["patient_id"]`, `obs["target"]` = subtype, `obs_names` = embedding ids | — |

The folds are patient-level (a patient with several zones is never split). To create them, balanced on the subtypes of the samples, from the bulk `.h5ad` (and to give the same folds to the zones of MIBC-Detect, whose csv needs a `patient_id` column; leave `zones_csv` out otherwise):

```bash
uv run python -m src.gexpred.make_splits --config_path configs/training/splits.yaml
```

It writes `splits/patients.csv` (`patient_id` and its fold; `csv_path` of MIBC-Subtyping) and `splits/zones.csv` (`csv_path` of MIBC-Detect), with the fold in `test_10_folds`.

Outputs saved under `savepath/`: `test_<fold>/best_model_run_<rep>.ckpt`, `best_model_paths.json` (best run of each fold), `config.yaml`, out-of-fold predictions (`test_results.csv`, plus `predicted_expression.h5ad` and `gene_corr.csv` for MIBC-Subtyping, `zone/` for MIBC-Detect) and `metrics.csv` + confusion matrix.


### Out-of-fold maps of the training cohort

`src.gexpred.evaluation.save_maps_cv` predicts every slide with the out-of-fold models. These maps are the input of ST-Surv. Fill `configs/training/maps_cv.yaml` (the `fold` column used for the training must be in `slide_csv`), then:

```bash
uv run python -m src.gexpred.evaluation.save_maps_cv --config_path configs/training/maps_cv.yaml
```

### ST-Surv

ST-Surv is trained on the predicted gene maps of the training cohort. Those maps must be **out-of-fold** (`save_cv_maps`: a patient is predicted by models that did not see it), then:

```bash
uv run python -m src.st_surv.cv --config_path configs/training/stsurv.yaml
```

The survival folds can be created, balanced on the subtype, the event time and the censoring, with:

```bash
uv run python -m src.st_surv.make_splits --config_path configs/training/splits_survival.yaml
```

For each fold of the `fold` column of the survival csv (`patient_id`, `fold`, time, event), `n_seeds` models are trained on the other folds. Outputs under `savepath/`: `f<fold>_s<seed>.pt` and `config.yaml` (the format read by `predict_risk` with `model_folder`, including the frozen risk cut = median held-out risk), `oof_risk.csv` and `cv_cindex.csv`.

The GexPred CV folds are not the survival folds, so the genes of a survival-training patient may come from a model that saw the RNA of a survival-test patient. The nested CV removes this: for each survival fold, an inner GexPred CV is trained on its training patients only.

```bash
uv run python -m src.st_surv.nested_cv --config_path configs/training/stsurv_nested.yaml --stage train   # inner GexPred models
uv run python -m src.st_surv.nested_cv --config_path configs/training/stsurv_nested.yaml --stage maps    # nested maps
uv run python -m src.st_surv.cv --config_path configs/training/stsurv_nested.yaml                        # ST-Surv on the nested maps
```

`--fold` and `--inner_fold` restrict a stage, to run one job per fold. The MIBC-Detect masks come from the maps of `save_cv_maps`. The models of the other steps are not retrained here.

## Citation

If you use this model in your research, please cite:

```bibtex
@article{Blondel2025.10.23.684013,
  author = {Blondel, Alice and Krucker, Clémentine and Harter, Valentin and Da Silva, Melissa and Groeneveld, Clarice S. and de Reynies, Aurélien and Karimi, Maryam and Benhamou, Simone and Bernard-Pierrot, Isabelle and Pfister, Christian and Culine, Stéphane and Allory, Yves and Walter, Thomas and Fontugne, Jacqueline},
  title = {Deep Learning Bridges Histology and Transcriptomics to Predict Molecular Subtypes and Outcomes in Muscle-Invasive Bladder Cancer},
  journal = {bioRxiv},
  year = {2025},
  doi = {10.1101/2025.10.23.684013},
  elocation-id = {2025.10.23.684013}
}
```
