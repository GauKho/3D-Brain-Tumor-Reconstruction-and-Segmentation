# 3D Brain Tumour Segmentation from Sparse MRI Slices

Sparse-slice-aware training for 3D brain tumour segmentation on BraTS 2020, with a strict evaluation protocol and an interactive 2D/3D web demo (**TumorMesh Studio**).

Routine clinical brain MRI is often acquired as thick axial slices with gaps between them, while most segmentation models are trained on 1 mm isotropic volumes. This project measures how much a standard 3D model loses when slices are missing, and shows that training the model on simulated sparse acquisitions recovers a large part of that loss.

> **Research use only.** This repository is for research and technical demonstration. It is not a medical device and must not be used for clinical diagnosis.

---

## Highlights

- **5-fold cross-validation on 368 BraTS 2020 cases**, scored in native image space with BraTS conventions (cases without enhancing tumour are kept, not dropped).
- **Sparse-slice-aware model (K1)** versus the usual *interpolate-then-segment* baseline. At 8 mm slice spacing K1 gains +0.05 Dice on WT and TC, +0.03 on ET, cuts HD95 (TC) by 7.5 mm and raises surface Dice by +0.08. The gains point the same way in all five folds.
- **Controlled ablations with negative results reported**: a signed-distance-function (SDF) head, wavelet input channels and volume-based ET post-processing did not help and are documented as such.
- **Reproducible**: fixed fold file, unit-tested preprocessing and metrics, and training that resumes across 12-hour GPU sessions (Kaggle 2 × T4).

## Results

All numbers come from the held-out fold of each split (5 folds, 368 cases). Each model is the checkpoint from its final epoch (epoch 100), so the test fold is never used for model selection.

### Full 1 mm volumes

| Model | Dice WT | Dice TC | Dice ET | HD95 WT / TC / ET (mm) |
|---|---|---|---|---|
| **A**: LATUPNet, T1ce + T2 + FLAIR | **0.899 ± 0.011** | **0.845 ± 0.024** | **0.752 ± 0.034** | 7.9 / 7.0 / 28.8 |
| **K1**: sparse-slice-aware | 0.896 ± 0.012 | 0.837 ± 0.025 | 0.740 ± 0.035 | 8.2 / 8.2 / 29.9 |

Mean ± SD across the five folds. On full volumes K1 costs about 0.01 Dice on TC and ET (paired tests over 368 cases: TC p ≈ 0.004, ET p ≈ 0.001), so A is the model of choice when a full 1 mm volume is available.

### Sparse axial slices (A → K1, 368 cases)

Only every *k*-th axial slice is kept (*k* in mm) and the volume is linearly interpolated back to 1 mm. *Thick* slices average the *k*-mm slab; *thin* slices sample the slice itself. Predictions are always scored against the full 1 mm labels.

| Slice spacing | Dice WT | Dice TC | Dice ET | HD95 TC (mm) | Surface Dice TC (1 mm) |
|---|---|---|---|---|---|
| 1 mm (full) | 0.899 → 0.896 | 0.845 → 0.837 | 0.752 → 0.740 | 7.0 → 8.2 | 0.683 → 0.677 |
| 5 mm, thick | 0.849 → **0.881** | 0.787 → **0.814** | 0.669 → **0.701** | 13.5 → **8.8** | 0.535 → **0.607** |
| 8 mm, thick | 0.806 → **0.857** | 0.739 → **0.786** | 0.626 → **0.656** | 17.6 → **10.1** | 0.431 → **0.513** |
| 8 mm, thin | 0.843 → **0.871** | 0.773 → **0.799** | 0.619 → **0.650** | 14.3 → **8.9** | 0.485 → **0.543** |
| 10 mm, thick | 0.780 → **0.836** | 0.709 → **0.767** | 0.593 → **0.624** | 19.4 → **10.9** | 0.382 → **0.460** |
| 15 mm, thick | 0.726 → **0.784** | 0.652 → **0.717** | 0.526 → **0.552** | 23.2 → **13.5** | 0.303 → **0.362** |
| 20 mm, thick | 0.679 → **0.735** | 0.604 → **0.666** | 0.483 → 0.487 | 27.4 → **17.2** | 0.251 → **0.294** |

Bold: K1 better than A with p < 0.05 (paired permutation test over 368 cases, uncorrected).

- From 5 mm spacing upwards, K1 is better on every metric, for both thick and thin slices.
- The advantage grows with slice spacing and is larger for thick slices.
- The break-even point is around 2–3 mm.

### What did not work

| Idea | Outcome |
|---|---|
| SDF head on the full volume (implicit surfaces) | Lower Dice, and surface meshes no better than marching cubes on the predicted mask |
| Six 3D wavelet energy channels (original LATUPNet input) | 3 MRI channels alone did better (fold 0, 30 epochs, all regions p < 0.01) |
| Volume threshold to remove false enhancing tumour | Chosen threshold varies 50–750 voxels across folds; over 5 folds it harmed more cases than it fixed |
| Distance-weighted loss for slices far from acquired data (K2) | No gain over K1 |

## Method

### Models

| Config | Input | Training | Purpose |
|---|---|---|---|
| **A** | T1ce, T2, FLAIR | full volumes | Main model for 1 mm data; baseline for sparse data (interpolate-then-segment) |
| **K1** | T1ce, T2, FLAIR + slice mask | random sparse slices (*k* ∈ {1, 2, 3, 5, 8}, thin or thick) + inter-slice consistency loss | Main model for sparse data |
| A-aug | T1ce, T2, FLAIR | as K1, without the slice-mask channel | Ablation: isolates the slice-mask channel |
| K0b | T1ce, T2, FLAIR + slice mask | as K1, without the inter-slice loss | Ablation: isolates the inter-slice loss |

- **Backbone:** [LATUP-Net](https://arxiv.org/abs/2404.05911) (about 3.0 M parameters): parallel 1³/3³/5³ convolutions, squeeze-excitation, instance normalisation.
- **Output:** three sigmoid maps (WT, TC, ET), converted to BraTS labels {0, 1, 2, 4}.
- **Loss:** region Dice + binary cross-entropy. Dice alone let TC/ET flood patches that contain no tumour.
- **Training:** 100 epochs, AdamW (lr 1e-4, cosine to 1e-6), batch 2, mixed precision, random 128³ patches inside the brain bounding box (one in three centred on tumour), random flips.
- **Inference:** sliding window (50 % overlap) over the brain bounding box, pasted back into the native 240 × 240 × 155 grid.
- **Slice-mask channel:** marks which axial slices were actually acquired, so the model can tell real slices from interpolated ones.
- **Inter-slice consistency loss:** penalises errors in the label change between adjacent axial slices.

### Evaluation protocol

- **Data:** BraTS 2020 training set (369 cases; case 355 excluded because its label file does not follow the dataset's naming convention), split once into five grade-stratified folds (`splits/brats2020_5fold.json`).
- **Metrics:** Dice and HD95 per region in native space. Following BraTS, an empty prediction on an empty reference scores Dice 1 / HD95 0, and a one-sided empty case scores Dice 0 / HD95 373.13 mm. Surface Dice (1 mm tolerance) is computed on marching-cubes meshes.
- **Statistics:** paired tests over cases (Wilcoxon or sign-flip permutation), Holm correction within each comparison family where stated.

## Repository layout

```text
modules/
  preprocessing/        case discovery, normalisation, brain-box cropping, sparse-slice simulation, patch dataset
  model/                LATUPNet, losses (region Dice, inter-slice, SDF terms)
  evaluation_metrics/   Dice, HD95, label conversion, mesh and surface metrics
scripts/
  make_folds.py         grade-stratified 5-fold split
  train.py              train and evaluate one configuration on one fold (A, K1, A-aug, K0b, ...)
  sparse_benchmark.py   sparse-slice benchmark: Dice/HD95/surface metrics for each k and slice profile
  postprocess_et.py     ET volume-threshold post-processing (tuned on training cases)
  eval_mesh.py          mesh quality: marching cubes vs SDF meshes
  evaluate_brats.py     re-evaluate a checkpoint under BraTS conventions
  profile_model.py      parameters, MACs, latency, memory
kaggle/                 notebooks that run the experiments on Kaggle (2 × T4, 12 h sessions)
splits/                 fixed fold file
tests/                  unit tests for preprocessing, sparse simulation, losses, metrics, training and the web app
webapp/                 TumorMesh Studio (FastAPI backend + Three.js frontend)
```

## Getting started

Requirements: Python 3.10 or 3.11; an NVIDIA GPU for training (CPU works for tests and inference).

```bash
git clone https://github.com/GauKho/3D-Brain-Tumor-Reconstruction-and-Segmentation.git
cd 3D-Brain-Tumor-Reconstruction-and-Segmentation
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests
```

Slow training smoke tests are skipped on CPU; set `RUN_SLOW=1` to run them.

### Data

Download the BraTS 2020 training data, for example the Kaggle mirror [`awsaf49/brats20-dataset-training-validation`](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation), and point `--data-root` at the folder `MICCAI_BraTS2020_TrainingData`. The data are subject to the BraTS data usage terms and are not redistributed here.

## Reproducing the experiments

```bash
# 1. Fold file (already committed as splits/brats2020_5fold.json)
python scripts/make_folds.py --data-root "$TRAIN" --out splits/brats2020_5fold.json

# 2. Train and evaluate one configuration on one fold (about 5-6 h on a T4)
python scripts/train.py --data-root "$TRAIN" --folds-file splits/brats2020_5fold.json --fold 0 \
    --config K1 --epochs 100 --cache-dir /tmp/brats_cache --out-dir runs/K1_f0
#    resume an interrupted run with: --resume runs/K1_f0/last.pt

# 3. Sparse-slice benchmark on the held-out fold (same slices for every model)
python scripts/sparse_benchmark.py --data-root "$TRAIN" --folds-file splits/brats2020_5fold.json --fold 0 \
    --out-dir runs/sparse_f0 --checkpoint A=runs/A_f0/last.pt --checkpoint K1=runs/K1_f0/last.pt \
    --k 1 2 3 5 8 10 15 20
```

Each training run writes `history.csv`, `last.pt`, `per_case.csv` (held-out metrics per case) and `summary.json`.

On Kaggle, `kaggle/main_A_K1.ipynb` trains two configurations of one fold in parallel (one per GPU), and `kaggle/eval_A_K1.ipynb` runs the sparse benchmark and ET post-processing for that fold.

## TumorMesh Studio (web demo)

A local web application that segments a case from three NIfTI files and shows the result in 2D and 3D.

![TumorMesh Studio](docs/images/tumormesh-studio.png)

| Model in the Studio | Checkpoint | Use it for |
|---|---|---|
| **LATUPNet A** (default) | `outputs/latupnet_A_fold4_epoch100.pt` | Full 1 mm volumes, such as BraTS data |
| **LATUPNet K1 (thick slices)** | `outputs/latupnet_K1_fold4_epoch100.pt` | Scans with thick axial slices (about 3 mm or more). Chosen automatically when the T1ce z spacing is above 2.5 mm |
| Latup-net-wavelet (legacy) | `outputs/best_latupnet_wavelet_region3_sigmoid_priority1.pth` | Earlier nine-channel model with a 128³ centre crop, kept for comparison |

A and K1 run exactly as in the evaluation above: brain-box preprocessing, sliding-window inference (128³ patches, 50 % overlap) and labels pasted back into the native grid. Both checkpoints come from fold 4, trained on the other four folds. Any fold would serve; the fold was not chosen by its test score. K1 receives a slice mask built from the z spacing and assumes the thick slices lie along the last image axis (axial for BraTS-oriented files).

**Features**
- **Input:** `T1ce`, `T2` and `FLAIR` NIfTI files from the same patient, checked for identical shape, affine and voxel spacing.
- **2D views:** axial, coronal and sagittal FLAIR overlays, plus tumour volumes.
- **Download:** the predicted mask as a NIfTI file in native patient space (T1ce affine and header preserved).
- **3D view:** interactive scene built with marching cubes and Three.js (separate NCR/NET, ED and ET surfaces, brain context, layer toggles, opacity, wireframe).

**Run**

1. Check that the checkpoints listed above are in `outputs/`. A missing checkpoint greys out its model.
2. Start the server:
   ```bash
   python -m uvicorn webapp.app:app --host 127.0.0.1 --port 8000
   ```
   On Windows, `.\run_app.ps1` picks a free port between 8000 and 8010.
3. Open `http://127.0.0.1:8000`. Do not open `webapp/static/index.html` directly.

Inference on a GPU takes a few seconds. On a CPU, A or K1 takes about one minute per case (typically 8 sliding windows).

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/status` | Available models and service status |
| `POST` | `/api/cases` | Upload multipart `t1ce`, `t2`, `flair` |
| `POST` | `/api/cases/{id}/diagnose?model_id=<id>` | Run a model (`latupnet-a`, `latupnet-k1` or `latup-net-wavelet`) |
| `GET` | `/api/cases/{id}/slice?index=n` | Input MRI preview |
| `GET` | `/api/cases/{id}/result-slice?axis=axial&index=n` | Segmentation overlay |
| `GET` | `/api/cases/{id}/mesh` | 3D mesh data |
| `GET` | `/api/cases/{id}/prediction` | Download the NIfTI mask |

**Troubleshooting**
- **Port in use:** start uvicorn with another `--port`.
- **A model is greyed out:** its checkpoint is missing from `outputs/`.
- **3D panel error (`reading 'precision'`):** the browser lost its WebGL context. Press `Ctrl+F5`, close older Studio tabs, or enable hardware acceleration.
- **GPU out of memory:** close other GPU programs and run one inference at a time.

## Limitations

- Sparse acquisitions are **simulated** from 1 mm volumes, along the axial axis only, with a box slice profile. Real thick-slice scans can also differ in contrast, in-plane resolution and slice misregistration.
- Training-time sparsification is applied to volumes normalised with all slices, while the benchmark normalises only the kept slices.
- Each configuration was trained once (one seed). Design choices were explored on fold 0, which is also one of the five test folds.
- Enhancing tumour remains the weakest region. Almost every case without enhancing tumour (24–25 of 27) receives a false-positive prediction, which drives most of the ET Dice and HD95 error.

## Acknowledgements and references

- **BraTS:**
  - B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)," *IEEE TMI*, 34(10), 2015. doi:10.1109/TMI.2014.2377694
  - S. Bakas et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features," *Scientific Data*, 4, 170117, 2017. doi:10.1038/sdata.2017.117
  - S. Bakas et al., "Identifying the best machine learning algorithms for brain tumor segmentation, progression assessment, and overall survival prediction in the BRATS challenge," arXiv:1811.02629, 2018.
- **Backbone:** E. J. Alwadee, X. Sun, Y. Qin, F. C. Langbein, "LATUP-Net: A Lightweight 3D Attention U-Net with Parallel Convolutions for Brain Tumor Segmentation," arXiv:2404.05911, 2024.
- **Compute:** Kaggle GPU notebooks.
