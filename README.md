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

**Starting point: the original notebook model.** The project began from a LATUPNet notebook (nine input channels: three MRI plus six wavelet channels; checkpoint from epoch 77; 128³ centre crop). It was scored on 73 validation cases from its own random split. That model is the *Latup-net-wavelet (legacy)* option in the web demo.

| Original notebook model, 73 cases | Dice WT | Dice TC | Dice ET | HD95 WT / TC / ET (mm) |
|---|---|---|---|---|
| Notebook protocol (128³ centre crop, cases with infinite HD95 dropped) | 0.915 | 0.877 | 0.747 | 4.7 / 5.1 / 4.3 |
| Same checkpoint and cases, scored with the protocol above | 0.893 | 0.855 | 0.728 | 6.6 / 6.5 / 26.1 |

- **The protocol alone lowers Dice by about 0.02 in every region.** Same checkpoint, same 73 cases. HD95 ET jumps because false enhancing tumour on cases with no enhancing tumour is now scored at 373 mm instead of being dropped.
- **The notebook numbers cannot be compared directly with the 5-fold table above.** They use different cases, a different protocol and a different number of epochs. Most of the remaining gap in WT/TC comes from the protocol change.

**The notebook architecture against the new configurations (fold 0, 74 cases).** The original checkpoint cannot be scored on the new folds, because its random training split overlaps them. Instead, **B** is the notebook architecture (nine channels, wavelet input) retrained with the new pipeline. Every row below uses the same 74 held-out cases, the same protocol and 100 epochs.

| Config | Inputs | Dice WT | Dice TC | Dice ET | Dice ET (68 true-ET cases) | HD95 WT / TC / ET (mm) |
|---|---|---|---|---|---|---|
| **B**: notebook architecture | 3 MRI + 6 wavelet | 0.898 | 0.868 | 0.762 | 0.814 | 6.08 / 5.46 / 28.29 |
| **A** | T1ce, T2, FLAIR | 0.902 | 0.869 | **0.771** | **0.824** | 5.76 / 4.90 / **28.08** |
| **K1** | + slice mask, sparse training, inter-slice loss | 0.900 | 0.870 | 0.764 | 0.816 | 5.77 / 5.30 / 28.20 |
| A-aug | sparse training, inter-slice loss | **0.905** | 0.869 | 0.745 | 0.811 | **5.55** / **4.41** / 33.38 |
| K0b | + slice mask, sparse training | 0.900 | **0.873** | 0.761 | 0.813 | 6.59 / 4.79 / 28.50 |

Paired difference to B over the same cases (sign-flip permutation test, 20 000 permutations, uncorrected):

| Config − B | Dice WT | Dice TC | Dice ET | Dice ET (true-ET cases) | HD95 TC (mm) |
|---|---|---|---|---|---|
| A | +0.004 (p = 0.17) | +0.001 | +0.009 (p = 0.50) | **+0.010 (p < 0.001)** | −0.56 (p = 0.71) |
| K1 | +0.001 | +0.002 | +0.002 | +0.002 (p = 0.50) | −0.17 (p = 0.30) |
| A-aug | **+0.006 (p = 0.03)** | +0.001 | −0.017 (p = 0.16) | −0.004 (p = 0.32) | −1.05 (p = 0.25) |
| K0b | +0.002 | +0.005 (p = 0.16) | −0.001 | −0.001 | **−0.68 (p = 0.01)** |

- **At 100 epochs, dropping the wavelet channels costs nothing on full volumes.** A matches B on WT and TC, and is better on ET in cases that contain enhancing tumour (+0.010, p < 0.001). A also needs no wavelet preprocessing and has a third of the input channels.
- **The new configurations add sparse-slice robustness at no full-volume cost against the notebook architecture.** K1 and K0b are not significantly worse than B on any region, and K0b has a lower HD95 TC (p = 0.01). Their full-volume cost of about 0.01 ET (section above) is measured against A, not against B.
- **B was not run on sparse slices.** The sparse gains are measured against A only.
- Single fold (74 cases), so small differences are within noise.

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

### Comparison with published results on BraTS 2020

> **Read with care.** The published numbers come from different splits, input modalities and scoring rules. None of them was re-run here. Treat this as context, not as a ranking.

All values are DSC (%) / HD95 (mm). The *ET (true-ET cases)* column drops the 27 cases with no enhancing tumour in the reference. The BraTS convention scores a false-positive prediction on those cases at 373 mm, which is where most of our ET HD95 comes from. The papers below do not say how they scored such cases.

**Full 1 mm volumes**

| Method | Evaluation | Inputs | WT | TC | ET | ET (true-ET cases) |
|---|---|---|---|---|---|---|
| **A (ours)** | 5-fold CV, 368 cases, BraTS conventions | T1ce, T2, FLAIR | **89.88** / 7.90 | **84.53** / 6.98 | 75.23 / 28.80 | 80.31 / 4.82 |
| **K1 (ours)** | same | same + slice mask | 89.62 / 8.24 | 83.71 / 8.19 | 74.00 / 29.85 | 79.28 / 4.86 |
| LATUP-Net, original paper [1] | 5-fold CV | T1ce, T2, FLAIR | 88.41 | 83.82 | 73.67 | – |
| Skinny [6] | reported in [2], Table 2 | – | 88.80 / 4.55 | 74.90 / 10.68 | 70.30 / 40.13 | – |
| Original MVP U-Net [7] | same | – | 79.90 / 26.88 | 63.50 / 29.83 | 60.00 / 56.66 | – |
| MTAU [8] | same | – | 72.00 / 20.81 | 61.00 / 24.22 | 59.00 / 38.87 | – |
| Agravat et al. [9] | same | – | 88.20 / 6.23 | 83.20 / 6.99 | 78.20 / 29.27 | – |
| Xu et al. [10] | same | – | 88.54 / 6.01 | 80.66 / 10.15 | 75.98 / 24.72 | – |

LATUP-Net is the backbone used here. With the same three input channels, our retrained A scores slightly higher than the original paper under a stricter protocol (native space, empty-ET cases kept). The original paper reports Dice only in its abstract, so its HD95 is not listed.

**Sparse axial slices (gap / thin slices only)**

InterFrameNet [2] keeps the first and last slice of each window of *N* slices, so the kept slices are *N* − 1 slices apart. Each row below pairs window *N* with our spacing *k* = *N*: our input is one slice sparser than theirs, which works against us. Their baselines fill missing slices by averaging (*mean*), our A by linear interpolation. Our rows are the *thin* profile, which matches their setting. They use all four modalities and a random 70/10/20 split.

| Spacing | Method | Inputs | WT | TC | ET | ET (true-ET cases) |
|---|---|---|---|---|---|---|
| N = 5 / k = 5 | SwinUNETR [3], mean | 4 modalities | 89.66 / 5.49 | 83.63 / 6.39 | 74.94 / 6.59 | – |
| | SegResNet [4], mean | 4 modalities | 89.80 / 5.37 | 84.67 / 5.64 | 75.92 / 5.89 | – |
| | InterFrameNet [2] | 4 modalities | **90.06** / 5.09 | **85.25** / 4.80 | **77.70** / 4.90 | – |
| | A, interpolate (ours) | 3 modalities | 87.15 / 11.57 | 81.06 / 10.44 | 68.05 / 34.30 | 73.15 / 8.56 |
| | K1 (ours) | 3 modalities | 88.83 / 8.23 | 82.03 / 7.86 | 69.77 / 30.28 | 74.70 / 5.32 |
| N = 10 / k = 10 | SwinUNETR [3], mean | 4 modalities | 84.34 / 6.65 | 79.11 / 7.23 | 62.41 / 8.83 | – |
| | SegResNet [4], mean | 4 modalities | 84.91 / 6.17 | 79.66 / 6.70 | 63.83 / 8.40 | – |
| | InterFrameNet [2] | 4 modalities | **87.67** / 5.61 | **80.91** / 6.91 | **68.30** / 8.08 | – |
| | A, interpolate (ours) | 3 modalities | 82.38 / 16.47 | 75.16 / 16.11 | 57.51 / 40.60 | 62.07 / 14.27 |
| | K1 (ours) | 3 modalities | 85.54 / 10.32 | 78.09 / 9.99 | 60.69 / 34.70 | 64.90 / 10.09 |
| N = 15 / k = 15 | SwinUNETR [3], mean | 4 modalities | 76.03 / 8.50 | 71.46 / 9.10 | 50.28 / 12.67 | – |
| | SegResNet [4], mean | 4 modalities | 77.11 / 8.29 | 72.34 / 8.51 | 52.09 / 11.59 | – |
| | InterFrameNet [2] | 4 modalities | **84.77** / 7.12 | **77.69** / 7.46 | **61.76** / 9.64 | – |
| | A, interpolate (ours) | 3 modalities | 77.74 / 19.47 | 69.76 / 18.24 | 50.58 / 40.02 | 54.30 / 14.74 |
| | K1 (ours) | 3 modalities | 80.97 / 12.44 | 72.73 / 12.42 | 52.60 / 35.60 | 56.18 / 11.06 |
| N = 20 / k = 20 | SwinUNETR [3], mean | 4 modalities | 67.65 / 11.04 | 62.82 / 12.76 | 40.45 / 16.59 | – |
| | SegResNet [4], mean | 4 modalities | 69.24 / 11.23 | 64.58 / 11.26 | 42.29 / 15.17 | – |
| | InterFrameNet [2] | 4 modalities | **80.86** / 8.11 | **74.51** / 7.85 | **54.33** / 11.43 | – |
| | A, interpolate (ours) | 3 modalities | 73.64 / 21.60 | 64.95 / 21.44 | 44.90 / 41.77 | 47.87 / 17.73 |
| | K1 (ours) | 3 modalities | 76.74 / 14.95 | 67.95 / 14.32 | 46.75 / 36.37 | 49.86 / 11.90 |

Our values are means over all 368 cases. [2] also reports UNETR [5] and nearest-slice copying, which score below the rows shown.

- **InterFrameNet is best at every spacing.** K1 trails it by about 1–4 points of WT Dice, 3–7 points of TC and 8–9 points of ET.
- **Against the retrained SwinUNETR and SegResNet baselines in [2], K1 gains as slices get sparser.** At k = 15 and 20 it is higher on all three regions (WT +3.9 and +7.5 points over SegResNet-mean). At k = 10 it is higher on WT only, with TC 1.6 and ET 3.1 points lower. At k = 5 it is lower on all three (WT −1.0, TC −2.6, ET −6.2). K1 uses three modalities, about 3 M parameters and input one slice sparser.
- **HD95 is not comparable.** Ours follows the BraTS convention for empty cases and is measured in native space; [2] does not describe its convention. On true-ET cases our ET HD95 (5–12 mm) is in the same range as theirs.
- **What [2] does not report and we do:** thick-slice profiles, surface Dice of the meshes, 5-fold cross-validation with paired tests, and parameter counts.

### What did not work

| Idea | Outcome |
|---|---|
| SDF head on the full volume (implicit surfaces) | Lower Dice, and surface meshes no better than marching cubes on the predicted mask |
| Six 3D wavelet energy channels (original LATUPNet input) | 3 MRI channels alone did better at 30 epochs (fold 0, all regions p < 0.01). At 100 epochs the gap closes, except ET on true-ET cases (+0.010 for 3 channels, p < 0.001). See the fold-0 comparison above |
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
- **Three of the four BraTS modalities are used** (T1ce, T2, FLAIR; native T1 is left out, as in the original LATUP-Net [1]). Most published BraTS methods, including all those in the sparse-slice comparison [2], use all four. Part of the gap to them may come from this, but the effect of adding T1 was not measured here.
- Each configuration was trained once (one seed). Design choices were explored on fold 0, which is also one of the five test folds.
- Enhancing tumour remains the weakest region. Almost every case without enhancing tumour (24–25 of 27) receives a false-positive prediction, which drives most of the ET Dice and HD95 error.

## Acknowledgements

- **Data:** BraTS 2020 [11]–[13]. We thank the challenge organisers and the contributing institutions. The data are used under the BraTS data usage terms and are not redistributed here; we used the Kaggle mirror [`awsaf49/brats20-dataset-training-validation`](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation).
- **Backbone:** the model architecture follows LATUP-Net [1]. We thank its authors for describing it in enough detail to reimplement.
- **Software:** PyTorch, NumPy, SciPy, nibabel, scikit-image (marching cubes), PyWavelets, scikit-learn, FastAPI and Uvicorn; Three.js for the 3D view of the web demo.
- **Compute:** all training and evaluation ran on free Kaggle GPU notebooks (2 × NVIDIA T4, 12-hour sessions).

## References

Numbers in square brackets match the citations in the comparison tables above. Results of [3]–[10] on BraTS 2020 are quoted from [2], not from the original papers.

**Backbone and closest work**

1. E. J. Alwadee, X. Sun, Y. Qin, F. C. Langbein, "LATUP-Net: A Lightweight 3D Attention U-Net with Parallel Convolutions for Brain Tumor Segmentation," arXiv:2404.05911, 2024.
2. H. Yang, Y. Chen, X. Hu, S. Nelakuditi, Y. Tong, S. Ma, F. Guo, "Beyond Slice-by-Slice: 3D Lesion Segmentation via Cross-Frame Prediction" (InterFrameNet), in *Proc. ECAI 2025*, IOS Press, pp. 715 ff., 2025. doi:10.3233/FAIA250871

**Methods in the comparison tables**

3. A. Hatamizadeh, V. Nath, Y. Tang, D. Yang, H. R. Roth, D. Xu, "Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images," in *BrainLes 2021 (MICCAI workshop)*, Springer, pp. 272–284, 2022.
4. A. Myronenko, "3D MRI Brain Tumor Segmentation Using Autoencoder Regularization" (SegResNet), in *BrainLes 2018 (MICCAI workshop)*, Springer, pp. 311–320, 2019.
5. A. Hatamizadeh, Y. Tang, V. Nath, D. Yang, A. Myronenko, B. Landman, H. R. Roth, D. Xu, "UNETR: Transformers for 3D Medical Image Segmentation," in *Proc. IEEE/CVF WACV*, pp. 574–584, 2022.
6. T. Tarasiewicz, M. Kawulok, J. Nalepa, "Lightweight U-Nets for Brain Tumor Segmentation" (Skinny), in *BrainLes 2020 (MICCAI workshop)*, Springer, pp. 3–14, 2021.
7. C. Zhao, Z. Zhao, Q. Zeng, Y. Feng, "MVP U-Net: Multi-View Pointwise U-Net for Brain Tumor Segmentation," in *BrainLes 2020 (MICCAI workshop)*, Springer, pp. 93–103, 2021.
8. N. Awasthi, R. Pardasani, S. Gupta, "Multi-Threshold Attention U-Net (MTAU) Based Model for Multimodal Brain Tumor Segmentation in MRI Scans," in *BrainLes 2020 (MICCAI workshop)*, Springer, pp. 168–178, 2021.
9. R. R. Agravat, M. S. Raval, "3D Semantic Segmentation of Brain Tumor for Overall Survival Prediction," in *BrainLes 2020 (MICCAI workshop)*, Springer, pp. 215–227, 2021.
10. J. H. Xu, W. P. K. Teng, X. J. Wang, A. Nürnberger, "A Deep Supervised U-Attention Net for Pixel-Wise Brain Tumor Segmentation," in *BrainLes 2020 (MICCAI workshop)*, Springer, pp. 278–289, 2021.

**Dataset**

11. B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)," *IEEE Transactions on Medical Imaging*, 34(10), pp. 1993–2024, 2015. doi:10.1109/TMI.2014.2377694
12. S. Bakas et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features," *Scientific Data*, 4, 170117, 2017. doi:10.1038/sdata.2017.117
13. S. Bakas et al., "Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge," arXiv:1811.02629, 2018.
