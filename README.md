# PairedColour

**Breast lesion classification across available ultrasound modes**

PairedColour combines a patient-level image network with a reliability-weighted kernel predictor. It estimates the probability of malignancy using any nonempty combination of B-mode (B), Doppler (D) and elastography (E). The study uses the public US3M dataset from [Yan et al.](https://doi.org/10.1016/j.inffus.2024.102592).

This repository covers the five-fold US3M experiment, its controls and ablations. The study evaluated simulated omissions in complete examinations. Reuse of US3M during method development makes this an exploratory internal validation. An independent multimodal cohort would be necessary to assess transfer. The code serves research purposes only.

## Results

The study retained 1,520 frames from 246 case identifiers after checking for duplicates. Each case contributed to exactly one outer test fold. The table gives the unweighted mean of the five fold estimates.

| Available modes | AUROC | Brier score | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| B | 0.8828 | 0.1440 | 0.8029 | 0.7754 |
| D | 0.7952 | 0.1874 | 0.9019 | 0.3768 |
| E | 0.8976 | 0.1329 | 0.7871 | 0.7973 |
| BD | 0.8816 | 0.1498 | 0.8824 | 0.5936 |
| BE | 0.9353 | 0.1029 | 0.8138 | 0.8948 |
| DE | 0.9125 | 0.1190 | 0.8738 | 0.7340 |
| BDE | 0.9323 | 0.1060 | 0.8438 | 0.8458 |
| Equal average across all seven | 0.8910 | 0.1346 | 0.8437 | 0.7168 |

The Brier score measures mean squared probability error. Lower values indicate less error. For the seven-condition mean, PairedColour reduced the Brier score by 0.00407 relative to DualMean (paired 95% interval for the reduction, 0.00149 to 0.00667). The AUROC difference of 0.00494 had an interval spanning zero (−0.00030 to 0.01051). These pointwise intervals condition on the fitted models. They do not account for model selection or multiplicity.

| File | Contents |
|---|---|
| [cv_folds.csv](results/cv_folds.csv) | Fold-level estimates, cutoffs and confusion counts |
| [cv_summary.csv](results/cv_summary.csv) | Means across folds, 95% percentile intervals and the five individual estimates |
| [cv_contrasts.csv](results/cv_contrasts.csv) | Paired differences, intervals and counts of favourable folds |
| [PROTOCOL.md](PROTOCOL.md) | Cohort audit, fold generation, mechanism, controls, definitions and source credits |

## Check the evidence on a CPU

The seven tests check split isolation, kernel centring, reliability weighting, calibration, weighted AUROC with tied scores, scenario aggregation and numerical consistency of all three reference tables. They require no patient data.

Run from the checkout root with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=2" "pandas>=2.2" scipy scikit-learn
python -m unittest discover -s tests -v
python -m pairedcolour.verify
```

## Reproduce the image experiment

Use Linux, Bash and one or two NVIDIA GPUs with bfloat16 support. The study used Python 3.12, PyTorch 2.9.1, CUDA 12.8 and two NVIDIA RTX PRO 4500 Blackwell Server Edition GPUs. A single device can process the same fits sequentially. Use a clean Python environment with the CUDA wheels and study dependencies.

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
mkdir -p work/weights
```

Obtain the [original US3M archive on Kaggle](https://www.kaggle.com/datasets/timesxy/multimodal-breast-ultrasound-dataset-us3m) under the [authors’ terms](https://github.com/TimesXY/TDF_Net#dataset) for noncommercial research or education. Save the original ZIP as `work/us3m.zip`. It must contain `BD3M.xlsx` and the image hierarchy `US3M/US3M/BD3M/`. Keep the ZIP intact. Repacking changes the archive hash.

Download the public pretrained weights from their original hosts after reviewing the applicable terms.

```bash
curl -fL --retry 3 -o work/weights/r18.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
curl -fL --retry 3 -o work/weights/conv.pth https://download.pytorch.org/models/convnext_tiny-983f1562.pth
curl -fL --retry 3 -o work/weights/dino.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
```

Choose one command. The launcher verifies all four hashes and the exact fold assignments before fitting. It keeps generated files under `work/` and preserves the published tables in `results/`.

```bash
# One GPU
bash run.sh

# Two GPUs, one process per device
GPUS=2 GPU0=0 GPU1=1 CPU_WORKERS=8 bash run.sh
```

Add `--save-checkpoints` to retain the 25 full outer-training networks. The default saves only their predictions and the inner held-out scores. For an interrupted run, set `RESUME=1` only if the inputs, software and method settings remain unchanged. The launcher rebuilds the image features, then reuses completed network score files. Start from a new checkout after any change to the model or inputs.

## Inspect a local run

```bash
# Compare a fresh run with all published numerical fields
python -m pairedcolour.verify --compare

# Regenerate statistics only, using existing work/results/cv_ensemble.csv
python -m pairedcolour.evaluate --stats-only
```

The study replayed this implementation from the original cached encoder features and held-out network margins. All 560 fold rows, 768 summaries and 1,296 paired contrasts matched the study tables under the strict check. The largest absolute numerical discrepancy was approximately 8.33 × 10⁻¹⁷. This checks the fusion, calibration and statistics stages.

The comparison prints maximum absolute discrepancies by column. The optional `--strict` mode tests equality to within 1e−10 for replay with the original cached scores. Device kernels, numerical libraries and image batching can affect a fresh training run. This US3M-only release separates the multimodal pipeline from other cohort analyses. The archived tables originate from the study implementation. A complete new run from raw images in this standalone checkout remains to be verified.

Keep the entire `work/` directory private. It contains source images, case identifiers, labels, fitted features and per-case predictions. The public evidence contains aggregate statistics only.

## Figures and paired changes

With the plotting dependencies installed, the first command reads the public aggregate tables. The other commands require a local experiment with held-out probabilities. The final command also requires the outer weights saved with `--save-checkpoints` and an NVIDIA GPU. Do not share the resulting case-level files or source images.

```bash
python scripts/quantitative.py --source results --output work/figures
python -m pairedcolour.additions
python scripts/performance.py --scores work/results/cv_ensemble.csv --output work/figures
python -m pairedcolour.panels
```

[additions.csv](results/additions.csv) reports all 12 changes from a nonempty subset of modes to a strict superset. The paired bootstrap uses the same patient counts across input sets in each draw. Each interval uses the 95th percentile of the maximum absolute deviation across those 12 contrasts after scaling by the bootstrap standard deviation for each contrast. The bands apply to one metric at a time and condition on the original fits. Changes in correct and incorrect calls use either separate calibrated cutoffs or a common 0.5 cutoff.

The local panel script uses the case closest to the median risk in each of the four outcome groups, then two distinct cases with representative score changes among corrected and newly incorrect B-to-BDE calls. It shows the first frame per mode. The signed activation maps use the last ResNet block and explain only the neural score. They do not delineate lesions. A new fit may select different examples. See [Grad-CAM](https://doi.org/10.1109/ICCV.2017.74) for the gradient-weighted activation approach.
