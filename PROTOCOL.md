# Evaluation protocol

## Cohort

[prepare.py](pairedcolour/prepare.py) reads the US3M workbook in its original row order and orders the JPEG frames lexicographically within each case. A US3M case identifier serves as the grouping unit. The public release contains 145 benign and 103 malignant cases. An image-level similarity screen checks exact decoded pixel hashes and compares a 63-bit perceptual hash from a 48 × 48 grayscale image. A pair passes the near-duplicate screen when the Hamming distance is at most eight and the centred intensity correlation reaches 0.965.

The procedure counts an exact repeat in the same mode of the same case once. For a same-label cross-case match, it retains the earlier entry. A discordant cross-case match excludes both entries. The screen excluded two benign records, leaving 143 benign and 103 malignant cases. Similarity cannot establish identity. The script resizes accepted images to 392 × 392 pixels with area interpolation, preserves RGB colour and checks that each case has all three modes.

The release regenerates the same outer and inner folds from the workbook. The canonical UTF-8 CSV with LF line endings has SHA-256 digest `15542701059c39bc79cf708bce69dc0b670b83accdc020deea43016a32f28b09`. Only the digest appears in the public release.

## Partitions and training

1. Stratified five-fold allocation uses seed 90314. Outer fold j, numbered from zero, holds out 49 or 50 cases.
2. A stratified random split with seed 50221 + j sets aside 25 further cases for calibration. The remaining 171 or 172 cases supply model fitting.
3. Within each outer training partition, five inner folds use seed 2514 + j. Each inner fit predicts the cases absent from its training data. The model seeds for folds 0 through 4 are 11, 23, 37, 53 and 71.
4. Five separate fits use the entire outer training partition, each with one of the same five seeds. Each predicts the calibration and test cases. The final estimator averages the five calibrated probabilities and the five cutoffs.
5. The entire experiment therefore uses 25 inner fits and 25 full training fits. One case contributes once per training epoch irrespective of its frame count.

## Two complementary predictions

**Patient network.** [network.py](pairedcolour/network.py) pools ImageNet-initialized ResNet-18 features within each mode of a case. A shared linear head and a mode-specific residual head produce a margin. A small network learns to estimate how omitting one mode changes squared probability error in uniform combinations. Its target uses the current training batch with gradients stopped. A masked softmax gives the available branches 75% of their weight, with the remaining 25% distributed uniformly. The same training step evaluates all seven masks. The inference check perturbs unavailable branches to verify that the output for the observed subset remains unchanged.

[train.py](pairedcolour/train.py) runs 18 epochs with AdamW, weight decay 0.02, one-cycle maximum learning rates of 0.00016 and 0.0017 for encoder and heads, and a gradient-norm cap of 1. Batches contain at most 19 cases. All frames of a case share the geometric augmentation. The model averages original and horizontally reflected features during evaluation.

**Kernel predictor.** [encode.py](pairedcolour/encode.py) extracts frozen DINOv2 ViT-B/14 and ConvNeXt-Tiny features from original, cropped, multiscale, intensity and colour-difference inputs. For normalized RGB, luminance Y equals 0.299R + 0.587G + 0.114B. The chroma input clips 0.5 + 1.35(RGB − Y) to the unit interval. The transformations describe displayed pixels. They cannot measure blood flow velocity or stiffness.

[fusion.py](pairedcolour/fusion.py) draws 88% of the feature coordinates per encoder and representation family using the seed of each outer fit. It pools frames by case and mode before constructing normalized linear kernels centred on the outer training features. The RGB kernel combines original, medium and zoom scores in proportions 0.50, 0.25 and 0.25. The original representation blends the full image and a crop with weights 0.65 and 0.35. B-mode uses 70% RGB kernel and 30% intensity kernel. Doppler and elastography each use 60% RGB, 20% intensity and 20% chroma kernel.

For each available subset, the single-mode margins from inner held-out predictions determine one Brier error per mode. The kernel coefficients combine 75% softmax of negative ten times those errors with 25% uniform weighting. This estimate varies by outer training set and subset. The patient network separately determines case-specific mode weights. Kernel ridge regression uses a regularization coefficient of 0.6. The model multiplies the mean-centred prediction relative to 0.5 by five to obtain a margin.

**PairedColour.** The final score averages the patient-network and reliability-weighted kernel margins. A bounded positive-slope logistic model fits a slope and intercept separately for each model, outer fold, seed and available subset on the 25 calibration cases. Its penalty is half the sum of squared departures from slope one and intercept zero. The threshold is the sorted malignant calibration score at zero-based index floor(0.1 × malignant count). The procedure targets 90% sensitivity in calibration. Actual sensitivity can decrease on held-out cases.

## Controls and ablations

| Code | Definition |
|---|---|
| MatchedConcat | Concatenation of the original frozen features for the available modes followed by kernel ridge regression |
| Paired | Patient network alone |
| DualMean | Equal average of MatchedConcat and Paired margins |
| ScaleMean | Equal mean of available multiscale RGB kernels |
| Chroma | Equal mean of available mode kernels with the intensity and chroma components |
| PrecisionMix | Reliability-weighted kernel predictor alone |
| PairedRGB | Paired plus the reliability-weighted multiscale RGB kernel score |
| PairedIntensity | Paired plus a reliability-weighted 70% RGB and 30% intensity kernel score in every mode |
| Interaction | Blend of the uniform mode kernel and pairwise kernel products with altered regularization |
| TriFamily | Mean of MatchedConcat, Paired and PrecisionMix margins |
| TriUniform | Replace PrecisionMix in TriFamily with Chroma |
| TriRGB | Replace PrecisionMix with reliability-weighted RGB kernels |
| TriIntensity | Replace PrecisionMix with reliability-weighted RGB and intensity kernels |
| MarginMix | Bounded nonnegative stack of five margins fitted with penalized logistic loss |
| ErrorCov | Convex stack fitted by penalized residual second moments |

All kernel comparisons use only US3M training cases. The supplementary stacking controls share an unsupervised centring transformation fitted on all outer training features. The model fit, centring and calibration for each fold exclude its outer test cases.

## Statistics

[evaluate.py](pairedcolour/evaluate.py) estimates AUROC with half-credit for ties. Each fold receives equal weight. Each bootstrap draw samples patients with replacement within each fold. The analysis shares these case counts across models and input combinations. It computes all paired contrasts within a draw before taking the 2.5th and 97.5th percentiles across 5,000 draws using seed 99887. The intervals reflect resampling of the observed cases conditional on fitted predictions. They omit uncertainty from retraining and the reuse of US3M in development.

| Scenario code | Interpretation |
|---|---|
| B, D, E, BD, BE, DE, BDE | The specified inputs only |
| all7 | Arithmetic mean across the seven subsets |
| incomplete6 | Arithmetic mean across the six subsets omitting at least one mode |
| with_B4 | Mean across B, BD, BE and BDE |
| worst7 | Lowest AUROC, sensitivity or specificity, or highest Brier score, within each draw and fold |
| balanced | Equal average of BDE and incomplete6 |

A difference equals the named model minus the reference. A positive AUROC difference and a negative Brier difference favour the named model. Fold wins count favourable differences larger than 1e−9 in magnitude. The columns fold1 to fold5 correspond to zero-based outer indices 0 to 4 in the fold table.

## Source credits

- Yan et al. [TDF-Net](https://doi.org/10.1016/j.inffus.2024.102592), *Information Fusion* 112, 102592 (2024). [US3M data](https://www.kaggle.com/datasets/timesxy/multimodal-breast-ultrasound-dataset-us3m) and [authors’ conditions of use](https://github.com/TimesXY/TDF_Net#dataset).
- He et al. [Deep Residual Learning for Image Recognition](https://doi.org/10.1109/CVPR.2016.90) (2016). [TorchVision models](https://github.com/pytorch/vision).
- Liu et al. [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545) (2022). [ConvNeXt project](https://github.com/facebookresearch/ConvNeXt). The implementation here uses the TorchVision model.
- Oquab et al. [DINOv2](https://arxiv.org/abs/2304.07193). [DINOv2 project](https://github.com/facebookresearch/dinov2). The frozen ViT uses the [timm implementation](https://github.com/huggingface/pytorch-image-models) and the original public checkpoint.

The repository contains the experiment-specific implementation. The US3M study credits refer to the dataset and clinical task. This code does not train TDF-Net. Dataset and pretrained model terms remain with their respective providers.
