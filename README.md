# MCNN

Code, fold assignments and results for **MCNN**, a convolutional neural network that classifies
crops of marine-debris objects in forward-looking sonar (FLS) images of the Marine Debris FLS
datasets, and for its evaluation under random splits and under scene-grouped cross-validation.

## Setup
`uv sync`. The dataset goes in `data/raw/` (git-ignored): a sparse clone of
`mvaldenegro/marine-debris-fls-datasets`, folders `md_fls_dataset/data/watertank-cropped`
(cropped set) and `md_fls_dataset/data/watertank-segmentation` (full frames, commit `4a77998`).

## Model
`sonar_cnn.models.MCNNTable2` (model name `mcnn_t2`): three 5x5 convolutions with 32 filters and
stride 2, 3x3/stride-2 max pooling, two 3x3 convolutions with 64 filters, 3x3/stride-2 max
pooling, a 2x2 convolution with 128 filters, batch normalization, fully connected layers with 256
and 10 units; a ReLU follows every convolution and the first fully connected layer. Input: the
crop zero-padded to 305x305. 2,797,706 parameters, 236.9 M MACs per crop.

## Random splits of the cropped set and shortcut probes
`watertank-cropped` (2,364 crops, 10 classes), stratified random splits, 3 seeds, AdamW lr 1e-3,
cosine schedule, 30 epochs (50 with random resizing), weights of the last epoch:

```
./run_t2.sh     # 80/20 and 90/10 splits, silhouette probe, group split, scene and random folds
./run_t2b.sh    # random-size probes, group split and near-duplicate-filtered set
```

Results: `results/mcnn_t2_*.json` (per-class precision/recall/F1 and confusion matrices).
Input modes: `pad` (centred zero-pad to 305x305), `silhouette` (padded, content replaced by 1s),
`randsize-pad` (random size in [48, 160] per axis, independent of class) and `-constant` probes.
Splits: `random` (stratified) and `group` (pseudo-sequences: single-linkage chains of 32x32
thumbnails with correlation >= 0.85, kept on one side). `sonar_cnn.dupes` and `sonar_cnn.dedup`
measure and filter near-duplicate crops.

## Scene-grouped evaluation on full frames (`sonar_cnn.scene`)

Instead of `watertank-cropped`, the crops are cut from the 1,868 full frames of
`watertank-segmentation` (every annotated box of the ten debris classes, 2,826 crops, zero-padded
to 305x305), so they can be assigned to folds that keep each recording scene on one side of the split. Add the
frames to the sparse dataset clone with
`git -C data/raw/marine-debris-fls-datasets sparse-checkout add md_fls_dataset/data/watertank-segmentation`
(commit `4a77998`).

- `splits/scene_folds_v1.json`: frames grouped into scenes reconstructed from the box layouts and
  assigned to five folds (fold k test, fold k+1 validation, the rest training).
- `splits/random_folds_v1.json`: the same frames assigned to five folds of the same sizes at
  random (image level), for comparison; selected with `MCNN_SPLIT=splits/random_folds_v1.json`.
- Models: MCNN (`--arch mcnn_t2`),
  MobileNetV3-Small and ShuffleNetV2 x0.5 from scratch with a one-channel first convolution, all
  with MCNN's recipe (AdamW lr 1e-3, wd 1e-4, cosine, 30 epochs, batch 32, best validation epoch).

```
uv run python -m sonar_cnn.scene.classifiers train --arch mcnn_t2 --seeds 0 1 2   # also mnv3s, shufv2x05
uv run python -m sonar_cnn.scene.classifiers summary --arch mnv3s                 # -> results/scene_cv/
MCNN_SPLIT=splits/random_folds_v1.json uv run python -m sonar_cnn.scene.classifiers train --arch mcnn_t2 --prefix rcls
uv run python -m sonar_cnn.scene.classifiers summary --arch mcnn_t2 --prefix rcls
uv run python -m sonar_cnn.scene.material [--random] [--ablation]                # microplastic sources vs other debris
uv run python -m sonar_cnn.scene.overlap                                           # share of test frames whose scene occurs in training
```

Scene folds, pooled over the five test folds, mean ± sd over three seeds:

| Model | Params | MACs/crop | Accuracy | Macro-F1 |
|---|---|---|---|---|
| MCNN (`mcnn_t2`) | 2.80 M | 236.9 M | 76.2 ± 2.0 | 69.6 ± 3.3 |
| MobileNetV3-Small | 1.53 M | 103.0 M | 71.9 ± 0.8 | 65.3 ± 1.8 |
| ShuffleNetV2 x0.5 | 0.35 M | 68.1 M | 66.7 ± 2.1 | 58.3 ± 2.3 |

Random image-level folds of the same sizes (same frames, recipe and evaluator; 90-96% of the
test frames of each fold share their scene with training frames):

| Model | Accuracy | Macro-F1 | Scene folds → random: accuracy gain |
|---|---|---|---|
| MCNN (`mcnn_t2`) | 95.9 ± 0.0 | 95.4 ± 0.2 | +19.7 |
| MobileNetV3-Small | 93.7 ± 0.8 | 92.7 ± 1.0 | +21.8 |
| ShuffleNetV2 x0.5 | 88.7 ± 1.4 | 86.2 ± 1.5 | +22.0 |

Microplastic sources vs other debris, F1 of the microplastic group (scene / random folds): MCNN
86.5 / 98.2, MobileNetV3-Small 81.6 / 96.8, ShuffleNetV2 x0.5 75.5 / 92.9.


## Design study (MCNN-v2)
Five modifications of MCNN under the scene-grouped folds, chosen among on validation data only by
a rule fixed in `results/ablation/PLAN.md` before their runs; selection and test results of every
variant in `results/ablation/` (`selection.txt`, `selection.json`, `material_summary.json`).

## Other code
`sonar_cnn.models` also contains exploratory networks that are not part of the paper: `MCNN`
(the same layers with 2x2 pooling) and `VarCNN` (a fully convolutional network on crops at their
own size, with masked batch normalization; `tests/test_varcnn.py`), with the scripts
`run_all.sh`, `run_randsize.sh`, `run_group.sh`, `run_dedup.sh` and `run_rerun.sh` that train them.

## License

The code is released under the MIT License (see `LICENSE`). The sonar images are not included;
they belong to the Marine Debris FLS datasets
(<https://github.com/mvaldenegro/marine-debris-fls-datasets>, doi:10.5281/zenodo.15101686),
distributed under CC BY-NC-SA 4.0. The fold files in `splits/` list frame identifiers of that
dataset; cite the dataset when using them.
