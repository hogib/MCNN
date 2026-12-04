# Revision experiments (pre-registered 2026-12-04, before any run)

These experiments answer two AI reviews and Bülent Hoca's comments on the MCNN manuscript
(SIVP submission). The user approved the scope: cheap checks, fair-baseline runs, and more seeds
with bootstrap intervals. The training code and recipe are unchanged (`scene/classifiers.py`):
AdamW, lr 1e-3, weight decay 1e-4, batch 32, 30 epochs with a cosine schedule, best epoch on the
validation fold, scene-grouped folds `splits/` as in the paper. Only what is listed below
changes.

## R1 More seeds (3 → 5)

- **Seeds:** 3 and 4, for every configuration in the paper's main comparison tables.
  - Table P3, scene-grouped folds (`cls_`): mcnn_t2 (MCNN), mnv3s, shufv2x05.
  - Table P3, random folds (`rcls_`, `MCNN_SPLIT=splits/random_folds_v1.json`): the same three.
  - The augmented comparison (Table "refs"):
    - `abl_aug_mcnn_t2` (MCNN V1);
    - `aug_` mnv3s, shufv2x05, resnet18, mnv3s_pt, resnet18_pt.
  - MCNN-v2: `abl_aug_c160_mcnn_t2_bn_gap`.
- **The design study stays at three seeds** (variants V2–V4 are not extended). Its selection rule
  was fixed and applied on three seeds and is not re-run. Its test figures for V0, V1 and V5 are
  reported at five seeds, noting that selection used seeds 0–2.
- **Statistics, replacing the current tests:**
  - every table reports mean ± sd over five seeds;
  - differences are tested with the fold-level paired t-test (5 folds, seed-averaged, df = 4),
    with Holm correction across the comparisons within each table;
  - 95% intervals of pooled accuracy and of paired differences come from a bootstrap of the
    191 scenes: 2,000 resamples, percentile intervals, with the seed-averaged predictions of each
    object.

## R2 References at the MCNN-v2 canvas (160 × 160)

- **Runs:** `--aug --canvas 160`, prefix `c160`, seeds 0–4, for mnv3s, shufv2x05, resnet18,
  mnv3s_pt and resnet18_pt. Crops larger than 160 px are shrunk as for MCNN-v2
  (`pad_canvas`).
- **Purpose:** separates the effect of the smaller canvas from the effect of the MCNN-v2
  architecture (reviewer 1, major 2).
- **Reported:** accuracy, macro F1, MACs and the paired difference from MCNN-v2.

## R3 Training sanity checks (seeds 0–2)

- **(a) Longer training:** scratch networks without augmentation, 100 epochs instead of 30
  (`--epochs 100`, prefix `e100`). Run for mnv3s, shufv2x05, and mcnn_t2 for symmetry.
- **(b) Lower learning rate:** pretrained networks with augmentation, lr 1e-4 instead of 1e-3
  (`--aug --lr 1e-4`, prefix `lr4`). Run for mnv3s_pt and resnet18_pt.
- **Reading:** if a reference network gains more than 2.0 points of pooled accuracy, the paper
  reports it in the better setting and its comparisons are updated. The user decides the wording
  if a conclusion changes. Otherwise the checks are reported in the supplement as sanity checks.

## R4 Probes without training

- **(a) Residual similarity under the scene folds:** for every test crop, the highest correlation
  of its 32 × 32 thumbnail with any training-fold crop of the same run. Reported:
  - the 1-NN classification accuracy;
  - the share of crops above 0.9;
  - both separately for crops from single-frame scenes.
- **(b) Size-only baseline under the scene folds,** per class: a random forest on (h, w),
  existing `size_probe`. Reports the standing-bottle recall without image content.
- **(c) Macro F1 without the standing-bottle class,** for every model in the tables.
- **(d) Confusion matrices,** pooled over folds and seeds, for MCNN, MCNN V1 and MCNN-v2.

## Readings fixed now

- **R1:** if five seeds move a headline accuracy by more than 1.0 point, or reverse the order of
  two models in a table, this is reported to the user before any text changes. Otherwise the
  tables are updated to five seeds.
- **R2:** if MCNN-v2 is not more accurate than the references at the same canvas, the efficiency
  claim of MCNN-v2 is reworded as a canvas effect.
- **R4(a):** if the 1-NN accuracy under the scene folds exceeds 60%, the residual leakage is
  discussed as a limitation with that number.
