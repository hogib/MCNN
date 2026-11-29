"""Paired significance tests of the P3 comparisons from the per-run test accuracies.

For each comparison A - B the per-run test accuracies (runs/<prefix>_s<seed>_f<k>/results.json,
field test_acc) are paired by fold and seed. Two paired t-tests are reported:

- folds: the differences are averaged over the three seeds within each test fold, and a
  one-sample t-test on the five per-fold means (4 degrees of freedom) is run. This is the
  primary test, since the folds are the independent units.
- pairs: the t-test on all 15 fold-seed differences (14 df). The three seeds of a fold share
  its training and test images, so these differences are not independent and this p-value
  is optimistic; it is given for reference only.

Also reported: the unweighted mean and SD of the 15 differences with the number of runs in
which A is better (the "paired difference" of the paper), and the difference of the pooled
accuracies (all five test folds pooled, mean over seeds), which is what the tables show.

  uv run python -m sonar_cnn.scene.stats_tests   ->  results/scene_cv/stats_tests.json
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"
OUT = ROOT / "results" / "scene_cv" / "stats_tests.json"
SEEDS = (0, 1, 2)
FOLDS = (0, 1, 2, 3, 4)

# (name, prefix A, prefix B)
COMPARISONS = [
    ("MCNN - MobileNetV3-Small (scene)", "cls_mcnn_t2", "cls_mnv3s"),
    ("MCNN - ShuffleNetV2 x0.5 (scene)", "cls_mcnn_t2", "cls_shufv2x05"),
    ("V1 - V0 (scene)", "abl_aug_mcnn_t2", "cls_mcnn_t2"),
    ("V2 - V0 (scene)", "abl_mcnn_t2_bn", "cls_mcnn_t2"),
    ("V3 - V0 (scene)", "abl_mcnn_t2_gap", "cls_mcnn_t2"),
    ("V4 - V0 (scene)", "abl_aug_mcnn_t2_bn_gap", "cls_mcnn_t2"),
    ("V5 - V0 (scene)", "abl_aug_c160_mcnn_t2_bn_gap", "cls_mcnn_t2"),
    ("MCNN - MobileNetV3-Small (random)", "rcls_mcnn_t2", "rcls_mnv3s"),
    ("MCNN - ShuffleNetV2 x0.5 (random)", "rcls_mcnn_t2", "rcls_shufv2x05"),
]


def load(prefix):
    """acc[seed, fold] in %, and correct/total counts per seed for the pooled accuracy."""
    acc = np.zeros((len(SEEDS), len(FOLDS)))
    correct = np.zeros(len(SEEDS))
    total = np.zeros(len(SEEDS))
    for i, s in enumerate(SEEDS):
        for j, k in enumerate(FOLDS):
            r = json.loads((RUNS / f"{prefix}_s{s}_f{k}" / "results.json").read_text())
            assert r["test_fold"] == k and r["seed"] == s
            a = float(r["test_acc"])
            acc[i, j] = a * 100 if a <= 1 else a
            n = len(r["test_pred"])
            correct[i] += acc[i, j] / 100 * n
            total[i] += n
    return acc, 100 * correct / total


def ttest(d):
    t, p = stats.ttest_1samp(d, 0.0)
    return {"t": float(t), "df": int(len(d) - 1), "p": float(p)}


def main():
    out = {}
    for name, a, b in COMPARISONS:
        acc_a, pooled_a = load(a)
        acc_b, pooled_b = load(b)
        d = acc_a - acc_b  # [seed, fold]
        per_fold = d.mean(axis=0)
        out[name] = {
            "A": a,
            "B": b,
            "pooled_diff_mean": float((pooled_a - pooled_b).mean()),
            "pooled_diff_per_seed": [float(x) for x in pooled_a - pooled_b],
            "paired_mean_15": float(d.mean()),
            "paired_sd_15": float(d.std(ddof=1)),
            "wins_15": int((d > 0).sum()),
            "per_fold_diff_seed_mean": [float(x) for x in per_fold],
            "folds_test": ttest(per_fold),
            "pairs_test_not_independent": ttest(d.ravel()),
        }
        o = out[name]
        print(f"{name:36s} pooled {o['pooled_diff_mean']:+5.2f}  paired {o['paired_mean_15']:+5.2f}"
              f" +- {o['paired_sd_15']:4.2f} ({o['wins_15']:2d})  folds "
              + " ".join(f"{x:+5.1f}" for x in per_fold)
              + f"  t(4)={o['folds_test']['t']:+.2f} p={o['folds_test']['p']:.3f}"
              f"  t(14)={o['pairs_test_not_independent']['t']:+.2f}"
              f" p={o['pairs_test_not_independent']['p']:.4f}")
    OUT.write_text(json.dumps({
        "method": "paired one-sample t-tests on test-accuracy differences (percentage points); "
                  "folds_test: per-fold differences averaged over 3 seeds, 5 folds, 4 df; "
                  "pairs_test_not_independent: 15 fold-seed differences, 14 df, seeds share folds",
        "comparisons": out}, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
