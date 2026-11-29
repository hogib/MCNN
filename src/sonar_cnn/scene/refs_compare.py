"""Stronger reference classifiers (runs aug_*, sonar_cnn.scene.classifiers --aug --prefix aug)
against MCNN with augmentation (V1, runs abl_aug_mcnn_t2_*) and without (V0, runs cls_mcnn_t2_*).

For every model: pooled ten-class accuracy and macro-F1 (mean and sd over seeds 0-2), per-class
recall, params and MACs per 305x305 crop, the microplastic-source task (sonar_cnn.scene.material),
and the paired test-accuracy difference against V1 and V0 (percentage points):
  pairs   the 15 (fold, seed) pairs: mean, sd, wins (pairs not independent, descriptive only)
  folds   seed-averaged difference per test fold, one-sample t-test over the 5 folds (df 4)

  uv run python -m sonar_cnn.scene.refs_compare      # -> results/scene_cv/aug_refs_summary.json
"""
import json

import numpy as np
import torch
from scipy import stats

from .classifiers import make
from .macs import count_macs, count_params
from .material import runs as material_runs
from .mcnn_cv import PAD, ROOT, scores

SEEDS = (0, 1, 2)
# run stem (runs/{stem}_s{seed}_f{k}), arch, ImageNet-pretrained, training augmentation
MODELS = [
    ("cls_mcnn_t2", "mcnn_t2", False, False),          # V0
    ("abl_aug_mcnn_t2", "mcnn_t2", False, True),       # V1
    ("cls_mnv3s", "mnv3s", False, False),              # published references
    ("cls_shufv2x05", "shufv2x05", False, False),
    ("aug_mnv3s", "mnv3s", False, True),
    ("aug_shufv2x05", "shufv2x05", False, True),
    ("aug_resnet18", "resnet18", False, True),
    ("aug_mnv3s_pt", "mnv3s_pt", True, True),
    ("aug_resnet18_pt", "resnet18_pt", True, True),
]
BASES = {"V1": "abl_aug_mcnn_t2", "V0": "cls_mcnn_t2"}


def load(stem):
    """-> test accuracy array (seed, fold) and per-seed pooled scores, or None if runs are missing."""
    rs = {}
    for s in SEEDS:
        for k in range(5):
            p = ROOT / "runs" / f"{stem}_s{s}_f{k}" / "results.json"
            if not p.exists():
                return None
            rs[s, k] = json.loads(p.read_text())
    acc = np.array([[rs[s, k]["test_acc"] for k in range(5)] for s in SEEDS])
    classes = rs[0, 0]["classes"]
    pooled = []
    for s in SEEDS:
        yt = np.concatenate([rs[s, k]["labels"] for k in range(5)])
        yp = np.concatenate([rs[s, k]["test_pred"] for k in range(5)])
        pooled.append(scores(yt, yp, len(classes)))
    return acc, pooled, classes


def short(stem):
    return {"cls_mcnn_t2": "V0", "abl_aug_mcnn_t2": "V1"}.get(stem, stem.replace("aug_", "a:").replace("cls_", "c:"))


def paired(a, b):
    d = 100 * (a - b)  # (seed, fold), percentage points
    per_fold = d.mean(0)
    t, p = stats.ttest_1samp(per_fold, 0.0)
    return {"pairs_mean": float(d.mean()), "pairs_sd": float(d.std(ddof=1)), "wins_15": int((d > 0).sum()),
            "ties_15": int((d == 0).sum()), "fold_diff": per_fold.tolist(), "fold_mean": float(per_fold.mean()),
            "fold_sd": float(per_fold.std(ddof=1)), "fold_t": float(t), "fold_p": float(p),
            "folds_won": int((per_fold > 0).sum())}


def main():
    loaded = {pre: load(pre) for pre, *_ in MODELS}
    out, classes = {}, None
    for pre, arch, pt, aug in MODELS:
        L = loaded[pre]
        if L is None:
            print(f"{pre}: runs missing, skipped")
            continue
        acc, pooled, classes = L
        m = make(arch, load_weights=False)
        a = np.array([p[0] for p in pooled])
        f = np.array([p[1] for p in pooled])
        R = np.array([p[2] for p in pooled])
        mat = [material_runs(pre, s) for s in SEEDS]
        o = {"arch": arch, "pretrained": pt, "aug": aug, "params": count_params(m),
             "macs_per_crop": count_macs(m, torch.zeros(1, 1, PAD, PAD)),
             "acc_mean": float(a.mean()), "acc_sd": float(a.std(ddof=1)),
             "macro_f1_mean": float(f.mean()), "macro_f1_sd": float(f.std(ddof=1)),
             "recall_mean": R.mean(0).tolist(), "acc_per_fold_mean": acc.mean(0).tolist(),
             "micro_f1_mean": float(np.mean([r["micro_f1"] for r in mat])),
             "micro_f1_sd": float(np.std([r["micro_f1"] for r in mat], ddof=1)),
             "micro_acc_mean": float(np.mean([r["acc"] for r in mat])),
             "micro_recall_mean": float(np.mean([r["micro_recall"] for r in mat])),
             "micro_precision_mean": float(np.mean([r["micro_precision"] for r in mat]))}
        for name, base in BASES.items():
            if base != pre and loaded[base] is not None:
                o[f"vs_{name}"] = paired(acc, loaded[base][0])
        out[pre] = o

    print(f"{'runs':18s} {'pt':>3s} {'aug':>3s} {'params':>11s} {'MACs':>8s} {'acc':>12s} {'macro-F1':>12s} "
          f"{'micro-F1':>12s}  {'d vs V1 pairs (wins) / folds p':34s} {'d vs V0':>14s}")
    for pre, o in out.items():
        v1, v0 = o.get("vs_V1"), o.get("vs_V0")
        s1 = (f"{v1['pairs_mean']:+6.2f}±{v1['pairs_sd']:5.2f} ({v1['wins_15']:2d}/15) p={v1['fold_p']:.3f}"
              if v1 else "-")
        s0 = f"{v0['pairs_mean']:+6.2f} ({v0['wins_15']:2d}) p={v0['fold_p']:.3f}" if v0 else "-"
        print(f"{pre:18s} {'y' if o['pretrained'] else 'n':>3s} {'y' if o['aug'] else 'n':>3s} {o['params']:>11,} "
              f"{o['macs_per_crop'] / 1e6:7.1f}M {100 * o['acc_mean']:6.2f}±{100 * o['acc_sd']:4.2f} "
              f"{100 * o['macro_f1_mean']:6.2f}±{100 * o['macro_f1_sd']:4.2f} "
              f"{100 * o['micro_f1_mean']:6.2f}±{100 * o['micro_f1_sd']:4.2f}  {s1:34s} {s0}")
    print("\nper-class recall (mean over seeds):")
    print(f"{'class':16s} " + " ".join(f"{short(p):>11s}" for p in out))
    for i, c in enumerate(classes):
        print(f"{c:16s} " + " ".join(f"{100 * o['recall_mean'][i]:11.1f}" for o in out.values()))
    res = {"method": "test accuracy differences in percentage points, paired by (test fold, seed); fold-level "
                     "test: one-sample t-test of the 5 seed-averaged per-fold differences (df 4); the 15 pairs "
                     "are not independent (seeds share folds) and are reported descriptively",
           "classes": classes, "models": out}
    dest = ROOT / "results" / "scene_cv" / "aug_refs_summary.json"
    dest.write_text(json.dumps(res, indent=1))
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
