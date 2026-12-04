"""Revision probes without training (results/revision/PLAN.md, R4).

  residual   R4(a): for every test crop, the highest correlation of its 32x32 thumbnail (mean-centred,
             L2-normalised, as dupes.load_thumbs) with any crop of the training folds of the same run
             (fold k test, k+1 validation, the other three training), and the 1-NN class. Scene folds
             and, for contrast, the random folds; crops of single-frame scenes reported separately.
  classwise  R4(b-d): standing-bottle recall of the size-only random forest (size_probe_rf.json);
             macro F1 with and without Standing-bottle, and confusion matrices pooled over folds and
             seeds, from runs/<prefix>_<arch>_s<seed>_f<k>/results.json.

  uv run python -m sonar_cnn.scene.probes residual
  uv run python -m sonar_cnn.scene.probes classwise --seeds 0 1 2 3 4
"""

import argparse
import json

import numpy as np
from PIL import Image

from .mcnn_cv import ROOT, object_crops

OUT = ROOT / "results" / "revision"
T = 32
SCENE = ROOT / "splits" / "scene_folds_v1.json"
RANDOM = ROOT / "splits" / "random_folds_v1.json"


def thumbs(crops):
    out = []
    for c in crops:
        v = np.asarray(Image.fromarray(c).resize((T, T), Image.BILINEAR), np.float32).ravel()
        v -= v.mean()
        out.append(v / (np.linalg.norm(v) + 1e-8))
    return np.stack(out)


def fold_of_crops(split_file, ids):
    f = {int(i): k for i, k in json.loads(split_file.read_text())["fold"].items()}
    return np.array([f[fr] for fr, _ in ids])


def probe(X, y, folds, mask_single):
    best, nn = np.zeros(len(y)), np.zeros(len(y), int)
    for k in range(5):
        te = np.where(folds == k)[0]
        tr = np.where((folds != k) & (folds != (k + 1) % 5))[0]
        S = X[te] @ X[tr].T
        j = S.argmax(1)
        best[te], nn[te] = S[np.arange(len(te)), j], y[tr][j]

    def stats(m):
        return {"n": int(m.sum()), "nn1_acc": float((nn[m] == y[m]).mean()),
                "median_best_corr": float(np.median(best[m])),
                "share_above_0.9": float((best[m] > 0.9).mean()), "share_above_0.95": float((best[m] > 0.95).mean())}

    allm = np.ones(len(y), bool)
    return {"all": stats(allm), "single_frame_scenes": stats(mask_single), "multi_frame_scenes": stats(~mask_single)}


def cmd_residual(args):
    crops, y, folds, ids, classes = object_crops()
    X = thumbs(crops)
    groups = {int(i): g for i, g in json.loads(SCENE.read_text())["group"].items()}
    size = {}
    for g in groups.values():
        size[g] = size.get(g, 0) + 1
    single = np.array([size[groups[fr]] == 1 for fr, _ in ids])
    res = {"thumb": f"{T}x{T}, mean-centred, L2-normalised; correlation = dot product",
           "train_folds": "the three folds that are neither test (k) nor validation (k+1)",
           "crops_in_single_frame_scenes": int(single.sum()),
           "scene": probe(X, y, fold_of_crops(SCENE, ids), single),
           "random": probe(X, y, fold_of_crops(RANDOM, ids), single)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "residual_similarity.json").write_text(json.dumps(res, indent=1))
    for split in ("scene", "random"):
        for part, r in res[split].items():
            print(f"{split:6s} {part:20s} n {r['n']:5d}  1-NN acc {100 * r['nn1_acc']:5.1f}  median corr "
                  f"{r['median_best_corr']:.3f}  >0.9 {100 * r['share_above_0.9']:5.1f}%  >0.95 "
                  f"{100 * r['share_above_0.95']:5.1f}%")


RUNS = {"MCNN": "cls_mcnn_t2", "MNv3-S": "cls_mnv3s", "SNv2": "cls_shufv2x05", "MCNN (V1)": "abl_aug_mcnn_t2",
        "MCNN-v2": "abl_aug_c160_mcnn_t2_bn_gap", "MNv3-S aug": "aug_mnv3s", "SNv2 aug": "aug_shufv2x05",
        "ResNet-18 aug": "aug_resnet18", "MNv3-S PT": "aug_mnv3s_pt", "ResNet-18 PT": "aug_resnet18_pt"}


def f1s(cm):
    tp = np.diag(cm).astype(float)
    p = tp / np.maximum(cm.sum(0), 1)
    r = tp / np.maximum(cm.sum(1), 1)
    return np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)


def cmd_classwise(args):
    rf = json.loads((ROOT / "results" / "scene_cv" / "size_probe_rf.json").read_text())
    classes = rf["classes"]
    sb = classes.index("Standing-bottle")
    out = {"classes": classes, "seeds": args.seeds,
           "size_only_rf_standing_bottle_recall": float(np.mean([s["recall"][sb] for s in rf["train3"]["per_seed"]])),
           "models": {}}
    for name, run in RUNS.items():
        cms, mf1, mf1_wo, found = [], [], [], []
        for seed in args.seeds:
            paths = [ROOT / "runs" / f"{run}_s{seed}_f{k}" / "results.json" for k in range(5)]
            if not all(p.exists() for p in paths):
                continue
            found.append(seed)
            cm = np.zeros((len(classes), len(classes)), int)
            for p in paths:
                r = json.loads(p.read_text())
                for t, q in zip(r["labels"], r["test_pred"]):
                    cm[t, q] += 1
            f = f1s(cm)
            cms.append(cm)
            mf1.append(f.mean())
            mf1_wo.append(np.delete(f, sb).mean())
        if not found:
            continue
        out["models"][name] = {"run": run, "seeds_found": found, "macro_f1": float(np.mean(mf1)),
                               "macro_f1_sd": float(np.std(mf1, ddof=1)) if len(mf1) > 1 else None,
                               "macro_f1_without_standing_bottle": float(np.mean(mf1_wo)),
                               "macro_f1_without_standing_bottle_sd": float(np.std(mf1_wo, ddof=1)) if len(mf1_wo) > 1 else None,
                               "confusion_sum_over_seeds": np.sum(cms, 0).tolist()}
        m = out["models"][name]
        print(f"{name:14s} seeds {found}  macro F1 {100 * m['macro_f1']:.1f}  without SB "
              f"{100 * m['macro_f1_without_standing_bottle']:.1f}")
    print(f"size-only RF standing-bottle recall: {100 * out['size_only_rf_standing_bottle_recall']:.1f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "classwise.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    sub.add_parser("residual").set_defaults(fn=cmd_residual)
    c = sub.add_parser("classwise")
    c.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    c.set_defaults(fn=cmd_classwise)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
