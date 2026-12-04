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


def nearest(X, y, folds):
    best, nn = np.zeros(len(y)), np.zeros(len(y), int)
    for k in range(5):
        te = np.where(folds == k)[0]
        tr = np.where((folds != k) & (folds != (k + 1) % 5))[0]
        S = X[te] @ X[tr].T
        j = S.argmax(1)
        best[te], nn[te] = S[np.arange(len(te)), j], y[tr][j]
    return best, nn


def baseline_scores(y, nn, classes):
    """The thumbnail 1-NN as a classifier: accuracy, macro F1 (mcnn_cv.scores) and the
    microplastic task (material.binary_scores, Bottle excluded from the truth)."""
    from .material import binary_scores, group_of
    from .mcnn_cv import scores
    acc, mf1, rec = scores(y, nn, len(classes))
    grp = np.array([-2 if group_of(c) is None else group_of(c) for c in classes])
    keep = grp[y] >= 0
    p = grp[nn[keep]]
    mp = binary_scores(grp[y[keep]], np.where(p < 0, -1, p))
    return {"acc": acc, "macro_f1": mf1, "recall": [float(r) for r in rec], "mp_f1": mp["micro_f1"]}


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
    return {"all": stats(allm), "single_frame_scenes": stats(mask_single), "multi_frame_scenes": stats(~mask_single)}, nn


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
           }
    for split, f in (("scene", SCENE), ("random", RANDOM)):
        res[split], nn = probe(X, y, fold_of_crops(f, ids), single)
        res[split + "_nn_baseline"] = baseline_scores(y, nn, classes)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "residual_similarity.json").write_text(json.dumps(res, indent=1))
    for split in ("scene", "random"):
        b = res[split + "_nn_baseline"]
        print(f"{split}: 1-NN baseline acc {100 * b['acc']:.1f} macro F1 {100 * b['macro_f1']:.1f} MP F1 {100 * b['mp_f1']:.1f}")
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


QUART = {"1-NN thumbnail": None, "MCNN": "cls_mcnn_t2", "MNv3-S": "cls_mnv3s", "MCNN (V1)": "abl_aug_mcnn_t2",
         "MCNN-v2": "abl_aug_c160_mcnn_t2_bn_gap", "MNv3-S PT": "aug_mnv3s_pt", "ResNet-18 PT": "aug_resnet18_pt"}


def cmd_quartiles(args):
    """Accuracy by quartile of the test crop's best thumbnail correlation with its training folds
    (scene folds), per model, mean over seeds; and each model's accuracy on the crops the 1-NN
    gets wrong."""
    crops, y, folds, ids, classes = object_crops()
    best, nn = nearest(thumbs(crops), y, fold_of_crops(SCENE, ids))
    pos = {tuple(i): n for n, i in enumerate(ids)}
    q = np.quantile(best, [0, 0.25, 0.5, 0.75, 1])
    bins = [(best >= q[a]) & ((best < q[a + 1]) if a < 3 else (best <= q[a + 1])) for a in range(4)]
    out = {"quartile_edges": q.tolist(), "seeds": args.seeds, "models": {}}
    for name, run in QUART.items():
        if run is None:
            c = (nn == y).astype(float)
        else:
            c, n = np.zeros(len(y)), 0
            for seed in args.seeds:
                paths = [ROOT / "runs" / f"{run}_s{seed}_f{k}" / "results.json" for k in range(5)]
                if not all(p.exists() for p in paths):
                    continue
                n += 1
                for p in paths:
                    r = json.loads(p.read_text())
                    for i, pr in zip(r["ids"], r["test_pred"]):
                        c[pos[tuple(i)]] += pr == y[pos[tuple(i)]]
            c /= max(n, 1)
        out["models"][name] = {"by_quartile": [float(c[b].mean()) for b in bins],
                               "where_1nn_wrong": float(c[nn != y].mean()), "where_1nn_right": float(c[nn == y].mean())}
        m = out["models"][name]
        print(f"{name:15s} " + " ".join(f"{100 * v:5.1f}" for v in m["by_quartile"])
              + f"   1-NN wrong {100 * m['where_1nn_wrong']:5.1f}")
    out["n_1nn_wrong"] = int((nn != y).sum())
    (OUT / "similarity_quartiles.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    qa = None
    sub = ap.add_subparsers(required=True)
    sub.add_parser("residual").set_defaults(fn=cmd_residual)
    qa = sub.add_parser("quartiles")
    qa.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    qa.set_defaults(fn=cmd_quartiles)
    c = sub.add_parser("classwise")
    c.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    c.set_defaults(fn=cmd_classwise)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
