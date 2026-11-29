"""Size shortcut under the scene-grouped folds: how much of the crop class is predictable from
the crop's size alone, on the crops cut from the full frames (mcnn_cv.object_crops) with the
folds of splits/scene_folds_v1.json (fold k test, fold k+1 validation, the other three training).

  rf          random forest (300 trees, random_state=seed) on the crop's (height, width) only, the
              features of the size probe on the cropped set (sonar_cnn.train size-baseline). Trained
              on the three training folds of each test fold k (the crops MCNN trains on; no epoch
              selection, so the validation fold is unused) and, as a secondary variant, on all four
              non-test folds; scored on fold k, predictions pooled over the five test folds.
  silhouette  MCNN (MCNNTable2) trained with the scene-fold recipe (classifiers.train_fold: AdamW
              lr 1e-3, wd 1e-4, cosine, 30 epochs, batch 32, best-validation epoch, no augmentation)
              on silhouettes: the crop zero-padded to 305x305 with its content replaced by 1s, as the
              `silhouette` input mode of sonar_cnn.data.FixedPadDataset. Runs runs/sil_mcnn_t2_s{seed}_f{k}.

  uv run python -m sonar_cnn.scene.size_probe rf --seeds 0 1 2
  uv run python -m sonar_cnn.scene.size_probe silhouette --seeds 0 1 2
  uv run python -m sonar_cnn.scene.size_probe summary --seeds 0 1 2
"""

import argparse
import json

import numpy as np
import torch

from .classifiers import summarize, train_fold
from .mcnn_cv import PAD, ROOT, object_crops, scores

OUT = ROOT / "results" / "scene_cv"


def silhouettes(crops):
    out = np.zeros((len(crops), 1, PAD, PAD), np.float32)
    for i, c in enumerate(crops):
        h, w = c.shape
        t, l = (PAD - h) // 2, (PAD - w) // 2
        out[i, 0, t : t + h, l : l + w] = 1.0
    return torch.from_numpy(out)


def chance(y):
    return float(np.bincount(y).max() / len(y))


def cmd_rf(args):
    from sklearn.ensemble import RandomForestClassifier

    crops, y, folds, ids, classes = object_crops()
    hw = np.array([c.shape for c in crops])
    res = {"classes": classes, "n": len(y), "features": "crop (height, width) in pixels",
           "model": "RandomForestClassifier(300, random_state=seed)",
           "chance_largest_class": chance(y), "largest_class": classes[int(np.bincount(y).argmax())]}
    for variant in ("train3", "train4"):
        per_seed = []
        for seed in args.seeds:
            yp = np.empty_like(y)
            per_fold = []
            for k in range(5):
                v = (k + 1) % 5
                tr = np.where((folds != k) & (folds != v))[0] if variant == "train3" else np.where(folds != k)[0]
                te = np.where(folds == k)[0]
                clf = RandomForestClassifier(300, random_state=seed).fit(hw[tr], y[tr])
                yp[te] = clf.predict(hw[te])
                per_fold.append(float((yp[te] == y[te]).mean()))
            acc, mf1, rec = scores(y, yp, len(classes))
            per_seed.append({"seed": seed, "acc": acc, "macro_f1": mf1, "recall": [float(r) for r in rec],
                             "acc_per_fold": per_fold})
        a = np.array([p["acc"] for p in per_seed])
        f = np.array([p["macro_f1"] for p in per_seed])
        R = np.array([p["recall"] for p in per_seed])
        res[variant] = {"per_seed": per_seed, "acc_mean": float(a.mean()), "acc_sd": float(a.std(ddof=1)),
                        "macro_f1_mean": float(f.mean()), "macro_f1_sd": float(f.std(ddof=1)),
                        "recall_mean": R.mean(0).tolist()}
        print(f"RF (h, w) {variant}: acc {100 * a.mean():.2f} +- {100 * a.std(ddof=1):.2f}  "
              f"macro-F1 {100 * f.mean():.2f} +- {100 * f.std(ddof=1):.2f}")
        for c, r in zip(classes, R.mean(0)):
            print(f"   {c:16s} recall {100 * r:5.1f}")
    res["train3"]["note"] = "trained on the three training folds of each test fold (MCNN's training crops)"
    res["train4"]["note"] = "trained on all four non-test folds"
    print(f"chance (largest class {res['largest_class']}): {100 * res['chance_largest_class']:.2f}")
    (OUT / "size_probe_rf.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {(OUT / 'size_probe_rf.json').relative_to(ROOT)}")


def cmd_silhouette(args):
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    crops, y, folds, ids, classes = object_crops()
    X = silhouettes(crops)
    for seed in args.seeds:
        for k in range(5):
            out = ROOT / "runs" / f"sil_mcnn_t2_s{seed}_f{k}"
            if (out / "results.json").exists():
                print(f"skip {out.name} (done)", flush=True)
                continue
            out.mkdir(parents=True, exist_ok=True)
            model, r = train_fold("mcnn_t2", X, y, folds, k, seed, args, device)
            r |= {"classes": classes, "ids": [ids[i] for i in r["test_idx"]], "labels": y[r["test_idx"]].tolist(),
                  "input": "silhouette"}
            torch.save({"model": model.state_dict(), "classes": classes, "arch": "mcnn_t2", "input": "silhouette"},
                       out / "best.pt")
            (out / "results.json").write_text(json.dumps(r))
            print(f"silhouette mcnn_t2 seed {seed} fold {k}: test acc {100 * r['test_acc']:.2f} "
                  f"(best epoch {r['best_epoch']}, val {100 * r['val_acc']:.2f}, {r['train_s']} s)", flush=True)


def cmd_summary(args):
    _, y, *_ = object_crops()
    s = summarize("mcnn_t2", args.seeds, "sil_{arch}_s{seed}_f{k}")
    real = json.loads((OUT / "cls_mcnn_t2_summary.json").read_text())
    s |= {"input": "silhouette (305x305 canvas, crop region set to 1)", "chance_largest_class": chance(y),
          "mcnn_t2_real_crops": {"acc_mean": real["acc_mean"], "acc_sd": real["acc_sd"],
                                 "macro_f1_mean": real["macro_f1_mean"], "macro_f1_sd": real["macro_f1_sd"]}}
    print(f"silhouette MCNN: acc {100 * s['acc_mean']:.2f} +- {100 * s['acc_sd']:.2f}  macro-F1 "
          f"{100 * s['macro_f1_mean']:.2f} +- {100 * s['macro_f1_sd']:.2f}  (real crops {100 * real['acc_mean']:.2f})")
    for c, r in zip(s["classes"], s["recall_mean"]):
        print(f"   {c:16s} recall {100 * r:5.1f}")
    (OUT / "size_probe_silhouette.json").write_text(json.dumps(s, indent=1))
    print(f"wrote {(OUT / 'size_probe_silhouette.json').relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("rf")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.set_defaults(func=cmd_rf)
    t = sub.add_parser("silhouette")
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--bs", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--threads", type=int, default=4)
    t.set_defaults(func=cmd_silhouette, aug=False, canvas=PAD)
    s = sub.add_parser("summary")
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.set_defaults(func=cmd_summary)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
