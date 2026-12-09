"""Figures of the MCNN manuscript (written to paper/figures/, the private manuscript repo).

  assets     image tiles for the overview diagram (paper/figures/overview.tex):
             one full frame with its boxes; one crop per class on the 305x305 zero-padded canvas
             (as MCNN sees it, so the size differences stay visible); a near-copy example: a test
             crop, its most similar training crop under the random folds and under the scene folds.
  confusion  row-normalised confusion matrices (recall %) of MCNN and MCNN-v2, scene folds, pooled
             over folds and seeds (results/revision/classwise.json).
  curves     validation accuracy per epoch, mean over the 15 (or more) fold-seed runs, per network
             (runs/<prefix>_<arch>_s<seed>_f<k>/results.json "log").
  folds      object images per class and scene-grouped fold (heatmap with counts).

  uv run python -m sonar_cnn.scene.figures assets|confusion|curves|folds
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from .data import load_frames
from .mcnn_cv import PAD, ROOT, object_crops
from .probes import RANDOM, SCENE, fold_of_crops, thumbs

FIG = ROOT / "paper" / "figures"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
SHORT = {"Bottle": "Bottle", "Can": "Can", "Chain": "Chain", "Drink-carton": "Carton", "Hook": "Hook",
         "Propeller": "Propeller", "Shampoo-bottle": "Shampoo", "Standing-bottle": "Stand. bottle",
         "Tire": "Tire", "Valve": "Valve"}


def padded(c, size=PAD):
    out = np.zeros((size, size), np.uint8)
    h, w = c.shape
    if max(h, w) > size:
        s = size / max(h, w)
        c = np.asarray(Image.fromarray(c).resize((max(1, int(w * s)), max(1, int(h * s)))))
        h, w = c.shape
    t, l = (size - h) // 2, (size - w) // 2
    out[t:t + h, l:l + w] = c
    return out


def cmd_assets(args):
    FIG.mkdir(parents=True, exist_ok=True)
    crops, y, folds, ids, classes = object_crops()
    # one crop per class: the one whose area is closest to the class median
    for ci, c in enumerate(classes):
        idx = np.where(y == ci)[0]
        area = np.array([crops[i].size for i in idx])
        i = idx[np.argmin(np.abs(area - np.median(area)))]
        Image.fromarray(padded(crops[i])).save(FIG / f"class_{ci}.png")
        Image.fromarray(crops[i]).save(FIG / f"crop_{ci}.png")
    # one full frame with its boxes (the frame with the most debris classes)
    frames = load_frames()
    f = max(frames, key=lambda fr: len({b.cls for b in fr.boxes if b.cls != "Wall"}))
    img = Image.fromarray(f.load()).convert("RGB")
    d = ImageDraw.Draw(img)
    for b in f.boxes:
        if b.cls != "Wall":
            d.rectangle([b.x, b.y, b.x + b.w - 1, b.y + b.h - 1], outline=(255, 170, 0), width=2)
    img.save(FIG / "frame.png")
    # near-copy example
    X = thumbs(crops)
    fr = fold_of_crops(RANDOM, ids)
    fs = fold_of_crops(SCENE, ids)

    def best(i, folds_):
        k = folds_[i]
        tr = np.where((folds_ != k) & (folds_ != (k + 1) % 5))[0]
        tr = tr[np.array([ids[j][0] != ids[i][0] for j in tr])]  # another frame
        s = X[tr] @ X[i]
        j = tr[s.argmax()]
        return j, float(s.max())

    cand = [i for i in range(len(y)) if y[i] == classes.index("Propeller")]
    scored = []
    for i in cand:
        jr, cr = best(i, fr)
        js, cs = best(i, fs)
        scored.append((cr - cs, i, jr, cr, js, cs))
    _, i, jr, cr, js, cs = max(scored)
    # common canvas just larger than the three crops, so their relative sizes stay comparable
    side = max(max(crops[k].shape) for k in (i, jr, js)) + 16
    for name, k in (("dup_test", i), ("dup_random", jr), ("dup_scene", js)):
        Image.fromarray(padded(crops[k], side)).save(FIG / f"{name}.png")
    info = {"frame": f.index, "classes": classes, "dup": {"test": ids[i], "random_match": ids[jr],
            "random_corr": cr, "scene_match": ids[js], "scene_corr": cs, "class": classes[y[i]]}}
    (FIG / "assets.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info["dup"]), "frame", f.index)


def cmd_confusion(args):
    cw = json.loads((ROOT / "results" / "revision" / "classwise.json").read_text())
    classes = [SHORT[c] for c in cw["classes"]]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.95), constrained_layout=True)
    for ax, name in zip(axs, ("MCNN", "MCNN-v2")):
        cm = np.array(cw["models"][name]["confusion_sum_over_seeds"], float)
        label = name.replace("MCNN", NAME)
        r = 100 * cm / cm.sum(1, keepdims=True)
        ax.imshow(r, cmap="Blues", vmin=0, vmax=100)
        for a in range(len(classes)):
            for b in range(len(classes)):
                if r[a, b] >= 0.5:
                    ax.text(b, a, f"{r[a, b]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if r[a, b] > 55 else "black")
        ax.set_xticks(range(len(classes)), classes, rotation=50, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(classes)), classes if ax is axs[0] else [])
        ax.set_title(label, fontsize=9)
    fig.savefig(FIG / "confusion.pdf")
    print("confusion.pdf", cw["seeds"])


NAME = "Proposed CNN"  # placeholder display name of MCNN in the manuscript figures
CURVES = [(NAME, "cls_mcnn_t2"), ("MobileNetV3-Small", "cls_mnv3s"), ("ShuffleNetV2", "cls_shufv2x05"),
          (f"{NAME} (V1)", "abl_aug_mcnn_t2"), ("MobileNetV3-Small, PT", "aug_mnv3s_pt"), ("ResNet-18, PT", "aug_resnet18_pt")]
CURVES_LONG = [(NAME, "e100_mcnn_t2"), ("MobileNetV3-Small", "e100_mnv3s"), ("ShuffleNetV2", "e100_shufv2x05")]


def mean_curve(run, seeds):
    logs = []
    for s in seeds:
        for k in range(5):
            p = ROOT / "runs" / f"{run}_s{s}_f{k}" / "results.json"
            if p.exists():
                logs.append([e["val_acc"] for e in json.loads(p.read_text())["log"]])
    if not logs:
        return None, 0
    n = min(map(len, logs))
    return 100 * np.mean([l[:n] for l in logs], 0), len(logs)


def cmd_curves(args):
    colors = ["#000000", "#D55E00", "#009E73", "#0072B2", "#E69F00", "#CC79A7"]  # Okabe-Ito
    styles = ["-", "-", "-", "-", "--", "--"]  # dashed: ImageNet-pretrained
    long_ = any((ROOT / "runs" / f"{r}_s0_f0" / "results.json").exists() for _, r in CURVES_LONG)
    fig, axs = plt.subplots(1, 2 if long_ else 1, figsize=(6.3 if long_ else 3.4, 2.7), constrained_layout=True,
                            squeeze=False)
    ax = axs[0, 0]
    for (name, run), c, ls in zip(CURVES, colors, styles):
        m, n = mean_curve(run, args.seeds)
        if m is not None:
            ax.plot(np.arange(1, len(m) + 1), m, color=c, lw=1.2, ls=ls, label=f"{name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Recipe of the study (30 epochs)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.grid(alpha=0.25, lw=0.5)
    if long_:
        ax = axs[0, 1]
        for (name, run), c in zip(CURVES_LONG, colors):
            m, n = mean_curve(run, [0, 1, 2])
            if m is not None:
                ax.plot(np.arange(1, len(m) + 1), m, color=c, lw=1.2, label=name)
        ax.axvline(30, color="0.5", lw=0.6, ls="--")
        ax.set_xlabel("Epoch")
        ax.set_title("Trained for 100 epochs (sanity check)", fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        ax.grid(alpha=0.25, lw=0.5)
    fig.savefig(FIG / "curves.pdf")
    print("curves.pdf", "with 100-epoch panel" if long_ else "30-epoch only")


def cmd_folds(args):
    crops, y, folds, ids, classes = object_crops()
    cnt = np.array([[np.sum((y == c) & (folds == k)) for k in range(5)] for c in range(len(classes))])
    fig, ax = plt.subplots(figsize=(4.2, 3.3), constrained_layout=True)
    share = cnt / cnt.sum(1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for c in range(len(classes)):
        for k in range(5):
            ax.text(k, c, str(cnt[c, k]), ha="center", va="center", fontsize=7.5,
                    color="white" if share[c, k] > 0.55 else "black")
    ax.set_xticks(range(5), [f"Fold {k}" for k in range(5)])
    ax.set_yticks(range(len(classes)), [SHORT[c] for c in classes])
    fig.savefig(FIG / "folds.pdf")
    print("folds.pdf")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    for name, fn in (("assets", cmd_assets), ("confusion", cmd_confusion), ("curves", cmd_curves), ("folds", cmd_folds)):
        p = sub.add_parser(name)
        p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        p.set_defaults(fn=fn)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
