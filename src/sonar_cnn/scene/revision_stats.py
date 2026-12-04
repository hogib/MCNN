"""Revision statistics (results/revision/PLAN.md, R1-R3): summaries over all available seeds,
fold-level paired t-tests with Holm correction within each table, and scene-level bootstrap
intervals.

For every configuration: pooled accuracy and macro F1 (mean ± sd over seeds), from
classifiers.summarize. For every comparison A - B:
  - paired difference over the fold-seed runs both have (mean ± sd, runs in which A is better);
  - fold-level t-test: per-fold differences averaged over seeds, 5 folds, 4 df; Holm-adjusted p within
    the comparison's family (one family per table);
  - 95% bootstrap interval of the pooled-accuracy difference: 2,000 resamples of the 191 scenes
    (percentile), each object scored by its correctness averaged over the common seeds.

  uv run python -m sonar_cnn.scene.revision_stats   -> results/revision/stats.json
"""

import json

import numpy as np
from scipy import stats

from .classifiers import summarize
from .mcnn_cv import ROOT, object_crops

OUT = ROOT / "results" / "revision"
SCENE = ROOT / "splits" / "scene_folds_v1.json"
RANDOM = ROOT / "splits" / "random_folds_v1.json"
ALL_SEEDS = (0, 1, 2, 3, 4)

# family -> list of (name, prefixA_arch, prefixB_arch, split)
FAMILIES = {
    "P3 scene": [("MCNN - MobileNetV3-Small", "cls_mcnn_t2", "cls_mnv3s", "scene"),
                 ("MCNN - ShuffleNetV2", "cls_mcnn_t2", "cls_shufv2x05", "scene"),
                 ("MCNN - ShuffleNetV2 (100 epochs)", "cls_mcnn_t2", "e100_shufv2x05", "scene")],
    "P3 random": [("MCNN - MobileNetV3-Small", "rcls_mcnn_t2", "rcls_mnv3s", "random"),
                  ("MCNN - ShuffleNetV2", "rcls_mcnn_t2", "rcls_shufv2x05", "random")],
    "augmented references": [(f"MCNN (V1) - {n}", "abl_aug_mcnn_t2", p, "scene") for n, p in (
        ("MobileNetV3-Small", "aug_mnv3s"), ("ShuffleNetV2", "aug_shufv2x05"), ("ResNet-18", "aug_resnet18"),
        ("MobileNetV3-Small PT", "aug_mnv3s_pt"), ("ResNet-18 PT", "aug_resnet18_pt"))],
    "design study": [(f"{v} - V0", p, "cls_mcnn_t2", "scene") for v, p in (
        ("V1", "abl_aug_mcnn_t2"), ("V2", "abl_mcnn_t2_bn"), ("V3", "abl_mcnn_t2_gap"),
        ("V4", "abl_aug_mcnn_t2_bn_gap"), ("V5", "abl_aug_c160_mcnn_t2_bn_gap"))],
    "canvas 160": [(f"MCNN-v2 - {n} (160)", "abl_aug_c160_mcnn_t2_bn_gap", p, "scene") for n, p in (
        ("MobileNetV3-Small", "c160_mnv3s"), ("ShuffleNetV2", "c160_shufv2x05"), ("ResNet-18", "c160_resnet18"),
        ("MobileNetV3-Small PT", "c160_mnv3s_pt"), ("ResNet-18 PT", "c160_resnet18_pt"))],
    "sanity: 100 epochs": [(f"{n}, 100 - 30 epochs", f"e100_{a}", f"cls_{a}", "scene") for n, a in (
        ("MCNN", "mcnn_t2"), ("MobileNetV3-Small", "mnv3s"), ("ShuffleNetV2", "shufv2x05"))],
    "sanity: lr 1e-4": [(f"{n}, lr 1e-4 - 1e-3", f"lr4_{a}", f"aug_{a}", "scene") for n, a in (
        ("MobileNetV3-Small PT", "mnv3s_pt"), ("ResNet-18 PT", "resnet18_pt"))],
}


def run(prefix, s, k):
    p = ROOT / "runs" / f"{prefix}_s{s}_f{k}" / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


def seeds_of(prefix):
    return [s for s in ALL_SEEDS if all(run(prefix, s, k) for k in range(5))]


def split_arch(prefix):
    for arch in ("mcnn_t2_bn_gap", "mcnn_t2_bn", "mcnn_t2_gap", "mcnn_t2", "mnv3s_pt", "mnv3s", "shufv2x05",
                 "resnet18_pt", "resnet18"):
        if prefix.endswith("_" + arch):
            return prefix[: -len(arch) - 1], arch
    raise ValueError(prefix)


def correctness(prefix, seeds, pos, n):
    c = np.zeros(n)
    for s in seeds:
        for k in range(5):
            r = run(prefix, s, k)
            for i, p, t in zip(r["ids"], r["test_pred"], r["labels"]):
                c[pos[tuple(i)]] += p == t
    return c / len(seeds)


def holm(ps):
    order = np.argsort(ps)
    adj, m, running = np.zeros(len(ps)), len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj.tolist()


def main():
    crops, y, folds, ids, classes = object_crops()
    pos = {tuple(i): n for n, i in enumerate(ids)}
    group = {int(i): g for i, g in json.loads(SCENE.read_text())["group"].items()}
    scene = np.array([group[fr] for fr, _ in ids])
    scenes = np.unique(scene)
    members = [np.where(scene == g)[0] for g in scenes]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([members[j] for j in rng.integers(0, len(scenes), len(scenes))]) for _ in range(2000)]

    summaries = {}
    for fam in FAMILIES.values():
        for _, a, b, _ in fam:
            for p in (a, b):
                if p not in summaries and seeds_of(p):
                    pre, arch = split_arch(p)
                    s = summarize(arch, seeds_of(p), pre + "_{arch}_s{seed}_f{k}")
                    summaries[p] = {"seeds": seeds_of(p), "acc": [s["acc_mean"], s["acc_sd"]],
                                    "macro_f1": [s["macro_f1_mean"], s["macro_f1_sd"]],
                                    "acc_per_fold": s["acc_per_fold_mean"], "recall": s["recall_mean"]}

    out = {"method": __doc__, "summaries": summaries, "families": {}}
    for fam, comps in FAMILIES.items():
        rows = []
        for name, a, b, split in comps:
            common = sorted(set(seeds_of(a)) & set(seeds_of(b)))
            if not common:
                continue
            d = np.array([[100 * (run(a, s, k)["test_acc"] - run(b, s, k)["test_acc"]) for k in range(5)]
                          for s in common])
            per_fold = d.mean(0)
            t, p = stats.ttest_1samp(per_fold, 0.0)
            row = {"name": name, "A": a, "B": b, "seeds": common, "paired_mean": float(d.mean()),
                   "paired_sd": float(d.std(ddof=1)), "wins": int((d > 0).sum()), "runs": int(d.size),
                   "per_fold": per_fold.tolist(), "t": float(t), "p": float(p)}
            if split == "scene":
                ca, cb = correctness(a, common, pos, len(y)), correctness(b, common, pos, len(y))
                diff = ca - cb
                bs = np.array([100 * diff[ix].mean() for ix in boot])
                row["pooled_diff"] = float(100 * diff.mean())
                row["boot_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            rows.append(row)
        for row, pa in zip(rows, holm([r["p"] for r in rows])):
            row["p_holm"] = pa
        out["families"][fam] = rows
        for r in rows:
            ci = r.get("boot_ci95")
            print(f"[{fam}] {r['name']:42s} seeds {len(r['seeds'])}  {r['paired_mean']:+5.1f} ± {r['paired_sd']:4.1f}"
                  f" ({r['wins']}/{r['runs']})  t(4)={r['t']:+.2f} p={r['p']:.3f} holm={r['p_holm']:.3f}"
                  + (f"  pooled {r['pooled_diff']:+.1f} CI [{ci[0]:+.1f}, {ci[1]:+.1f}]" if ci else ""))
    # bootstrap interval of each scene-fold configuration's pooled accuracy
    for p, s in summaries.items():
        if p.startswith("rcls_"):
            continue
        c = correctness(p, s["seeds"], pos, len(y))
        bs = np.array([100 * c[ix].mean() for ix in boot])
        s["acc_boot_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stats.json").write_text(json.dumps(out, indent=1))
    for p, s in summaries.items():
        print(f"{p:32s} seeds {len(s['seeds'])}  acc {100 * s['acc'][0]:.1f} ± {100 * (s['acc'][1] or 0):.1f}"
              f"  macro F1 {100 * s['macro_f1'][0]:.1f}" + (f"  CI {s['acc_boot_ci95'][0]:.1f}-{s['acc_boot_ci95'][1]:.1f}"
                                                               if "acc_boot_ci95" in s else ""))


if __name__ == "__main__":
    main()
