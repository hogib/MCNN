"""Numbers for the revised manuscript tables at all available seeds (results/revision/PLAN.md, R1).

Per configuration: pooled accuracy and macro F1 (mean ± sd over seeds), per-class recall, per-fold
accuracy (mean over seeds), the microplastic task (material.runs: F1, accuracy, recall, precision,
other recall; mean ± sd over seeds) and, for the design study, standing-bottle recall.
Paired differences and tests come from revision_stats (results/revision/stats.json).

  uv run python -m sonar_cnn.scene.revision_tables   -> results/revision/tables.json
"""

import json

import numpy as np

from .classifiers import summarize
from .material import runs as material_runs
from .revision_stats import seeds_of, split_arch
from .mcnn_cv import ROOT

OUT = ROOT / "results" / "revision"
CONFIGS = ["cls_mcnn_t2", "cls_mnv3s", "cls_shufv2x05", "rcls_mcnn_t2", "rcls_mnv3s", "rcls_shufv2x05",
           "abl_aug_mcnn_t2", "abl_mcnn_t2_bn", "abl_mcnn_t2_gap", "abl_aug_mcnn_t2_bn_gap",
           "abl_aug_c160_mcnn_t2_bn_gap", "aug_mnv3s", "aug_shufv2x05", "aug_resnet18", "aug_mnv3s_pt",
           "aug_resnet18_pt", "c160_mnv3s", "c160_shufv2x05", "c160_resnet18", "c160_mnv3s_pt", "c160_resnet18_pt",
           "e100_mcnn_t2", "e100_mnv3s", "e100_shufv2x05", "lr4_mnv3s_pt", "lr4_resnet18_pt"]


def ms(xs):
    xs = np.array(xs, float)
    return [float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else None]


def main():
    out = {}
    for p in CONFIGS:
        seeds = seeds_of(p)
        if not seeds:
            continue
        pre, arch = split_arch(p)
        s = summarize(arch, seeds, pre + "_{arch}_s{seed}_f{k}")
        mats = [material_runs(p, sd) for sd in seeds]
        sb = s["classes"].index("Standing-bottle")
        out[p] = {"seeds": seeds, "acc": [s["acc_mean"], s["acc_sd"]], "macro_f1": [s["macro_f1_mean"], s["macro_f1_sd"]],
                  "recall": dict(zip(s["classes"], s["recall_mean"])), "acc_per_fold": s["acc_per_fold_mean"],
                  "standing_bottle_recall": s["recall_mean"][sb],
                  "mp": {k: ms([m[k] for m in mats]) for k in ("micro_f1", "acc", "micro_recall", "micro_precision",
                                                                "other_recall")},
                  "params": None}
        o = out[p]
        print(f"{p:30s} seeds {len(seeds)} acc {100 * o['acc'][0]:.1f}±{100 * (o['acc'][1] or 0):.1f} "
              f"mF1 {100 * o['macro_f1'][0]:.1f}±{100 * (o['macro_f1'][1] or 0):.1f} "
              f"MP F1 {100 * o['mp']['micro_f1'][0]:.1f}±{100 * (o['mp']['micro_f1'][1] or 0):.1f} "
              f"SB {100 * o['standing_bottle_recall']:.1f} folds " + " ".join(f"{100 * x:.1f}" for x in o["acc_per_fold"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
