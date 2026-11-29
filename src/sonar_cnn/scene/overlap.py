"""Share of test frames whose scene also occurs in the training folds, per fold, for a fold
assignment (default: the random image-level split). Training folds of test fold k are all folds
except k and its validation fold (k + 1) mod 5, as in the cross-validation.

  uv run python -m sonar_cnn.scene.overlap            # -> results/scene_cv/random_scene_overlap.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    scene = {int(i): g for i, g in json.loads((ROOT / "splits/scene_folds_v1.json").read_text())["group"].items()}
    out = {}
    for name in ("random_folds_v1", "scene_folds_v1"):
        fold = {int(i): f for i, f in json.loads((ROOT / f"splits/{name}.json").read_text())["fold"].items()}
        shares = []
        for k in range(5):
            train = {scene[i] for i, f in fold.items() if f not in (k, (k + 1) % 5)}
            test = [i for i, f in fold.items() if f == k]
            shares.append(sum(scene[i] in train for i in test) / len(test))
        out[name] = [round(100 * s, 1) for s in shares]
        print(name, out[name])
    dest = ROOT / "results/scene_cv/random_scene_overlap.json"
    dest.write_text(json.dumps({"percent_of_test_frames_in_a_training_scene": out}, indent=1))
    print("wrote", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
