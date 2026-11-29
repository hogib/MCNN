"""Per-crop cost of MCNN, MCNN-v2 and the two reference networks on the Raspberry Pi 4 and Pi 2,
with ncnn (fp32 and int8) and ONNX Runtime (fp32, Pi 4 only), plus params and MACs per crop.

Models (seed 0, fold 0 checkpoints of the scene-grouped folds, splits/scene_folds_v1.json):
  mcnn     runs/cls_mcnn_t2_s0_f0                   MCNNTable2, input 1x305x305
  mcnn_v2  runs/abl_aug_c160_mcnn_t2_bn_gap_s0_f0   MCNNVariant(bn, gap, canvas=160), input 1x160x160
  mnv3s    runs/cls_mnv3s_s0_f0                     MobileNetV3-Small, 1-channel first conv, 1x305x305
  shufv2   runs/cls_shufv2x05_s0_f0                 ShuffleNetV2 x0.5, 1-channel first conv, 1x305x305

Pipeline (the approach of sonar_edge bench/baselines/mcnn_ncnn.py):
  export    torch -> ONNX (opset 17, fixed batch 1) -> ncnn with pnnx (fp16=0, fp32 weights)
  calib     64 training crops of fold 0 (folds 2-4; fold 1 is validation), default_rng(0).choice,
            padded exactly as in training (mcnn_cv.pad, or classifiers.pad_canvas for the 160 canvas),
            saved as 8-bit PNGs (lossless: the inputs are grey levels / 255)
  quantize  ncnn2table method=percentile (mean 0, norm 1/255, GRAY) -> ncnn2int8
  eval      every fold-0 test crop through ncnn fp32 and int8 on the laptop CPU: accuracy and
            agreement with the PyTorch predictions in the run's results.json
  cost      params and MACs per crop (sonar_cnn.scene.macs)
  board     bench/embedded_bench.py on each Pi (see there: warm-up, 3 x 50 timed runs, one model
            per process for VmHWM, thermal checks before and after every block)
  report    collects everything into results/embedded/embedded.json

  W=runs/embedded; T=<ncnn tools bin dir with ncnn2table, ncnn2int8>
  uv run --with onnx --with pnnx --with ncnn==1.0.20261020 python -m sonar_cnn.scene.embedded export --work $W
  uv run --with ncnn==1.0.20261020 python -m sonar_cnn.scene.embedded calib --work $W
  uv run python -m sonar_cnn.scene.embedded quantize --work $W --tools $T
  uv run --with ncnn==1.0.20261020 python -m sonar_cnn.scene.embedded eval --work $W
  uv run --with ncnn==1.0.20261020 python -m sonar_cnn.scene.embedded int8diag --work $W --tools $T --models shufv2
  uv run python -m sonar_cnn.scene.embedded report --work $W
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from .classifiers import make, pad_canvas
from .macs import count_macs, count_params
from .mcnn_cv import ROOT, object_crops, pad

MODELS = {  # name: (run dir, arch, canvas)
    "mcnn": ("cls_mcnn_t2_s0_f0", "mcnn_t2", 305),
    "mcnn_v2": ("abl_aug_c160_mcnn_t2_bn_gap_s0_f0", "mcnn_t2_bn_gap", 160),
    "mnv3s": ("cls_mnv3s_s0_f0", "mnv3s", 305),
    "shufv2": ("cls_shufv2x05_s0_f0", "shufv2x05", 305),
}
OUT = ROOT / "results" / "embedded"


def load(name):
    run, arch, canvas = MODELS[name]
    ck = torch.load(ROOT / "runs" / run / "best.pt", map_location="cpu", weights_only=False)
    m = make(arch, len(ck["classes"]), canvas)
    m.load_state_dict(ck["model"])
    return m.eval(), canvas


def inputs(crops, canvas):
    return (pad(crops) if canvas == 305 else pad_canvas(crops, canvas)).numpy()


def cmd_export(args):
    W = Path(args.work)
    W.mkdir(parents=True, exist_ok=True)
    pnnx = Path(sys.executable).parent / "pnnx"
    for name in args.models:
        m, c = load(name)
        x = torch.zeros(1, 1, c, c)
        onnx = W / f"{name}.onnx"
        torch.onnx.export(m, (x,), onnx, opset_version=17, dynamo=False, input_names=["x"], output_names=["logits"])
        r = subprocess.run([str(pnnx), onnx.name, f"inputshape=[1,1,{c},{c}]", "fp16=0"], cwd=W,
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"pnnx {name} failed: {r.stderr[-800:]}")
        print(f"{name}: {onnx.name}, {name}.ncnn.param/bin", flush=True)
        # ncnn parity on a random input
        import ncnn
        net = ncnn.Net()
        net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = net.opt.use_fp16_packed = False
        net.load_param(str(W / f"{name}.ncnn.param"))
        net.load_model(str(W / f"{name}.ncnn.bin"))
        a = np.random.default_rng(0).random((1, c, c), dtype=np.float32)
        ex = net.create_extractor()
        ex.input("in0", ncnn.Mat(a))
        _, y = ex.extract("out0")
        with torch.no_grad():
            ref = m(torch.from_numpy(a)[None]).numpy()[0]
        print(f"   ncnn vs torch max |diff| {np.abs(np.array(y).ravel() - ref).max():.2e}", flush=True)


def cmd_calib(args):
    from PIL import Image

    W = Path(args.work)
    crops, y, folds, ids, classes = object_crops()
    tr = np.where((folds != 0) & (folds != 1))[0]
    pick = tr[np.random.default_rng(0).choice(len(tr), 64, replace=False)]
    for canvas in sorted({MODELS[n][2] for n in args.models}):
        d = W / f"calib_{canvas}"
        d.mkdir(parents=True, exist_ok=True)
        X = inputs([crops[i] for i in pick], canvas)
        names = []
        for i, x in zip(pick, X):
            u = np.round(x[0] * 255).astype(np.uint8)
            assert np.allclose(u / 255.0, x[0], atol=1e-6)
            p = d / f"crop{i}.png"
            Image.fromarray(u).save(p)
            names.append(str(p.resolve()))
        (d / "list.txt").write_text("\n".join(names) + "\n")
        print(f"canvas {canvas}: 64 calibration crops -> {d}")


def cmd_quantize(args):
    W, T = Path(args.work), Path(args.tools)
    log = {}
    for name in args.models:
        c = MODELS[name][2]
        fp, q, table = W / f"{name}.ncnn", W / f"{name}_int8.ncnn", W / f"{name}_{args.method}.table"
        cmd = [str(T / "ncnn2table"), f"{fp}.param", f"{fp}.bin", str(W / f"calib_{c}" / "list.txt"), str(table),
               "mean=[0]", "norm=[0.00392156862745098]", f"shape=[{c},{c},1]", "pixel=GRAY", "thread=8",
               f"method={args.method}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"ncnn2table {name} failed: {r.stderr[-800:]}")
        r = subprocess.run([str(T / "ncnn2int8"), f"{fp}.param", f"{fp}.bin", f"{q}.param", f"{q}.bin", str(table)],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"ncnn2int8 {name} failed: {r.stderr[-800:]}")
        log[name] = {"table_args": " ".join(cmd[5:]), "fp32_bin_bytes": Path(f"{fp}.bin").stat().st_size,
                     "int8_bin_bytes": Path(f"{q}.bin").stat().st_size}
        print(name, log[name], flush=True)
    (W / "quantize_log.json").write_text(json.dumps(log, indent=1))


class Net:
    def __init__(self, param, threads=8):
        import ncnn
        self.ncnn = ncnn
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.opt.use_fp16_storage = self.net.opt.use_fp16_arithmetic = self.net.opt.use_fp16_packed = False
        self.net.load_param(str(param))
        self.net.load_model(str(param)[:-6] + ".bin")
        self.out = sorted({t for l in open(param) for t in l.split() if re.fullmatch(r"out\d+", t)})[0]

    def __call__(self, x):
        ex = self.net.create_extractor()
        ex.input("in0", self.ncnn.Mat(np.ascontiguousarray(x)))
        _, y = ex.extract(self.out)
        return np.array(y).ravel().copy()


def cmd_eval(args):
    W = Path(args.work)
    crops, y, folds, ids, classes = object_crops()
    out = {}
    for name in args.models:
        run, arch, canvas = MODELS[name]
        ref = json.loads((ROOT / "runs" / run / "results.json").read_text())
        te = np.array(ref["test_idx"])
        assert (te == np.where(folds == 0)[0]).all()
        X = inputs([crops[i] for i in te], canvas)
        r = {"run": run, "n_test": len(te), "pytorch_acc": ref["test_acc"]}
        for prec, stem in (("fp32", name), ("int8", f"{name}_int8")):
            net = Net(W / f"{stem}.ncnn.param")
            yp = np.array([int(np.argmax(net(x))) for x in X])
            r[f"ncnn_{prec}"] = {"acc": float((yp == y[te]).mean()),
                                 "agree_pytorch": float((yp == np.array(ref["test_pred"])).mean())}
        if args.ort:
            import onnxruntime as ort
            s = ort.InferenceSession(str(W / f"{name}.onnx"), providers=["CPUExecutionProvider"])
            yp = np.array([int(np.argmax(s.run(None, {"x": x[None]})[0])) for x in X])
            r["ort_fp32"] = {"acc": float((yp == y[te]).mean()),
                             "agree_pytorch": float((yp == np.array(ref["test_pred"])).mean())}
        out[name] = r
        print(name, json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "int8_accuracy_fold0.json").write_text(json.dumps(out, indent=1))


def cmd_int8diag(args):
    """Why ShuffleNetV2's int8 model fails: other calibration methods (KL, ACIQ) and keeping groups of
    layers in fp32 (layers left out of the table stay fp32 in ncnn2int8), scored on all fold-0 test
    crops as accuracy and agreement with PyTorch."""
    W, T, name = Path(args.work), Path(args.tools), args.models[0]
    run, arch, canvas = MODELS[name]
    D = W / f"int8diag_{name}"
    D.mkdir(exist_ok=True)
    crops, y, folds, ids, classes = object_crops()
    ref = json.loads((ROOT / "runs" / run / "results.json").read_text())
    te, rp = np.array(ref["test_idx"]), np.array(ref["test_pred"])
    X = inputs([crops[i] for i in te], canvas)
    fp = W / f"{name}.ncnn"

    def score(table, tag):
        q = D / f"{tag}.ncnn"
        subprocess.run([str(T / "ncnn2int8"), f"{fp}.param", f"{fp}.bin", f"{q}.param", f"{q}.bin", str(table)],
                       check=True, capture_output=True)
        net = Net(f"{q}.param")
        yp = np.array([int(np.argmax(net(x))) for x in X])
        return {"acc": float((yp == y[te]).mean()), "agree_pytorch": float((yp == rp).mean())}

    out = {}
    for m in ("percentile", "kl", "aciq"):
        table = D / f"{m}.table"
        subprocess.run([str(T / "ncnn2table"), f"{fp}.param", f"{fp}.bin", str(W / f"calib_{canvas}" / "list.txt"),
                        str(table), "mean=[0]", "norm=[0.00392156862745098]", f"shape=[{canvas},{canvas},1]",
                        "pixel=GRAY", "thread=8", f"method={m}"], check=True, capture_output=True)
        out[f"int8_{m}"] = score(table, m)
        print(m, out[f"int8_{m}"], flush=True)
    lines = (D / "percentile.table").read_text().splitlines()
    layers = [l.split()[0] for l in lines if not l.split()[0].endswith("_param_0")]
    dw = {l for l in layers if l.startswith("convdw")}
    groups = {"depthwise_fp32": dw, "all_but_depthwise_fp32": set(layers) - dw}
    for tag, keep in groups.items():
        t = D / f"{tag}.table"
        t.write_text("\n".join(l for l in lines if l.split()[0].removesuffix("_param_0") not in keep) + "\n")
        out[tag] = score(t, tag) | {"n_fp32_layers": len(keep), "n_layers": len(layers)}
        print(tag, out[tag], flush=True)
    (OUT / f"int8_diagnostic_{name}.json").write_text(json.dumps(out, indent=1))


def cost():
    res = {}
    for name in MODELS:
        m, c = load(name)
        res[name] = {"params": count_params(m), "macs_per_crop": count_macs(m, torch.zeros(1, 1, c, c)),
                     "input": [1, c, c]}
    return res


def cmd_report(args):
    W = Path(args.work)
    res = {"models": {n: {"run": r, "arch": a, "canvas": c} for n, (r, a, c) in MODELS.items()}, "cost": cost(),
           "int8_accuracy_fold0": json.loads((OUT / "int8_accuracy_fold0.json").read_text()),
           "quantize": json.loads((W / "quantize_log.json").read_text())}
    for p in sorted(OUT.glob("int8_diagnostic_*.json")):
        res[p.stem] = json.loads(p.read_text())
    for b in ("pi4", "pi2"):
        p = OUT / f"bench_raw_{b}.json"
        if not p.exists():
            continue
        raw = json.loads(p.read_text())
        lat = {}
        for key, v in raw["runs"].items():
            lat[key] = {"mean_ms": round(v["mean_ms"], 2), "median_ms": round(v["median_ms"], 2),
                        "block_ms": [round(x, 2) for x in v["ms"]], "vmhwm": v["vmhwm"]}
        res[b] = {"latency": lat, "max_temp_c": raw["max_temp_c"], "thermal_events": raw["thermal_events"],
                  "throttled_values": sorted({t["throttled"] for t in raw["thermal_log"]}), "env": raw["env"]}
    for n, c in res["cost"].items():
        print(f"{n:8s} params {c['params']:>9,}  MACs {c['macs_per_crop'] / 1e6:7.1f} M")
    (OUT / "embedded.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {(OUT / 'embedded.json').relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    for name, fn in (("export", cmd_export), ("calib", cmd_calib), ("quantize", cmd_quantize), ("eval", cmd_eval),
                     ("int8diag", cmd_int8diag), ("report", cmd_report)):
        p = sub.add_parser(name)
        p.add_argument("--work", default=str(ROOT / "runs" / "embedded"))
        p.add_argument("--models", nargs="+", default=list(MODELS))
        p.set_defaults(func=fn)
        if name in ("quantize", "int8diag"):
            p.add_argument("--tools", required=True)
            p.add_argument("--method", default="percentile")
        if name == "eval":
            p.add_argument("--ort", action="store_true", help="also ONNX Runtime fp32 on the laptop")
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
