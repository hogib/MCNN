"""On-board per-crop latency and peak memory (run on the Raspberry Pi; needs only numpy and ncnn,
plus onnxruntime for .onnx models). Standalone: copy this file and the model files to the board.

Protocol (as sonar_edge bench/baselines/pi_latency.py / mcnn_ncnn.py): one model and thread
count per child process, so that peak RSS (VmHWM) belongs to that model alone; a random
1xCxHxW input; 10 warm-up runs, then 3 blocks of 50 timed runs (one ncnn Extractor per run,
fp16 storage/arithmetic off; ORT: intra-op threads = t, inter-op 1, ORT_ENABLE_ALL, CPU EP);
10 s pause between children.

Thermal rule: `vcgencmd measure_temp` and `vcgencmd get_throttled` are read before and after
every timed block (a block lasts well under 2 minutes) and every 30 s during pauses. If a
reading is >= 75 C or get_throttled shows current throttling / soft temperature limit
(bits 0-3), or a sticky bit (16-19) that was clear at the start, the child stops, the parent
waits until the board is below 55 C, and the model is run again from the start. After the
second such event the run stops and the partial results are written.

  python embedded_bench.py --out raw.json --threads 1 4 \
      mcnn.ncnn.param:1x305x305 mcnn_int8.ncnn.param:1x305x305 mcnn.onnx:1x305x305 ...
"""

import argparse
import json
import re
import subprocess
import sys
import time

HOT, COOL = 75.0, 55.0


def thermal():
    t = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout
    th = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout
    return float(re.search(r"([\d.]+)", t)[1]), th.strip().split("=")[-1]


def bad(temp, thr, thr0):
    v, v0 = int(thr, 16), int(thr0, 16)
    return temp >= HOT or (v & 0xF) != 0 or (v & ~v0 & 0xF0000) != 0


CHILD = r"""
import json, re, subprocess, sys, time, numpy as np
sys.path.insert(0, sys.argv[5]); from embedded_bench import thermal, bad
path, threads, shape, thr0 = sys.argv[1], int(sys.argv[2]), tuple(map(int, sys.argv[3].split("x"))), sys.argv[4]
a = np.random.default_rng(0).random(shape, dtype=np.float32)
if path.endswith(".param"):
    import ncnn
    outs = sorted({t for l in open(path) for t in l.split() if re.fullmatch(r"out\d+", t)})
    net = ncnn.Net(); net.opt.num_threads = threads
    net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = net.opt.use_fp16_packed = False
    net.load_param(path); net.load_model(path[:-6] + ".bin")
    x = ncnn.Mat(a)  # a kept alive: Mat shares its memory
    def run():
        ex = net.create_extractor(); ex.input("in0", x)
        for o in outs: ex.extract(o)
    ver = "ncnn " + ncnn.__version__
else:
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name; xa = a[None]
    def run(): s.run(None, {name: xa})
    ver = "onnxruntime " + ort.__version__
for _ in range(10): run()
reps, single, log = [], [], []
for b in range(3):
    t, th = thermal(); log.append({"when": f"before block {b}", "temp": t, "throttled": th})
    if bad(t, th, thr0): print(json.dumps({"hot": True, "thermal": log})); sys.exit(3)
    t0 = time.perf_counter()
    for _ in range(50):
        t1 = time.perf_counter(); run(); single.append(1e3 * (time.perf_counter() - t1))
    reps.append(1e3 * (time.perf_counter() - t0) / 50)
    t, th = thermal(); log.append({"when": f"after block {b}", "temp": t, "throttled": th})
    if bad(t, th, thr0): print(json.dumps({"hot": True, "thermal": log})); sys.exit(3)
st = dict(l.split(":", 1) for l in open("/proc/self/status") if ":" in l)
print(json.dumps({"input": list(shape), "ms": reps, "mean_ms": float(np.mean(reps)), "median_ms": float(np.median(single)),
                  "vmhwm": st["VmHWM"].strip(), "engine": ver, "thermal": log}))
"""


def main():
    import os
    import platform

    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="path:CxHxW")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    t0, thr0 = thermal()
    res = {"env": {"machine": platform.machine(), "python": platform.python_version(),
                   "model": open("/proc/device-tree/model").read().strip("\x00")},
           "start": {"temp": t0, "throttled": thr0}, "runs": {}, "thermal_log": [], "thermal_events": []}
    max_t = t0

    def dump():
        res["max_temp_c"] = max_t
        open(args.out, "w").write(json.dumps(res, indent=1))

    def cool(reason):
        nonlocal max_t
        res["thermal_events"].append({"reason": reason, "time": time.time()})
        print(f"THERMAL EVENT {len(res['thermal_events'])}: {reason}; cooling", flush=True)
        if len(res["thermal_events"]) >= 2:
            dump()
            raise SystemExit("second thermal event: stopping this board")
        while True:
            time.sleep(30)
            t, th = thermal()
            max_t = max(max_t, t)
            res["thermal_log"].append({"when": "cooling", "temp": t, "throttled": th})
            if t < COOL:
                return

    for spec in args.models:
        path, shape = spec.rsplit(":", 1)
        for t in args.threads:
            key = f"{os.path.basename(path)}_t{t}"
            while True:
                r = subprocess.run([sys.executable, "-c", CHILD, path, str(t), shape, thr0, here],
                                   capture_output=True, text=True)
                out = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
                for e in out.get("thermal", []):
                    max_t = max(max_t, e["temp"])
                    res["thermal_log"].append(e | {"run": key})
                if r.returncode == 3:
                    cool(f"{key}: {out['thermal'][-1]}")
                    continue
                if r.returncode:
                    raise SystemExit(f"{key} failed ({r.returncode}): {r.stderr[-800:]}")
                break
            res["runs"][key] = out
            print(key, f"{out['mean_ms']:.2f} ms", out["ms"], out["vmhwm"],
                  f"temps {[e['temp'] for e in out['thermal']]}", flush=True)
            dump()
            time.sleep(10)
            tt, th = thermal()
            max_t = max(max_t, tt)
            res["thermal_log"].append({"when": "between runs", "temp": tt, "throttled": th})
            if bad(tt, th, thr0):
                cool(f"between runs after {key}: {tt} {th}")
    t1, thr1 = thermal()
    max_t = max(max_t, t1)
    res["end"] = {"temp": t1, "throttled": thr1}
    dump()
    print(f"done; max {max_t} C, end throttled {thr1}")


if __name__ == "__main__":
    main()
