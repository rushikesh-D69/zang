"""DS-R003G identification, offline half: BAM process -> BAM fit -> export to the sims' servo JSON, plus self-tests.

    PY=rl/.venv/bin/python
    $PY tools/servo_bench_fit.py process --raw sysid/data_raw --logdir sysid/data_processed
    $PY tools/servo_bench_fit.py fit     --logdir sysid/data_processed --models m1 m2 m4 --trials 3000 --validation-kp 8
    $PY tools/servo_bench_fit.py export  --params sysid/params/m2.json --logdir sysid/data_processed --source real \
                                         [--write-assets]
    $PY tools/servo_bench_fit.py check   --params sysid/params/m2.json --logdir sysid/data_processed --png fit.png
    $PY tools/servo_bench_fit.py selftest        # synthetic truth: does the fit recover known parameters?
    $PY tools/servo_bench_fit.py pipeline --raw sysid/out/emulator/data_raw --source emulator   # process + fit + export

`fit` runs BAM's own `bam.fit` (CMA-ES through optuna) via `python -m sysid.bam_cli fit`, once per model variant, then
scores every result with BAM's simulator on the training and the held-out kp logs and picks the best held-out model.
`export` maps the model to ServoCfg fields (assets/servo_ds_r003g.json) and prints what the mapping costs. Only
--source real may write the assets file. Everything is CPU and light (one core, < 1 GB).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AI = os.path.dirname(HERE)
RL = os.path.join(AI, "rl")
sys.path[:0] = [AI, RL]

from sysid import ds_actuator  # noqa: E402

ds_actuator.register()


def bam(*args, log=None):
    cmd = [sys.executable, "-m", "sysid.bam_cli", *map(str, args)]
    out = open(log, "w") if log else None
    r = subprocess.run(cmd, cwd=RL, stdout=out, stderr=subprocess.STDOUT if out else None, check=False)
    if out:
        out.close()
    if r.returncode:
        raise SystemExit(f"{' '.join(cmd)} failed ({r.returncode})" + (f", see {log}" if log else ""))


def do_process(raw, logdir, dt=0.005):
    raw, logdir = os.path.abspath(raw), os.path.abspath(logdir)
    os.makedirs(logdir, exist_ok=True)
    bam("process", "--raw", raw, "--logdir", logdir, "--dt", dt, log=os.path.join(logdir, "process.log"))
    n = len(glob.glob(os.path.join(logdir, "*.json")))
    print(f"processed {n} logs -> {logdir}")
    return n


def score(model_json, logdir, validation_kp=0):
    """MAE (rad) of a BAM params file on all logs and, if given, on the logs with kp == validation_kp only."""
    import numpy as np
    from bam import simulate
    from bam.logs import Logs
    from bam.model import load_model
    logs = Logs(logdir)
    val = logs.split(validation_kp) if validation_kp else None

    def mae(ls):
        m = load_model(model_json)
        return float(np.mean([np.mean(np.abs(np.array(simulate.Simulator(m).rollout_log(l, simulate_control=True)[0]) -
                                             np.array([e["position"] for e in l["entries"]]))) for l in ls.logs]))
    return {"train": mae(logs), "val": mae(val) if val else None}


def do_fit(logdir, models, trials, validation_kp, outdir, method="cmaes"):
    logdir, outdir = os.path.abspath(logdir), os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)
    table = {}
    for mname in models:
        out = os.path.join(outdir, f"{mname}.json")
        t0 = time.time()
        extra = ["--validation_kp", validation_kp] if validation_kp else []
        bam("fit", "--actuator", ds_actuator.NAME, "--model", mname, "--logdir", logdir, "--output", out, "--trials",
            trials, "--method", method, *extra, log=os.path.join(outdir, f"{mname}.fit.log"))
        # bam.fit writes the best params at most every 0.2 s; score what is on disk
        table[mname] = score(out, logdir, validation_kp) | {"seconds": round(time.time() - t0, 1)}
        print(f"  {mname}: train MAE {table[mname]['train'] * 1000:.2f} mrad"
              + (f", held-out kp={validation_kp} MAE {table[mname]['val'] * 1000:.2f} mrad" if validation_kp else "")
              + f"  ({table[mname]['seconds']} s)")
    key = "val" if validation_kp else "train"
    best = min(table, key=lambda k: table[k][key])
    table["_best"] = best
    with open(os.path.join(outdir, "fit_summary.json"), "w") as fh:
        json.dump(table, fh, indent=1)
    print(f"best by {'held-out' if validation_kp else 'training'} MAE: {best}")
    return table


def do_export(params, logdir, out, source, validation_logdir=None, write_assets=False, no_refit=False, robot_kp=None):
    from sysid import export
    rep = export.export(params, logdir, out, source, validation_logdir, write_assets, do_refit=not no_refit,
                        robot_kp=robot_kp)
    m = rep["mae_rad"]
    print(f"source: {source}   model: {rep['bam_model']}   logs: {rep['n_logs']}")
    print("position MAE on the fit logs (mrad):")
    for k, v in m.items():
        print(f"  {k:22s} {v * 1000:8.2f}")
    print("exported servo fields:", {k: round(v, 5) for k, v in rep["servo"].items()})
    print("mapping cost (mrad): ", {k: round(v * 1000, 2) for k, v in rep["mapping_cost_rad"].items()},
          "  % of BAM MAE:", {k: round(v, 1) for k, v in rep["mapping_cost_percent_of_bam"].items()})
    print("report:", out)
    return rep


def do_check(params, logdir, report, png):
    from sysid import export
    out = export.check_fit(params, logdir, report, png)
    print(json.dumps(out, indent=1))
    return out


def do_selftest(workdir, trials, models):
    """Synthetic truth -> raw logs -> bam.process -> bam.fit -> parameter recovery + export."""
    import numpy as np
    from sysid import synth
    raw, proc, pdir = (os.path.join(workdir, d) for d in ("data_raw", "data_processed", "params"))
    synth.make_logs(raw, kps=(8, 32))
    do_process(raw, proc)
    tab = do_fit(proc, models, trials, 8, pdir)
    best = os.path.join(pdir, f"{tab['_best']}.json")
    fitted = json.load(open(best))
    print("\nparameter recovery (truth -> fitted), model", fitted["model"], "(truth is m2):")
    rec = {}
    for k, v in synth.TRUTH.items():
        if isinstance(v, float) and k in fitted:
            rec[k] = (v, fitted[k])
            print(f"  {k:18s} {v:10.5f} -> {fitted[k]:10.5f}  ({100 * (fitted[k] - v) / v:+6.1f} %)")
    rep = do_export(best, proc, os.path.join(workdir, "export_report.json"), "synthetic")
    with open(os.path.join(workdir, "recovery.json"), "w") as fh:
        json.dump({"summary": tab, "recovery": rec}, fh, indent=1)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process")
    p.add_argument("--raw", required=True)
    p.add_argument("--logdir", required=True)
    p.add_argument("--dt", type=float, default=0.005)
    p = sub.add_parser("fit")
    p.add_argument("--logdir", required=True)
    p.add_argument("--models", nargs="+", default=["m1", "m2", "m4"])
    p.add_argument("--trials", type=int, default=3000)
    p.add_argument("--validation-kp", type=int, default=0)
    p.add_argument("--outdir", default=os.path.join(RL, "sysid", "params"))
    p.add_argument("--method", default="cmaes")
    p = sub.add_parser("export")
    p.add_argument("--params", required=True)
    p.add_argument("--logdir", required=True)
    p.add_argument("--source", required=True, choices=["real", "emulator", "synthetic"])
    p.add_argument("--out", default=os.path.join(RL, "sysid", "export_report.json"))
    p.add_argument("--validation-logdir")
    p.add_argument("--write-assets", action="store_true", help="write assets/servo_ds_r003g.json (source real only)")
    p.add_argument("--no-refit", action="store_true")
    p.add_argument("--robot-kp", type=float, default=None,
                   help="firmware P gain the robot runs with (default 32, the nominal label); ServoCfg.kp is the gain at this value")
    p = sub.add_parser("check")
    p.add_argument("--params", required=True)
    p.add_argument("--logdir", required=True)
    p.add_argument("--report", default=None, help="export_report.json (adds the exported ServoCfg to the plot)")
    p.add_argument("--png", default=None)
    p = sub.add_parser("selftest")
    p.add_argument("--workdir", default=os.path.join(RL, "sysid", "out", "selftest"))
    p.add_argument("--trials", type=int, default=3000)
    p.add_argument("--models", nargs="+", default=["m1", "m2"])
    p = sub.add_parser("pipeline")
    p.add_argument("--raw", required=True)
    p.add_argument("--source", required=True, choices=["real", "emulator", "synthetic"])
    p.add_argument("--workdir", default=None)
    p.add_argument("--trials", type=int, default=2000)
    p.add_argument("--models", nargs="+", default=["m1", "m2"])
    p.add_argument("--validation-kp", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "process":
        do_process(a.raw, a.logdir, a.dt)
    elif a.cmd == "fit":
        do_fit(a.logdir, a.models, a.trials, a.validation_kp, a.outdir, a.method)
    elif a.cmd == "export":
        do_export(a.params, a.logdir, a.out, a.source, a.validation_logdir, a.write_assets, a.no_refit, a.robot_kp)
    elif a.cmd == "check":
        do_check(a.params, a.logdir, a.report, a.png)
    elif a.cmd == "selftest":
        do_selftest(a.workdir, a.trials, a.models)
    elif a.cmd == "pipeline":
        wd = a.workdir or os.path.dirname(os.path.abspath(a.raw))
        proc, pdir = os.path.join(wd, "data_processed"), os.path.join(wd, "params")
        do_process(a.raw, proc)
        tab = do_fit(proc, a.models, a.trials, a.validation_kp, pdir)
        do_export(os.path.join(pdir, f"{tab['_best']}.json"), proc, os.path.join(wd, "export_report.json"), a.source)


if __name__ == "__main__":
    main()
