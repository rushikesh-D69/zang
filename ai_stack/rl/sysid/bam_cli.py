"""Run BAM's own command-line tools with the DS-R003G actuator registered.

    python -m sysid.bam_cli process --raw data_raw --logdir data_processed --dt 0.005
    python -m sysid.bam_cli fit --actuator ds_r003g --model m4 --logdir data_processed --output params/m4.json ...
    python -m sysid.bam_cli jitter --logdir data_raw
    python -m sysid.bam_cli mae --params params/ --logdir data_processed --json out.json [--mujoco]

These are `python -m bam.<tool>` run unmodified through runpy, after `sysid.ds_actuator.register()` has added
"ds_r003g" to bam.actuators.actuators. bam.fit imports wandb at module level although it only uses it with --wandb;
when wandb is not installed a stub module is put in sys.modules so the import succeeds (--wandb then fails clearly).
"""
import runpy
import sys
import types

TOOLS = {"process": "bam.process", "fit": "bam.fit", "jitter": "bam.jitter", "mae": "bam.mae", "plot": "bam.plot",
         "to_mujoco": "bam.to_mujoco"}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in TOOLS:
        print(__doc__)
        raise SystemExit(2)
    from sysid import ds_actuator
    ds_actuator.register()
    try:
        import wandb  # noqa: F401
    except ImportError:
        stub = types.ModuleType("wandb")

        def _no(*a, **k):
            raise RuntimeError("wandb is not installed: do not pass --wandb")
        stub.init = stub.log = stub.save = stub.finish = _no
        sys.modules["wandb"] = stub
    tool = TOOLS[argv[0]]
    sys.argv = [tool] + argv[1:]
    runpy.run_module(tool, run_name="__main__")


if __name__ == "__main__":
    main()
