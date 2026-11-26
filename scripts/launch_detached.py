"""Laptop-free session: create + bootstrap an instance, queue experiment files ON the instance, exit.

    python scripts/launch_detached.py rtx4090 configs/exp/a.yaml configs/exp/b.yaml --cpu "EPYC 9684X" --wait-offer 60

Unlike `gpubench-vast exp`, nothing keeps running on the laptop: one tmux session on the instance runs the files'
job runners back to back (never overlapping on the GPU). A file with `stop_session_on_fail: true` ends the queue only
if one of its non-`allow_fail` jobs fails (it also stops that file at the failing job). When everything has finished
the instance writes /workspace/jobs/QUEUE_DONE and then sits IDLE, STILL BILLING, until you destroy it:

    gpubench-vast status          # progress (and QUEUE_DONE)
    gpubench-vast pull            # results -> results/<gpu>/
    gpubench-vast down -y         # stop billing

No auto-destroy and no max-hours watchdog (both need the laptop); each job still has its own timeout.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpubench.launcher import cli  # noqa: E402
from gpubench.launcher import instance as I  # noqa: E402
from gpubench.launcher.jobs import expand  # noqa: E402

DONE = "/workspace/jobs/QUEUE_DONE"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gpu")
    p.add_argument("exp", nargs="+")
    p.add_argument("--cpu", help="regex on host CPU name (see `gpubench-vast offers --cpu`)")
    p.add_argument("--wait-offer", type=float, default=0, metavar="MIN")
    p.add_argument("--offer", type=int)
    p.add_argument("--allow-dirty", action="store_true")
    a = p.parse_args()
    if a.cpu:
        os.environ["GPUBENCH_CPU_REGEX"] = a.cpu
    if a.wait_offer:
        os.environ["GPUBENCH_WAIT_OFFER_MIN"] = str(a.wait_offer)
    os.chdir(I.ROOT)

    specs = [expand(f) for f in a.exp]  # validate everything before paying for a GPU
    created: list = []
    try:
        inst_id, inst, rem = cli._up_with_retry(a.gpu, a.offer, a.allow_dirty, created)
    except BaseException as e:
        for i in created:  # bootstrap failed / interrupted: an unusable instance must not keep billing
            print(f"setup failed ({e!r}); destroying instance {i}")
            I.destroy(i)
        raise
    sha = I.load_state().get(str(inst_id), {}).get("git_sha")

    steps = []
    for spec in specs:
        spec["git_sha"] = sha
        if spec["stop_session_on_fail"]:
            spec["stop_on_fail"] = True  # jobrunner: stop this file at its first hard failure
        remote = f"/workspace/jobs/{spec['exp']}.json"
        rem.put_text(remote, json.dumps(spec, indent=2))
        run = (f"echo \"[$(date -u +%FT%TZ)] start {spec['exp']}\"; "
               f"python -m gpubench.launcher.jobrunner {remote} > /workspace/logs/{spec['exp']}.runner.log 2>&1")
        if spec["stop_session_on_fail"]:
            run += (f" || {{ echo \"{spec['exp']} failed (stop_session_on_fail): queue stopped\"; "
                    f"echo stopped_after_{spec['exp']} > {DONE}; exit 1; }}")
        steps.append(run)
    chain = f"rm -f {DONE}; mkdir -p /workspace/logs; " + "; ".join(steps) + f"; echo ok > {DONE}; echo queue done"
    rem.detach("queue", chain, "/workspace/logs/queue.log")

    names = " -> ".join(s["exp"] for s in specs)
    n = sum(len(s["jobs"]) for s in specs)
    print(f"\nqueued on instance {inst_id} @ {(sha or '?')[:10]}: {names} ({n} jobs). You can close the laptop.")
    print(f"  progress:   .venv/Scripts/gpubench-vast.exe status {inst_id}")
    print(f"  finished?:  .venv/Scripts/gpubench-vast.exe ssh {inst_id} --cmd 'cat {DONE}; tail -n 5 /workspace/logs/queue.log'")
    print(f"  then:       .venv/Scripts/gpubench-vast.exe pull {inst_id} && .venv/Scripts/gpubench-vast.exe down {inst_id} -y")
    print("  The instance keeps billing after the queue finishes until you run `down`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
