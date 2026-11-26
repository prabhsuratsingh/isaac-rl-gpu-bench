"""Simulator-only cost grid (step 6, reviewer point 2): ms per env.step() vs (N, k), random actions, no learning.

One process per (task, N, k), so every configuration boots its own Isaac Sim (as a training run does):

    python scripts/bench_sim_grid.py --task ant --num-envs 4096 --substep-mult 16

Per repeat: `--warmup` untimed env.step() calls, then `--steps` timed calls, each bracketed by
torch.cuda.synchronize() so one sample = one complete step on the GPU. Repeated `--repeats` times in the same
process. Appends one row per repeat to the CSV (task, N, k, repeat, median_ms_per_call, p90_ms_per_call) and
writes a per-config sidecar with host/GPU info and every raw sample. Uses envs/isaac.py::make_env unchanged,
so the sim-cost knob (and the Ant reward correction) is exactly the one the training runs use.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

COLUMNS = ["task", "N", "k", "repeat", "median_ms_per_call", "p90_ms_per_call"]


def _p90(xs: list[float]) -> float:
    s = sorted(xs)
    i = 0.9 * (len(s) - 1)  # linear interpolation, same as numpy's default percentile
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--num-envs", type=int, required=True)
    p.add_argument("--substep-mult", type=int, default=1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="results/step6_crossover_seeds/sim_grid")
    args = p.parse_args()

    from gpubench.envs.isaac import launch_app

    app = launch_app(device=args.device, headless=True)
    import torch
    import yaml

    from gpubench.common.sysinfo import collect
    from gpubench.envs.isaac import make_env, shutdown

    task = yaml.safe_load((ROOT / "configs" / "task" / f"{args.task}.yaml").read_text())
    task["sim_substep_mult"] = args.substep_mult
    env, env_cfg = make_env(task, args.device, seed=args.seed, num_envs=args.num_envs)
    u = env.unwrapped
    n, da = u.num_envs, u.single_action_space.shape[-1]
    assert n == args.num_envs, (n, args.num_envs)
    gen = torch.Generator(device=u.device).manual_seed(args.seed)
    env.reset()

    def step():
        act = torch.rand(n, da, device=u.device, generator=gen) * 2 - 1
        env.step(act)

    rows, raw = [], []
    for r in range(args.repeats):
        for _ in range(args.warmup):
            step()
        ms = []
        for _ in range(args.steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            step()
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1e3)
        raw.append(ms)
        rows.append({"task": args.task, "N": n, "k": args.substep_mult, "repeat": r,
                     "median_ms_per_call": round(statistics.median(ms), 4), "p90_ms_per_call": round(_p90(ms), 4)})
        print(json.dumps(rows[-1]), flush=True)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "sim_cost_grid.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)
    meta = {"task": args.task, "N": n, "k": args.substep_mult, "warmup": args.warmup, "steps": args.steps,
            "repeats": args.repeats, "seed": args.seed, "sim_dt": env_cfg.sim.dt, "decimation": env_cfg.decimation,
            "rows": rows, "raw_ms": raw, "sys": collect()}
    (out / "meta").mkdir(exist_ok=True)
    (out / "meta" / f"{args.task}_n{n}_k{args.substep_mult}.json").write_text(json.dumps(meta, indent=1, default=str))
    shutdown(app, 0, env)  # does not return


if __name__ == "__main__":
    sys.exit(main())
