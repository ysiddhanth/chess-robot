#!/usr/bin/env python3
"""Grid search of the P, PI and PID gains of PIDController on the benchmark trajectory (controller_benchmark.py).

    python src/sweep_gains.py        (run from the project root; uses all CPU cores)

Every gain set is simulated with and without velocity feedforward. Cost = rms tracking error [mm] + JERK_WEIGHT * rms TCP
jerk [m/s^3], so a gain set does not win by tracking well with a violent command. The best sets are printed per
controller and mode.
"""
import itertools
import sys
from multiprocessing import Pool

import numpy as np

from controller import VERTICAL, PIDController
from controller_benchmark import run

JERK_WEIGHT = 0.1                        # [mm per m/s^3]
KP = [5, 10, 20, 40, 60, 100, 150, 200, 300]
KI_RATIO = [0.05, 0.1, 0.25, 0.5, 1.0]    # ki = ratio * kp
KD_RATIO = [0.0125, 0.025, 0.05, 0.1]     # kd = ratio * kp (kd is dimensionless in PIDController, kp in 1/s)


def candidates():
    for kp in KP:
        yield "P", kp, 0.0, 0.0
        for ki in KI_RATIO:
            yield "PI", kp, ki * kp, 0.0
            for kd in KD_RATIO:
                yield "PID", kp, ki * kp, kd * kp / 10


def evaluate(job):
    kind, kp, ki, kd, feedforward = job
    try:
        _, mean, rms, mx, tilt, jerk, _ = run(lambda m, d: PIDController(m.opt.timestep, kp=kp, ki=ki, kd=kd, vertical=VERTICAL),
                                              kind, feedforward)
        jerk_rms = float(np.sqrt((jerk ** 2).mean()))
        cost = rms + JERK_WEIGHT * jerk_rms
        if not np.isfinite(cost):
            cost = np.inf
    except Exception:
        rms = mx = tilt = jerk_rms = cost = np.inf
    return kind, kp, ki, kd, feedforward, rms, mx, jerk_rms, cost


def main():
    jobs = [(*c, ff) for c in candidates() for ff in (False, True)]
    with Pool() as pool:
        results = pool.map(evaluate, jobs, chunksize=2)
    for ff in (False, True):
        print(f"\n=== {'with' if ff else 'without'} velocity feedforward (cost = rms + {JERK_WEIGHT} * jerk rms) ===")
        for kind in ("P", "PI", "PID"):
            rows = sorted((r for r in results if r[0] == kind and r[4] == ff), key=lambda r: r[8])[:3]
            for r in rows:
                print(f"{kind:4s} kp={r[1]:6g} ki={r[2]:7.3g} kd={r[3]:7.3g}  rms={r[5]:8.3f} mm  max={r[6]:8.3f} mm  "
                      f"jerk rms={r[7]:7.1f}  cost={r[8]:8.3f}")
            print()


if __name__ == "__main__":
    main()
