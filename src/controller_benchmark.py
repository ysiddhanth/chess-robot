#!/usr/bin/env python3
"""Headless comparison of P, PD, PID and feedback linearization controllers on the same TCP trajectory.

    python src/controller_benchmark.py        (run from the project root)

The white arm follows a lift - traverse - lower path with the usual trapezoidal speed profile. The tracking error is
the distance between the TCP target at time t and the actual TCP position (forward kinematics of the measured joints),
averaged over the run (plus the RMS and the maximum, and the mean tool tilt).

The feedback linearization controller is in controller.py.
"""
import sys

import mujoco
import numpy as np

import kinematics as kin
from base_robot import gripper_pose, load_scene
from controller import VERTICAL, FeedbackLinearization, PIDController, RateController
from path_planning import Trajectory

ARM = "white_"


def trajectory(arm_name=ARM):
    home = kin.forward_kinematics(kin.HOME, arm_name)[:3, 3]
    start = np.array([-0.30, 0.15, 0.90])
    pts = [start, start + [0, 0, 0.10], start + [0.30, -0.25, 0.10], start + [0.50, -0.30, 0.02], start + [0.50, -0.30, -0.05]]
    return Trajectory(pts, max_speed=0.25, max_accel=0.3)


def run(make_controller, label, feedforward=True):
    m, d = load_scene()
    joint = m.actuator_trnid[:, 0][:12]
    qadr = m.jnt_qposadr[joint]
    ours = [i for i in range(12) if m.actuator(i).name.startswith(ARM)]
    q = lambda: d.qpos[qadr[ours]]
    traj = trajectory()
    # go to the start point first (not measured), with the P controller
    start_pose = gripper_pose(traj.at(0)[0])
    pre = RateController(m.opt.timestep)
    for _ in range(int(20 / m.opt.timestep)):
        if np.linalg.norm(kin.pose_error(kin.forward_kinematics(q(), ARM), start_pose)) < 5e-4 and np.abs(d.qvel).max() < 1e-3:
            break
        d.ctrl[:12] = 0
        d.ctrl[ours] = pre(q(), start_pose, ARM)
        mujoco.mj_step(m, d)
    control = make_controller(m, d)
    control.reset()
    dt, steps = m.opt.timestep, int(traj.duration / m.opt.timestep)
    errors, tilts, positions, previous_v = [], [], [], traj.at(0)[1]
    for k in range(steps):
        t = k * dt
        xyz, v = traj.at(t)
        a = (v - previous_v) / dt if k else np.zeros(3)
        previous_v = v
        T = gripper_pose(xyz)
        T_now = kin.forward_kinematics(q(), ARM)
        positions.append(T_now[:3, 3])
        errors.append(np.linalg.norm(T[:3, 3] - T_now[:3, 3]))
        tilts.append(np.degrees(np.linalg.norm(kin.rotation_error(T_now[:3, :3], T[:3, :3]))))
        d.ctrl[:12] = 0
        kwargs = {"feedforward": v if feedforward else None}
        if isinstance(control, FeedbackLinearization):
            kwargs["acceleration"] = a if feedforward else None
        d.ctrl[ours] = control(q(), T, ARM, **kwargs)
        mujoco.mj_step(m, d)
    e = np.array(errors) * 1000
    jerk = np.linalg.norm(np.diff(np.array(positions), n=3, axis=0), axis=1) / dt ** 3      # TCP jerk [m/s^3]
    return label, e.mean(), np.sqrt((e ** 2).mean()), e.max(), np.mean(tilts), jerk, traj.duration


# gains from sweep_gains.py (kp [1/s], ki [1/s^2], kd [-]), per feedforward mode
GAINS = {
    False: {"P": (150, 0, 0), "PI": (150, 150, 0), "PID": (150, 150, 0.1875)},
    True: {"P": (40, 0, 0), "PI": (40, 40, 0), "PID": (40, 40, 0.05)},
}


def main():
    for feedforward in (False, True):
        controllers = []
        for name, (kp, ki, kd) in GAINS[feedforward].items():
            controllers.append((f"{name:3s} (kp={kp:g}, ki={ki:g}, kd={kd:g})",
                                lambda m, d, kp=kp, ki=ki, kd=kd: PIDController(m.opt.timestep, kp=kp, ki=ki, kd=kd, vertical=VERTICAL)))
        controllers.append(("Feedback linearization", lambda m, d: FeedbackLinearization(m, d, ARM)))     # kp=25600, kd=320
        print(f"\n=== {'with' if feedforward else 'without'} velocity feedforward ===")
        print(f"{'controller':36s} {'mean [mm]':>10s} {'rms [mm]':>10s} {'max [mm]':>10s} {'tilt [deg]':>11s} {'jerk rms':>9s} {'jerk max':>9s} [m/s^3]")
        for label, factory in controllers:
            _, mean, rms, mx, tilt, jerk, duration = run(factory, label, feedforward)
            print(f"{label:36s} {mean:10.2f} {rms:10.2f} {mx:10.2f} {tilt:11.3f} {np.sqrt((jerk ** 2).mean()):9.1f} {jerk.max():9.1f}")
        print(f"(trajectory duration {duration:.1f} s)")


if __name__ == "__main__":
    main()
