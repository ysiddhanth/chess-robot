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
from controller import FeedbackLinearization, PIDController, RateController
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
    errors, tilts, previous_v = [], [], traj.at(0)[1]
    for k in range(steps):
        t = k * dt
        xyz, v = traj.at(t)
        a = (v - previous_v) / dt if k else np.zeros(3)
        previous_v = v
        T = gripper_pose(xyz)
        T_now = kin.forward_kinematics(q(), ARM)
        errors.append(np.linalg.norm(T[:3, 3] - T_now[:3, 3]))
        tilts.append(np.degrees(np.linalg.norm(kin.rotation_error(T_now[:3, :3], T[:3, :3]))))
        d.ctrl[:12] = 0
        kwargs = {"feedforward": v if feedforward else None}
        if isinstance(control, FeedbackLinearization):
            kwargs["acceleration"] = a if feedforward else None
        d.ctrl[ours] = control(q(), T, ARM, **kwargs)
        mujoco.mj_step(m, d)
    e = np.array(errors) * 1000
    return label, e.mean(), np.sqrt((e ** 2).mean()), e.max(), np.mean(tilts), traj.duration


def main():
    kp = 100.0                                         # gains from the sweep: kd = kp / 40, ki = kp / 4
    controllers = [
        (f"P   (kp={kp:g})", lambda m, d: PIDController(m.opt.timestep, kp=kp, ki=0.0, kd=0.0)),
        (f"PD  (kp={kp:g}, kd={kp / 40:g})", lambda m, d: PIDController(m.opt.timestep, kp=kp, ki=0.0, kd=kp / 40)),
        (f"PID (kp={kp:g}, ki={kp / 4:g}, kd={kp / 40:g})", lambda m, d: PIDController(m.opt.timestep, kp=kp, ki=kp / 4, kd=kp / 40)),
        ("Feedback linearization", lambda m, d: FeedbackLinearization(m, d, ARM)),     # kp=25600, kd=320
    ]
    for feedforward in (False, True):
        print(f"\n=== {'with' if feedforward else 'without'} velocity feedforward ===")
        print(f"{'controller':36s} {'mean [mm]':>10s} {'rms [mm]':>10s} {'max [mm]':>10s} {'tilt [deg]':>11s}")
        for label, factory in controllers:
            _, mean, rms, mx, tilt, duration = run(factory, label, feedforward)
            print(f"{label:36s} {mean:10.2f} {rms:10.2f} {mx:10.2f} {tilt:11.3f}")
        print(f"(trajectory duration {duration:.1f} s)")


if __name__ == "__main__":
    main()
