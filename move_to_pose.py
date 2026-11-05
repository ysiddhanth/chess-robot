#!/usr/bin/env python3
"""Move one arm's gripper TCP to a target position + orientation (quaternion) with a Cartesian controller.

    python move_to_pose.py                                         # white arm, 18 cm above the board centre, pointing down
    python move_to_pose.py --arm black 0.1 0.05 0.9 0 1 0 0        # x y z [m, world frame]  qw qx qy qz

How it works (resolved-rate control), every simulation step:
  1. forward kinematics gives the TCP pose now, so we know the pose error (position + rotation)
  2. the wanted TCP velocity is that error times a gain, capped to a safe speed
  3. the Jacobian turns this TCP velocity into joint speeds, which go to the velocity actuators
Before moving, inverse kinematics checks that the target can be reached at all.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import kinematics as kin
from random_arm_motion import ARMS, HOME, JOINTS, load, park

GAIN = 2.0              # [1/s] how fast the pose error is closed
MAX_LINEAR = 0.15       # max TCP speed [m/s]
MAX_ANGULAR = 0.8       # max TCP turn rate [rad/s]
MAX_JOINT_SPEED = 1.0   # [rad/s]
DONE = (0.001, 0.01)    # target reached when within 1 mm and 0.01 rad


def limit(vector, max_norm):
    """Scale a vector down so its length is at most max_norm (keeps its direction)."""
    norm = np.linalg.norm(vector)
    return vector if norm <= max_norm else vector * max_norm / norm


def controller(q, T_goal, arm):
    """Joint speeds that move the TCP from where it is (joint angles q) towards T_goal."""
    error = kin.pose_error(kin.forward_kinematics(q, arm), T_goal)
    tcp_velocity = np.concatenate([limit(GAIN * error[:3], MAX_LINEAR), limit(GAIN * error[3:], MAX_ANGULAR)])
    joint_speeds = kin.damped_pinv(kin.jacobian(q, arm)) @ tcp_velocity
    return np.clip(joint_speeds, -MAX_JOINT_SPEED, MAX_JOINT_SPEED)


PITCH_SUM = HOME[1] + HOME[2] + HOME[3]    # shoulder_lift + elbow + wrist_1 = -pi/2 keeps the tool pointing straight down ...
WRIST_2 = HOME[4]                          # ... together with wrist_2 at -pi/2; wrist_3 then only turns the gripper about the vertical
HOLD_GAIN = 10.0                           # [1/s] how fast an error in those two conditions is removed


def vertical_controller(q, T_goal, arm, feedforward=None):
    """Like controller(), but the tool is held exactly vertical. The wrist is tied to the arm: wrist_1 moves opposite to
    shoulder_lift + elbow, wrist_2 stays put, and only shoulder_pan, shoulder_lift, elbow and wrist_3 are solved for
    (x, y, z and the turn of the gripper). The measured joint angles correct any drift, so the tool does not tilt even
    when the joints lag behind their commands. T_goal must point down.
    feedforward: optional TCP velocity [m/s] of a moving target, added so that the TCP follows it without lagging."""
    error = kin.pose_error(kin.forward_kinematics(q, arm), T_goal)
    linear = GAIN * error[:3] if feedforward is None else GAIN * error[:3] + feedforward
    tcp_velocity = np.concatenate([limit(linear, MAX_LINEAR if feedforward is None else 2 * MAX_LINEAR),
                                   limit(GAIN * error[3:], MAX_ANGULAR)])
    J = kin.jacobian(q, arm)
    J4 = np.column_stack([J[:, 0], J[:, 1] - J[:, 3], J[:, 2] - J[:, 3], J[:, 5]])     # columns for pan, lift, elbow, wrist_3
    pan, lift, elbow, wrist_3 = kin.damped_pinv(J4) @ tcp_velocity
    wrist_1 = -(lift + elbow) + HOLD_GAIN * (PITCH_SUM - (q[1] + q[2] + q[3]))
    wrist_2 = HOLD_GAIN * (WRIST_2 - q[4])
    return np.clip([pan, lift, elbow, wrist_1, wrist_2, wrist_3], -MAX_JOINT_SPEED, MAX_JOINT_SPEED)


def reached(q, T_goal, arm):
    error = kin.pose_error(kin.forward_kinematics(q, arm), T_goal)
    return np.linalg.norm(error[:3]) < DONE[0] and np.linalg.norm(error[3:]) < DONE[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=["white", "black"], default="white")
    parser.add_argument("pose", nargs="*", type=float, default=[0.0, 0.0, 0.95, 0, 1, 0, 0],
                        help="x y z qw qx qy qz (default: above the board centre, gripper pointing down)")
    args = parser.parse_args()
    if len(args.pose) != 7:
        parser.error("give 7 numbers: x y z qw qx qy qz")
    arm = args.arm + "_"
    T_goal = kin.pose(args.pose[:3], args.pose[3:])

    m = load()
    d = mujoco.MjData(m)
    joint = m.actuator_trnid[:, 0]                # the 12 arm joints, in actuator order
    qadr = m.jnt_qposadr[joint]
    park(m, d, qadr, m.jnt_dofadr[joint], np.tile(HOME, len(ARMS)))
    ours = [i for i in range(m.nu) if m.actuator(i).name.startswith(arm)]    # this arm's 6 actuators
    assert [m.actuator(i).name for i in ours] == [arm + j for j in JOINTS]

    q_goal, ok = kin.inverse_kinematics(T_goal, arm, d.qpos[qadr[ours]])
    if not ok:
        raise SystemExit("target pose is out of reach")
    print(f"IK solution [rad]: {np.round(q_goal, 3)}")

    done = False
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            start = time.time()
            q = d.qpos[qadr[ours]]
            d.ctrl[:] = 0                                     # the other arm holds still
            d.ctrl[ours] = controller(q, T_goal, arm)
            mujoco.mj_step(m, d)
            if not done and reached(q, T_goal, arm):
                done = True
                tcp = d.body(arm + "tcp")
                print(f"reached in {d.time:.2f} s: tcp xyz = {np.round(tcp.xpos, 4)}, quat = {np.round(tcp.xquat, 4)}")
            viewer.sync()
            time.sleep(max(0.0, m.opt.timestep - (time.time() - start)))


if __name__ == "__main__":
    main()
