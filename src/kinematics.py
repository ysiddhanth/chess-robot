#!/usr/bin/env python3
"""Forward and inverse kinematics of the two UR5e arms, built from the DH table in ur5e_dh_params.yaml.

All poses are 4x4 homogeneous matrices in the world frame and describe the gripper TCP (the point between
the fingertips). Quaternions are [w, x, y, z], the same order MuJoCo uses.

    python kinematics.py        # quick self-test: FK -> IK -> FK round trip
"""
import os

import numpy as np
import yaml

YAML = "ur5e_dh_params.yaml"
with open(YAML) as f:
    PARAMS = yaml.safe_load(f)

DH = [(j["a"], j["d"], j["alpha"], j["theta_offset"]) for j in PARAMS["joints"]]
ARMS = ("white_", "black_")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
HOME = np.array([0.0, -2.35, 1.90, -1.1208, -1.5708, 0.0])   # safe pose: gripper pointing down, behind the board edge
TOOL_LENGTH = 0.011 + 0.145      # DH flange (= URDF tool0) -> TCP, straight along the flange z axis [m]


# ---------------------------------------------------------------- small math helpers

def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def translate(x, y, z):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T

def dh_transform(a, d, alpha, theta):
    """Standard DH: Rz(theta) * Tz(d) * Tx(a) * Rx(alpha)."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca,  st * sa, a * ct],
                     [st,  ct * ca, -ct * sa, a * st],
                     [0,   sa,       ca,      d],
                     [0,   0,        0,       1]])


def quat_to_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
                     [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)]])


def matrix_to_quat(R):
    """Rotation matrix -> unit quaternion [w, x, y, z] with w >= 0.
    Starts from the largest of w, x, y, z, so it never divides by a number close to zero."""
    trace = np.trace(R)
    largest = np.argmax([trace, R[0, 0], R[1, 1], R[2, 2]])
    if largest == 0:
        w = np.sqrt(1 + trace) / 2
        q = [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
    elif largest == 1:
        x = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) / 2
        q = [(R[2, 1] - R[1, 2]) / (4 * x), x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x)]
    elif largest == 2:
        y = np.sqrt(1 - R[0, 0] + R[1, 1] - R[2, 2]) / 2
        q = [(R[0, 2] - R[2, 0]) / (4 * y), (R[0, 1] + R[1, 0]) / (4 * y), y, (R[1, 2] + R[2, 1]) / (4 * y)]
    else:
        z = np.sqrt(1 - R[0, 0] - R[1, 1] + R[2, 2]) / 2
        q = [(R[1, 0] - R[0, 1]) / (4 * z), (R[0, 2] + R[2, 0]) / (4 * z), (R[1, 2] + R[2, 1]) / (4 * z), z]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def pose(xyz, quat):
    """Position + quaternion [w, x, y, z] -> 4x4 pose."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_to_matrix(np.asarray(quat, float)), xyz
    return T


def rotation_error(R_now, R_goal):
    """Rotation vector (axis * angle, world frame) that turns R_now into R_goal."""
    R = R_goal @ R_now.T
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(axis) < 1e-6:              # angle ~ 180 deg: then R + I = 2 * axis * axis^T
        columns = R + np.eye(3)
        axis = columns[:, np.argmax(np.linalg.norm(columns, axis=0))]
    return angle * axis / np.linalg.norm(axis)


def pose_error(T_now, T_goal):
    """6-vector [position error, rotation error] from T_now to T_goal."""
    return np.concatenate([T_goal[:3, 3] - T_now[:3, 3], rotation_error(T_now[:3, :3], T_goal[:3, :3])])


# ---------------------------------------------------------------- forward kinematics

def base_frame(arm):
    """World -> DH base frame of an arm ("white_" or "black_").
    The URDF base_link sits at the mounting pose; the DH base is that frame turned 180 deg about z."""
    mount = PARAMS["mounting"][arm]
    return translate(*mount["xyz"]) @ rot_z(mount["yaw"]) @ rot_z(np.pi)


def joint_frames(q, arm):
    """World poses of the DH frames 0..6 (frame 0 = base, frame 6 = flange)."""
    frames = [base_frame(arm)]
    for (a, d, alpha, offset), angle in zip(DH, q):
        frames.append(frames[-1] @ dh_transform(a, d, alpha, angle + offset))
    return frames


def forward_kinematics(q, arm):
    """Joint angles (6) -> world pose of the TCP."""
    return joint_frames(q, arm)[-1] @ translate(0, 0, TOOL_LENGTH)


def jacobian(q, arm):
    """6x6 geometric Jacobian of the TCP: [linear velocity; angular velocity] = J @ joint speeds."""
    frames = joint_frames(q, arm)
    p_tcp = forward_kinematics(q, arm)[:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        z = frames[i][:3, 2]                 # joint i+1 turns about the z axis of DH frame i
        p = frames[i][:3, 3]
        J[:3, i] = np.cross(z, p_tcp - p)
        J[3:, i] = z
    return J


def damped_pinv(J, damping=0.05):
    """Damped least squares inverse: like the pseudo inverse, but stays finite near singularities."""
    return J.T @ np.linalg.inv(J @ J.T + damping ** 2 * np.eye(J.shape[0]))


def inverse_kinematics(T_goal, arm, q_start, iterations=200, tolerance=1e-5):
    """Find joint angles that put the TCP at T_goal, starting from q_start (normally the current pose,
    so the solution stays in the same elbow/wrist configuration).
    Returns (q, success)."""
    q = np.array(q_start, float)
    for _ in range(iterations):
        error = pose_error(forward_kinematics(q, arm), T_goal)
        if np.linalg.norm(error) < tolerance:
            return q, True
        step = damped_pinv(jacobian(q, arm)) @ error
        q += np.clip(step, -0.2, 0.2)        # small steps keep the iteration stable
    # Keep joint angles within limit
    q[abs(q)>(2*np.pi-0.001)] %= 2*np.pi 
    return q, False


if __name__ == "__main__":
    for arm in PARAMS["mounting"]:
        T_home = forward_kinematics(HOME, arm)
        print(f"{arm} HOME tcp  xyz = {np.round(T_home[:3, 3], 4)}  quat = {np.round(matrix_to_quat(T_home[:3, :3]), 4)}")
        q_random = HOME + np.random.uniform(-0.4, 0.4, 6)
        T_goal = forward_kinematics(q_random, arm)
        q, ok = inverse_kinematics(T_goal, arm, HOME)
        print(f"{arm} IK round trip: success = {ok}, pose error = {np.linalg.norm(pose_error(forward_kinematics(q, arm), T_goal)):.1e}")
