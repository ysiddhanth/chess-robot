#!/usr/bin/env python3
"""Open the dual-UR5e chess sim, park both arms in a safe pose, then move them with small random joint velocities.

    pip install mujoco numpy
    python random_arm_motion.py

The URDF has no actuators, camera or lights, so they are added here: one velocity actuator per arm joint
(ctrl = joint speed in rad/s) and the "top_view" camera. Arm and gripper links get gravcomp, so a zero
command holds the pose.
"""
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

URDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chess_robot.urdf")
ARMS = ("white_", "black_")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
HOME = np.array([0.0, -2.35, 1.90, -1.1208, -1.5708, 0.0])   # safe pose: gripper pointing down, behind the board edge
VMAX = 0.05      # max random joint speed [rad/s]
MAX_DEV = 0.15   # how far a joint may drift from HOME [rad]
PERIOD = 0.7     # seconds between new random speeds
GRIP_FRICTION = [1.0, 0.02, 0.001]    # sliding, torsional, rolling friction of the finger and piece surfaces (default: 1, 0.005, 0.0001)
GRIP_SOLREF = [0.005, 1]              # contact stiffness [time constant, damping ratio] of the finger and piece surfaces: stiffer than the default [0.02, 1], so a light piece cannot sway in the grip
PIECES = ("pawn", "rook", "knight", "bishop", "queen", "king")
# link pairs whose meshes overlap by design (so contacts between them are ignored)
OVERLAPS = [("base_link_inertia", "shoulder_link"), ("wrist_3_link", "robotiq_85_base_link"),
            ("robotiq_85_left_finger_tip_link", "robotiq_85_left_inner_knuckle_link"),
            ("robotiq_85_right_finger_tip_link", "robotiq_85_right_inner_knuckle_link")]


def load(grippers=False):
    spec = mujoco.MjSpec.from_file(URDF)
    spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    for g in spec.geoms:                          # show the visual geoms, hide the collision ones
        if g.contype or g.conaffinity:
            g.group = 3
            name = g.parent.name
            if ("robotiq_85_" in name and "finger" in name) or name.split("_")[1:2] in [[p] for p in PIECES]:
                g.condim, g.friction[:], g.solref[:] = 4, GRIP_FRICTION, GRIP_SOLREF    # a contact uses the larger friction of its two geoms
    for arm in ARMS:
        for b in spec.bodies:
            if b.name.startswith(arm) and "link" in b.name:    # arm + gripper links, not the chess pieces
                b.gravcomp = 1.0
        for a, b in OVERLAPS:
            e = spec.add_exclude()
            e.bodyname1, e.bodyname2 = arm + a, arm + b
        for k, joint in enumerate(JOINTS):        # velocity actuator: force = kv * (ctrl - joint speed)
            kv, force = (400, 150) if k < 3 else (100, 28)        # UR5e torque limits [N m]
            act = spec.add_actuator()
            act.name, act.target = arm + joint, f"{arm}{joint}_joint"
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0], act.biasprm[2] = kv, -kv
            act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            act.forcerange = [-force, force]
    if grippers:                                  # after the arm actuators, so their indices stay 0..11
        for arm in ARMS:                          # position actuator on the left knuckle (the mimic joints follow): ctrl 0 = open, 0.8 = closed
            act = spec.add_actuator()
            act.name, act.target = arm + "gripper", f"{arm}robotiq_85_left_knuckle_joint"
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0], act.biasprm[1] = 20, -20
            act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            act.forcerange = [-20, 20]
        
    for j in spec.joints:                         # gripper fingers: a little damping and a spring that keeps them open
        if "robotiq_85_" in j.name:
            j.armature, j.damping[0], j.stiffness[0] = 0.005, 0.1, 1.0
    spec.body("top_camera_link").add_camera(name="top_view", quat=[0, 1, 0, 0], fovy=45, resolution=[640, 640])
    spec.visual.headlight.ambient[:], spec.visual.headlight.diffuse[:] = 0.45, 0.15    # brighter scene
    light = spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    light.type, light.castshadow = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, 0
    light.diffuse[:], light.specular[:] = 0.4, 0.0
    sky = spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, width=512, height=3072)
    sky.builtin, sky.rgb1[:], sky.rgb2[:] = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, [0.42, 0.6, 0.85], [0.78, 0.86, 0.95]
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.8, 0.82, 0.85, 1])
    return spec.compile()


def park(m, d, qadr, dadr, home):
    """Put the arms at HOME, hold them for 2 s, and stop if they are not still and clear of everything."""
    d.qpos[qadr] = home
    for _ in range(int(2.0 / m.opt.timestep)):
        d.ctrl[:len(home)] = np.clip(5 * (home - d.qpos[qadr]), -0.5, 0.5)
        mujoco.mj_step(m, d)
    is_arm = lambda g: m.body(m.geom_bodyid[g]).name.startswith(ARMS) and "link" in m.body(m.geom_bodyid[g]).name
    touching = any(is_arm(c.geom1) or is_arm(c.geom2) for c in d.contact[:d.ncon])
    if touching or np.abs(d.qvel[dadr]).max() > 0.01 or np.abs(d.qpos[qadr] - home).max() > 0.01:
        raise RuntimeError("arms are not in a safe, settled pose")


def main():
    m = load()
    d = mujoco.MjData(m)
    joint = m.actuator_trnid[:, 0]                # the 12 arm joints, in actuator order
    qadr, dadr = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
    home = np.tile(HOME, len(ARMS))
    park(m, d, qadr, dadr, home)

    rng = np.random.default_rng()
    target, vel, next_pick = np.zeros(len(home)), np.zeros(len(home)), 0.0
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            start = time.time()
            if d.time >= next_pick:                                   # new random joint speeds
                target, next_pick = rng.uniform(-VMAX, VMAX, len(home)), d.time + PERIOD
            vel += 0.01 * (target - vel)                              # smooth them
            dev = d.qpos[qadr] - home
            vel[((dev > MAX_DEV) & (vel > 0)) | ((dev < -MAX_DEV) & (vel < 0))] = 0   # stay near HOME
            d.ctrl[:] = vel
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(max(0.0, m.opt.timestep - (time.time() - start)))


if __name__ == "__main__":
    main()
