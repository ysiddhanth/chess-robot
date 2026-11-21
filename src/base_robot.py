"""A simulated UR5e arm with a gripper in the MuJoCo scene: loading, kinematics, motion control, gripper and planning.

Nothing here knows about chess. The arm is driven in real time in the passive viewer with the controller from
controller.py; chess_robot.py adds the pick-and-place operations on top.
"""
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

import kinematics as kin
from controller import FEEDFORWARD, new_controller, reached
from kinematics import ARMS, HOME, JOINTS
from path_planning import MAX_ACCEL, MAX_SPEED, Space, plan_path

URDF = "chess_robot.urdf"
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


GRIPPER_START = 0.6     # left knuckle angle [rad] the fingers are parked at (0.8 = closed, 0.5 ~ 35 mm between the pads)

def park(m, d, qadr, dadr, home):
    """Put the arms at HOME, hold them for 2 s, and stop if they are not still and clear of everything."""
    d.qpos[qadr] = home
    d.ctrl[12:] = GRIPPER_START                       # gripper actuators follow the 12 arm ones
    for _ in range(int(2.0 / m.opt.timestep)):
        d.ctrl[:len(home)] = np.clip(5 * (home - d.qpos[qadr]), -0.5, 0.5)
        mujoco.mj_step(m, d)
    is_arm = lambda g: m.body(m.geom_bodyid[g]).name.startswith(ARMS) and "link" in m.body(m.geom_bodyid[g]).name
    touching = any(is_arm(c.geom1) or is_arm(c.geom2) for c in d.contact[:d.ncon])
    if touching or np.abs(d.qvel[dadr]).max() > 0.01 or np.abs(d.qpos[qadr] - home).max() > 0.01:
        raise RuntimeError("arms are not in a safe, settled pose")

MIN_REACH, MAX_REACH = 0.20, 0.86    # horizontal distance from an arm's base that its downward pointing TCP can work at [m]
GRIPPER_DOWN = [0, 1, 0, 0]          # TCP orientation quaternion [w, x, y, z]: gripper pointing down, fingers opening along world x


def gripper_pose(xyz, yaw=0.0):
    """Pose of the TCP at xyz, pointing down, with the finger axis turned by yaw about the vertical (0 = along x)."""
    T = kin.pose(xyz, GRIPPER_DOWN)
    T[:3, :3] = kin.rot_z(yaw)[:3, :3] @ T[:3, :3]
    return T


def load_scene():
    """Load the model with grippers, put both arms at HOME and settle them. Returns (model, data)."""
    m = load(grippers=True)
    d = mujoco.MjData(m)
    joint = m.actuator_trnid[:, 0][:12]
    park(m, d, m.jnt_qposadr[joint], m.jnt_dofadr[joint], np.tile(HOME, len(ARMS)))
    return m, d


class BaseRobot:
    GRIPPER_OPEN = 0.6         # commanded left knuckle angle [rad] when "open": 0 = wide open (pads 85 mm apart), 0.8 = closed; 0.3 leaves the pads about 56 mm apart, 0.4 about 45 mm, 0.5 about 35 mm. The widest piece at the height the fingers pass it is the knight (44 mm across), so 0.4 leaves it under a millimetre on each side
    GRIPPER_FULL = 0.8        # left knuckle angle [rad] with the gripper fully closed (joint limit)
    SYNC_EVERY = 5            # update the viewer every this many simulation steps (1 = every step, slower)
    CLOSE_SPEED = 0.5          # how fast the commanded knuckle angle ramps up when closing [rad/s]
    GRIP_FORCE = 15.0          # close until each finger presses on the piece with at least this force [N]
    GRIPPER_TIME = 1.5         # time allowed for the gripper to open [s]
    MOVE_TIMEOUT = 20.0        # [s]

    def __init__(self, m, d, viewer, arm):
        """arm: "white" or "black"."""
        self.m, self.d, self.viewer, self.arm = m, d, viewer, arm + "_"
        joint = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[joint][:12]
        self.ours = [i for i in range(12) if m.actuator(i).name.startswith(self.arm)]
        self.gripper = m.actuator(self.arm + "gripper").id
        self._steps = 0
        self._hold = None          # TCP pose to hold during gripper actions
        self.on_sync = None        # optional function called after every viewer update (e.g. to redraw the camera window)
        self.control = new_controller(m, d, self.arm)    # see controller.CONTROLLER
        self.yaw = 0.0         # gripper turn about the vertical used by the motions below

    def step(self):
        if self._hold is not None:          # keep the arm where it is (e.g. while the gripper opens)
            self.d.ctrl[self.ours] = self.control(self.joints(), self._hold, self.arm)
        mujoco.mj_step(self.m, self.d)
        self._steps += 1
        if self._steps % self.SYNC_EVERY == 0:      # redrawing is the slow part: do it only every few steps
            self.viewer.sync()
            if self.on_sync:
                self.on_sync()

    def joints(self):
        return self.d.qpos[self.qadr[self.ours]]

    def tcp(self):
        return kin.forward_kinematics(self.joints(), self.arm)[:3, 3]

    def home_tcp(self):
        return kin.forward_kinematics(HOME, self.arm)[:3, 3]

    def base_xy(self):
        return np.array(kin.PARAMS["mounting"][self.arm]["xyz"][:2])

    def can_reach(self, xyz):
        return MIN_REACH <= np.hypot(*(np.asarray(xyz)[:2] - self.base_xy())) <= MAX_REACH


    def move_to(self, xyz):
        self.move_to_pose(gripper_pose(xyz, self.yaw))

    def move_to_pose(self, T_goal):
        end = self.d.time + self.MOVE_TIMEOUT
        self.control.reset()
        while self.viewer.is_running():
            q = self.joints()
            if reached(q, T_goal, self.arm):
                break
            if self.d.time > end:
                raise RuntimeError(f"could not reach {np.round(T_goal[:3, 3], 3)} (out of reach or blocked)")
            self.d.ctrl[:12] = 0                  # the other arm holds still
            self.d.ctrl[self.ours] = self.control(q, T_goal, self.arm)
            self.step()
        self.d.ctrl[:12] = 0

    def follow(self, trajectory):
        """Move the TCP along a path_planning.Trajectory, without stopping on the way: the TCP target runs along the
        curve in time and the controller tracks it (with the target's velocity as feedforward)."""
        start, end = self.d.time, self.d.time + trajectory.duration + self.MOVE_TIMEOUT
        self.control.reset()
        while self.viewer.is_running() and self.d.time - start < trajectory.duration:
            if self.d.time > end:
                raise RuntimeError("could not follow the path")
            xyz, velocity = trajectory.at(self.d.time - start)
            self.d.ctrl[:12] = 0
            self.d.ctrl[self.ours] = self.control(self.joints(), gripper_pose(xyz, self.yaw), self.arm,
                                                       velocity if FEEDFORWARD else None)
            self.step()
        self.move_to(trajectory.at(trajectory.duration)[0])       # settle on the end point

    def go_home(self):
        self.move_to_pose(kin.forward_kinematics(HOME, self.arm))

    def plan(self, start, goal, obstacles, lower, upper, drop, radius, margin, max_speed=MAX_SPEED, max_accel=MAX_ACCEL,
             vertical_start=True, vertical_end=True):
        space = Space(obstacles, lower=lower, upper=upper, drop=drop, radius=radius, margin=margin, reachable=self.can_reach)
        return plan_path(start, goal, space, max_speed=max_speed, max_accel=max_accel,
                         vertical_start=vertical_start, vertical_end=vertical_end)

    def knuckle(self):
        return float(self.d.qpos[self.m.jnt_qposadr[self.m.actuator_trnid[self.gripper, 0]]])

    def finger_forces(self):
        """Normal force [N] that the left and right finger of this arm press on a chess piece with."""
        forces, f6 = {"left": 0.0, "right": 0.0}, np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            names = [self.m.body(self.m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
            finger = [n for n in names if n.startswith(self.arm + "robotiq_85_") and "finger" in n]
            piece = [n for n in names if n.split("_")[1:2] and n.split("_")[1] in PIECES]
            if finger and piece:
                mujoco.mj_contactForce(self.m, self.d, i, f6)
                forces["left" if "left" in finger[0] else "right"] += f6[0]
        return forces

    def set_gripper(self, closed):
        """Open the gripper, or close until fingers press on the piece with GRIP_FORCE. The arm holds its pose meanwhile."""
        self._hold = kin.forward_kinematics(self.joints(), self.arm)
        self.control.reset()
        try:
            self._set_gripper(closed)
        finally:
            self._hold = None
            self.d.ctrl[self.ours] = 0

    def _set_gripper(self, closed):
        if not closed:
            self.d.ctrl[self.gripper] = self.GRIPPER_OPEN
            end = self.d.time + self.GRIPPER_TIME
            while self.viewer.is_running() and self.d.time < end:
                self.step()
            return
        command = self.knuckle()
        while self.viewer.is_running() and min(self.finger_forces().values()) < self.GRIP_FORCE:
            command += self.CLOSE_SPEED * self.m.opt.timestep
            if self.knuckle() > self.GRIPPER_FULL - 0.02:          # the fingers met without a piece in between
                raise RuntimeError("gripper closed on nothing")
            self.d.ctrl[self.gripper] = command
            self.step()
        end = self.d.time + 0.1                                   # let the grip settle
        while self.viewer.is_running() and self.d.time < end:
            self.step()