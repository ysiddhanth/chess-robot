#!/usr/bin/env python3
"""Chess board geometry and a pick-and-place routine for the robot arms.

    python chess_moves.py        # dry run: prints the steps for e2 -> e4

A place for a piece is a Position: either Board(file, rank) (0-based, Board(4, 1) = e2) or Table(arm, slot),
one of 16 storage slots beside an arm, where captured pieces go.
move_piece() does not talk to the simulator itself: it needs an object with two methods
    move_to(xyz, yaw)     move the gripper TCP (pointing straight down) to xyz [m, world frame] and wait until it is there;
                          yaw [rad] turns the gripper about the vertical: the fingers open along (cos yaw, sin yaw)
    set_gripper(closed)   close (True) or open (False) the gripper and wait until it has finished
    go_home()             return the arm to its initial pose
so it works with a real arm or with MujocoRobot below, which uses the controller from move_to_pose.py.

    python chess_moves.py                      # white arm moves the e2 pawn to e4
    python chess_moves.py --arm black e7 e5    # black arm moves the e7 pawn to e5
    python chess_moves.py e4 table:white:0     # white arm puts the piece on e4 into its storage slot 0
"""
import argparse
import time
from dataclasses import dataclass
from typing import Union

import mujoco
import mujoco.viewer
import numpy as np

import kinematics as kin
from move_to_pose import reached, controller, vertical_controller
from random_arm_motion import ARMS, HOME, JOINTS, PIECES, load, park

BOARD_CENTER = np.array([0.0, 0.0, 0.765])    # centre of the playing surface (top face of the squares) [m]
BOARD_SCALE = 1.4                             # board and pieces are the original 5 cm-square size times this (see chess_robot.urdf)
SQUARE_SIZE = 0.05 * BOARD_SCALE              # [m]
PIECE_HEIGHT = {name: h * BOARD_SCALE for name, h in             # base to top of each piece [m], from the meshes
                {
                    "pawn": 0.0516 - 0.025,
                    "rook": 0.0588 - 0.025,
                    "knight": 0.0708 - 0.035,
                    "bishop": 0.0708 - 0.025,
                    "queen": 0.0816 - 0.025,
                    "king": 0.0936 - 0.025
                }.items()}
TABLE_Z = 0.75                                # table top surface [m]
ARM_X = {"white": -0.47, "black": 0.47}       # arm base positions [m]
SLOTS = 16                                    # storage slots per arm, in a 4 x 4 grid
SLOT_FIRST_X = 0.40        # |x| of the slot column nearest the board (the board frame ends at 0.35)
SLOT_PITCH_X = 0.08        # wider than the squares: the open fingers spread along x and must not touch the neighbours
SLOT_FIRST_Y = 0.24        # |y| of the first slot row
SLOT_PITCH_Y = 0.06
GRASP_DEPTH = 0 * 0.025 * BOARD_SCALE          # how far below the top of the piece the TCP goes when grasping [m]
PLACE_MARGIN = 0.03        # the piece is let go this far above its surface instead of being pressed onto it [m]
CLEARANCE = 0.08           # height of the TCP above the tallest piece while travelling [m]
GRIPPER_YAW = np.pi / 2    # gripper turn used for every move: the fingers open along y
GRIPPER_DOWN = [0, 1, 0, 0]     # TCP orientation quaternion [w, x, y, z]: gripper pointing down, fingers opening along world x


def gripper_pose(xyz, yaw=0.0):
    """Pose of the TCP at xyz, pointing down, with the finger axis turned by yaw about the vertical (0 = along x)."""
    T = kin.pose(xyz, GRIPPER_DOWN)
    T[:3, :3] = kin.rot_z(yaw)[:3, :3] @ T[:3, :3]
    return T

@dataclass(frozen=True)
class Board:
    """A square of the board, as 0-based indices: Board(0, 0) = a1, Board(7, 0) = h1, Board(4, 1) = e2."""
    file: int
    rank: int


@dataclass(frozen=True)
class Table:
    """One of the SLOTS storage slots beside an arm ("white" or "black"), for captured pieces."""
    arm: str
    slot: int


Position = Union[Board, Table]


def position_center(position):
    """Board or Table -> [x, y, z] of the centre of that square / slot, on the surface it stands on.
    Board: rank 1 (white) is at -x and the a-file at +y, as in ur5e_dh_params.yaml.
    Table: a 4 x 4 grid (slot = 4 * row + column) beside the arm, at +y for white and -y for black, clear of the board."""
    if isinstance(position, Board):
        if not (0 <= position.file < 8 and 0 <= position.rank < 8):
            raise ValueError(f"{position} is not on the board")
        return BOARD_CENTER + [(position.rank - 3.5) * SQUARE_SIZE, (3.5 - position.file) * SQUARE_SIZE, 0.0]
    if isinstance(position, Table):
        if position.arm not in ARM_X or not 0 <= position.slot < SLOTS:
            raise ValueError(f"{position} is not a storage slot")
        row, col = divmod(position.slot, 4)
        sign = 1 if position.arm == "white" else -1        # the black side is the white side turned 180 deg
        return np.array([-sign * (SLOT_FIRST_X + col * SLOT_PITCH_X), sign * (SLOT_FIRST_Y + row * SLOT_PITCH_Y), TABLE_Z])
    raise TypeError(f"expected Board or Table, got {position!r}")


def position_name(position):
    if isinstance(position, Board):
        return "abcdefgh"[position.file] + str(position.rank + 1)
    return f"table:{position.arm}:{position.slot}"


def move_piece(robot, start, dest, piece):
    """Pick the piece of type `piece` (e.g. "pawn") up from `start` and put it down on `dest`.
    Both are a Board or a Table position, so this also moves a captured piece off the board into a slot."""
    height = PIECE_HEIGHT[piece]
    travel_z = BOARD_CENTER[2] + max(PIECE_HEIGHT.values()) + CLEARANCE    # high enough to clear every piece
    above = lambda xy, z: np.array([xy[0], xy[1], z])
    src, dst = position_center(start), position_center(dest)
    src_grasp_z = src[2] + height - GRASP_DEPTH      # TCP height while holding the piece, standing on its surface
    dst_grasp_z = dst[2] + height - GRASP_DEPTH + PLACE_MARGIN    # the piece may sit lower in the gripper than planned

    # Fingers along the direction of travel: the piece is held at its front and back, so it cannot swing while the arm moves.
    # A turn by 180 deg is the same grip, so use the smaller turn.
    travel = dst[:2] - src[:2]
    go = lambda xy, z: robot.move_to(above(xy, z), GRIPPER_YAW)

    robot.set_gripper(False)
    go(src, travel_z)                          # a) above the start square, gripper turned along the move
    go(src, src_grasp_z)                       # b) down to just below the top of the piece
    robot.set_gripper(True)                    # c) grab it
    go(src, travel_z)                          # d) up ...
    go(dst, travel_z)                          #    ... and across to the destination
    go(dst, dst_grasp_z)                       # e) down, until the piece stands on the board
    robot.set_gripper(False)                   # f) let go ...
    go(dst, travel_z)                          #    ... and back up

def finish_move(robot):
    robot.go_home()

class DryRun:
    """Stand-in robot that only prints what it is asked to do."""

    def move_to(self, xyz, yaw=0.0):
        print(f"  move_to  {np.round(xyz, 4)}  yaw {np.degrees(yaw):.0f} deg")

    def set_gripper(self, closed):
        print(f"  gripper  {'close' if closed else 'open'}")

    def go_home(self):
        print("  go_home")


class MujocoRobot:
    """One arm of the simulated cell, driven in real time in the passive viewer."""
    GRIPPER_FULL = 0.77        # left knuckle angle [rad] with the gripper fully closed (joint limit)
    CLOSE_SPEED = 0.5         # how fast the commanded knuckle angle ramps up when closing [rad/s]
    GRIP_FORCE = 15.0          # close until each finger presses on the piece with at least this force [N]
    GRIPPER_TIME = 1.5        # time allowed for the gripper to open [s]
    MOVE_TIMEOUT = 20.0       # [s]

    def __init__(self, m, d, viewer, arm):
        self.m, self.d, self.viewer, self.arm = m, d, viewer, arm + "_"
        joint = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[joint][:12]
        self.ours = [i for i in range(12) if m.actuator(i).name.startswith(self.arm)]
        self.gripper = m.actuator(self.arm + "gripper").id

    def step(self):
        start = time.time()
        mujoco.mj_step(self.m, self.d)
        self.viewer.sync()
        time.sleep(max(0.0, self.m.opt.timestep - (time.time() - start)))

    def move_to(self, xyz, yaw=0.0):
        self.move_to_pose(gripper_pose(xyz, yaw))

    def go_home(self):
        self.move_to_pose(kin.forward_kinematics(HOME, self.arm))

    def move_to_pose(self, T_goal):
        end = self.d.time + self.MOVE_TIMEOUT
        while self.viewer.is_running():
            q = self.d.qpos[self.qadr[self.ours]]
            if reached(q, T_goal, self.arm):
                break
            if self.d.time > end:
                raise RuntimeError(f"could not reach {np.round(T_goal[:3, 3], 3)} (out of reach or blocked)")
            self.d.ctrl[:12] = 0
            self.d.ctrl[self.ours] = vertical_controller(q, T_goal, self.arm)
            self.step()
        self.d.ctrl[:12] = 0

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
        print(forces)
        return forces

    def set_gripper(self, closed):
        """Open fully, or close until both fingers press on the piece with GRIP_FORCE.
        Closing ramps the commanded knuckle angle up slowly and measures the contact forces, so the grip is
        as tight as GRIP_FORCE and no tighter, whatever the piece. Raises if the gripper closes fully on nothing."""
        if not closed:
            self.d.ctrl[self.gripper] = 0.5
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
        end = self.d.time + 0.3                                    # let the grip settle
        while self.viewer.is_running() and self.d.time < end:
            self.step()


def main():
    start = Board(4, 1)
    dest = Board(4, 4)
    arm = 'white'
    piece = 'pawn'

    m = load(grippers=True)
    d = mujoco.MjData(m)
    joint = m.actuator_trnid[:, 0][:12]
    park(m, d, m.jnt_qposadr[joint], m.jnt_dofadr[joint], np.tile(HOME, len(ARMS)))
    with mujoco.viewer.launch_passive(m, d) as viewer:
        robot = MujocoRobot(m, d, viewer, arm)
        print(f"{arm} arm: {position_name(start)} -> {position_name(dest)} ({piece})")
        move_piece(robot, start, dest, piece)
        finish_move(robot)
        print("done")
        while viewer.is_running():
            robot.step()

def main2():
    m = load(grippers=True)
    d = mujoco.MjData(m)
    joint = m.actuator_trnid[:, 0][:12]
    park(m, d, m.jnt_qposadr[joint], m.jnt_dofadr[joint], np.tile(HOME, len(ARMS)))
    with mujoco.viewer.launch_passive(m, d) as viewer:
        white = MujocoRobot(m, d, viewer, 'white')
        black = MujocoRobot(m, d, viewer, 'black')

        """

        move_piece(white, Board(0, 0), Board(0, 0), 'rook')
        move_piece(white, Board(1, 0), Board(1, 0), 'knight')
        move_piece(white, Board(2, 0), Board(2, 0), 'bishop')
        move_piece(white, Board(3, 0), Board(3, 0), 'king')
        move_piece(white, Board(4, 0), Board(4, 0), 'queen')
        finish_move(white)
        """

        move_piece(white, Board(4, 1), Board(4, 3), 'pawn')
        finish_move(white)
        move_piece(black, Board(1, 7), Board(2, 5), 'knight')
        finish_move(black)
        move_piece(white, Board(4, 3), Board(4, 4), 'pawn')
        finish_move(white)
        move_piece(black, Board(4, 4), Table('black', 0), 'pawn')
        move_piece(black, Board(2, 5), Board(4, 4), 'knight')
        finish_move(black)
        while viewer.is_running():
            white.step()
            black.step()


if __name__ == "__main__":
    main2()
