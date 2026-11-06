"""A BaseRobot arm that plays chess: picks pieces up and puts them down on the Chessboard.

play() turns one game.Move into pick-and-place motions:
  * a capture first takes the captured piece off the board into the capturing arm's next free storage slot,
  * the moving piece is then carried to its new square,
  * a castle then also carries the rook,
  * and the arm goes back to its home pose before the other arm plays.
"""
from dataclasses import dataclass

import numpy as np

from base_robot import BaseRobot
from chessboard import Board, Chessboard
from path_planning import MAX_ACCEL, MAX_SPEED

GRASP_DEPTH = 0.005          # how far below the top of the piece the TCP goes when grasping [m]
PLACE_MARGIN = 0.03        # the piece is let go this far above its surface instead of being pressed onto it [m]
CLEARANCE = 0.08           # gap between the bottom of the held piece and the top of the tallest piece at the planner's ceiling [m]
PIECE_CLEARANCE = 0.069    # sideways distance the TCP keeps from the centre of a piece it passes at a height where they could touch:
                           # each piece is an enlarged hitbox, wider than the pieces and the gripper need [m]
HEIGHT_MARGIN = 0.03       # gap kept between the bottom of the carried piece and the top of a piece it passes over [m]


@dataclass
class PlanConfig:
    """Settings of the path planning (see path_planning.py)."""
    max_speed: float = MAX_SPEED                # cruise speed along the paths [m/s]
    max_accel: float = MAX_ACCEL                # [m/s^2]
    piece_clearance: float = PIECE_CLEARANCE    # sideways size of the enlarged hitbox around each piece [m]
    height_margin: float = HEIGHT_MARGIN        # extra height of that hitbox above the piece [m]


class ChessRobot(BaseRobot):
    def __init__(self, m, d, viewer, arm, chessboard: Chessboard, config=None):
        super().__init__(m, d, viewer, arm)
        self.board = chessboard
        self.config = config or PlanConfig()
        self.color = arm
        if self.color == 'white':
            self.yaw = -np.pi / 2
        else:
            self.yaw = np.pi / 2

    def ceiling(self, drop=0.0):
        """Highest TCP height the planner may use for a gripper with its lowest point `drop` below the TCP:
        enough to clear every piece, but the paths only go that high if they have to."""
        return self.board.props.top + self.board.props.tallest + drop + CLEARANCE

    def plan_move(self, start, goal, obstacles, drop, vertical_start, vertical_end):
        """Planned Trajectory from start to goal around the obstacles, for a gripper (or a carried piece) hanging
        `drop` below the TCP. vertical_start / vertical_end: rise straight up from the start / descend straight onto
        the goal (a piece to pick up or a place to put one down)."""
        c, props = self.config, self.board.props
        return self.plan(start, goal, obstacles,
                         lower=np.array([-0.62, -0.5, props.top + drop + 0.01]),
                         upper=np.array([0.62, 0.5, self.ceiling(drop)]),
                         drop=drop, radius=c.piece_clearance, margin=c.height_margin,
                         max_speed=c.max_speed, max_accel=c.max_accel,
                         vertical_start=vertical_start, vertical_end=vertical_end)

    def plan_from_here(self, goal, obstacles, goal_vertical):
        """Plan the empty gripper from where it is now to goal. It rises straight up first if it is down among the pieces."""
        now = self.tcp()
        return self.plan_move(now, goal, obstacles, 0.0, now[2] < self.ceiling() - 0.01, goal_vertical)

    def move_piece(self, start, dest, piece, obstacles):
        """Pick the piece model of type `piece` (e.g. "pawn") up from `start` and put it down on `dest`.
        The arm is left where it let go of the piece."""
        props = self.board.props
        drop = props.piece_height[piece] - GRASP_DEPTH       # the held piece hangs this far below the TCP
        src_grasp = self.board.position_centre(start) + [0, 0, drop]                     # TCP height while holding the piece, standing on its surface
        dst_grasp = self.board.position_centre(dest) + [0, 0, drop + PLACE_MARGIN]       # the piece may sit lower in the gripper than planned
        approach = self.plan_from_here(src_grasp, obstacles, goal_vertical=True)
        carry = self.plan_move(src_grasp, dst_grasp, obstacles, drop, True, True)

        self.set_gripper(False)
        self.follow(approach)                                       # a) over to the piece and down around it
        self.set_gripper(True)                                      # b) grab it
        self.follow(carry)                                          # c) carry it to the destination, without stopping on the way
        self.set_gripper(False)                                     # d) let go

    def go_home(self):
        """Take the arm back to its home pose: up, then along a planned smooth curve around the pieces."""
        self.follow(self.plan_from_here(self.home_tcp(), self.board.to_scene(), goal_vertical=False))
        super().go_home()

    def play(self, move):
        """Carry out a game.Move and keep the board's piece models up to date."""
        board = self.board
        if move.captured:                          # clear the captured piece away first (for en passant it is not on to_pos)
            slot = board.reserve_slot(self.color)
            board.stored[slot] = board.lift_model(move.captured_pos)
            self.move_piece(Board(*move.captured_pos), slot, board.stored[slot], board.to_scene(exclude=[slot]))
        self._carry(move.from_pos, move.to_pos)
        if move.rook_move:                         # castling: the king has moved, now the rook
            self._carry(*move.rook_move)
        self.go_home()

    def _carry(self, from_pos, to_pos):
        model = self.board.lift_model(from_pos)
        self.move_piece(Board(*from_pos), Board(*to_pos), model, self.board.to_scene())
        self.board.put_model(to_pos, model)
