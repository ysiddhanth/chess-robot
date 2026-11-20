"""Everything about the physical chessboard: where squares and storage slots are, and which piece models stand where.

A place for a piece is a Position: either Board(file, rank) (0-based, Board(4, 1) = e2, the same (x, y) as game.py)
or Table(arm, slot), one of 16 storage slots beside an arm, where captured pieces go.

The Chessboard tracks the piece *models* in the scene. Promotion: the scene has no spare pieces, so a promoted pawn
stays on the board as a pawn model. game.py knows it is a queen and plays it as one; only the model shows a pawn.
"""
from dataclasses import dataclass, field
from typing import Union

import numpy as np

from game import BLACK_ARM, WHITE_ARM, Game
from path_planning import Obstacle

ARMS = (WHITE_ARM, BLACK_ARM)

BOARD_SCALE = 1.6        # board and pieces are the original 5 cm-square size times this (see chess_robot.urdf)
PIECE_HEIGHT = {name: h * BOARD_SCALE for name, h in         # base to top of each piece [m], from the meshes
                {
                    "pawn": 0.0516,
                    "rook": 0.0588,
                    "knight": 0.0708,
                    "bishop": 0.0708,
                    "queen": 0.0816,
                    "king": 0.0936,
                }.items()}


@dataclass(frozen=True)
class BoardProps:
    """Geometry of the board and the storage slots (world frame, metres)."""
    center: tuple = (0.0, 0.0, 0.765)       # centre of the playing surface (top face of the squares)
    table_height: float = 0.75              # table top surface
    square_size: float = 0.05 * BOARD_SCALE
    piece_height: dict = field(default_factory=lambda: dict(PIECE_HEIGHT))
    slots: int = 16                         # storage slots per arm, in a 4 x 4 grid (an arm captures at most 15 pieces)
    slots_start: tuple = (0.45, 0.24)       # |x|, |y| of the first slot (x: column nearest the board, the board frame ends at 0.36)
    slots_pitch: tuple = (0.07, 0.07)       # x pitch is wider than the squares: open fingers spread along x

    @property
    def top(self):
        """Height of the playing surface."""
        return self.center[2]

    @property
    def tallest(self):
        return max(self.piece_height.values())


@dataclass(frozen=True)
class Board:
    """A square on the board"""
    file: int
    rank: int


@dataclass(frozen=True)
class Table:
    """One of the storage slots beside an arm"""
    arm: str
    slot: int


Position = Union[Board, Table]


class Chessboard:
    def __init__(self, game: Game, props=None):
        self.game = game
        self.props = props or BoardProps()
        self.reset()

    @property
    def turn(self):
        return self.game.turn

    def next_move(self):
        """The next game.Move (already applied to the game), or None if the game is over."""
        return self.game.get_move()

    def propose_move(self):
        """The next game.Move, NOT yet applied to the game (call commit once the robot has carried it out)."""
        return self.game.propose_move()

    def commit(self, move):
        self.game.commit(move)

    def end(self):
        self.game.end()

    def position_centre(self, position):
        """Board or Table -> [x, y, z] of the centre of that square / slot, on the surface it stands on.
        Board: rank 1 (white) is at -x and the a-file at +y, as in ur5e_dh_params.yaml.
        Table: a 4 x 4 grid (slot = 4 * row + column) beside the arm, at +y for white and -y for black, clear of the board."""
        p = self.props
        if isinstance(position, Board):
            if not (0 <= position.file < 8 and 0 <= position.rank < 8):
                raise ValueError(f"{position} is not on the board")
            return np.array(p.center) + [(position.rank - 3.5) * p.square_size, (3.5 - position.file) * p.square_size, 0.0]
        if isinstance(position, Table):
            if position.arm not in ARMS or not 0 <= position.slot < p.slots:
                raise ValueError(f"{position} is not a storage slot")
            row, col = divmod(position.slot, 4)
            sign = 1 if position.arm == WHITE_ARM else -1        # the black side is the white side turned 180 deg
            return np.array([-sign * (p.slots_start[0] + col * p.slots_pitch[0]),
                             sign * (p.slots_start[1] + row * p.slots_pitch[1]), p.top])
        raise TypeError(f"expected Board or Table, got {position!r}")

    def surface_height(self, position):
        return self.props.top if isinstance(position, Board) else self.props.table_height

    def square_at(self, x, y):
        """The inverse of position_centre for the board: the Board square nearest to world (x, y), or None if that is
        off the 8 x 8 squares."""
        p = self.props
        file = int(np.rint(3.5 - (y - p.center[1]) / p.square_size))
        rank = int(np.rint((x - p.center[0]) / p.square_size + 3.5))
        return Board(file, rank) if 0 <= file < 8 and 0 <= rank < 8 else None

    @staticmethod
    def position_name(position):
        if isinstance(position, Board):
            return "abcdefgh"[position.file] + str(position.rank + 1)
        return f"table:{position.arm}:{position.slot}"

    def reset(self):
        """Set up the models to match the game's current position."""
        self.models = {tuple(p.position): p.type for p in self.game.get_pieces()}
        self.observed = {}          # (file, rank) -> (x, y) where the camera last saw the piece standing on that square
        self.stored = {}
        self.next_slot = {arm: 0 for arm in ARMS}

    def update_from_scan(self, observed):
        """Replace what is known about the pieces on the board by what the camera saw (vision.ObservedPiece list):
        which model (type) stands on which square, and exactly where. The camera is the source of truth for this;
        models put down by the robot are only predictions until the next scan. Captured pieces in the storage slots
        are outside the camera's view and are left alone."""
        self.models = {tuple(o.square): o.kind for o in observed}
        self.observed = {tuple(o.square): tuple(o.xy) for o in observed}

    def observed_xy(self, position):
        """Where the piece on this Board square really stands (x, y): as seen by the camera if it has been scanned
        since the piece was put there, else the centre of the square."""
        position = Board(*position) if not isinstance(position, Board) else position
        return np.array(self.observed.get((position.file, position.rank), self.position_centre(position)[:2]))

    def lift_model(self, position):
        """Take the model off a Board position (it is about to be carried)"""
        position = tuple(position)
        if position not in self.models:
            raise RuntimeError(f"no piece to pick up on {self.position_name(Board(*position))}: the camera does not see one there")
        self.observed.pop(position, None)
        return self.models.pop(position)

    def put_model(self, position, kind):
        self.models[tuple(position)] = kind
        self.observed.pop(tuple(position), None)        # the old reading belongs to whatever stood here before

    def reserve_slot(self, arm):
        """The arm's next free storage slot."""
        slot = Table(arm, self.next_slot[arm])
        self.next_slot[arm] += 1
        return slot

    def to_scene(self, exclude=()):
        """The pieces as obstacles for the path planner: those standing on the board and the captured ones in the
        storage slots. The piece being moved must already be lifted off; `exclude` lists slots to leave out."""
        p = self.props
        out = [Obstacle(*self.observed_xy(Board(*pos)), p.top + p.piece_height[kind])
               for pos, kind in self.models.items()]
        out += [Obstacle(*self.position_centre(slot)[:2], p.top + p.piece_height[kind])
                for slot, kind in self.stored.items() if slot not in exclude]
        print(len(out), "obstacles")
        return out
