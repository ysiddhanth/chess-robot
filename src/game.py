import os
import shutil
from dataclasses import dataclass
from typing import Optional

import chess
import chess.engine

# ---------------------------------------------------------------------------
# Make sure Stockfish is installed before anything else
# ---------------------------------------------------------------------------

# Debian/Ubuntu put the apt package in /usr/games, which isn't always on PATH.
STOCKFISH_PATH = shutil.which("stockfish") or (
    "/usr/games/stockfish" if os.access("/usr/games/stockfish", os.X_OK) else None
)
if STOCKFISH_PATH is None:
    raise FileNotFoundError(
        "Stockfish is not installed (not on PATH or at /usr/games/stockfish). "
        "Install it with: sudo apt install stockfish"
    )

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


WHITE_ARM = "white"
BLACK_ARM = "black"

# Default strength of each arm. Stockfish 16 accepts values from 1320 to 3190.
ARM_ELO = {
    WHITE_ARM: 1800,
    BLACK_ARM: 1400,
}

# Default time Stockfish may think per move, in seconds.
THINK_TIME = 0.1


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------

PIECE_TYPES = ("pawn", "knight", "bishop", "rook", "queen", "king")


@dataclass(frozen=True)
class Piece:
    type: str              # one of PIECE_TYPES
    color: str             # "white" or "black"
    position: tuple        # (x, y), each 0..7

@dataclass(frozen=True)
class Move:
    piece: str                         # type of the piece that moves
    from_pos: tuple                    # (x, y) start square
    to_pos: tuple                      # (x, y) end square
    captured: bool                     # True if an enemy piece is taken
    captured_pos: Optional[tuple] = None
    # If a pawn promotes: the new piece type, else None
    promotion: Optional[str] = None
    # This holds the rook's (from_pos, to_pos) when the move is a castle.
    rook_move: Optional[tuple] = None

_TYPE_TO_CHESS = {
    "pawn": chess.PAWN,
    "knight": chess.KNIGHT,
    "bishop": chess.BISHOP,
    "rook": chess.ROOK,
    "queen": chess.QUEEN,
    "king": chess.KING,
}
_CHESS_TO_TYPE = {v: k for k, v in _TYPE_TO_CHESS.items()}
_COLOR_TO_CHESS = {"white": chess.WHITE, "black": chess.BLACK}
_CHESS_TO_COLOR = {v: k for k, v in _COLOR_TO_CHESS.items()}

def _to_square(pos) -> int:
    x, y = int(pos[0]), int(pos[1])
    if not (0 <= x <= 7 and 0 <= y <= 7):
        raise ValueError(f"Position {pos} is off the board; x and y must be 0..7")
    return chess.square(x, y)


def _to_pos(square: int) -> tuple:
    return (chess.square_file(square), chess.square_rank(square))


class Game:
    def __init__(self, board: chess.Board, elo_white: int, elo_black: int, think_time: float):
        self.think_time = think_time
        self.board = board

        white_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        white_engine.configure({
            "UCI_LimitStrength": True,
            "UCI_Elo": elo_white
        })

        black_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        black_engine.configure({
            "UCI_LimitStrength": True,
            "UCI_Elo": elo_black
        })

        self.engines = {
            chess.WHITE: white_engine,
            chess.BLACK: black_engine
        }

    def get_piece_at(self, pos: tuple) -> Optional[Piece]:
        p = self.board.piece_at(_to_square(pos))
        if p is None:
            return None
        return Piece(_CHESS_TO_TYPE[p.piece_type], _CHESS_TO_COLOR[p.color], pos)

    def get_pieces(self) -> list:
        """The tracked board as a list of Piece, e.g. to check the sim is in sync."""
        return [
            Piece(_CHESS_TO_TYPE[p.piece_type], _CHESS_TO_COLOR[p.color], _to_pos(sq))
            for sq, p in self.board.piece_map().items()
        ]

    def get_fen(self) -> str:
        return self.board.fen()

    def get_move(self) -> Optional[Move]:
        """
        Ask Stockfish for this arm's next move

        Returns a Move, or None if the game is over (checkmate, stalemate, or a
        draw by repetition, the 75-move rule or insufficient material).
        """
        if self.board.is_game_over():
            return None

        engine = self.engines[self.board.turn]
        m = engine.play(self.board, chess.engine.Limit(time=self.think_time)).move

        captured_pos = None
        if self.board.is_en_passant(m):
            # The taken pawn is beside the start square, in the column it moves to.
            captured_pos = (chess.square_file(m.to_square), chess.square_rank(m.from_square))
        elif self.board.is_capture(m):
            captured_pos = _to_pos(m.to_square)

        rook_move = None
        if self.board.is_castling(m):
            rank = chess.square_rank(m.from_square)
            if self.board.is_kingside_castling(m):
                rook_move = ((7, rank), (5, rank))
            else:
                rook_move = ((0, rank), (3, rank))

        move = Move(
            piece=_CHESS_TO_TYPE[self.board.piece_type_at(m.from_square)],
            from_pos=_to_pos(m.from_square),
            to_pos=_to_pos(m.to_square),
            captured=captured_pos is not None,
            captured_pos=captured_pos,
            promotion=_CHESS_TO_TYPE[m.promotion] if m.promotion else None,
            rook_move=rook_move,
        )
        self.board.push(m)
        return move

    @property
    def turn(self) -> str:
        return _CHESS_TO_COLOR[self.board.turn]

    def end(self):
        for engine in self.engines.values():
            engine.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.end()

def starting_pieces() -> list:
    """The standard starting position, in the sim's piece-list format."""
    back = ["rook", "knight", "bishop", "queen", "king", "bishop", "knight", "rook"]
    pieces = []
    for x in range(8):
        pieces.append(Piece(back[x], "white", (x, 0)))
        pieces.append(Piece("pawn", "white", (x, 1)))
        pieces.append(Piece("pawn", "black", (x, 6)))
        pieces.append(Piece(back[x], "black", (x, 7)))
    return pieces

def board_from_pieces(pieces: list[Piece], turn: str) -> chess.Board:
    board = chess.Board(fen=None)  # empty board
    for p in pieces:
        sq = _to_square(p.position)
        if board.piece_at(sq) is not None:
            raise ValueError(f"Two pieces on the same square {p.position}")
        board.set_piece_at(sq, chess.Piece(_TYPE_TO_CHESS[p.type], _COLOR_TO_CHESS[p.color]))

    board.turn = _COLOR_TO_CHESS[turn]

    # Infer castling rights: king and rook still on their home squares.
    # TODO: Better check for castling rights
    rights = ""
    for color, king_sq, rook_k, rook_q, k_char, q_char in (
        (chess.WHITE, chess.E1, chess.H1, chess.A1, "K", "Q"),
        (chess.BLACK, chess.E8, chess.H8, chess.A8, "k", "q"),
    ):
        king = chess.Piece(chess.KING, color)
        rook = chess.Piece(chess.ROOK, color)
        if board.piece_at(king_sq) == king:
            if board.piece_at(rook_k) == rook:
                rights += k_char
            if board.piece_at(rook_q) == rook:
                rights += q_char
    board.set_castling_fen(rights or "-")
    return board

if __name__ == "__main__":
    # Demo: play a short game between the two arms, without any robots.
    with Game(board_from_pieces(starting_pieces(), WHITE_ARM), ARM_ELO[WHITE_ARM], ARM_ELO[BLACK_ARM], THINK_TIME) as game:
        for ply in range(20):
            arm = game.turn
            move = game.get_move()
            if move is None:
                print("Game over.")
                break
            print(f"{arm:5s}: {move}")
        print("Final position:", game.get_fen())
