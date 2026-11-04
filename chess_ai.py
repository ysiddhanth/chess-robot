"""
Stockfish move provider for the two-arm chess sim.

This module keeps track of the game itself, so castling and en passant follow
the full rules. The sim calls set_board() once to start a game, then calls
get_move() for each turn. Every move get_move() returns has already been
applied to the module's board, so the sim only has to carry the move out.

Coordinates
-----------
Every position is an (x, y) pair of ints from 0 to 7.
    x = column (file), 0 = a-file ... 7 = h-file
    y = row (rank),    0 = rank 1 (white's back row) ... 7 = rank 8
So (0, 0) is the bottom-left corner as seen from white's side (square a1),
and (7, 7) is the top-right corner (square h8).

Usage
-----
    import chess_ai
    from chess_ai import WHITE_ARM, BLACK_ARM

    chess_ai.set_board(chess_ai.starting_pieces())   # or a FEN string
    while True:
        move = chess_ai.get_move(WHITE_ARM)
        if move is None:
            break   # game over
        ...         # carry out the move with the white arm
        move = chess_ai.get_move(BLACK_ARM)
        if move is None:
            break
        ...         # carry out the move with the black arm

set_board() accepts either
  * a FEN string, which sets everything exactly: turn, castling rights and
    the en passant square, or
  * a list of Piece(type, color, (x, y)), or plain (type, color, (x, y))
    tuples. A list doesn't record history, so castling rights are inferred
    (king and rook on their starting squares), there's no en passant on the
    first move, and you say whose turn it is with `turn`.
After set_board(), every move made through get_move() is tracked, so castling
and en passant are exact from then on.
"""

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

# Strength of each arm. Stockfish 16 accepts values from 1320 to 3190.
ARM_ELO = {
    WHITE_ARM: 1800,
    BLACK_ARM: 1400,
}

# How long Stockfish may think per move, in seconds.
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
    piece: str                         # type of the piece that moves, e.g. "knight"
    from_pos: tuple                    # (x, y) start square
    to_pos: tuple                      # (x, y) end square
    captured: bool                     # True if an enemy piece is taken
    # Square of the captured piece, or None. Usually the same as to_pos.
    # For en passant it's the square of the pawn that is taken, which is
    # NOT to_pos.
    captured_pos: Optional[tuple] = None
    promotion: Optional[str] = None    # if a pawn promotes: the new piece type, else None
    # Castling also moves a rook. This holds the rook's (from_pos, to_pos)
    # when the move is a castle, and None otherwise.
    rook_move: Optional[tuple] = None


# ---------------------------------------------------------------------------
# Conversion helpers (internal)
# ---------------------------------------------------------------------------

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


def _normalize_piece(p) -> Piece:
    piece = p if isinstance(p, Piece) else Piece(*p)
    if piece.type not in _TYPE_TO_CHESS:
        raise ValueError(f"Unknown piece type {piece.type!r}; expected one of {PIECE_TYPES}")
    if piece.color not in _COLOR_TO_CHESS:
        raise ValueError(f"Unknown color {piece.color!r}; expected 'white' or 'black'")
    return piece


def _check_arm(arm: str):
    if arm not in ARM_ELO:
        raise ValueError(f"Unknown arm {arm!r}; expected {WHITE_ARM!r} or {BLACK_ARM!r}")


def _board_from_pieces(pieces, turn: str) -> chess.Board:
    board = chess.Board(fen=None)  # empty board
    for p in pieces:
        p = _normalize_piece(p)
        sq = _to_square(p.position)
        if board.piece_at(sq) is not None:
            raise ValueError(f"Two pieces on the same square {p.position}")
        board.set_piece_at(sq, chess.Piece(_TYPE_TO_CHESS[p.type], _COLOR_TO_CHESS[p.color]))

    board.turn = _COLOR_TO_CHESS[turn]

    # Infer castling rights: king and rook still on their home squares.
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


# ---------------------------------------------------------------------------
# Game state (internal)
# ---------------------------------------------------------------------------

_board: Optional[chess.Board] = None

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def set_board(board, turn: str = WHITE_ARM):
    """
    Start (or restart) a game from the given position.

    board: a FEN string, or a list of Piece / (type, color, (x, y)) tuples.
    turn:  whose move it is, WHITE_ARM or BLACK_ARM. Only used for piece lists,
           because a FEN string already says whose turn it is.

    Raises ValueError if the position is invalid.
    """
    global _board
    if isinstance(board, str):
        try:
            new_board = chess.Board(board)
        except ValueError as e:
            raise ValueError(f"Invalid FEN string: {e}") from None
    else:
        _check_arm(turn)
        new_board = _board_from_pieces(board, turn)

    status = new_board.status()
    if status != chess.STATUS_VALID:
        raise ValueError(f"Invalid board position: {status!r}")
    _board = new_board


def get_move(arm: str) -> Optional[Move]:
    """
    Ask Stockfish for this arm's next move and apply it to the tracked board.

    arm: WHITE_ARM or BLACK_ARM. It must be that arm's turn.

    Returns a Move, or None if the game is over (checkmate, stalemate, or a
    draw by repetition, the 75-move rule or insufficient material).
    Raises RuntimeError if set_board() hasn't been called, and ValueError if
    it's not this arm's turn.
    """
    _check_arm(arm)
    if _board is None:
        raise RuntimeError("Call set_board() before get_move()")
    if _board.turn != _COLOR_TO_CHESS[arm]:
        raise ValueError(f"It's {_CHESS_TO_COLOR[_board.turn]}'s turn, not {arm}'s")
    if _board.is_game_over():
        return None

    # A fresh Stockfish process per call (~0.1 s startup). This avoids leaving
    # engine processes and threads around for callers to clean up.
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": ARM_ELO[arm]})
        m = engine.play(_board, chess.engine.Limit(time=THINK_TIME)).move

    captured_pos = None
    if _board.is_en_passant(m):
        # The taken pawn is beside the start square, in the column it moves to.
        captured_pos = (chess.square_file(m.to_square), chess.square_rank(m.from_square))
    elif _board.is_capture(m):
        captured_pos = _to_pos(m.to_square)

    rook_move = None
    if _board.is_castling(m):
        rank = chess.square_rank(m.from_square)
        if _board.is_kingside_castling(m):
            rook_move = ((7, rank), (5, rank))
        else:
            rook_move = ((0, rank), (3, rank))

    move = Move(
        piece=_CHESS_TO_TYPE[_board.piece_type_at(m.from_square)],
        from_pos=_to_pos(m.from_square),
        to_pos=_to_pos(m.to_square),
        captured=captured_pos is not None,
        captured_pos=captured_pos,
        promotion=_CHESS_TO_TYPE[m.promotion] if m.promotion else None,
        rook_move=rook_move,
    )
    _board.push(m)
    return move


def get_pieces() -> list:
    """The tracked board as a list of Piece, e.g. to check the sim is in sync."""
    if _board is None:
        raise RuntimeError("Call set_board() first")
    return [
        Piece(_CHESS_TO_TYPE[p.piece_type], _CHESS_TO_COLOR[p.color], _to_pos(sq))
        for sq, p in _board.piece_map().items()
    ]


def get_fen() -> str:
    """The tracked board as a FEN string (handy for debugging)."""
    if _board is None:
        raise RuntimeError("Call set_board() first")
    return _board.fen()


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


if __name__ == "__main__":
    # Demo: play a short game between the two arms.
    set_board(starting_pieces())
    arm = WHITE_ARM
    for ply in range(20):
        move = get_move(arm)
        if move is None:
            print("Game over.")
            break
        print(f"{arm:5s}: {move}")
        arm = BLACK_ARM if arm == WHITE_ARM else WHITE_ARM
    print("Final position:", get_fen())
