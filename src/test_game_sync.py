#!/usr/bin/env python3
"""Tests of the propose / commit / diff / resync logic in game.py. No simulator needed, only Stockfish.

    python test_game_sync.py        # or: pytest test_game_sync.py

The key idea: a second, independent record of where the pieces physically stand (`Physical`) is updated only from the
game.Move descriptions, the way the robot would move the models. The game's own board, which applies the rules, must
agree with it after every move. That checks the Move descriptions (captures, en passant, castling, promotion) too.
"""
from types import SimpleNamespace

import chess

from game import Game, board_from_pieces, pieces_from_scan, starting_pieces


class Physical:
    """Where the piece models stand: {(file, rank): (kind, color)}. A promoted pawn stays a pawn model."""

    def __init__(self, pieces):
        self.models = {tuple(p.position): (p.type, p.color) for p in pieces}

    def apply(self, move):
        if move.captured:
            del self.models[move.captured_pos]          # for en passant this is not move.to_pos
        self.models[move.to_pos] = self.models.pop(move.from_pos)
        if move.rook_move:
            src, dst = move.rook_move
            self.models[dst] = self.models.pop(src)

    def scan(self):
        """What a perfect camera reports."""
        return [SimpleNamespace(kind=k, color=c, square=sq) for sq, (k, c) in self.models.items()]


def new_game(fen=None, elo=1500):
    board = chess.Board(fen) if fen else board_from_pieces(starting_pieces(), "white")
    return Game(board, elo, elo, 0.01)


def play_line(game, physical, ucis):
    for uci in ucis:
        move = game.propose(chess.Move.from_uci(uci))
        game.commit(move)
        physical.apply(move)
        assert game.diff_with(physical.scan()) == [], (uci, game.diff_with(physical.scan()))


def test_propose_does_not_play_and_commit_does():
    with new_game() as game:
        before = game.get_fen()
        move = game.propose(chess.Move.from_uci("e2e4"))
        assert game.get_fen() == before and game.turn == "white"
        game.commit(move)
        assert game.turn == "black" and game.get_fen() != before
        other = game.propose(chess.Move.from_uci("e7e5"))
        try:
            game.commit(move)                           # not the pending move
            raise AssertionError("commit() accepted a move that was not proposed")
        except ValueError:
            pass
        game.commit(other)


def test_illegal_proposal_is_refused():
    with new_game() as game:
        try:
            game.propose(chess.Move.from_uci("e2e5"))
            raise AssertionError("illegal move accepted")
        except ValueError:
            pass


def test_castling_capture_and_en_passant_stay_in_sync():
    with new_game() as game:
        physical = Physical(starting_pieces())
        # castling (white king side) and a capture
        play_line(game, physical, ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1", "f6e4"])
        assert physical.models[(5, 0)] == ("rook", "white") and physical.models[(6, 0)] == ("king", "white")
    with new_game() as game:
        physical = Physical(starting_pieces())
        # en passant: the captured pawn is not on the square the capturing pawn lands on
        play_line(game, physical, ["e2e4", "a7a6", "e4e5", "d7d5", "e5d6"])
        assert (3, 4) not in physical.models and physical.models[(3, 5)] == ("pawn", "white")


def test_promotion_is_not_a_mismatch_but_a_wrong_type_is():
    with new_game("8/P6k/8/8/8/8/7K/8 w - - 0 1") as game:
        physical = Physical(pieces_from_scan(
            [SimpleNamespace(kind=k, color=c, square=sq) for sq, (k, c) in
             {(0, 6): ("pawn", "white"), (7, 6): ("king", "black"), (7, 1): ("king", "white")}.items()]))
        play_line(game, physical, ["a7a8q"])            # the rules have a queen on a8, the model is still a pawn
        assert game.board.piece_type_at(chess.A8) == chess.QUEEN
        assert physical.models[(0, 7)] == ("pawn", "white")
        play_line(game, physical, ["h7g7", "a8b8"])     # the promoted piece moves like a queen
        assert (1, 7) in game.promoted and (0, 7) not in game.promoted
        wrong = Physical(pieces_from_scan(physical.scan()))
        wrong.models[(1, 7)] = ("rook", "white")        # camera says rook where the model should be a pawn
        assert [str(m) for m in game.diff_with(wrong.scan())] == ["b8: expected white pawn, camera sees white rook"]


def test_diff_finds_displaced_pieces_and_resync_fixes_them_keeping_the_rules_state():
    with new_game() as game:
        physical = Physical(starting_pieces())
        play_line(game, physical, ["e2e4"])
        ep, castling, clock, turn = game.board.ep_square, game.board.castling_rights, game.board.halfmove_clock, game.turn
        physical.models[(3, 2)] = physical.models.pop((3, 1))        # the d2 pawn ends up on d3 by itself
        mismatches = game.diff_with(physical.scan())
        assert sorted(m.square for m in mismatches) == [(3, 1), (3, 2)]
        assert game.resync(physical.scan()) and game.diff_with(physical.scan()) == []
        assert game.board.piece_at(chess.D3) == chess.Piece(chess.PAWN, chess.WHITE)
        assert game.board.piece_at(chess.D2) is None
        assert (game.board.ep_square, game.board.castling_rights, game.board.halfmove_clock, game.turn) == (ep, castling, clock, turn)
        # and the game goes on from the corrected board
        play_line(game, physical, ["e7e5"])


def test_missing_and_unknown_pieces():
    with new_game() as game:
        physical = Physical(starting_pieces())
        scan = [o for o in physical.scan() if o.square != (0, 0)]                     # camera misses the a1 rook
        scan.append(SimpleNamespace(kind="pawn", color="white", square=(4, 3)))       # and sees a pawn on e4
        assert sorted(str(m) for m in game.diff_with(scan)) == [
            "a1: expected white rook, camera sees empty", "e4: expected empty, camera sees white pawn"]
        two = physical.scan() + [SimpleNamespace(kind="pawn", color="white", square=(4, 1))]    # two claim e2
        before = game.get_fen()
        game.resync(two)
        assert game.get_fen() == before                 # an ambiguous square is left alone


def test_a_whole_game_against_stockfish_stays_in_sync():
    with new_game(elo=1400) as game:
        physical = Physical(starting_pieces())
        for ply in range(120):
            move = game.propose_move()
            if move is None:
                break
            game.commit(move)
            physical.apply(move)
            assert game.diff_with(physical.scan()) == [], (ply, move)


if __name__ == "__main__":
    tests = [t for name, t in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"all {len(tests)} tests passed")
