#!/usr/bin/env python3
"""The two simulated arms play a game of chess against each other, with Stockfish choosing every move.

    python simulation.py

game.py keeps the rules and asks Stockfish for the next move, chessboard.py owns the game and knows where everything
stands in the scene, and chess_robot.py carries each move out with the arm whose turn it is.
"""
import argparse

import mujoco.viewer

from base_robot import load_scene
from chess_robot import HEIGHT_MARGIN, PIECE_CLEARANCE, ChessRobot, PlanConfig
from chessboard import Board, Chessboard
from game import ARM_ELO, BLACK_ARM, THINK_TIME, WHITE_ARM, Game, board_from_pieces, starting_pieces
from path_planning import MAX_ACCEL, MAX_SPEED


def describe(arm, move):
    """game.Move -> one line for the console, e.g. "white: knight g1 -> f3"."""
    name = Chessboard.position_name
    text = f"{arm}: {move.piece} {name(Board(*move.from_pos))} -> {name(Board(*move.to_pos))}"
    if move.captured:
        text += f", takes on {name(Board(*move.captured_pos))}"
    if move.rook_move:
        text += ", castles"
    if move.promotion:
        text += f", promotes to {move.promotion}"
    return text


def parse_args():
    parser = argparse.ArgumentParser(description="Two simulated arms play chess, with planned motions.")
    parser.add_argument("--speed", type=float, default=MAX_SPEED, help="cruise speed on planned paths [m/s] (default %(default)s)")
    parser.add_argument("--accel", type=float, default=MAX_ACCEL, help="acceleration on planned paths [m/s^2] (default %(default)s)")
    parser.add_argument("--clearance", type=float, default=PIECE_CLEARANCE, help="sideways distance kept from pieces [m] (default %(default)s)")
    parser.add_argument("--margin", type=float, default=HEIGHT_MARGIN, help="height kept above pieces [m] (default %(default)s)")
    parser.add_argument("--elo-white", type=int, default=ARM_ELO[WHITE_ARM], help="Stockfish strength of the white arm (default %(default)s)")
    parser.add_argument("--elo-black", type=int, default=ARM_ELO[BLACK_ARM], help="Stockfish strength of the black arm (default %(default)s)")
    parser.add_argument("--think-time", type=float, default=THINK_TIME, help="Stockfish time per move [s] (default %(default)s)")
    return parser.parse_args()


def main():
    args = parse_args()
    config = PlanConfig(args.speed, args.accel, args.clearance, args.margin)

    # the scene (chess_robot.urdf) is set up in the starting position
    game = Game(board_from_pieces(starting_pieces(), WHITE_ARM), args.elo_white, args.elo_black, args.think_time)
    chessboard = Chessboard(game)
    m, d = load_scene()
    try:
        with mujoco.viewer.launch_passive(m, d) as viewer:
            robots = {arm: ChessRobot(m, d, viewer, arm, chessboard, config) for arm in (WHITE_ARM, BLACK_ARM)}
            try:
                while viewer.is_running():
                    arm = chessboard.turn
                    move = chessboard.next_move()
                    if move is None:
                        print(f"game over, final position: {game.get_fen()}")
                        break
                    print(describe(arm, move))
                    robots[arm].play(move)
            except RuntimeError as e:              # an arm could not reach a target or missed a piece
                print(f"stopped: {e}")
            while viewer.is_running():             # keep the scene open until the viewer is closed
                robots[WHITE_ARM].step()
    finally:
        chessboard.end()


if __name__ == "__main__":
    main()
