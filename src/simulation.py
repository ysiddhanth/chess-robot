#!/usr/bin/env python3
"""The two simulated arms play a game of chess against each other, with Stockfish choosing every move.

    python simulation.py

game.py keeps the rules and asks Stockfish for the next move, chessboard.py owns the game and knows where everything
stands in the scene, and chess_robot.py carries each move out with the arm whose turn it is.
"""
import argparse

import chess
import mujoco.viewer
import numpy as np

from base_robot import BaseRobot, load_scene
from chess_robot import HEIGHT_MARGIN, PIECE_CLEARANCE, ChessRobot, PlanConfig
from chessboard import Board, BoardProps, Chessboard
from game import (ARM_ELO, BLACK_ARM, THINK_TIME, WHITE_ARM, Game, board_from_pieces, pieces_from_scan,
                  starting_pieces)
from path_planning import MAX_ACCEL, MAX_SPEED
from vision import BoardCamera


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
    parser.add_argument("--gripper-open", type=float, default=BaseRobot.GRIPPER_OPEN, help="knuckle angle [rad] of the open gripper: smaller = wider (0.3: pads ~56 mm apart, 0.4: ~45 mm, 0.5: ~35 mm) (default %(default)s)")
    parser.add_argument("--grip-turn", type=float, default=0.0, help="turn the gripper about the vertical by this many degrees, away from the default finger axis (world x) (default %(default)s)")
    parser.add_argument("--opening", default="", help='moves to play first instead of asking Stockfish, in UCI, e.g. "e2e4 d7d5 e4d5" (to replay a situation)')
    parser.add_argument("--no-vision", action="store_true", help="do not use the camera: trust the game's own record of where the pieces are (the old behaviour)")
    parser.add_argument("--depth-noise", type=float, default=0.0, help="std. deviation of the noise added to the camera's depth [m] (default %(default)s)")
    parser.add_argument("--keep-going", action="store_true", help="carry on playing after the camera sees a mismatch (default: stop, because a fallen piece cannot be picked up and the planner would avoid the wrong place)")
    parser.add_argument("--resync", action="store_true", help="when the camera disagrees with the game's board after a move, change the board to what the camera sees (default: only report it)")
    return parser.parse_args()


def scan(camera, game, chessboard, resync, label):
    """Look at the board (the arms must be at home), tell the chessboard where the pieces are, and report every square
    where the camera and the game's board disagree. Returns the list of mismatches."""
    observed = camera.observe()
    chessboard.update_from_scan(observed)
    for o in observed:
        if o.ambiguous:
            print(f"  [{label}] camera unsure about {o.color} {o.kind} on {Chessboard.position_name(Board(*o.square))}: {o.reason}")
    mismatches = game.diff_with(observed)
    for mismatch in mismatches:
        print(f"  [{label}] MISMATCH {mismatch}")
    if mismatches and resync:
        if any(o.ambiguous for o in observed):
            print(f"  [{label}] not changing the board: the camera is unsure about what it sees")
        else:
            game.resync(observed)
            print(f"  [{label}] board changed to match the camera")
    return mismatches


def main():
    args = parse_args()
    config = PlanConfig(args.speed, args.accel, args.clearance, args.margin)
    props = BoardProps()
    m, d = load_scene()                            # both arms at home, the pieces in the starting position
    camera = None if args.no_vision else BoardCamera(m, d, props, noise=args.depth_noise)
    if camera:
        # the game starts from what the camera sees, not from what we assume the scene looks like
        first = camera.observe()
        for o in first:
            if o.ambiguous:
                print(f"camera unsure about {o.color} {o.kind} on {Chessboard.position_name(Board(*o.square))}: {o.reason}")
        game = Game(board_from_pieces(pieces_from_scan(first), WHITE_ARM), args.elo_white, args.elo_black, args.think_time)
        print(f"camera sees {len(first)} pieces; starting from {game.get_fen()}")
    else:
        game = Game(board_from_pieces(starting_pieces(), WHITE_ARM), args.elo_white, args.elo_black, args.think_time)
    chessboard = Chessboard(game, props)
    if camera:
        chessboard.update_from_scan(first)
    mismatch_count = 0
    forced = args.opening.split()
    try:
        with mujoco.viewer.launch_passive(m, d) as viewer:
            robots = {arm: ChessRobot(m, d, viewer, arm, chessboard, config) for arm in (WHITE_ARM, BLACK_ARM)}
            for robot in robots.values():
                robot.GRIPPER_OPEN = args.gripper_open
                robot.yaw += np.radians(args.grip_turn)
            try:
                while viewer.is_running():
                    arm = chessboard.turn
                    move = game.propose(chess.Move.from_uci(forced.pop(0))) if forced else chessboard.propose_move()
                    if move is None:
                        print(f"game over, final position: {game.get_fen()}")
                        break
                    print(describe(arm, move))
                    robots[arm].play(move)         # ends with the arm at home, clear of the board
                    chessboard.commit(move)
                    if camera:
                        found = scan(camera, game, chessboard, args.resync, "scan")
                        mismatch_count += len(found)
                        if found and not (args.resync or args.keep_going):
                            raise RuntimeError("the board no longer matches the game (see MISMATCH above): a piece fell over or was moved")
            except RuntimeError as e:              # an arm could not reach a target or missed a piece
                print(f"stopped: {e}")
            if camera:
                print(f"camera / board mismatches over the game: {mismatch_count}")
            grasps = [g for robot in robots.values() for g in robot.grasps]
            if grasps:
                errors = np.array([g[1:] for g in grasps]) * 1000
                for name, column in zip(("camera error", "arm tracking error", "piece off the TCP"), errors.T):
                    print(f"{len(grasps)} grasps, {name}: mean {column.mean():.1f} mm, max {column.max():.1f} mm")
            while viewer.is_running():             # keep the scene open until the viewer is closed
                robots[WHITE_ARM].step()
    finally:
        if camera:
            camera.close()
        chessboard.end()


if __name__ == "__main__":
    main()