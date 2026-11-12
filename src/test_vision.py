#!/usr/bin/env python3
"""Checks of vision.py against the simulator's own ground truth (the piece bodies' positions).

    python test_vision.py            # prints a report and exits non-zero if a check fails
    pytest test_vision.py

Run from the project folder (it loads chess_robot.urdf). Needs a working offscreen renderer; on headless Linux try
`MUJOCO_GL=egl python test_vision.py` (or osmesa). chessboard.py is imported for BoardProps, so Stockfish must be installed.
"""
import re

import mujoco
import numpy as np

from base_robot import load_scene
from chessboard import BoardProps
from vision import BoardCamera

NAME = re.compile(r"^(white|black)_(pawn|rook|knight|bishop|queen|king)_([a-h])([1-8])$")
XY_TOLERANCE = 0.004          # observed axis vs true axis [m]


def ground_truth(m, d, props):
    """{(file, rank): (kind, colour, x, y)} for every piece standing on the board, from the simulator state.
    The square is the one nearest to the piece's true position, like the camera's."""
    truth = {}
    for b in range(m.nbody):
        match = NAME.match(m.body(b).name)
        if match:
            color, kind = match.group(1), match.group(2)
            x, y = d.xpos[b][:2]
            ss = props.square_size
            file = int(np.rint(3.5 - (y - props.center[1]) / ss))
            rank = int(np.rint((x - props.center[0]) / ss + 3.5))
            if 0 <= file < 8 and 0 <= rank < 8:
                truth[(file, rank)] = (kind, color, x, y)
    return truth


def compare(observed, truth):
    """(problems, per-kind max xy error [m])."""
    problems, errors = [], {}
    seen = {o.square: o for o in observed}
    for square, (kind, color, x, y) in truth.items():
        o = seen.get(square)
        if o is None:
            problems.append(f"{color} {kind} on {square} not seen")
            continue
        if (o.kind, o.color) != (kind, color):
            problems.append(f"{square}: saw {o.color} {o.kind}, truth {color} {kind}")
        if o.ambiguous:
            problems.append(f"{square}: flagged ambiguous ({o.reason})")
        errors[kind] = max(errors.get(kind, 0.0), float(np.hypot(o.xy[0] - x, o.xy[1] - y)))
    for square in seen.keys() - truth.keys():
        problems.append(f"{square}: piece seen where there is none")
    return problems, errors


def report(title, problems, errors):
    print(f"\n{title}")
    print("  max xy error per type [mm]: " + ", ".join(f"{k} {1000 * v:.1f}" for k, v in sorted(errors.items())))
    for p in problems:
        print("  PROBLEM:", p)


def run():
    m, d = load_scene()
    props = BoardProps()
    failures = 0
    camera = BoardCamera(m, d, props)

    error = camera.check_calibration()
    print(f"calibration: max depth error on the board frame {1000 * error:.1f} mm")
    if error > 0.003:
        print("  FAIL: the camera pose / axes do not match the geometry")
        failures += 1

    truth = ground_truth(m, d, props)
    assert len(truth) == 32, f"expected 32 pieces on the board, found {len(truth)}"
    problems, errors = compare(camera.observe(), truth)
    report("starting position", problems, errors)
    failures += bool(problems) or max(errors.values(), default=1) > XY_TOLERANCE

    # nudge one piece by a few millimetres: the observed xy must follow, the square label must not change
    body = m.body("white_pawn_e2").id
    adr = m.jnt_qposadr[m.body_jntadr[body]]
    saved = d.qpos[adr:adr + 3].copy()
    d.qpos[adr:adr + 2] += [0.008, -0.006]
    mujoco.mj_forward(m, d)
    problems, errors = compare(camera.observe(), ground_truth(m, d, props))
    report("white pawn e2 moved by (+8, -6) mm", problems, errors)
    failures += bool(problems) or max(errors.values(), default=1) > XY_TOLERANCE
    d.qpos[adr:adr + 3] = saved
    mujoco.mj_forward(m, d)
    camera.close()

    noisy = BoardCamera(m, d, props, noise=0.002)
    problems, errors = compare(noisy.observe(), ground_truth(m, d, props))
    report("2 mm depth noise", problems, errors)
    failures += bool(problems) or max(errors.values(), default=1) > 2 * XY_TOLERANCE
    noisy.close()

    print("\nFAILED" if failures else "\nall checks passed")
    return failures


def test_vision():
    assert run() == 0


if __name__ == "__main__":
    raise SystemExit(run() != 0)
