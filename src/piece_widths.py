#!/usr/bin/env python3
"""Width of every chess piece at the heights where the gripper's fingers meet it, from the STL meshes.

    python piece_widths.py meshes          # the folder with pawn.stl, rook.stl, ... (the URDF scales them by 1.4)

For each piece it prints, at 5, 10, ..., 30 mm below the top of the piece: the diameter of the piece there (twice the
largest distance of the mesh from the piece's vertical axis, which goes through the body origin) and the extent along
world x and y (they differ only for the knight, which is not round). Compare with the gap between the open gripper's
pads (about 34 mm at --gripper-open 0.5, 45 mm at 0.4, 56 mm at 0.3): a piece wider than the gap at the grasp height
cannot be gripped without the fingers landing on it.
"""
import os
import struct
import sys

import numpy as np

SCALE = 1.4                                   # scale="1.4 1.4 1.4" in chess_robot.urdf
PIECES = ("pawn", "rook", "knight", "bishop", "queen", "king")
DEPTHS = (5, 10, 15, 20, 25, 30)              # mm below the top of the piece


def triangles(path):
    """(n, 3, 3) array of triangle corners from a binary or ASCII STL file."""
    data = open(path, "rb").read()
    if len(data) >= 84 and 84 + 50 * struct.unpack("<I", data[80:84])[0] == len(data):          # binary
        n = struct.unpack("<I", data[80:84])[0]
        raw = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
        return raw["v"].astype(float)
    words = data.decode("ascii", "ignore").split()
    vertices = [float(words[i + k]) for i, w in enumerate(words) if w == "vertex" for k in (1, 2, 3)]
    return np.array(vertices).reshape(-1, 3, 3)


def points(tri, levels=4):
    """Sample of the surface: the triangles are split into four, `levels` times, so that long thin triangles (a flat
    cylinder wall has none between its top and bottom edge) still give points at every height."""
    for _ in range(levels):
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tri = np.concatenate([np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return tri.reshape(-1, 3)


def main(folder):
    for name in PIECES:
        path = os.path.join(folder, name + ".stl")
        if not os.path.exists(path):
            print(f"{name}: {path} not found")
            continue
        p = points(triangles(path)) * SCALE
        top = p[:, 2].max()
        print(f"{name:7s} height {1000 * (top - p[:, 2].min()):5.1f} mm   (z from {1000 * p[:, 2].min():.1f} to {1000 * top:.1f} mm)")
        for d in DEPTHS:
            band = p[np.abs(p[:, 2] - (top - d / 1000)) < 0.0025]
            if len(band) == 0:
                print(f"    {d:2d} mm below the top: no mesh points")
                continue
            diameter = 2000 * np.hypot(band[:, 0], band[:, 1]).max()
            print(f"    {d:2d} mm below the top: diameter {diameter:5.1f} mm   extent x {1000 * np.ptp(band[:, 0]):5.1f} mm, y {1000 * np.ptp(band[:, 1]):5.1f} mm")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "meshes")
