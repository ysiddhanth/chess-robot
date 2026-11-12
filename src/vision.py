"""RGB-D board camera: the source of truth for where the chess pieces are.

The `top_view` camera of the scene renders colour and depth. Every pixel is turned into a 3D point in the world frame
(so perspective / parallax is handled exactly), the points above the board are grouped into one blob per piece, and
each blob gives

    kind    from the peak height of the blob (bishop vs knight: from how elongated the top of the blob is)
    color   from the mean brightness of the blob's pixels
    xy      the position of the piece's vertical axis, in metres (circle fit to a slice of the visible surface, which is
            correct even if only part of the slice is visible), NOT the position of the square's centre
    square  the square whose centre is nearest to xy, as (file, rank), the same convention as game.py / Board

    camera = BoardCamera(m, d, props)       # props: chessboard.BoardProps
    pieces = camera.observe()               # list[ObservedPiece]
    camera.check_calibration()              # max depth error [m] on the empty board frame, should be ~1 mm

Take a scan with the arms at HOME and everything at rest; arms over the board would hide pieces.
Nothing here imports chessboard.py (which needs Stockfish at import): `props` only has to provide
center, square_size, piece_height, top and tallest.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

CAMERA = "top_view"


@dataclass(frozen=True)
class ObservedPiece:
    kind: str            # "pawn", "rook", ...
    color: str           # "white" or "black"
    square: tuple        # (file, rank), 0..7
    xy: tuple            # observed (x, y) of the piece's axis, world frame [m]
    peak: float          # height of the top of the piece above the board surface [m]
    ambiguous: bool = False
    reason: str = ""


def unproject(depth, fovy_deg, R, t):
    """Depth image [m along the optical axis] -> (H*W, 3) world points. R, t: camera orientation (columns are the
    camera x, y, z axes in world coordinates) and position. MuJoCo cameras look along their -z axis, x is right,
    y is up in the image."""
    H, W = depth.shape
    f = (H / 2) / np.tan(np.radians(fovy_deg) / 2)
    v, u = np.mgrid[0:H, 0:W]
    x = (u + 0.5 - W / 2) / f * depth
    y = -(v + 0.5 - H / 2) / f * depth
    cam = np.stack([x, y, -depth], axis=-1).reshape(-1, 3)
    return cam @ np.asarray(R).T + np.asarray(t)


def circle_centre(xy):
    """Least-squares circle through 2D points (Kasa fit): returns (centre, radius). Works on a partial arc."""
    A = np.column_stack([2 * xy, np.ones(len(xy))])
    b = (xy ** 2).sum(axis=1)
    (a, c, k), *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.array([a, c]), np.sqrt(max(k + a * a + c * c, 0.0))


class BoardDetector:
    """World points + colours -> list[ObservedPiece]. No MuJoCo in here, so it can be tested on synthetic data."""

    def __init__(self, props, cell=0.002, min_height=0.010, min_points=30, base_band=(0.008, 0.020),
                 knight_anisotropy=1.5, white_brightness=100):
        self.props = props
        self.cell = cell                              # grid cell used to group points into pieces [m]
        self.min_height = min_height                  # points lower than this above the board are the board [m]
        self.min_points = min_points                  # smaller blobs are noise
        self.base_band = base_band                    # slice of heights used to locate a piece's axis [m]
        self.knight_anisotropy = knight_anisotropy    # top of the piece more elongated than this: knight, not bishop
        self.white_brightness = white_brightness      # mean (r+g+b)/3 above this: white piece

    def detect(self, P, colors):
        p = self.props
        ss = p.square_size
        cx, cy, top = p.center
        half = 4 * ss + 0.02                          # board plus a little margin
        h = P[:, 2] - top
        keep = ((h > self.min_height) & (h < p.tallest + 0.03)
                & (np.abs(P[:, 0] - cx) < half) & (np.abs(P[:, 1] - cy) < half))
        P, colors, h = P[keep], colors[keep], h[keep]
        if len(P) == 0:
            return []
        n = int(np.ceil(2 * half / self.cell))
        ij = np.clip(np.floor((P[:, :2] - [cx - half, cy - half]) / self.cell).astype(int), 0, n - 1)
        occupied = np.zeros((n, n), bool)
        occupied[ij[:, 0], ij[:, 1]] = True
        occupied = ndimage.binary_closing(occupied, iterations=2)       # fill the gaps between sampled pixels
        labels, count = ndimage.label(occupied)
        point_label = labels[ij[:, 0], ij[:, 1]]

        found = []
        for k in range(1, count + 1):
            sel = point_label == k
            if sel.sum() >= self.min_points:
                found.append(self._piece(P[sel], colors[sel], h[sel]))
        seen = {}
        for i, piece in enumerate(found):
            seen.setdefault(piece.square, []).append(i)
        for indices in seen.values():                  # two blobs claim the same square
            if len(indices) > 1:
                for i in indices:
                    found[i] = _flag(found[i], "two pieces nearest to the same square")
        return sorted(found, key=lambda o: o.square)

    def _piece(self, P, colors, h):
        p = self.props
        ss = p.square_size
        cx, cy, _ = p.center
        reasons = []
        peak = float(np.percentile(h, 99))

        diffs = {name: abs(height - peak) for name, height in p.piece_height.items()}
        best = min(diffs.values())
        candidates = [name for name, diff in diffs.items() if diff < best + 0.004]
        if best > 0.015:
            reasons.append(f"peak height {peak:.3f} m matches no piece type")
        if "bishop" in candidates and "knight" in candidates:
            upper = P[h >= 0.6 * peak, :2]
            ratio = 1.0
            if len(upper) >= 10:
                eig = np.maximum(np.linalg.eigvalsh(np.cov(upper.T)), 1e-12)
                ratio = float(np.sqrt(eig[1] / eig[0]))
            kind = "knight" if ratio > self.knight_anisotropy else "bishop"
            # print(f"{kind}. Anisotropy={ratio}")
        else:
            kind = min(candidates, key=diffs.get)

        extent = float(np.ptp(P[:, :2], axis=0).max())
        if extent > 0.06:
            reasons.append(f"blob {extent:.3f} m wide: touching pieces?")

        xy = self._axis(P, h)
        file = int(np.rint(3.5 - (xy[1] - cy) / ss))
        rank = int(np.rint((xy[0] - cx) / ss + 3.5))
        if not (0 <= file < 8 and 0 <= rank < 8):
            reasons.append("outside the board")
            file, rank = int(np.clip(file, 0, 7)), int(np.clip(rank, 0, 7))
        off = max(abs(xy[0] - (cx + (rank - 3.5) * ss)), abs(xy[1] - (cy + (3.5 - file) * ss)))
        if off > ss / 2 - 0.010:
            reasons.append(f"{off * 1000:.0f} mm from its square's centre: near an edge")

        color = "white" if colors.mean() > self.white_brightness else "black"
        return ObservedPiece(kind, color, (file, rank), (float(xy[0]), float(xy[1])), peak,
                             bool(reasons), "; ".join(reasons))

    def _axis(self, P, h):
        """(x, y) of the vertical axis of the piece. A piece is (nearly) a surface of revolution, so any slice of its
        visible surface lies on a circle around the axis: fit one to the base slice (or, if that is hidden, to the
        lowest visible slice). Falls back to the centroid if the fit is not credible."""
        lo, hi = self.base_band
        for mask in (((h >= lo) & (h <= hi)), (h <= h.min() + 0.015)):
            if mask.sum() >= 20:
                xy = P[mask, :2]
                centre, radius = circle_centre(xy)
                if radius < 0.03 and np.linalg.norm(centre - xy.mean(axis=0)) < 0.02:
                    return centre
        return P[:, :2].mean(axis=0)


def _flag(piece, reason):
    return ObservedPiece(piece.kind, piece.color, piece.square, piece.xy, piece.peak, True,
                         "; ".join(filter(None, [piece.reason, reason])))


class BoardCamera:
    """Renders the `top_view` camera of the MuJoCo scene and detects the pieces in it."""

    def __init__(self, m, d, props, size=480, noise=0.0, seed=0, **detector_options):
        """size: image is size x size pixels (the default offscreen buffer of a model is 640 x 480, so 480 is the
        largest square that works without changing the model). noise: standard deviation of Gaussian noise added to
        every depth value [m], to see how robust the detection is."""
        import mujoco
        self.m, self.d, self.props, self.size, self.noise = m, d, props, size, noise
        self.cam = m.camera(CAMERA).id
        self.rng = np.random.default_rng(seed)
        self.detector = BoardDetector(props, **detector_options)
        self.renderer = mujoco.Renderer(m, size, size)

    def close(self):
        self.renderer.close()

    def render(self):
        """(depth [m] as an (H, W) array, rgb as (H, W, 3) floats 0..255)."""
        self.renderer.update_scene(self.d, camera=CAMERA)
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().astype(float)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render().astype(float)
        if self.noise:
            depth = depth + self.rng.normal(0.0, self.noise, depth.shape)
        return depth, rgb

    def image(self):
        """The current colour image as an (H, W, 3) uint8 array (no depth, so cheaper than render())."""
        self.renderer.update_scene(self.d, camera=CAMERA)
        return self.renderer.render()

    def pose(self):
        return self.d.cam_xmat[self.cam].reshape(3, 3), self.d.cam_xpos[self.cam].copy()

    def observe(self):
        depth, rgb = self.render()
        R, t = self.pose()
        P = unproject(depth, self.m.cam_fovy[self.cam], R, t)
        return self.detector.detect(P, rgb.reshape(-1, 3))

    def check_calibration(self):
        """Project points of the empty board frame (just outside the 8 x 8 squares) into the image and compare the
        rendered depth there with the geometric distance. Large error = wrong camera pose, fovy or image axes.
        Returns the largest error [m]."""
        depth, _ = self.render()
        R, t = self.pose()
        fovy = self.m.cam_fovy[self.cam]
        f = (self.size / 2) / np.tan(np.radians(fovy) / 2)
        cx, cy, top = self.props.center
        r = 4 * self.props.square_size + 0.02          # between the squares and the outer edge of the frame
        worst = 0.0
        for a in (-r, -r / 2, 0.0, r / 2, r):
            for b in (-r, r):
                for x, y in ((a, b), (b, a)):
                    pc = R.T @ (np.array([cx + x, cy + y, top - 0.001]) - t)     # frame top is 1 mm below the squares
                    z = -pc[2]
                    u = int(round(f * pc[0] / z + self.size / 2 - 0.5))
                    v = int(round(-f * pc[1] / z + self.size / 2 - 0.5))
                    if not (1 <= u < self.size - 1 and 1 <= v < self.size - 1):
                        raise RuntimeError(f"board frame point {(x, y)} is outside the image: widen fovy")
                    worst = max(worst, abs(np.median(depth[v - 1:v + 2, u - 1:u + 2]) - z))
        return worst


class CameraWindow:
    """A small window (tkinter, no extra packages) that shows the most recent image of a BoardCamera. Call update()
    often, e.g. on every viewer sync: it redraws at most every `period` seconds of wall-clock time."""

    def __init__(self, camera, period=0.1, title="top camera"):
        import tkinter
        self.camera, self.period, self.last, self.open = camera, period, 0.0, True
        self.tk = tkinter
        self.root = tkinter.Tk()
        self.root.title(title)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.label = tkinter.Label(self.root, borderwidth=0)
        self.label.pack()
        self.photo = None

    def update(self):
        import time
        if not self.open or time.time() - self.last < self.period:
            return
        self.last = time.time()
        try:
            rgb = self.camera.image()
            ppm = b"P6 %d %d 255\n" % (rgb.shape[1], rgb.shape[0]) + rgb.tobytes()
            self.photo = self.tk.PhotoImage(data=ppm, format="PPM")      # keep a reference, or it is garbage collected
            self.label.configure(image=self.photo)
            self.root.update()
        except self.tk.TclError:                                          # window was closed
            self.open = False

    def close(self):
        self.open = False
        try:
            self.root.destroy()
        except self.tk.TclError:
            pass
