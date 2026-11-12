"""Collision-free paths for the gripper (TCP) through the pieces on the table, as one smooth timed curve.

Planning works on the TCP position (x, y, z); the gripper always points straight down, so the arm is fully described
by it. The pieces are vertical cylinders. The carried piece (or the empty gripper) is a cylinder too, hanging
`drop` below the TCP, so a point of the path is free when, for every obstacle, either the TCP is far enough away
sideways or the bottom of the carried piece is above the obstacle's top.

    plan_path()   RRT-Connect between two free points, shortcut, then a cubic spline through the points, checked again
                  (a spline may cut corners the polyline did not), retrying with fresh trees if it clips something
    Trajectory    that spline with a speed profile: position and velocity at any time t. The robot follows it
                  continuously, without stopping at the points the planner chose.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicSpline

STEP = 0.04            # RRT extension length [m]
CHECK_STEP = 0.01      # spacing of collision checks along an edge or the spline [m]
MAX_ITERATIONS = 3000
MAX_SPEED = 0.25      # cruise speed along the path [m/s]
VERTICAL_RUN = 0.06    # minimum length of the straight vertical start and end of a path at a pick or place point [m]; they are otherwise only as long as needed to clear the neighbouring pieces. With 0 the open gripper (pads only ~35 mm apart) arrives sideways at an isolated piece, at the height of its head, and pushes it over
MAX_ACCEL = 0.3        # [m/s^2]
LIFT_RADIUS_FACTOR = 1.15   # the straight vertical leg at a pick or place point rises clear of every piece within this times the clearance radius (so also of the pieces on the adjacent squares)


@dataclass(frozen=True)
class Obstacle:
    """A vertical cylinder: a piece standing at (x, y) whose top is at height `top`."""
    x: float
    y: float
    top: float


@dataclass
class Space:
    """What the planner needs to know about the world, for one carried object."""
    obstacles: list
    lower: np.ndarray            # corner of the box the TCP may move in
    upper: np.ndarray
    drop: float                  # how far the carried object hangs below the TCP [m]
    radius: float                # sideways clearance to an obstacle's centre [m]
    margin: float = 0.02         # vertical clearance between the bottom of the carried object and an obstacle top [m]
    reachable: callable = None   # xyz -> bool, whether the arm can get the TCP there

    def free(self, p, radius=None, limits=True):
        """limits=False skips the box and reach checks (the pick and place points are allowed below the box)."""
        radius = self.radius if radius is None else radius
        if limits and (np.any(p < self.lower) or np.any(p > self.upper) or (self.reachable and not self.reachable(p))):
            return False
        bottom = p[2] - self.drop - self.margin
        return all(bottom >= o.top or np.hypot(p[0] - o.x, p[1] - o.y) >= radius for o in self.obstacles)

    def free_segment(self, a, b):
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / CHECK_STEP)) + 1)
        return all(self.free(a + (b - a) * t) for t in np.linspace(0, 1, n))

    def sample(self, rng):
        return self.lower + rng.random(3) * (self.upper - self.lower)

    def clearance_height(self, x, y, radius=None):
        """Lowest TCP height at (x, y) where the carried object clears every obstacle around it."""
        radius = self.radius if radius is None else radius
        tops = [o.top for o in self.obstacles if np.hypot(x - o.x, y - o.y) < radius]
        return max(tops, default=-np.inf) + self.margin + self.drop


# ---------------------------------------------------------------- RRT-Connect

def _extend(tree, parents, target, space):
    """Grow the tree one step towards target. Returns (new index or None, reached target)."""
    nearest = int(np.argmin(np.linalg.norm(np.array(tree) - target, axis=1)))
    delta = target - tree[nearest]
    dist = np.linalg.norm(delta)
    new = target if dist <= STEP else tree[nearest] + delta * STEP / dist
    if not space.free_segment(tree[nearest], new):
        return None, False
    tree.append(new)
    parents.append(nearest)
    return len(tree) - 1, dist <= STEP


def _branch(tree, parents, i):
    out = []
    while i != -1:
        out.append(tree[i])
        i = parents[i]
    return out[::-1]


def rrt_connect(start, goal, space, rng):
    """Polyline [start, ..., goal] of free points joined by free segments, or None."""
    trees = [([start], [-1]), ([goal], [-1])]
    for k in range(MAX_ITERATIONS):
        (a, pa), (b, pb) = trees
        # 10 % of the time grow towards the other tree's root: biases the search to a straight line when one exists
        target = b[0] if rng.random() < 0.1 else space.sample(rng)
        if space.free(target):
            i, _ = _extend(a, pa, target, space)
            if i is not None:
                j, done = None, False
                while True:                                     # the other tree chases the new node
                    j, done = _extend(b, pb, a[i], space)
                    if j is None or done:
                        break
                if done:
                    first, second = _branch(a, pa, i), _branch(b, pb, j)
                    path = first + second[::-1]
                    return path if k % 2 == 0 else path[::-1]   # trees swap roles every round
        trees.reverse()
    return None


def shortcut(path, space, rng, tries=60):
    """Replace stretches of the path by straight segments wherever that is collision free."""
    path = [np.asarray(p) for p in path]
    for _ in range(tries):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i > 1 and space.free_segment(path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return path


# ---------------------------------------------------------------- the smooth curve

class Trajectory:
    """A cubic spline through `points` (zero speed and a straight vertical start and end) with a trapezoidal speed
    profile along it: accelerate, cruise at max_speed, brake to rest at the end."""

    def __init__(self, points, max_speed=MAX_SPEED, max_accel=MAX_ACCEL, vertical_start=True, vertical_end=True):
        points = np.array(points)
        keep = np.concatenate([[True], np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6])     # no repeated points
        points = points[keep]
        chord = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        vertical = np.array([0.0, 0.0, 1.0])
        # clamped ends: leave the first point and arrive at the last one along the vertical (up or down), if asked to
        ends = [(1, np.sign(points[1, 2] - points[0, 2]) * vertical) if vertical_start else "natural",
                (1, np.sign(points[-1, 2] - points[-2, 2]) * vertical) if vertical_end else "natural"]
        self.spline = CubicSpline(chord, points, bc_type=tuple(ends))
        # arc length table, to drive the curve at a given speed rather than at the spline parameter's pace
        u = np.linspace(0, chord[-1], max(200, int(chord[-1] / 0.002)))
        xyz = self.spline(u)
        self.u = u
        self.arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
        self.length = self.arc[-1]
        self.max_speed = min(max_speed, np.sqrt(max_accel * self.length))      # short path: no time to reach cruise
        self.max_accel = max_accel
        self.ramp = self.max_speed / max_accel                                 # duration of the acceleration phase
        self.duration = self.length / self.max_speed + self.ramp

    def _arc_state(self, t):
        """(distance travelled, speed) at time t."""
        t = np.clip(t, 0.0, self.duration)
        if t < self.ramp:
            return 0.5 * self.max_accel * t * t, self.max_accel * t
        if t > self.duration - self.ramp:
            r = self.duration - t
            return self.length - 0.5 * self.max_accel * r * r, self.max_accel * r
        return 0.5 * self.max_accel * self.ramp ** 2 + self.max_speed * (t - self.ramp), self.max_speed

    def at(self, t):
        """(position, velocity) of the TCP at time t after the start."""
        s, speed = self._arc_state(t)
        u = np.interp(s, self.arc, self.u)
        tangent = self.spline(u, 1)
        tangent = tangent / (np.linalg.norm(tangent) or 1.0)
        return self.spline(u), tangent * speed

    def samples(self, spacing=CHECK_STEP):
        return self.spline(np.interp(np.arange(0, self.length, spacing), self.arc, self.u))


def plan_path(start, goal, space, rng=None, attempts=8, check_radius_factor=0.9, max_speed=MAX_SPEED,
              max_accel=MAX_ACCEL, vertical_start=True, vertical_end=True, vertical_run=VERTICAL_RUN):
    """Trajectory from start to goal (xyz arrays) that avoids the obstacles in `space`.
    vertical_start / vertical_end: the path leaves start / arrives at goal straight up or down, after rising until the
    carried object is clear of the pieces around it. That is for a pick or place point; turn it off for a free end
    such as the home pose or wherever the arm happens to be. The vertical part is as long as needed to clear the neighbouring pieces (and at least vertical_run, default 0), so the
    fingers go down around a piece (or up away from it) in a straight line. The box of the space grows to include both ends.
    Raises RuntimeError if no path is found."""
    rng = rng or np.random.default_rng()
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    space = replace(space, lower=np.minimum(space.lower, np.minimum(start, goal)),
                    upper=np.maximum(space.upper, np.maximum(start, goal)))
    # The vertical leg also clears the pieces on the neighbouring squares (a little further away than `radius`), not only
    # those inside it: a piece boxed in by neighbours that are just outside `radius` would otherwise have to find its
    # way out sideways through a gap a fraction of a millimetre wide, which the random search rarely does.
    def lift(p):
        # high enough to clear the neighbours (a must), and at least vertical_run above p (a wish: never above the ceiling)
        needed = max(space.lower[2], space.clearance_height(p[0], p[1], space.radius * LIFT_RADIUS_FACTOR) + 0.01)
        return np.array([p[0], p[1], max(needed, min(p[2] + vertical_run, space.upper[2]))])
    top_start, top_goal = (lift(start) if vertical_start else start), (lift(goal) if vertical_end else goal)
    for p in (top_start, top_goal):
        if not space.free(p):
            raise RuntimeError(f"path end {np.round(p, 3)} is not free")
    for _ in range(attempts):
        polyline = rrt_connect(top_start, top_goal, space, rng)
        if polyline is None:
            continue
        polyline = shortcut(polyline, space, rng)
        # extra points on long segments so the spline stays close to the polyline it was checked on
        dense = [polyline[0]]
        for a, b in zip(polyline, polyline[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.05)))
            dense += [a + (b - a) * k / n for k in range(1, n + 1)]
        points = [*([start] if vertical_start else []), *dense, *([goal] if vertical_end else [])]
        trajectory = Trajectory(points, max_speed, max_accel, vertical_start, vertical_end)
        # the curve may cut corners: it only has to keep a slightly smaller clearance than the planner demanded
        # (the vertical legs at a pick or place point are not checked: the piece or its neighbours are right beside them)
        ends = [e for e, vertical in ((start, vertical_start), (goal, vertical_end)) if vertical]
        samples = [p for p in trajectory.samples() if all(np.hypot(*(p[:2] - e[:2])) > 0.02 for e in ends)]
        if all(space.free(p, space.radius * check_radius_factor, limits=False) for p in samples):
            return trajectory
    raise RuntimeError("no collision-free path found")