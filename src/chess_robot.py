"""A BaseRobot arm that plays chess: picks pieces up and puts them down on the Chessboard.

play() turns one game.Move into pick-and-place motions:
  * a capture first takes the captured piece off the board into the capturing arm's next free storage slot,
  * the moving piece is then carried to its new square,
  * a castle then also carries the rook,
  * and the arm goes back to its home pose before the other arm plays.
"""
from dataclasses import dataclass

import numpy as np

from base_robot import PIECES, BaseRobot
from chessboard import Board, Chessboard
from path_planning import MAX_ACCEL, MAX_SPEED

GRASP_DEPTH = 0.005          # how far below the top of the piece the TCP goes when grasping [m]
PLACE_MARGIN = 0.03        # the piece is let go this far above its surface instead of being pressed onto it [m]
CLEARANCE = 0.08           # gap between the bottom of the held piece and the top of the tallest piece at the planner's ceiling [m]
PIECE_CLEARANCE = 0.069    # sideways distance the TCP keeps from the centre of a piece it passes at a height where they could touch:
                           # each piece is an enlarged hitbox, wider than the pieces and the gripper need [m]
HEIGHT_MARGIN = 0.03       # gap kept between the bottom of the carried piece and the top of a piece it passes over [m]


@dataclass
class PlanConfig:
    """Settings of the path planning (see path_planning.py)."""
    max_speed: float = MAX_SPEED                # cruise speed along the paths [m/s]
    max_accel: float = MAX_ACCEL                # [m/s^2]
    piece_clearance: float = PIECE_CLEARANCE    # sideways size of the enlarged hitbox around each piece [m]
    height_margin: float = HEIGHT_MARGIN        # extra height of that hitbox above the piece [m]


class ChessRobot(BaseRobot):
    def __init__(self, m, d, viewer, arm, chessboard: Chessboard, config=None):
        super().__init__(m, d, viewer, arm)
        self.board = chessboard
        self.config = config or PlanConfig()
        self.color = arm
        self._seen = {}          # piece model name -> (position, tilt) when watch() last looked
        self._step = ""          # what the arm is doing, for the messages of watch()
        self._before_grasp = ""  # where the piece stood relative to the TCP when the gripper started to close
        self._target = None      # name of the piece model being picked up / carried
        self._holding = False    # between closing the gripper on it and letting go
        self._phase = ""         # which part of a pick and place is going on (for the messages of log_contacts())
        self._touched = set()    # (what touched, piece) pairs already reported
        self._tick = 0
        self.grasps = []         # (step, camera error, arm tracking error, piece-to-TCP offset) [m] of every grasp, see record_grasp()
        self._target_body = -1   # body id of self._target
        self._slipped = False    # the carried piece has left the gripper
        self._goal_xy = None     # xy the TCP was sent to for the current pick
        self._camera_err = 0.0   # how far that xy was from where the piece really stood
        body = lambda g: m.body(m.geom_bodyid[g]).name
        self._arm_geoms = {g for g in range(m.ngeom) if body(g).startswith(self.arm) and "link" in body(g)}
        self._piece_geoms = {g for g in range(m.ngeom) if len(body(g).split("_")) >= 3
                             and body(g).split("_")[0] in ("white", "black") and body(g).split("_")[1] in PIECES}
        # The fingers open along world x, as base_robot.gripper_pose and the storage slot pitch in chessboard.py assume:
        # the pieces on the squares beside the grasped one are then met by the narrow side of the fingers, and a knight
        # (long in x, thin in y) is gripped across its wide face. The black arm faces the other way, hence pi.
        self.yaw = 0.0 if self.color == "white" else np.pi

    def ceiling(self, drop=0.0):
        """Highest TCP height the planner may use for a gripper with its lowest point `drop` below the TCP:
        enough to clear every piece, but the paths only go that high if they have to."""
        return self.board.props.top + self.board.props.tallest + drop + CLEARANCE

    def plan_move(self, start, goal, obstacles, drop, vertical_start, vertical_end):
        """Planned Trajectory from start to goal around the obstacles, for a gripper (or a carried piece) hanging
        `drop` below the TCP. vertical_start / vertical_end: rise straight up from the start / descend straight onto
        the goal (a piece to pick up or a place to put one down)."""
        c, props = self.config, self.board.props
        try:
            return self.plan(start, goal, obstacles,
                             lower=np.array([-0.62, -0.5, props.top + drop + 0.01]),
                             upper=np.array([0.62, 0.5, self.ceiling(drop)]),
                             drop=drop, radius=c.piece_clearance, margin=c.height_margin,
                             max_speed=c.max_speed, max_accel=c.max_accel,
                             vertical_start=vertical_start, vertical_end=vertical_end)
        except RuntimeError as e:
            raise RuntimeError(f"{e} (planning {np.round(start, 3)} -> {np.round(goal, 3)}, drop {drop:.3f}, "
                               f"clearance {c.piece_clearance}); {self.blockers(start, goal, obstacles)}") from None

    @staticmethod
    def blockers(start, goal, obstacles):
        """Text for a planning failure: the obstacles closest to the start and to the goal, with their distance [m]."""
        parts = []
        for label, p in (("start", start), ("goal", goal)):
            near = sorted(((float(np.hypot(p[0] - o.x, p[1] - o.y)), o) for o in obstacles), key=lambda t: t[0])[:4]
            parts.append(f"nearest to {label}: " + ", ".join(f"{d:.4f} m (top z {o.top:.3f})" for d, o in near))
        return "; ".join(parts)

    def plan_from_here(self, goal, obstacles, goal_vertical):
        """Plan the empty gripper from where it is now to goal. It rises straight up first if it is down among the pieces."""
        now = self.tcp()
        return self.plan_move(now, goal, obstacles, 0.0, now[2] < self.ceiling() - 0.01, goal_vertical)

    def move_piece(self, start, dest, piece, obstacles, start_xy=None):
        """Pick the piece model of type `piece` (e.g. "pawn") up from `start` and put it down on `dest`.
        start_xy: where the piece really stands (as seen by the camera), if not at the centre of `start`: it is grasped
        there. It is put down at the centre of `dest`, so placing errors do not add up from move to move.
        The arm is left where it let go of the piece."""
        self._step = f"{self.board.position_name(start)} -> {self.board.position_name(dest)}"
        props = self.board.props
        drop = props.piece_height[piece] - GRASP_DEPTH       # the held piece hangs this far below the TCP
        src_grasp = self.board.position_centre(start) + [0, 0, drop]                     # TCP height while holding the piece, standing on its surface
        if start_xy is not None:
            src_grasp[:2] = start_xy
        poses = self.piece_poses()
        self._target = min(poses, key=lambda n: np.hypot(*(poses[n][0][:2] - src_grasp[:2]))) if poses else None
        self._touched, self._holding, self._slipped = set(), False, False
        self._target_body = self.m.body(self._target).id if self._target else -1
        self._goal_xy = np.array(src_grasp[:2])
        self._camera_err = float(np.hypot(*(self._goal_xy - poses[self._target][0][:2]))) if self._target else 0.0
        dst_grasp =self.board.position_centre(dest) + [0, 0, drop + PLACE_MARGIN]       # the piece may sit lower in the gripper than planned
        approach = self.plan_from_here(src_grasp, obstacles, goal_vertical=True)
        carry = self.plan_move(src_grasp, dst_grasp, obstacles, drop, True, True)

        self._phase = "opening the gripper"
        self.set_gripper(False)
        self._phase = "approach"
        self.follow(approach)                                       # a) over to the piece and down around it
        self.watch("the approach", ignore_carried=False)            #    (nothing should have moved yet, not even the piece)
        self._phase = "grab"
        self.set_gripper(True)                                      # b) grab it
        self.watch("the grab")
        self._phase = "carry"
        self.follow(carry)                                          # c) carry it to the destination, without stopping on the way
        self.watch("the carry")
        self._phase = "letting go"
        self.set_gripper(False)                                     # d) let go
        self.watch("letting go")
        self._phase = ""

    def step(self):
        super().step()
        self._tick += 1
        if self._tick % 4 == 0:
            self.log_contacts()
            self.check_grip()

    def check_grip(self, slip_mm=15.0):
        """Report (once per pick and place) when the piece the arm is carrying is no longer under the gripper: it has
        slipped out of the fingers and is falling, which is not the same as the path running into another piece."""
        if self._slipped or not self._holding or self._target_body < 0:
            return
        pos = self.d.xpos[self._target_body]
        off = float(np.hypot(*(pos[:2] - self.tcp()[:2])))
        if 1000 * off > slip_mm:
            self._slipped = True
            print(f"    [slip] {self._step}, {self._phase}: {self._target} left the gripper ({1000 * off:.0f} mm to "
                  f"the side, {1000 * (pos[2] - self.board.props.top):.0f} mm above the board, TCP z = {self.tcp()[2]:.3f}, "
                  f"fingers at {self.knuckle():.2f} rad)")

    def log_contacts(self):
        """Debugging aid: report (once per pick and place) every part of this arm that touches a piece other than the
        one it is holding, and every piece the held piece bumps into, with the phase of the motion."""
        name = lambda g: self.m.body(self.m.geom_bodyid[g]).name
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            a, b = c.geom1, c.geom2
            where = ""
            if a in self._piece_geoms and b in self._arm_geoms:
                a, b = b, a
            if a in self._arm_geoms and b in self._piece_geoms:
                who, piece = name(a)[len(self.arm):], name(b)
                off = self.d.xpos[self.m.geom_bodyid[b]] - self.tcp()
                where = f"piece {off[0] * 1000:+.0f} mm in x, {off[1] * 1000:+.0f} mm in y from the TCP, "
                if piece == self._target and (self._holding or self._phase == "letting go"):
                    continue                                # the grip itself, and the fingers opening off the piece
            elif self._holding and a in self._piece_geoms and b in self._piece_geoms and self._target in (name(a), name(b)):
                who, piece = f"the held {self._target}", name(b) if name(a) == self._target else name(a)
            else:
                continue
            if (who, piece) not in self._touched:
                self._touched.add((who, piece))
                print(f"    [contact] {self._step}, {self._phase}: {who} touched {piece} ({where}TCP z = {self.tcp()[2]:.3f})")

    def set_gripper(self, closed):
        self._holding = closed
        if closed:
            self._before_grasp = self.grasp_offset()
            self.record_grasp()
        try:
            super().set_gripper(closed)
        except RuntimeError as e:
            if not closed:
                raise
            self.watch("closing the gripper", ignore_carried=False)     # did it push a piece over?
            raise RuntimeError(f"{e}; before closing: {self._before_grasp}; after: {self.nearest_piece()}") from None

    def grasp_offset(self):
        """Text: how far the piece closest to the TCP stands from it (simulator state) just before the fingers close."""
        poses, tcp = self.piece_poses(), self.tcp()
        if not poses:
            return "no piece models found"
        name = min(poses, key=lambda n: np.hypot(*(poses[n][0][:2] - tcp[:2])))
        (pos, tilt), off = poses[name], poses[name][0][:3] - tcp
        return (f"{name} was {off[0] * 1000:+.1f} mm in x and {off[1] * 1000:+.1f} mm in y from the TCP, "
                f"{(pos[2] - self.board.props.top) * 1000:.1f} mm above the board, tilted {tilt:.0f} deg")

    def nearest_piece(self):
        """Text for a failed grasp: where the gripper is, and where the closest piece model really is (position,
        height above the board and tilt from upright), read from the simulator."""
        tcp, best = self.tcp(), None
        for b in range(self.m.nbody):
            name = self.m.body(b).name.split("_")
            if len(name) >= 3 and name[0] in ("white", "black") and name[1] in PIECES:
                offset = float(np.hypot(*(self.d.xpos[b][:2] - tcp[:2])))
                if best is None or offset < best[0]:
                    best = (offset, b)
        if best is None:
            return "no piece models found"
        offset, b = best
        tilt = np.degrees(np.arccos(np.clip(self.d.xmat[b][8], -1.0, 1.0)))
        height = self.d.xpos[b][2] - self.board.props.top
        return (f"TCP at {np.round(tcp, 3)}; closest piece {self.m.body(b).name} at {np.round(self.d.xpos[b], 3)}, "
                f"{offset * 1000:.1f} mm to the side of the TCP, {height * 1000:.1f} mm above the board surface, tilted {tilt:.0f} deg")

    def record_grasp(self, report_mm=3.0):
        """Measure, as the fingers are about to close: the error of the xy the camera gave (against the piece's true
        position before the approach), the arm's tracking error (TCP against that xy), and how far the piece really is
        from the TCP now. Uses the simulator's own state, as a check on the camera and the controller."""
        poses = self.piece_poses()
        if self._goal_xy is None or self._target not in poses:
            return
        tcp = self.tcp()[:2]
        tracking = float(np.hypot(*(tcp - self._goal_xy)))
        offset = float(np.hypot(*(tcp - poses[self._target][0][:2])))
        self.grasps.append((self._step, self._camera_err, tracking, offset))
        if 1000 * max(self._camera_err, tracking, offset) > report_mm:
            print(f"    [grasp] {self._step}: camera error {1000 * self._camera_err:.1f} mm, arm tracking error "
                  f"{1000 * tracking:.1f} mm, piece off the TCP by {1000 * offset:.1f} mm")

    def piece_poses(self):
        """{piece model name: (xyz, tilt from upright [deg])} of every piece, read from the simulator (for watch())."""
        out = {}
        for b in range(self.m.nbody):
            name = self.m.body(b).name
            parts = name.split("_")
            if len(parts) >= 3 and parts[0] in ("white", "black") and parts[1] in PIECES:
                tilt = np.degrees(np.arccos(np.clip(self.d.xmat[b][8], -1.0, 1.0)))
                out[name] = (self.d.xpos[b].copy(), float(tilt))
        return out

    def watch(self, stage, ignore_carried=True, moved_mm=3.0, tilt_deg=5.0):
        """Debugging aid: print every piece that moved or tipped since the last look, using the simulator's own state
        (not something a real robot would know). ignore_carried: leave out the piece closest to the gripper, which is
        the one being held and is meant to move."""
        now, tcp, skip = self.piece_poses(), self.tcp(), None
        if ignore_carried and now:
            skip = min(now, key=lambda n: np.hypot(*(now[n][0][:2] - tcp[:2])))
        for name, (pos, tilt) in now.items():
            if name == skip or name not in self._seen:
                continue
            was_pos, was_tilt = self._seen[name]
            moved = 1000 * float(np.linalg.norm(pos - was_pos))
            if moved > moved_mm or abs(tilt - was_tilt) > tilt_deg:
                print(f"    [watch] {self._step}, during {stage}: {name} moved {moved:.0f} mm, now tilted {tilt:.0f} deg")
        self._seen = now

    def go_home(self):
        """Take the arm back to its home pose: up, then along a planned smooth curve around the pieces."""
        self._step, self._phase, self._target, self._holding, self._touched = "return home", "going home", None, False, set()
        self.follow(self.plan_from_here(self.home_tcp(), self.board.to_scene(), goal_vertical=False))
        super().go_home()
        self.watch("going home", ignore_carried=False)

    def play(self, move):
        """Carry out a game.Move and keep the board's piece models up to date."""
        board = self.board
        self._seen = self.piece_poses()            # baseline for watch()
        if move.captured:                          # clear the captured piece away first (for en passant it is not on to_pos)
            slot = board.reserve_slot(self.color)
            xy = board.observed_xy(move.captured_pos)          # read before the model is lifted
            board.stored[slot] = board.lift_model(move.captured_pos)
            self.move_piece(Board(*move.captured_pos), slot, board.stored[slot], board.to_scene(exclude=[slot]), xy)
        self._carry(move.from_pos, move.to_pos)
        if move.rook_move:                         # castling: the king has moved, now the rook
            self._carry(*move.rook_move)
        self.go_home()

    def _carry(self, from_pos, to_pos):
        xy = self.board.observed_xy(from_pos)                  # read before the model is lifted
        model = self.board.lift_model(from_pos)
        self.move_piece(Board(*from_pos), Board(*to_pos), model, self.board.to_scene(), xy)
        self.board.put_model(to_pos, model)