"""Cartesian control of a UR5e arm: control of the gripper TCP with the Jacobian, with a swappable controller (CONTROLLER below).

Every simulation step:
  1. forward kinematics gives the TCP pose now, so we know the pose error (position + rotation)
  2. the wanted TCP velocity is that error through the controller (P or PID), capped to a safe speed
  3. the Jacobian turns this TCP velocity into joint speeds, which go to the velocity actuators
"""
import mujoco
import numpy as np

import kinematics as kin

FEEDFORWARD = False        # track the moving target's velocity in follow(); False = pure feedback
GAIN = 100.0             # [1/s] how fast the pose error is closed
MAX_LINEAR = 0.30       # max TCP speed [m/s]
MAX_ANGULAR = 0.8       # max TCP turn rate [rad/s]
MAX_JOINT_SPEED = 1.0   # [rad/s]
JOINT_LIMIT = 2 * np.pi  # [rad] joints are kept within +-this (None = no limit)
DONE = (0.001, 0.01)    # target reached when within 1 mm and 0.01 rad


def limit(vector, max_norm):
    """Scale a vector down so its length is at most max_norm (keeps its direction)."""
    norm = np.linalg.norm(vector)
    return vector if norm <= max_norm else vector * max_norm / norm


# UNUSED
def controller(q, T_goal, arm):
    """Joint speeds that move the TCP from where it is (joint angles q) towards T_goal."""
    error = kin.pose_error(kin.forward_kinematics(q, arm), T_goal)
    tcp_velocity = np.concatenate([limit(GAIN * error[:3], MAX_LINEAR), limit(GAIN * error[3:], MAX_ANGULAR)])
    joint_speeds = kin.damped_pinv(kin.jacobian(q, arm)) @ tcp_velocity
    return np.clip(joint_speeds, -MAX_JOINT_SPEED, MAX_JOINT_SPEED)


PITCH_SUM = kin.HOME[1] + kin.HOME[2] + kin.HOME[3]    # shoulder_lift + elbow + wrist_1 = -pi/2 keeps the tool pointing straight down ...
WRIST_2 = kin.HOME[4]                          # ... together with wrist_2 at -pi/2; wrist_3 then only turns the gripper about the vertical
HOLD_GAIN = 10.0                           # [1/s] how fast an error in those two conditions is removed


def vertical_joint_speeds(q, tcp_velocity, arm):
    """Joint speeds that give the TCP the wanted velocity while the tool is held exactly vertical. The wrist is tied to
    the arm: wrist_1 moves opposite to shoulder_lift + elbow, wrist_2 stays put, and only shoulder_pan, shoulder_lift,
    elbow and wrist_3 are solved for (x, y, z and the turn of the gripper). The measured joint angles correct any drift,
    so the tool does not tilt even when the joints lag behind their commands."""
    J = kin.jacobian(q, arm)
    J4 = np.column_stack([J[:, 0], J[:, 1] - J[:, 3], J[:, 2] - J[:, 3], J[:, 5]])     # columns for pan, lift, elbow, wrist_3
    pan, lift, elbow, wrist_3 = kin.damped_pinv(J4) @ tcp_velocity
    wrist_1 = -(lift + elbow) + HOLD_GAIN * (PITCH_SUM - (q[1] + q[2] + q[3]))
    wrist_2 = HOLD_GAIN * (WRIST_2 - q[4])
    
    #return np.clip([pan, lift, elbow, wrist_1, wrist_2, wrist_3], -MAX_JOINT_SPEED, MAX_JOINT_SPEED)
    
    corrected_velocities = np.array([pan, lift, elbow, wrist_1, wrist_2, wrist_3])
    if corrected_velocities.max()>MAX_JOINT_SPEED: corrected_velocities*=MAX_JOINT_SPEED/corrected_velocities.max()
    return corrected_velocities


def free_joint_speeds(q, tcp_velocity, arm):
    """Joint speeds for the full 6-D TCP velocity (no vertical-hold constraint), scaled to the joint speed limit."""
    speeds = kin.damped_pinv(kin.jacobian(q, arm)) @ tcp_velocity
    peak = np.abs(speeds).max()
    return speeds if peak <= MAX_JOINT_SPEED else speeds * MAX_JOINT_SPEED / peak


class RateController:
    """Proportional controller (resolved-rate): TCP velocity = GAIN * pose error. T_goal must point down.
    feedforward: optional TCP velocity [m/s] of a moving target, added so that the TCP follows it without lagging."""

    def __init__(self, dt):
        pass

    def reset(self):
        pass

    def __call__(self, q, T_goal, arm, feedforward=None):
        error = kin.pose_error(kin.forward_kinematics(q, arm), T_goal)
        linear = GAIN * error[:3] if feedforward is None else GAIN * error[:3] + feedforward
        tcp_velocity = np.concatenate([limit(linear, MAX_LINEAR if feedforward is None else 2 * MAX_LINEAR),
                                       limit(GAIN * error[3:], MAX_ANGULAR)])
        return vertical_joint_speeds(q, tcp_velocity, arm)


class PIDController:
    """PID controller on the TCP pose error: TCP velocity = KP * e + KI * integral(e) + KD * de/dt (+ feedforward).
    The integral is clamped (anti-windup) and the derivative is low-pass filtered. Call reset() when a new motion starts."""
    # gains tuned with sweep_gains.py (minimum tracking error + jerk), for the selected FEEDFORWARD mode
    KP = 40.0 if FEEDFORWARD else 150.0      # [1/s]
    KI = 40.0 if FEEDFORWARD else 150.0      # [1/s^2]
    KD = 0.05 if FEEDFORWARD else 0.1875     # [-]
    INTEGRAL_LIMIT = 0.05   # max |integral| of the position [m s] and orientation [rad s] error, per axis
    D_FILTER = 0.2          # 0..1, weight of the newest derivative sample

    def __init__(self, dt, kp=None, ki=None, kd=None, vertical=True):
        """kp, ki, kd override the class gains (ki = kd = 0 gives P or PD control). vertical=False drops the
        vertical-tool constraint and controls the full 6-D pose."""
        self.dt = dt
        self.vertical = vertical
        self.KP = self.KP if kp is None else kp
        self.KI = self.KI if ki is None else ki
        self.KD = self.KD if kd is None else kd
        self.reset()

    def reset(self):
        self.integral = np.zeros(6)
        self.previous = None
        self.derivative = np.zeros(6)

    def __call__(self, q, T_goal, arm, feedforward=None):
        error = kin.pose_error(kin.forward_kinematics(q, arm), T_goal)
        if self.previous is not None:
            self.derivative += self.D_FILTER * ((error - self.previous) / self.dt - self.derivative)
        self.previous = error
        self.integral = np.clip(self.integral + error * self.dt, -self.INTEGRAL_LIMIT, self.INTEGRAL_LIMIT)
        command = self.KP * error + self.KI * self.integral + self.KD * self.derivative
        linear = command[:3] if feedforward is None else command[:3] + feedforward
        tcp_velocity = np.concatenate([limit(linear, MAX_LINEAR if feedforward is None else 2 * MAX_LINEAR),
                                       limit(command[3:], MAX_ANGULAR)])
        return (vertical_joint_speeds if self.vertical else free_joint_speeds)(q, tcp_velocity, arm)


class FeedbackLinearization:
    """Computed-torque control in task space. With tau = M qdd + C qd + g - (passive forces) and
    qdd = J^-1 (a_ref + KD (v_ref - v) + KP (x_ref - x) - Jdot qd) the TCP error obeys e'' + KD e' + KP e = 0.
    It needs torques, but the arm's actuators are velocity servos (force = kv * (ctrl - joint speed)), so the torque is
    sent as ctrl = joint speed + torque / kv. Unlike the controllers above it needs the simulation (m, d) and controls the
    full 6-D pose (no vertical-hold constraint); it is not in CONTROLLERS because its constructor takes more than dt."""
    KP = np.array([25600.0] * 3 + [25600.0] * 3)     # [1/s^2] per task axis: x, y, z, then rotation about x, y, z
    KD = 2 * np.sqrt(KP)                              # [1/s] critically damped (320 for 25600)
    KV = np.array([400, 400, 400, 100, 100, 100.0])       # actuator gains from base_robot.load

    def __init__(self, m, d, arm, kp=None, kd=None):
        """kp, kd: a number, or 6 values (x, y, z, rot x, rot y, rot z). kd defaults to critical damping, 2 sqrt(kp)."""
        self.m, self.d = m, d
        self.kp = self.KP if kp is None else np.broadcast_to(np.asarray(kp, dtype=float), 6)
        self.kd = 2 * np.sqrt(self.kp) if kd is None else np.broadcast_to(np.asarray(kd, dtype=float), 6)
        joint = m.actuator_trnid[:, 0][:12]
        arm_index = [i for i in range(12) if m.actuator(i).name.startswith(arm)]
        self.dof = m.jnt_dofadr[joint][arm_index]
        self.dt = m.opt.timestep

    def reset(self):
        pass

    def __call__(self, q, T_goal, arm, feedforward=None, acceleration=None):
        m, d, dof = self.m, self.d, self.dof
        qd = d.qvel[dof]
        J = kin.jacobian(q, arm)
        h = 1e-4
        Jdot_qd = (kin.jacobian(q + qd * h, arm) - J) @ qd / h         # d/dt(J) qd
        error = kin.pose_error(kin.forward_kinematics(q, arm), T_goal)
        v_ref = np.zeros(6) if feedforward is None else np.concatenate([feedforward, np.zeros(3)])
        a_ref = np.zeros(6) if acceleration is None else np.concatenate([acceleration, np.zeros(3)])
        a_cmd = a_ref + self.kd * (v_ref - J @ qd) + self.kp * error
        qdd = kin.damped_pinv(J, damping=0.01) @ (a_cmd - Jdot_qd)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        tau = M[np.ix_(dof, dof)] @ qdd + d.qfrc_bias[dof] - d.qfrc_passive[dof]
        return qd + tau / self.KV


CONTROLLER = "fl"          # which controller the arms use: "rate", "pid" or "fl"
VERTICAL = False


class JointLimited:
    """Wraps a controller and keeps every joint inside +-JOINT_LIMIT: a joint at (or past) a limit may only move back
    inside, and the command is capped so that the joint cannot cross it within one time step."""

    def __init__(self, controller, dt):
        self.controller, self.dt = controller, dt

    def reset(self):
        self.controller.reset()

    def __call__(self, q, *args, **kwargs):
        speeds = np.asarray(self.controller(q, *args, **kwargs), dtype=float)
        return np.clip(speeds, (-JOINT_LIMIT - q) / self.dt, (JOINT_LIMIT - q) / self.dt)


def new_controller(m, d, arm):
    """A fresh instance of the selected controller for the given simulation (m, d) and arm prefix (e.g. "white_")."""
    if CONTROLLER == "fl":
        controller = FeedbackLinearization(m, d, arm)
    elif CONTROLLER == "pid":
        controller = PIDController(m.opt.timestep, vertical=VERTICAL)
    else:
        controller = RateController(m.opt.timestep)
    return JointLimited(controller, m.opt.timestep) if JOINT_LIMIT else controller


def reached(q, T_goal, arm):
    error = kin.pose_error(kin.forward_kinematics(q, arm), T_goal)
    return np.linalg.norm(error[:3]) < DONE[0] and np.linalg.norm(error[3:]) < DONE[1]
