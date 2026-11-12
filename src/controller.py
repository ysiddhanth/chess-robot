"""Cartesian control of a UR5e arm: control of the gripper TCP with the Jacobian, with a swappable controller (CONTROLLER below).

Every simulation step:
  1. forward kinematics gives the TCP pose now, so we know the pose error (position + rotation)
  2. the wanted TCP velocity is that error through the controller (P or PID), capped to a safe speed
  3. the Jacobian turns this TCP velocity into joint speeds, which go to the velocity actuators
"""
import numpy as np

import kinematics as kin

GAIN = 2.0              # [1/s] how fast the pose error is closed
MAX_LINEAR = 0.15       # max TCP speed [m/s]
MAX_ANGULAR = 0.8       # max TCP turn rate [rad/s]
MAX_JOINT_SPEED = 1.0   # [rad/s]
DONE = (0.001, 0.01)    # target reached when within 1 mm and 0.01 rad


def limit(vector, max_norm):
    """Scale a vector down so its length is at most max_norm (keeps its direction)."""
    norm = np.linalg.norm(vector)
    return vector if norm <= max_norm else vector * max_norm / norm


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
    return np.clip([pan, lift, elbow, wrist_1, wrist_2, wrist_3], -MAX_JOINT_SPEED, MAX_JOINT_SPEED)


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
    KP = 2.0                # [1/s]
    KI = 0.5                # [1/s^2]
    KD = 0.05               # [-]
    INTEGRAL_LIMIT = 0.05   # max |integral| of the position [m s] and orientation [rad s] error, per axis
    D_FILTER = 0.2          # 0..1, weight of the newest derivative sample

    def __init__(self, dt):
        self.dt = dt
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
        return vertical_joint_speeds(q, tcp_velocity, arm)


CONTROLLERS = {"rate": RateController, "pid": PIDController}
CONTROLLER = "pid"          # which controller the arms use: edit this to swap ("rate" or "pid")


def new_controller(dt):
    """A fresh instance of the selected controller, for a time step of dt seconds."""
    return CONTROLLERS[CONTROLLER](dt)


def reached(q, T_goal, arm):
    error = kin.pose_error(kin.forward_kinematics(q, arm), T_goal)
    return np.linalg.norm(error[:3]) < DONE[0] and np.linalg.norm(error[3:]) < DONE[1]
