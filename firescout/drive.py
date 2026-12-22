"""Rover drive: the only thing that moves the robot. Six driven wheels, skid steering, torque-limited motors.

The brain asks for a planar velocity; a skid-steer rover can only go forwards/backwards and turn, so to_body() turns
the request into (forward speed, turn rate). step() runs every physics step (200 Hz): a speed loop per wheel plus a
gyro loop on the turn rate, each motor clipped to a DC-motor torque-speed line. Wheels can slip, stall and climb.

It also accumulates what real hardware would give for odometry: wheel encoder travel and integrated gyro yaw.
Motor and gain numbers are design assumptions for a ~6 kg rover, not measurements of a real one.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

WHEEL_R = 0.07
HALF_TRACK = 0.19          # m, wheel centre line to robot centre line
STALL_NM = 0.8             # per wheel at zero speed
NO_LOAD_RADS = 16.0        # about 1.1 m/s
MAX_V, MAX_W = 0.8, 1.5
KP_WHEEL, KI_WHEEL = 0.12, 0.6
KP_YAW, KI_YAW = 0.8, 3.0
ENCODER_TICK = 2 * math.pi / 1024
K_LATERAL = 2.0            # rad/s of turn per m/s of sideways request


def to_body(cmd, yaw: float) -> tuple[float, float]:
    """Planar velocity request -> (forward m/s, turn rad/s) using the robot's OWN heading estimate."""
    c, s = math.cos(yaw), math.sin(yaw)
    forward, left = c * cmd.vx + s * cmd.vy, -s * cmd.vx + c * cmd.vy
    return forward, cmd.wz + K_LATERAL * left


class Drive:
    def __init__(self, m, d):
        self.m, self.d = m, d
        act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f'm{s}{k}') for s in 'LR' for k in range(3)]
        jnt = m.actuator_trnid[act, 0]
        self.act = np.array(act)
        self.qadr, self.vadr = m.jnt_qposadr[jnt], m.jnt_dofadr[jnt]
        self.side = np.array([-1.0] * 3 + [1.0] * 3)    # left wheels slow down for a left (+) turn
        self.gyro = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, 'gyro')] + 2
        self.v = self.w = 0.0
        self._i_wheel, self._i_yaw = np.zeros(6), 0.0
        self.gyro_yaw = 0.0                              # rad, integrated since start (bias is added by rig.py)

    def set(self, v: float, w: float) -> None:
        self.v, self.w = float(np.clip(v, -MAX_V, MAX_V)), float(np.clip(w, -MAX_W, MAX_W))

    def travel(self) -> float:
        """Mean wheel travel in metres from quantised encoders."""
        ang = np.floor(self.d.qpos[self.qadr] / ENCODER_TICK) * ENCODER_TICK
        return float(ang.mean()) * WHEEL_R

    def step(self) -> None:
        """Set motor torques, then advance physics by one step."""
        d, dt = self.d, self.m.opt.timestep
        rate = float(d.sensordata[self.gyro])
        err_w = self.w - rate
        self._i_yaw = float(np.clip(self._i_yaw + KI_YAW * err_w * dt, -3.0, 3.0))
        turn = self.w + KP_YAW * err_w + self._i_yaw     # skid steering scrubs: the gyro loop finds the extra effort
        want = (self.v + self.side * turn * HALF_TRACK) / WHEEL_R
        speed = d.qvel[self.vadr]
        err = want - speed
        limit = STALL_NM * np.clip(1.0 - np.sign(err) * speed / NO_LOAD_RADS, 0.0, 1.0)
        self._i_wheel = np.clip(self._i_wheel + KI_WHEEL * err * dt, -limit, limit)
        d.ctrl[self.act] = np.clip(KP_WHEEL * err + self._i_wheel, -limit, limit)
        mujoco.mj_step(self.m, d)
        self.gyro_yaw += rate * dt
