"""Honest sensing rig: what the robot actually gets, with no ground truth in the brain's inputs.

Removes three leaks that the hackathon build had:
  * pose: the brain got the TRUE pose (+2 cm noise). Now it gets wheel-encoder + gyro odometry, which drifts.
  * building size: the brain got the true width/height. Now it gets one fixed arena that fits every preset.
  * frame: the brain worked in world coordinates. Now its frame is anchored where it was switched on.

The brain still talks in its own (odometry) frame; this rig converts at the boundary only:
  observe()  true sensors -> Observation with the estimated pose
  command()  brain-frame velocity -> forward speed + turn rate (a heading error makes the robot go the wrong way)
  to_brain() ground-truth point -> brain frame, for SCORING only (the true start offset, so drift shows up as error)

Wheel slip is not modelled here: it happens in MuJoCo (drive.py). OdomModel adds calibration and MEMS gyro errors;
its numbers are assumptions, not measurements. They are knobs: change them and re-run, do not tune them to flatter a result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import drive
from brain import compose

ARENA_W, ARENA_H = 22.0, 16.0     # fits the largest preset (18 m wide, 8 m deep) wherever the robot starts in it
ANCHOR = (2.0, 8.0)               # where the robot is switched on, in the brain frame


@dataclass
class OdomModel:
    scale_sigma: float = 0.01        # per-episode wheel-radius calibration error, 1 sigma (slip comes from physics)
    yaw_bias_dps_sigma: float = 0.05 # per-episode gyro bias, deg/s, 1 sigma (about 9 deg after 180 s)
    yaw_noise_deg: float = 0.1       # heading random walk, deg per 0.05 s


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class Rig:
    def __init__(self, sensors, drv, seed: int = 0, odom: OdomModel | None = None, anchor=ANCHOR):
        self.s, self.drive = sensors, drv
        self.o = odom or OdomModel()
        self.rng = np.random.default_rng(seed + 7919)
        self.start, self.anchor = tuple(sensors.layout.start), anchor   # anchor: start point in the brain frame
        self.scale = 1.0 + float(self.rng.normal(0, self.o.scale_sigma))
        self.bias = math.radians(float(self.rng.normal(0, self.o.yaw_bias_dps_sigma)))
        self.corr = (0.0, 0.0, 0.0)   # last map correction the brain worked out from its own scans
        self._prev = (drv.travel(), drv.gyro_yaw, float(sensors.d.time))
        self.est = [anchor[0], anchor[1], sensors._yaw()]   # frame axes start aligned with the world axes

    # -- scoring helper (ground truth in, brain frame out) --
    def to_brain(self, xy) -> tuple[float, float]:
        return (xy[0] - self.start[0] + self.anchor[0], xy[1] - self.start[1] + self.anchor[1])

    def pose_error(self) -> float:
        """Current estimate vs truth in metres (diagnostic, never given to the brain)."""
        tx, ty = self.s._robot_xy()
        bx, by = self.to_brain((tx, ty))
        x, y, _ = compose(self.corr, self.est)
        return math.hypot(x - bx, y - by)

    def _integrate(self) -> None:
        travel, gyro, t = self.drive.travel(), self.drive.gyro_yaw, float(self.s.d.time)
        ptravel, pgyro, pt = self._prev
        step = (travel - ptravel) * self.scale
        dyaw = gyro - pgyro + self.bias * (t - pt) + math.radians(float(self.rng.normal(0, self.o.yaw_noise_deg * math.sqrt(max(0.0, t - pt) / 0.05))))
        mid = self.est[2] + dyaw / 2
        self.est[0] += math.cos(mid) * step
        self.est[1] += math.sin(mid) * step
        self.est[2] = wrap(self.est[2] + dyaw)
        self._prev = (travel, gyro, t)

    def observe(self, want_breath_xy=None):
        """Sensor reading with the estimated pose. `want_breath_xy` is in the BRAIN frame."""
        self._integrate()
        target = None
        if want_breath_xy is not None:
            # a radar beam is aimed relative to the robot: brain-frame offset -> robot axes -> true world
            x, y, yaw = compose(self.corr, self.est)
            rx, ry = want_breath_xy[0] - x, want_breath_xy[1] - y
            ce, se = math.cos(-yaw), math.sin(-yaw)
            vx, vy = ce * rx - se * ry, se * rx + ce * ry
            tx, ty = self.s._robot_xy()
            yt = self.s._yaw()
            target = (tx + math.cos(yt) * vx - math.sin(yt) * vy, ty + math.sin(yt) * vx + math.cos(yt) * vy)
        obs = self.s.observe(target)
        obs.pose = (self.est[0], self.est[1], self.est[2])
        return obs

    def command(self, cmd) -> tuple[float, float]:
        """Brain-frame velocity -> (forward, turn) using only the estimated heading, as on a real robot."""
        self.corr = cmd.corr
        return drive.to_body(cmd, self.est[2] + self.corr[2])
