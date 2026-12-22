"""Honest sensing rig: what the robot actually gets, with no ground truth in the brain's inputs.

Removes three leaks that the hackathon build had:
  * pose: the brain got the TRUE pose (+2 cm noise). Now it gets dead-reckoned odometry that drifts.
  * building size: the brain got the true width/height. Now it gets one fixed arena that fits every preset.
  * frame: the brain worked in world coordinates. Now its frame is anchored where it was switched on.

The brain still talks in its own (odometry) frame; this rig converts at the boundary only:
  observe()  true sensors -> Observation with the estimated pose
  command()  brain-frame velocity -> world-frame actuator command (a heading error makes the robot go the wrong way)
  to_brain() ground-truth point -> brain frame, for SCORING only (the true start offset, so drift shows up as error)

OdomModel numbers are assumptions for a small tracked robot on a hard floor (track slip + MEMS gyro), not
measurements. They are knobs: change them and re-run, do not tune them to flatter a result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ARENA_W, ARENA_H = 22.0, 16.0     # fits the largest preset (18 m wide, 8 m deep) wherever the robot starts in it
ANCHOR = (2.0, 8.0)               # where the robot is switched on, in the brain frame


@dataclass
class OdomModel:
    scale_sigma: float = 0.03        # per-episode distance scale error (track slip), 1 sigma
    noise_frac: float = 0.01         # per-step random error, as a fraction of the step length
    yaw_bias_dps_sigma: float = 0.05 # per-episode gyro bias, deg/s, 1 sigma (about 9 deg after 180 s)
    yaw_noise_deg: float = 0.1       # per-step heading noise, deg


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class Rig:
    def __init__(self, sensors, seed: int = 0, odom: OdomModel | None = None):
        self.s = sensors
        self.o = odom or OdomModel()
        self.rng = np.random.default_rng(seed + 7919)
        self.start = tuple(sensors.layout.start)
        self.scale = 1.0 + float(self.rng.normal(0, self.o.scale_sigma))
        self.bias = math.radians(float(self.rng.normal(0, self.o.yaw_bias_dps_sigma)))
        x, y = sensors._robot_xy()
        self._prev = (x, y, sensors._yaw(), float(sensors.d.time))
        self.est = [ANCHOR[0], ANCHOR[1], self._prev[2]]   # frame axes start aligned with the world axes

    # -- scoring helper (ground truth in, brain frame out) --
    def to_brain(self, xy) -> tuple[float, float]:
        return (xy[0] - self.start[0] + ANCHOR[0], xy[1] - self.start[1] + ANCHOR[1])

    def pose_error(self) -> float:
        """Current estimate vs truth in metres (diagnostic, never given to the brain)."""
        tx, ty = self.s._robot_xy()
        bx, by = self.to_brain((tx, ty))
        return math.hypot(self.est[0] - bx, self.est[1] - by)

    def _integrate(self) -> None:
        px, py, pyaw, pt = self._prev
        x, y = self.s._robot_xy()
        yaw, t = self.s._yaw(), float(self.s.d.time)
        dx, dy, dt = x - px, y - py, max(0.0, t - pt)
        c, s_ = math.cos(pyaw), math.sin(pyaw)
        bx, by = c * dx + s_ * dy, -s_ * dx + c * dy          # step in the robot's own axes
        mag = math.hypot(bx, by)
        bx = bx * self.scale + float(self.rng.normal(0, self.o.noise_frac * mag))
        by = by * self.scale + float(self.rng.normal(0, self.o.noise_frac * mag))
        dyaw = wrap(yaw - pyaw) + self.bias * dt + math.radians(float(self.rng.normal(0, self.o.yaw_noise_deg)))
        mid = self.est[2] + dyaw / 2
        self.est[0] += math.cos(mid) * bx - math.sin(mid) * by
        self.est[1] += math.sin(mid) * bx + math.cos(mid) * by
        self.est[2] = wrap(self.est[2] + dyaw)
        self._prev = (x, y, yaw, t)

    def observe(self, want_breath_xy=None):
        """Sensor reading with the estimated pose. `want_breath_xy` is in the BRAIN frame."""
        self._integrate()
        target = None
        if want_breath_xy is not None:
            # a radar beam is aimed relative to the robot: brain-frame offset -> robot axes -> true world
            rx, ry = want_breath_xy[0] - self.est[0], want_breath_xy[1] - self.est[1]
            ce, se = math.cos(-self.est[2]), math.sin(-self.est[2])
            vx, vy = ce * rx - se * ry, se * rx + ce * ry
            tx, ty = self.s._robot_xy()
            yt = self.s._yaw()
            target = (tx + math.cos(yt) * vx - math.sin(yt) * vy, ty + math.sin(yt) * vx + math.cos(yt) * vy)
        obs = self.s.observe(target)
        obs.pose = (self.est[0], self.est[1], self.est[2])
        return obs

    def command(self, cmd) -> tuple[float, float, float]:
        """Brain-frame velocity -> actuator command in world axes."""
        d = wrap(self.s._yaw() - self.est[2])   # heading error: brain's idea of 'east' is rotated by d in the world
        c, s_ = math.cos(d), math.sin(d)
        return (c * cmd.vx - s_ * cmd.vy, s_ * cmd.vx + c * cmd.vy, cmd.wz)
