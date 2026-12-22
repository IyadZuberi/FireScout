import math

import mujoco
import numpy as np

import drive
import rig
import scene
import sensors
from brain import Command


def world(doors=()):
    outer = [(0, 0, 12, 0), (0, 8, 12, 8), (0, 0, 0, 8), (12, 0, 12, 8)]
    L = scene.Layout(12, 8, outer, [], (2.0, 4.0), 0, doors=list(doors))
    m, d = scene.load(L)
    drv = drive.Drive(m, d)
    for _ in range(100):
        drv.step()
    return L, m, d, drv, sensors.Sensors(m, d, L, render_rgb=False)


def go(drv, v, w, seconds):
    drv.set(v, w)
    for _ in range(int(seconds / drv.m.opt.timestep)):
        drv.step()


def test_no_force_without_wheels():
    """The robot has no hidden actuator: every actuator is a wheel motor on a spin joint."""
    _, m, _, drv, _ = world()
    names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in m.actuator_trnid[:, 0]}
    assert m.nu == 6 and all(n.startswith('spin') for n in names)


def test_drives_straight_at_commanded_speed():
    _, _, _, drv, s = world()
    go(drv, 0.5, 0, 1.0)
    x0, y0 = s._robot_xy()
    go(drv, 0.5, 0, 4.0)
    x1, y1 = s._robot_xy()
    assert abs((x1 - x0) / 4.0 - 0.5) < 0.05 and abs(y1 - y0) < 0.05


def test_turns_in_place():
    _, _, _, drv, s = world()
    p0 = s._robot_xy()
    go(drv, 0, 1.0, 1.5)
    assert 1.1 < s._yaw() < 1.7
    assert math.dist(p0, s._robot_xy()) < 0.08


def test_cannot_move_sideways():
    _, _, _, drv, s = world()
    v, w = drive.to_body(Command(0.0, 0.4, 0.0), 0.0)
    assert v == 0.0 and w > 0


def test_climbs_a_door_sill():
    _, _, d, drv, s = world(doors=[(4.0, 4.0, False)])
    tilt = 0.0
    drv.set(0.4, 0)
    for _ in range(1600):
        drv.step()
        tilt = max(tilt, abs(math.degrees(math.asin(np.clip(-d.xmat[s.scout_body][6], -1, 1)))))
    assert s._robot_xy()[0] > 4.6
    assert tilt > 0.3


def test_motors_respect_torque_limit_against_a_wall():
    _, _, d, drv, s = world()
    scene.set_robot_pose(drv.m, d, 11.5, 4.0, 0.0)
    go(drv, 0.8, 0, 3.0)
    assert np.abs(d.ctrl).max() <= drive.STALL_NM + 1e-9
    assert s._robot_xy()[0] < 11.95


def test_odometry_uses_wheels_and_drifts_when_they_slip():
    _, _, d, drv, s = world()
    r = rig.Rig(s, drv, odom=rig.OdomModel(0, 0, 0))
    scene_x = s._robot_xy()[0]
    go(drv, 0.5, 0, 4.0)
    r._integrate()
    assert r.pose_error() < 0.1 and s._robot_xy()[0] > scene_x + 1.5
    go(drv, 0.0, 0, 1.0)
    drv.m.geom_friction[:, 0] = 0.02                 # ice, from rest: wheels spin, robot barely moves
    go(drv, 0.8, 0, 3.0)
    r._integrate()
    assert r.pose_error() > 0.3
