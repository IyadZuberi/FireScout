"""Noisy sensor models: the ONLY bridge between MuJoCo ground truth and the robot brain.

Real-part equivalents: FLIR Lepton 3.5 (thermal, 160x120, 57 deg HFOV), 60 GHz mmWave
radar (ranges + breathing micro-motion), electrochemical CO cell, IMU/odometry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

from scene import MESH_GROUP, SMOKE_GROUP, Layout

AMBIENT_C = 20.0
WALL_C = 22.0
SCOUT_C = 30.0
FIRE_MIN_C = 150.0
MAX_RANGE = 6.0
BREATH_RANGE = 3.0
COMMS_RANGE = 9.0
H, W = 120, 160
GEOM_T = int(mujoco.mjtObj.mjOBJ_GEOM)   # int: comparing arrays with the enum itself is ~1000x slower
SMOKE_K = 1.6                # 1/m, extinction near a fire at robot height once the smoke has fully banked down
DEPTH_OPTICAL = 2.0          # the active-IR depth camera reaches this many extinction lengths, then returns nothing
RADAR_DROP, RADAR_GHOST = 0.03, 0.01   # chance per ray of no echo / of a false nearer echo (multipath)
GAS_TAU_S = 15.0             # electrochemical cell response time
SELF_NOISE_DB = 38.0         # motors, at the robot's own microphones while driving
FIRE_NOISE_DB = 50.0         # crackle at 1 m
BREATH_DROP0, BREATH_DROP1 = 0.05, 0.15   # per-sample dropout probability at contact / at BREATH_RANGE
BREATH_PET = 0.45        # mean sample from a warm pet in the beam (weak, irregular breather)
BREATH_VIB_P = 0.10      # chance a radiator/pipe in the beam produces a breathing-like sample
BREATH_SPIKE_P, BREATH_SPIKE = 0.02, 0.35   # motion-artefact spikes


@dataclass
class Observation:
    t: float
    pose: tuple[float, float, float]
    thermal: np.ndarray
    depth: np.ndarray
    ranges: np.ndarray
    gas_ppm: float
    comms: bool
    self_temp_c: float
    battery: float
    rgb: np.ndarray | None = None
    breath: float | None = None
    o2_pct: float = 20.9
    pitch: float = 0.0   # rad, nose up (IMU)
    air_c: float = 20.0  # air temperature at the hull (thermocouple)
    voices: list = None  # [(bearing rad relative to heading, level dB)] from the 4-mic array

    def __post_init__(self):
        if self.voices is None:
            self.voices = []


class Sensors:
    def __init__(self, model, data, layout: Layout, seed: int = 0, render_rgb: bool = True):
        self.m, self.d, self.layout = model, data, layout
        self.rng = np.random.default_rng(seed)
        self.r = mujoco.Renderer(model, H, W)
        self.render_rgb = render_rgb
        self.force_comms_drop = False
        self.smoke_fill = 0.0      # 0..1, set by world.World as smoke banks down
        self._co, self._o2_now = 0.0, 20.9
        self.self_temp = 25.0
        self.battery = 1.0
        self._last_t = data.time
        self.scout_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'scout')
        self.thing_body = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'thing{i}')
                           for i in range(len(layout.things))]
        self.temp_by_thing = {i: t.temp_c for i, t in enumerate(layout.things)}
        # geom -> thing index (or -1 wall/floor, -2 scout)
        body_to_thing = {b: i for i, b in enumerate(self.thing_body)}
        gb = model.geom_bodyid
        self.geom_thing = np.array([body_to_thing.get(int(b), -2 if model.body_rootid[b] == self.scout_body else -1)
                                    for b in gb], dtype=np.int32)
        self.floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        self.cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'thermal')
        self.vopt = mujoco.MjvOption()
        self.vopt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0  # sensor sees the world, not debug rays
        self.vopt_rgb = mujoco.MjvOption()
        self.vopt_rgb.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        self.vopt.geomgroup[SMOKE_GROUP] = 0  # long-wave IR sees through smoke; the RGB camera does not
        self.vopt.geomgroup[3] = 1            # thermal/depth: cheap box colliders instead of detailed meshes
        self.vopt.geomgroup[MESH_GROUP] = 0
        self.vopt_rgb.geomgroup[MESH_GROUP] = 1
        self.ray_groups = np.array([1, 0, 0, 1, 0, 0], np.uint8)  # walls/people/debris + box colliders
        self.los_groups = np.array([1, 0, 0, 1, 1, 1], np.uint8)  # everything except wheels, flames and smoke
        fy = (H / 2) / math.tan(math.radians(model.cam_fovy[self.cam]) / 2)
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        self._ray_cam = np.stack([(u - W / 2) / fy, -(v - H / 2) / fy, -np.ones_like(u)], -1)  # per-pixel, z=-1

    # -- ground-truth helpers (never exported to the brain) --
    def ignite(self, i: int, temp_c: float = 450.0) -> None:
        self.temp_by_thing[i] = temp_c

    def _thing_xy(self, i):
        p = self.d.xpos[self.thing_body[i]]
        return float(p[0]), float(p[1])

    def _fires(self):
        return [(self._thing_xy(i), T) for i, T in self.temp_by_thing.items() if T >= FIRE_MIN_C]

    def _robot_xy(self):
        p = self.d.xpos[self.scout_body]
        return float(p[0]), float(p[1])

    def _yaw(self):
        q = self.d.xquat[self.scout_body]
        return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))

    # -- sensor channels --
    def _geom_temps(self):
        lut = np.full(self.m.ngeom + 1, WALL_C, dtype=np.float32)  # last slot = background
        for g, ti in enumerate(self.geom_thing):
            lut[g] = self.temp_by_thing[ti] if ti >= 0 else (SCOUT_C if ti == -2 else WALL_C)
        lut[self.floor_geom] = AMBIENT_C
        lut[-1] = AMBIENT_C
        return lut

    def _ids_and_depth(self):
        """Geom id per pixel (-1 = background) + metric depth from ONE render of the current scene. Same maths as
        mujoco.Renderer's segmentation and depth modes, which would draw the scene twice."""
        r = self.r
        flags = r.scene.flags.copy()
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = 1
        r.scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 1
        if r._gl_context:
            r._gl_context.make_current()
        rgb, z = np.empty((H, W, 3), np.uint8), np.empty((H, W), np.float32)
        mujoco.mjr_render(r._rect, r.scene, r._mjr_context)
        mujoco.mjr_readPixels(rgb, z, r._rect, r._mjr_context)
        r.scene.flags[:] = flags
        seg = rgb[..., 0].astype(np.int64) | rgb[..., 1].astype(np.int64) << 8 | rgb[..., 2].astype(np.int64) << 16
        lut = np.full(r.scene.ngeom + 1, -1, np.int64)
        for g in r.scene.geoms[:r.scene.ngeom]:
            if g.segid != -1 and g.objtype == GEOM_T:
                lut[g.segid + 1] = g.objid
        near = np.float32(self.m.vis.map.znear * self.m.stat.extent)
        far = np.float32(self.m.vis.map.zfar * self.m.stat.extent)
        cc = np.float32(0.5) * ((far + near) / (far - near)) - np.float32(0.5)
        dd = far * near / (far - near)
        depth = (dd / (z.astype(np.float64) + cc)).astype(np.float32)
        ids = lut[seg]
        return (np.flipud(ids), np.flipud(depth)) if r._gl_context else (ids, depth)

    def _thermal_and_depth(self):
        r = self.r
        r.update_scene(self.d, self.cam, scene_option=self.vopt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0  # no mirror images of fires on the floor
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        ids, depth = self._ids_and_depth()
        depth = (depth * (1 + self.rng.normal(0, 0.01, depth.shape))).astype(np.float32)   # assumed 1% range noise
        thermal = self._geom_temps()[ids]
        # surfaces that are not people/objects (walls, floor, furniture) take the local heat field
        surface = np.where(ids >= 0, self.geom_thing[np.clip(ids, 0, None)] < 0, True)
        pts = self.d.cam_xpos[self.cam] + (self._ray_cam * depth[..., None]) @ self.d.cam_xmat[self.cam].reshape(3, 3).T
        thermal = np.where(surface, np.maximum(thermal, self._heat_field(pts)), thermal)
        depth = np.where(depth > self.depth_reach(), np.nan, depth)   # smoke: no return, long-wave thermal is unaffected
        thermal = np.minimum(thermal, 450.0)  # Lepton 3.5 saturates at ~450 C (low-gain scene range)
        thermal = cv2.GaussianBlur(thermal.astype(np.float32), (5, 5), 0)
        thermal = (thermal + self.rng.normal(0, 0.5, thermal.shape)).astype(np.float32)
        return thermal, depth

    def depth_reach(self) -> float:
        """Metres the depth camera can see through the smoke here. Engineered model, not CFD."""
        near = min((math.dist(self._robot_xy(), f) for f, _ in self._fires()), default=99.0)
        k = 0.1 + SMOKE_K * self.smoke_fill ** 1.5 * math.exp(-near / 8.0)
        return DEPTH_OPTICAL / k

    def _heat_field(self, pts: np.ndarray) -> np.ndarray:
        """Surface temperature near fires: radiant/convective falloff + hot gas layer under the ceiling."""
        field = np.full(pts.shape[:-1], AMBIENT_C, np.float32)
        for (fx, fy), T in self._fires():
            dT = T - AMBIENT_C
            d = np.sqrt((pts[..., 0] - fx) ** 2 + (pts[..., 1] - fy) ** 2 + (pts[..., 2] - 0.5) ** 2)
            dxy = np.hypot(pts[..., 0] - fx, pts[..., 1] - fy)
            layer = np.clip((pts[..., 2] - 1.2) / 1.2, 0, 1)
            field += 0.25 * dT * np.exp(-d / 0.5) + 0.08 * dT * np.exp(-dxy / 2.5) * layer
        return field

    def _rgb(self):
        self.r.update_scene(self.d, self.cam, scene_option=self.vopt_rgb)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        return self.r.render().copy()

    def _ranges(self):
        """60 GHz radar ring: 36 rays at 10 deg, 0.14 m high, walls/furniture colliders/people (not meshes/smoke)."""
        x, y = self._robot_xy()
        a = self._yaw() + np.radians(np.arange(36) * 10.0)
        vec = np.stack([np.cos(a), np.sin(a), np.zeros(36)], 1).ravel()
        gid = np.zeros(36, np.int32)
        dist = np.zeros(36, np.float64)
        mujoco.mj_multiRay(self.m, self.d, np.array([x, y, 0.14]), vec, self.ray_groups, 1, self.scout_body,
                           gid, dist, None, 36, MAX_RANGE)
        raw = dist.astype(np.float32)
        raw = np.where((raw < 0) | (raw > MAX_RANGE), MAX_RANGE, raw)
        noisy = raw + self.rng.normal(0, 0.05, 36)
        u = self.rng.random(36)
        noisy = np.where(u < RADAR_DROP, MAX_RANGE, noisy)
        ghost = (u > 1 - RADAR_GHOST) & (raw > 1.0)
        noisy = np.where(ghost, self.rng.uniform(0.5, 1.0, 36) * raw, noisy)
        return np.clip(noisy, 0.05, MAX_RANGE).astype(np.float32)

    def _gas(self, xy):
        co = sum(2000.0 * math.exp(-math.dist(xy, f) / 2.0) for f, _ in self._fires())
        return max(0.0, co + float(self.rng.normal(0, 20)))

    def _o2(self, xy):
        """Electrochemical O2 cell: combustion depletes oxygen near the fire seat (clean air 20.9%)."""
        dep = sum(min(1.0, (T - AMBIENT_C) / 600) * 4.0 * math.exp(-math.dist(xy, f) / 1.5) for f, T in self._fires())
        return float(np.clip(20.9 - dep + self.rng.normal(0, 0.05), 10.0, 20.95))

    def _voices(self, xy):
        """Responsive casualties shout ~2 s in every 7 s. 70 dB at 1 m, spherical spreading, -12 dB through walls;
        the mic array reports bearing (+/-0.15 rad noise) relative to the robot heading when level > 30 dB."""
        out = []
        t = float(self.d.time)
        moving = float(np.linalg.norm(self.d.qvel[:2])) > 0.1
        noise = 10 * math.log10(1 + (10 ** (SELF_NOISE_DB / 10) if moving else 0)
                                + sum(10 ** ((FIRE_NOISE_DB - 20 * math.log10(max(0.5, math.dist(xy, f)))) / 10)
                                      for f, _ in self._fires()))
        for i, th in enumerate(self.layout.things):
            if th.kind != 'casualty' or not th.responsive or (t + 2.3 * i) % 7.0 >= 2.0:
                continue
            p = self._thing_xy(i)
            if p[0] < 0 or p[1] < 0:      # already walked out and handed to the crew: no longer in the building
                continue
            dist = max(0.3, math.dist(xy, p))
            db = 70.0 - 20 * math.log10(dist) - (0.0 if self._los(xy, p) else 12.0) + float(self.rng.normal(0, 1))
            if db > max(30.0, noise):
                b = math.atan2(p[1] - xy[1], p[0] - xy[0]) - self._yaw() + float(self.rng.normal(0, 0.15))
                out.append((math.atan2(math.sin(b), math.cos(b)), db))
        return out

    def _los(self, a, b, z: float = 0.15):
        """True if nothing but the target thing / free space lies between a and b."""
        pnt = np.array([a[0], a[1], z])
        vec = np.array([b[0] - a[0], b[1] - a[1], 0.0])
        dist = float(np.linalg.norm(vec))
        if dist < 1e-6:
            return True
        gid = np.array([-1], dtype=np.int32)
        hit = mujoco.mj_ray(self.m, self.d, pnt, vec / dist, self.los_groups, 1, self.scout_body, gid)
        return hit < 0 or hit >= dist - 0.6 or self.geom_thing[gid[0]] >= 0

    def _breath(self, target):
        """One 60 GHz micro-motion sample (0..1) for a beam aimed at `target` (true world xy).
        People breathe (amplitude falls with range, with random dropouts); a warm pet looks like a weak, irregular
        breather; radiators/pipes add vibration clutter; any sample may carry a motion-artefact spike.
        The constants are modelling assumptions (see the BREATH_* knobs), not measurements."""
        rxy = self._robot_xy()
        tgt = np.array(target)
        person_rng, best_other = None, 0.0
        for i, t in enumerate(self.layout.things):
            if t.breathing:
                mode = 'person'
            elif t.kind == 'decoy' and t.style in ('pet', 'radiator', 'pipe'):
                mode = 'pet' if t.style == 'pet' else 'vib'
            else:
                continue
            # body = 1.7 m segment along its yaw; the radar beam (0.8 m footprint) must land on some part of it
            c = np.array(self._thing_xy(i))
            ax = (0.0 if (t.awake or mode != 'person') else 0.85) * np.array([math.cos(t.yaw), math.sin(t.yaw)])
            k = float(np.clip(np.dot(tgt - c, ax) / max(1e-9, np.dot(ax, ax)), -1, 1))
            if np.linalg.norm(tgt - (c + k * ax)) > 0.8:
                continue
            r = np.array(rxy)
            kr = float(np.clip(np.dot(r - c, ax) / max(1e-9, np.dot(ax, ax)), -1, 1))
            near_pt = tuple(c + kr * ax)  # closest body point to the robot
            dist = math.dist(rxy, near_pt)
            if dist > BREATH_RANGE or not (self._los(rxy, near_pt, 0.15) or self._los(rxy, near_pt, 0.3)):
                continue
            if mode == 'person':
                person_rng = dist if person_rng is None else min(person_rng, dist)
            elif mode == 'pet':
                best_other = max(best_other, BREATH_PET * (1.0 - 0.3 * dist / BREATH_RANGE))
            elif self.rng.random() < BREATH_VIB_P:
                best_other = max(best_other, 0.5)
        base = 0.10
        if person_rng is not None:
            # micro-Doppler amplitude falls with range (0.85 at contact -> ~0.60 at the limit); dropouts get likelier too
            if self.rng.random() >= BREATH_DROP0 + (BREATH_DROP1 - BREATH_DROP0) * person_rng / BREATH_RANGE:
                base = 0.85 * (1.0 - 0.3 * person_rng / BREATH_RANGE)
        base = max(base, best_other)
        if self.rng.random() < BREATH_SPIKE_P:
            base += BREATH_SPIKE
        return float(np.clip(base + self.rng.normal(0, 0.05), 0, 1))

    def observe(self, want_breath_xy: tuple[float, float] | None = None) -> Observation:
        dt = max(0.0, self.d.time - self._last_t)
        self._last_t = self.d.time
        xy = self._robot_xy()
        t_local = AMBIENT_C + sum((T - AMBIENT_C) * math.exp(-math.dist(xy, f) / 0.8) for f, T in self._fires())
        self.self_temp += dt * 0.05 * (t_local - self.self_temp)
        self.battery = max(0.0, self.battery - dt / 600.0)
        lag = 1.0 - math.exp(-dt / GAS_TAU_S) if dt > 0 else 1.0
        self._co += lag * (self._gas(xy) - self._co)
        self._o2_now += lag * (self._o2(xy) - self._o2_now)
        thermal, depth = self._thermal_and_depth()
        pose = (xy[0] + float(self.rng.normal(0, 0.02)), xy[1] + float(self.rng.normal(0, 0.02)),
                self._yaw() + float(self.rng.normal(0, 0.01)))
        reach = COMMS_RANGE - (0.0 if self._los(xy, self.layout.start, 0.3) else 2.0)
        comms = not self.force_comms_drop and math.dist(xy, self.layout.start) <= reach
        return Observation(
            t=float(self.d.time), pose=pose, thermal=thermal, depth=depth, ranges=self._ranges(),
            gas_ppm=self._co, air_c=t_local + float(self.rng.normal(0, 1)), comms=comms, self_temp_c=self.self_temp, battery=self.battery,
            rgb=self._rgb() if self.render_rgb else None,
            breath=self._breath(want_breath_xy) if want_breath_xy is not None else None,
            pitch=math.asin(float(np.clip(self.d.xmat[self.scout_body][6], -1, 1))) + float(self.rng.normal(0, 0.005)),
            o2_pct=self._o2_now, voices=self._voices(xy))
