"""What the fire and the people do while the robot works: fires grow and spread, smoke banks down, occupants who are
told to walk out do so. Shared by the live console and the headless evaluation. The brain never sees this module."""
from __future__ import annotations

import math

import mujoco
import numpy as np

import scene
import sensors

SPREAD_EVERY = 25.0
FIRE_GROW_S = 180.0    # time for a fire to reach full size (~1.8 m across, ~2x taller)
SMOKE_FILL_S = 240.0   # time for the smoke layer to come down from the ceiling to ~1 m


class World:
    """Things the IC or the fire does to the world (main thread only): fires grow and spread, smoke banks down."""

    def __init__(self, m, d, L, s: sensors.Sensors):
        self.m, self.d, self.L, self.s = m, d, L, s
        self.lights = {i: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, f'firelight{i}')
                       for i, t in enumerate(L.things) if t.kind in ('fire', 'spare')}
        self.base_diffuse = {i: np.array([1.6, 0.75, 0.15]) for i in self.lights}
        self.flames = [g for g in range(m.ngeom) if m.geom_matid[g] >= 0 and
                       (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, m.geom_matid[g]) or '').startswith('flame')]
        self.base_size = {g: m.geom_size[g].copy() for g in self.flames}
        self.base_pos = {g: m.geom_pos[g].copy() for g in self.flames}
        self.flame_thing = {g: s.geom_thing[g] for g in self.flames}
        self.char = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, 'char')
        self.bed = {}  # fire thing -> its char/ember geoms (grow with the fire)
        for i, t in enumerate(L.things):
            if t.kind in ('fire', 'spare'):
                gs = [g for g in np.where(m.geom_bodyid == s.thing_body[i])[0] if g not in self.base_size]
                self.bed[i] = {int(g): m.geom_size[g].copy() for g in gs}
        self.base_temp = dict(s.temp_by_thing)
        self.t_lit = {i: 0.0 for i, t in enumerate(L.things) if t.kind == 'fire'}
        self.smoke = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'smoke{k}') for k in range(scene.N_SMOKE)]
        self.smoke_mat = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, 'smoke')
        self.smoke_home = [self.d.mocap_pos[m.body_mocapid[b]].copy() for b in self.smoke]
        self.smoke_size = [m.geom_size[m.body_geomadr[b]].copy() for b in self.smoke]
        self.rng = np.random.default_rng(L.seed)
        self.next_spread = SPREAD_EVERY
        # awake occupants: 'stand' -> told 'walk' (along the robot's safe route) -> 'out', or 'kneel' (stay put)
        self.occ = {i: {'mode': 'stand', 'path': None, 'k': 0, 'yaw': t.yaw,
                        'mocap': m.body_mocapid[s.thing_body[i]]} for i, t in enumerate(L.things) if t.awake}
        self.evacuated = 0
        self._t_last = 0.0

    def speak(self, say: dict, robot_xy) -> int | None:
        """Robot speaker reaches the awake occupant nearest the addressed track (if within earshot)."""
        best = min(self.occ, key=lambda i: math.dist(self.s._thing_xy(i), say['xy']), default=None)
        if best is None or math.dist(self.s._thing_xy(best), say['xy']) > 1.6 or \
                math.dist(self.s._thing_xy(best), robot_xy) > 6.0 or self.occ[best]['mode'] != 'stand':
            return None
        o = self.occ[best]
        if say['kind'] == 'EVACUATE' and say['route']:
            o['mode'], o['path'], o['k'] = 'walk', [self.s._thing_xy(best)] + list(say['route']), 1
        else:
            o['mode'] = 'kneel'
        return best

    def move_people(self, t: float):
        dt, self._t_last = max(0.0, t - self._t_last), t
        for i, o in self.occ.items():
            if o['mode'] != 'walk':
                continue
            p = self.d.mocap_pos[o['mocap']]
            step = 0.5 * dt  # stooped walk in smoke
            while step > 0 and o['k'] < len(o['path']):
                tx, ty = o['path'][o['k']]
                dx, dy = tx - p[0], ty - p[1]
                dd = math.hypot(dx, dy)
                if dd <= step:
                    p[0], p[1], step, o['k'] = tx, ty, step - dd, o['k'] + 1
                else:
                    p[0] += dx / dd * step
                    p[1] += dy / dd * step
                    o['yaw'] = math.atan2(dy, dx)
                    step = 0
            q = self.d.mocap_quat[o['mocap']]
            q[:] = [math.cos(o['yaw'] / 2), 0, 0, math.sin(o['yaw'] / 2)]
            if o['k'] >= len(o['path']):  # reached the entry: handed to the crew outside
                o['mode'] = 'out'
                p[:] = [-3.0 - self.evacuated, -3.0, 0.0]
                self.evacuated += 1

    def growth(self, i: int) -> float:
        return min(1.0, max(0.0, (self.d.time - self.t_lit[i]) / FIRE_GROW_S)) if i in self.t_lit else 0.0

    def fire_at(self, xy) -> str:
        """Unscripted change: start a new fire at any point the IC / a judge clicks."""
        spare = next((i for i, t in enumerate(self.L.things) if t.kind == 'spare'
                      and self.s.temp_by_thing[i] < sensors.FIRE_MIN_C), None)
        if spare is None:
            return 'no more fires available'
        mid = self.m.body_mocapid[self.s.thing_body[spare]]
        self.d.mocap_pos[mid] = [xy[0], xy[1], 0.01]
        mujoco.mj_forward(self.m, self.d)
        return self.ignite(spare, 520.0).replace(self.L.things[spare].name, f'new fire at ({xy[0]:.1f}, {xy[1]:.1f})')

    def ignite(self, i: int, temp=450.0) -> str:
        t = self.L.things[i]
        if self.s.temp_by_thing[i] >= sensors.FIRE_MIN_C or t.kind == 'casualty':
            return ''
        self.s.ignite(i, temp)
        self.base_temp[i] = temp
        self.t_lit[i] = self.d.time
        body = self.s.thing_body[i]
        for gid in np.where(self.m.geom_bodyid == body)[0]:
            if self.m.geom_group[gid] == 4:
                self.m.geom_group[gid] = 1  # reveal flames
            elif gid not in self.base_size:
                self.m.geom_matid[gid] = self.char
        return f'{t.name} ignited ({temp:.0f} C)'

    def grow(self):
        """Fire development: hotter and wider over FIRE_GROW_S (heat the thermal camera, gas and O2 cells feel)."""
        for i in self.t_lit:
            if self.s.temp_by_thing[i] >= sensors.FIRE_MIN_C:
                self.s.temp_by_thing[i] = min(950.0, self.base_temp[i] + 350.0 * self.growth(i))
        for i, geoms in self.bed.items():
            k = 1 + 2.2 * self.growth(i)
            for g, base in geoms.items():
                self.m.geom_size[g] = base * np.array([k, k, 1.0])

    def animate(self, t: float):
        self.move_people(t)
        for i, lid in self.lights.items():
            lit = self.s.temp_by_thing[i] >= sensors.FIRE_MIN_C
            self.m.light_diffuse[lid] = lit * self.base_diffuse[i] * (1 + 1.2 * self.growth(i)) * \
                (0.7 + 0.3 * math.sin(t * 17 + i) * self.rng.random())
        for g in self.flames:  # tongues: spread out, stretch and flicker independently
            gr = self.growth(int(self.flame_thing[g]))
            spread = 1 + 3.5 * gr
            ph = g * 1.7
            fl = 0.72 + 0.18 * math.sin(t * (7 + g % 6) + ph) + 0.1 * math.sin(t * 23 + 2 * ph) \
                + 0.06 * self.rng.standard_normal()
            r, _, h = self.base_size[g]
            h2 = h * (1 + 1.1 * gr) * fl
            bp = self.base_pos[g]
            z0 = bp[2] - h * 0.8
            self.m.geom_size[g] = [r * (1 + 0.6 * gr), r * 0.8 * (1 + 0.6 * gr), max(0.05, h2)]
            self.m.geom_pos[g] = [bp[0] * spread + 0.03 * math.sin(t * 5 + ph), bp[1] * spread
                                  + 0.03 * math.cos(t * 6 + ph), z0 + h2 * 0.8]
        # smoke: hot layer under the ceiling that thickens, spreads and banks down over SMOKE_FILL_S
        age = max([t - t0 for i, t0 in self.t_lit.items() if self.s.temp_by_thing[i] >= sensors.FIRE_MIN_C] or [0.0])
        fill = self.s.smoke_fill = min(1.0, age / SMOKE_FILL_S)
        self.m.mat_rgba[self.smoke_mat][3] = 0.05 + 0.17 * fill
        fires = [self.s._thing_xy(i) for i in self.t_lit if self.s.temp_by_thing[i] >= sensors.FIRE_MIN_C]
        for k, b in enumerate(self.smoke):
            home = self.smoke_home[k]
            f = fires[k % len(fires)] if fires else (self.L.width / 2, self.L.height / 2)
            reach = 0.35 + 1.4 * fill
            p = self.d.mocap_pos[self.m.body_mocapid[b]]
            p[0] = min(max(f[0] + (home[0] - f[0]) * reach + 0.25 * math.sin(t * 0.21 + k), 0.4), self.L.width - 0.4)
            p[1] = min(max(f[1] + (home[1] - f[1]) * reach + 0.2 * math.cos(t * 0.17 + 2 * k), 0.4),
                       self.L.height - 0.4)
            p[2] = max(1.0, home[2] - 1.1 * fill)
            self.m.geom_size[self.m.body_geomadr[b]] = self.smoke_size[k] * (1 + 0.5 * fill)

    def spread(self) -> str:
        if self.d.time < self.next_spread:
            return ''
        self.next_spread += SPREAD_EVERY
        fires = [self.s._thing_xy(i) for i, T in self.s.temp_by_thing.items() if T >= sensors.FIRE_MIN_C]
        cand = [(min(math.dist(self.s._thing_xy(i), f) for f in fires), i) for i, t in enumerate(self.L.things)
                if self.s.temp_by_thing[i] < sensors.FIRE_MIN_C and t.kind != 'casualty' and t.style != 'pet'] \
            if fires else []
        reach = 1.2 + 1.6 * max([self.growth(i) for i in self.t_lit] or [0.0])
        cand = [c for c in cand if c[0] <= reach]
        return self.ignite(min(cand)[1]) if cand else ''
