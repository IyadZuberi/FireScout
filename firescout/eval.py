"""Headless evaluation: FireScout vs a wall-following firefighter search on unseen random floors.

Ground truth (Layout) is used ONLY here for scoring; the brain never sees it.
Usage: python eval.py --n 30 --workers 8
"""
from __future__ import annotations

import argparse
import math
import os
import time
from multiprocessing import Pool

import mujoco
import numpy as np

import brain as B
import detector
import drive
import rig as RIG
import scene
import sensors
import world as WORLD

CREW_DELAY_S = 150.0   # assumption: BA don + entry-control briefing before a crew enters (stated in results)
CRAWL_MPS = 0.3        # assumption: crawling wall-following search speed in zero visibility
CREW_RES = 0.25         # m, grid the crew baseline walks on
REACH_M = 1.5          # assumption: arm + tool sweep reach from the wall line
FOUND_M = 1.2          # a pin within this distance of a casualty centre counts as correct
NET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'detector_net.json')
DT = 0.1                 # s: same 10 Hz tick as the live console (a Lepton 3.5 gives about 9 frames/s)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def true_grid(L: scene.Layout, res: float = B.RES) -> np.ndarray:
    g = B.Grid(L.width, L.height, res)
    occ = np.zeros((g.rows, g.cols), np.int8)
    for x0, y0, x1, y1 in L.walls:
        n = int(max(abs(x1 - x0), abs(y1 - y0)) / (res / 4)) + 1
        for t in np.linspace(0, 1, n):
            occ[g.to_cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))] = 1
    return occ


def baseline_time(L: scene.Layout, crew_delay_s: float = CREW_DELAY_S, speed_mps: float = CRAWL_MPS):
    """Right-hand wall-following search on the true map; time until within 1 m of the first casualty."""
    cas = [t.xy for t in L.things if t.kind == 'casualty']
    if not cas:
        return None
    occ = true_grid(L, CREW_RES)
    rows, cols = occ.shape
    free = lambda c: 0 <= c[0] < rows and 0 <= c[1] < cols and occ[c] == 0
    dirs = [(0, 1), (-1, 0), (0, -1), (1, 0)]  # E, S, W, N  (clockwise -> index+1 is a right turn)
    pos = (int(L.start[1] / CREW_RES), int(L.start[0] / CREW_RES))
    h = 0
    steps = 0
    seen = set()
    touching = False  # crawl straight until a wall is found, then keep it on the right hand
    for steps in range(1, 20000):
        if not touching:
            nxt = (pos[0] + dirs[h][0], pos[1] + dirs[h][1])
            if free(nxt):
                pos = nxt
                xy = ((pos[1] + 0.5) * CREW_RES, (pos[0] + 0.5) * CREW_RES)
                if any(math.dist(xy, c) <= REACH_M for c in cas):
                    return crew_delay_s + steps * CREW_RES / speed_mps
                continue
            touching, h = True, (h - 1) % 4  # wall ahead: turn left so it is on the right
        if (pos, h) in seen:  # searched every wall reachable from the entry
            return None
        seen.add((pos, h))
        for turn in (1, 0, -1, 2):  # right, straight, left, back
            nh = (h + turn) % 4
            nxt = (pos[0] + dirs[nh][0], pos[1] + dirs[nh][1])
            if free(nxt):
                pos, h = nxt, nh
                break
        xy = ((pos[1] + 0.5) * CREW_RES, (pos[0] + 0.5) * CREW_RES)
        if any(math.dist(xy, c) <= REACH_M for c in cas):
            return crew_delay_s + steps * CREW_RES / speed_mps
    return None


TUNABLE = ('VERIFY_CONF', 'REJECT_CONF', 'PIN_CONF', 'BREATH_SAMPLES', 'BREATH_RANGE', 'VERIFY_TIMEOUT', 'SPEED')


def thermal_frame(th: np.ndarray) -> np.ndarray:
    """What the AI planner looks at in the headless run: the robot's thermal camera in false colour (RGB)."""
    import cv2
    norm = np.clip((th - 15) / 105 * 255, 0, 255).astype(np.uint8)
    return cv2.resize(cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)[:, :, ::-1], (320, 240)).copy()


def moving_score(b, people, log) -> None:
    """Record who each new pin points at, using where people are NOW (they may walk out later)."""
    for tr in b.tracker.tracks:
        if tr.state == 'pinned' and tr.id not in log:
            near = [k for k, c in enumerate(people) if math.dist(tr.xy, c) <= FOUND_M]
            log[tr.id] = near[0] if near else None


def outcome(b, c) -> str:
    """Why this casualty (brain frame) was or was not found, from the brain's final state. Scoring only."""
    near = [tr for tr in b.tracker.tracks if tr.kind == 'warm' and math.dist(tr.xy, c) <= FOUND_M]
    if any(tr.state == 'pinned' for tr in near):
        return 'found'
    if near:
        tr = max(near, key=lambda t: t.conf)
        w, h = tr.width_m, tr.height_m
        return (f'tracked:{tr.state} conf={tr.conf:.2f} breath={-1 if tr.breath is None else tr.breath:.2f} '
                f'n={tr.breath_n} tries={tr.verify_tries} size={w:.1f}x{h:.1f}')
    return 'scanned, no track' if b.grid.scanned[b.grid.to_cell(*c)] else 'never scanned'


def run_episode(seed: int, t_max: float = 180.0, params: dict | None = None, weights: list | None = None,
                dataset: bool = False, model: str = 'off', preset: str = 'care_home',
                n_casualties: int | None = None, honest: bool = True, slam: bool = True,
                net: bool = True) -> dict:
    """One unseen floor. `honest` = drifting odometry, fixed arena, no true pose/size (rig.py); False = hackathon leaks. `params` overrides agent thresholds (tuning sweeps), `weights` sets the person detector,
    `dataset` also returns warm-track features + ground-truth labels once a second (training data for detector.py)."""
    old = {k: getattr(B, k) for k in (params or {})}
    for k, v in (params or {}).items():
        if k not in TUNABLE:
            raise ValueError(f'not tunable: {k}')
        setattr(B, k, type(getattr(B, k))(v))
    try:
        return _episode(seed, t_max, weights, dataset, model, preset, n_casualties, honest, slam, net)
    finally:
        for k, v in old.items():
            setattr(B, k, v)


def _episode(seed: int, t_max: float, weights: list | None, dataset: bool, model: str = 'off',
             preset: str = 'care_home', n_casualties: int | None = None, honest: bool = True,
             slam: bool = True, net: bool = True) -> dict:
    L = scene.generate_layout(seed, preset, n_casualties)
    m, d = scene.load(L)
    s = sensors.Sensors(m, d, L, seed=seed, render_rgb=False)
    drv = drive.Drive(m, d)
    rig = RIG.Rig(s, drv, seed) if honest else None
    b = (B.Brain(RIG.ARENA_W, RIG.ARENA_H, RIG.ANCHOR, feedback_path=os.devnull) if honest
         else B.Brain(L.width, L.height, L.start, feedback_path=os.devnull))
    if honest and slam:
        b.slam = B.ScanMatcher()
    if net and os.path.exists(NET):
        b.cal.use_net(NET)
    if weights is not None:
        b.cal.w = np.array(weights, float)
    if model != 'off':   # text-only summary (no camera frame) in this headless eval
        import model_client
        b.model = model_client.make_client(model, b.sem_cfg)
        while getattr(b.model, '_loading', False):
            time.sleep(0.5)
        if getattr(b.model, 'load_error', ''):
            raise RuntimeError('model did not load: ' + b.model.load_error)   # never report a rules run as a model run
    world = WORLD.World(m, d, L, s)
    idx = [i for i, t in enumerate(L.things) if t.kind == 'casualty']
    frame = rig.to_brain if honest else (lambda c: c)   # score in the brain's own frame: drift shows up as pin error
    cas = [frame(L.things[i].xy) for i in idx]
    moved, log, rows = [False] * len(cas), {}, []
    cmd = B.Command(0, 0, 0)
    steps = int(round(DT / m.opt.timestep))
    err, hottest, ms, breach = [], 0.0, [], None
    lat, breaches, t_first, t_found, dist_m, last = [], 0, None, [None] * len(cas), 0.0, s._robot_xy()
    tick0 = time.perf_counter()
    while d.time < t_max:
        o = rig.observe(cmd.want_breath_xy) if honest else s.observe(cmd.want_breath_xy)
        if b.model is not None and b._ticks % 5 == 0:
            b.model_image = thermal_frame(o.thermal)
        cmd = b.step(o)
        lat.append(b.timings['total'])
        if b.sem_ms and (not ms or ms[-1] != b.sem_ms):
            ms.append(b.sem_ms)
        hottest = max(hottest, o.self_temp_c)
        rxy = s._robot_xy()
        world.grow()
        world.spread()
        world.animate(d.time)
        says, b.say_out = b.say_out, []
        for sy in says:
            if honest:   # the instruction was given in the brain's frame; people live in the world
                back = lambda p: (p[0] + L.start[0] - RIG.ANCHOR[0], p[1] + L.start[1] - RIG.ANCHOR[1])
                sy = {**sy, 'xy': back(sy['xy']), 'route': sy['route'] and [back(p) for p in sy['route']]}
            world.speak(sy, rxy)
        now = [frame(s._thing_xy(i)) for i in idx]
        moved = [m0 or math.dist(a, c) > 0.5 for m0, a, c in zip(moved, now, cas)]
        moving_score(b, now, log)
        if dataset and b._ticks % 10 == 0:     # training rows: the robot's own features + a true label
            for tr in b.tracker.tracks:
                near = min((math.dist(tr.xy, c) for c in now), default=99.0)
                if tr.kind == 'warm' and len(tr.hits) >= 3 and tr.seen_t == b.t and not 0.9 < near < 1.6:
                    rows.append({'id': tr.id, 'f': detector.features(tr, b.fires).round(4).tolist(), 'y': int(near <= 0.9),
                                 'old': round(b.cal.conf(tr), 4)})
        if rig is not None:
            err.append(rig.pose_error())
        dist_m, last = dist_m + math.dist(rxy, last), rxy
        if any(math.dist(rxy, f) < 0.8 for f, _ in s._fires()):
            breaches += 1
            if breach is None:   # context for debugging, from ground truth
                fi, fd = min(((i, math.dist(rxy, s._thing_xy(i))) for i, T in s.temp_by_thing.items() if T >= sensors.FIRE_MIN_C), key=lambda q: q[1])
                f = frame(s._thing_xy(fi))
                breach = dict(t=round(d.time, 1), mode=b.mode, fire=L.things[fi].kind, dist=round(fd, 2), lit_at=round(world.t_lit[fi], 1),
                              known=any(math.dist(f, k[:2]) < 1.0 for k in b.fires), upright=round(float(d.xmat[s.scout_body][8]), 2),
                              speed=round(float(np.linalg.norm(d.qvel[:2])), 2), asked=round(math.hypot(cmd.vx, cmd.vy), 2))
        if t_first is None and any(tr.state == 'pinned' and any(math.dist(tr.xy, c) <= FOUND_M for c in now)
                                   for tr in b.tracker.tracks):
            t_first = round(d.time, 1)
        for k, c in enumerate(cas):
            if t_found[k] is None and any(tr.state == 'pinned' and math.dist(tr.xy, now[k]) <= FOUND_M for tr in b.tracker.tracks):
                t_found[k] = round(d.time, 1)
        drv.set(*(rig.command(cmd) if honest else drive.to_body(cmd, s._yaw())))
        for _ in range(steps):
            drv.step()
        if model == 'local':   # real model latency is wall-clock: pace the sim to real time or goals would always be stale
            time.sleep(max(0.0, DT - (time.perf_counter() - tick0)))
        tick0 = time.perf_counter()
    pins = [tr for tr in b.tracker.tracks if tr.state == 'pinned']
    # someone who stayed put must still be pinned correctly at the end; someone who walked out counts if pinned on the way
    hit = [t_found[k] is not None if moved[k] else any(math.dist(tr.xy, c) <= FOUND_M for tr in pins) for k, c in enumerate(cas)]
    found = sum(hit)
    false_pins = sum(log.get(tr.id) is None and not any(math.dist(tr.xy, c) <= FOUND_M for c in cas) for tr in pins)
    possible = sum(tr.kind == 'warm' and tr.state in ('verify', 'candidate') and tr.conf >= 0.4
                   for tr in b.tracker.tracks)
    return dict(seed=seed, preset=preset, honest=honest, pose_err_m=None if rig is None else round(err[-1], 2),
                pose_err_mean_m=round(float(np.mean(err)), 3) if err else None, pose_err_max_m=round(max(err), 2) if err else None,
                t_first_casualty=t_first, found=found, total_casualties=len(cas),
                t_found=t_found, outcomes=['found' if h else outcome(b, c) for h, c in zip(hit, cas)], evacuated=world.evacuated,
                fires=sum(T >= sensors.FIRE_MIN_C for T in s.temp_by_thing.values()), dist_m=round(dist_m, 1), end_mode=b.mode, max_self_c=round(hottest, 1),
                false_pins=false_pins, possible=possible, heat_breaches=breaches, first_breach=breach,
                scanned_pct=round(100.0 * (b.grid.scanned & (b.grid.occ == 0)).sum() / max(1, (b.grid.occ == 0).sum()), 1),
                loop_ms_p50=round(float(np.percentile(lat, 50)), 1), loop_ms_p95=round(float(np.percentile(lat, 95)), 1),
                baseline_t=(lambda bt: None if bt is None else round(bt, 1))(baseline_time(L)),
                never_clear=not any('clear' in str(c).lower() for c in b.cards),
                guard_stops=b.guard_stops,
                model_calls=getattr(b.model, 'calls', 0), model_goals=sum(c.rule.endswith('-goal') for c in b.cards if c.kind == 'MODEL'),
                fallbacks=b.fallbacks, model_ms=round(float(np.median(ms)), 0) if ms else None,
                rows=rows if dataset else None)


def summarize(rows: list[dict]) -> str:
    with_cas = [r for r in rows if r['total_casualties'] > 0]
    tf = [r['t_first_casualty'] for r in with_cas if r['t_first_casualty'] is not None]
    tb = [r['baseline_t'] for r in with_cas if r['baseline_t'] is not None]
    found = sum(r['found'] for r in rows)
    total = sum(r['total_casualties'] for r in rows)
    pins = found + sum(r['false_pins'] for r in rows)
    rlo, rhi = wilson(found, total)
    plo, phi = wilson(found, pins)
    med = lambda v: f'{np.median(v):.0f} s (IQR {np.percentile(v, 25):.0f}-{np.percentile(v, 75):.0f})' if v else 'n/a'
    lines = [
        '# FireScout evaluation (simulation, unseen procedurally generated floors)', '',
        f'Episodes: {len(rows)} floors · {total} casualties · 180 s robot mission each.',
        f'Baseline assumptions: crew enters after **{CREW_DELAY_S:.0f} s** (BA don + entry control), '
        f'right-hand wall-following crawl at **{CRAWL_MPS} m/s** with a {REACH_M} m sweep reach '
        '(zero visibility, no thermal camera; a crew with a TIC would be faster).',
        'Ground truth is used only for scoring; the robot never sees it. These are simulated results, '
        'not real-world performance.', '',
        '| Metric | Result |', '|---|---|',
        f'| Time to first confirmed casualty, FireScout | {med(tf)} ({len(tf)}/{len(with_cas)} floors) |',
        f'| Time to first casualty, wall-following crew baseline | {med(tb)} |',
        f'| Casualty recall (confirmed pins) | {found}/{total} = {found / max(1, total):.0%} (95% CI {rlo:.0%}-{rhi:.0%}) |',
        f'| Pin precision | {found}/{pins} = {found / max(1, pins):.0%} (95% CI {plo:.0%}-{phi:.0%}) |',
        f'| Unconfirmed "POSSIBLE" casualties flagged for crew | {sum(r["possible"] for r in rows)} |',
        f'| Heat-limit breaches (robot within 0.8 m of a fire) | {sum(r["heat_breaches"] for r in rows)} ticks |',
        f'| Any card/report claiming an area is clear | {"0 (by design)" if all(r["never_clear"] for r in rows) else "VIOLATION"} |',
        f'| Thermal scan coverage (median) | {np.median([r["scanned_pct"] for r in rows]):.0f}% of mapped free space |',
        f'| Brain loop latency p50 / p95 (laptop CPU) | {np.median([r["loop_ms_p50"] for r in rows]):.1f} / '
        f'{np.median([r["loop_ms_p95"] for r in rows]):.1f} ms |', '',
        '## Per floor', '',
        '| seed | casualties | found | FireScout t (s) | baseline t (s) | false pins | possible | breaches | scanned % |',
        '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['seed']} | {r['total_casualties']} | {r['found']} | {r['t_first_casualty']} | "
                     f"{r['baseline_t']} | {r['false_pins']} | {r['possible']} | {r['heat_breaches']} | {r['scanned_pct']} |")
    return '\n'.join(lines) + '\n'


def main(n: int = 30, workers: int = 8, t_max: float = 180.0, out: str = 'results.md'):
    t0 = time.time()
    with Pool(workers) as p:
        rows = p.starmap(run_episode, [(s, t_max) for s in range(n)])
    text = summarize(sorted(rows, key=lambda r: r['seed']))
    open(out, 'w', encoding='utf-8').write(text)
    print(text)
    print(f'wall time {time.time() - t0:.0f} s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--t-max', type=float, default=180.0)
    a = ap.parse_args()
    main(a.n, a.workers, a.t_max)
