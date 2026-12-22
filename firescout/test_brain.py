import math

import numpy as np

from brain import RES, Grid, astar, cost_map, frontiers, integrate_ranges, rescue_route

K = int(0.25 / RES)   # cells per 0.25 m


# ---------------- Task 3: map + planners

def open_grid(w=4, h=4):
    g = Grid(w, h)
    g.occ[:] = 0
    return g


def test_astar_avoids_no_go():
    g = open_grid()
    g.heat[6 * K:10 * K, 0:12 * K] = 600  # hot band with a gap on the right (x 3..4 m)
    c = cost_map(g)
    p = astar(c, g.to_cell(0.5, 0.5), g.to_cell(0.5, 3.5))
    assert p is not None and all(np.isfinite(c[i, j]) for i, j in p)
    assert max(j for _, j in p) >= 12 * K  # went through the gap


def test_astar_none_when_fully_blocked():
    g = open_grid()
    g.heat[6 * K:10 * K, :] = 600
    assert astar(cost_map(g), g.to_cell(0.5, 0.5), g.to_cell(0.5, 3.5)) is None


def test_fire_cell_itself_is_no_go():
    g = open_grid()
    g.heat[8, 8] = 600  # a single small fire blob
    assert not np.isfinite(cost_map(g)[8, 8])


def test_integrate_ranges_marks_wall():
    g = Grid(6, 6)
    r = np.full(36, 6.0)
    r[0] = 2.0  # ray 0 points along robot heading (+x)
    integrate_ranges(g, (1.0, 3.0, 0.0), r)
    assert g.occ[g.to_cell(3.0, 3.0)] == 1
    assert g.occ[g.to_cell(2.0, 3.0)] == 0


def test_frontiers_found_at_known_unknown_border():
    g = Grid(4, 4)
    g.occ[0:4, 0:4] = 0
    f = frontiers(g)
    assert f and all(i <= 3 and j <= 3 for i, j in f)


def test_rescue_route_orders_targets():
    g = open_grid(8, 4)
    c = cost_map(g)
    start = g.to_cell(0.5, 2.0)
    near, far = g.to_cell(3.0, 2.0), g.to_cell(7.0, 2.0)
    order, path = rescue_route(c, start, [far, near])
    assert order == [1, 0] and path[0] == start and path[-1] == far


# ---------------- Task 4: perception
from collections import deque

from brain import Blob, Calibrator, Track, Tracker, detect_blobs


def test_detect_fire_and_warm_blob_projection():
    th = np.full((120, 160), 20, np.float32)
    th[50:70, 70:90] = 500
    th[60:66, 10:40] = 36
    dp = np.full((120, 160), 3.0, np.float32)
    bs = detect_blobs(th, dp, (0.0, 0.0, 0.0))
    fire = [b for b in bs if b.kind == 'fire'][0]
    assert abs(fire.xy[0] - 3.3) < 0.2 and abs(fire.xy[1]) < 0.2  # near surface 3.0 m + 0.3 m to seat centre
    warm = [b for b in bs if b.kind == 'warm'][0]
    assert warm.xy[1] > 0  # left of image => +y
    assert warm.width_m > warm.height_m


def test_blob_at_edge_is_finite():
    th = np.full((120, 160), 20, np.float32)
    th[0:10, 150:160] = 36
    bs = detect_blobs(th, np.full((120, 160), 2.0, np.float32), (1, 1, 0))
    assert bs and all(np.isfinite(b.xy).all() for b in bs)


def test_blob_with_no_depth_is_skipped():
    th = np.full((120, 160), 20, np.float32)
    th[40:60, 40:60] = 36
    assert detect_blobs(th, np.full((120, 160), np.inf, np.float32), (0, 0, 0)) == []


def test_decoy_scores_below_casualty():
    cal = Calibrator()
    cas = Track(1, 'warm', (0, 0), deque([36] * 5), deque([True] * 5), 1.7, 0.4, breath=0.85)
    rad = Track(2, 'warm', (1, 0), deque([50] * 5), deque([True] * 5), 1.0, 0.6, breath=0.1)
    assert cal.conf(cas) >= 0.8 > 0.4 > cal.conf(rad)


def test_feedback_lowers_similar_track(tmp_path):
    cal = Calibrator(path=str(tmp_path / 'fb.jsonl'))
    t = Track(3, 'warm', (0, 0), deque([38] * 5), deque([True] * 5), 0.4, 0.3)
    before = cal.conf(t)
    cal.update(t, False)
    assert cal.conf(t) < before
    assert (tmp_path / 'fb.jsonl').read_text().count('\n') == 1


def test_tracker_associates_and_counts_misses():
    tr = Tracker()
    b = Blob('warm', (2.0, 0.0), 36.0, 1.7, 0.4)
    tr.update([b], 0.0, (0, 0, 0))
    tracks = tr.update([Blob('warm', (2.3, 0.1), 36.0, 1.7, 0.4)], 0.05, (0, 0, 0))
    assert len(tracks) == 1 and list(tracks[0].hits) == [True, True]
    tracks = tr.update([], 0.1, (0, 0, 0))  # still in view, not seen -> miss
    assert list(tracks[0].hits) == [True, True, False]
    tracks = tr.update([], 0.15, (0, 0, math.pi))  # looking away -> no miss recorded
    assert len(tracks[0].hits) == 3


# ---------------- Task 5: brain loop
from brain import Brain, Card, Command
from sensors import Observation


def obs(**kw):
    base = dict(t=0.0, pose=(0.6, 4.0, 0.0), thermal=np.full((120, 160), 20, np.float32),
                depth=np.full((120, 160), 5.0, np.float32), ranges=np.full(36, 6.0, np.float32),
                gas_ppm=0.0, comms=True, self_temp_c=25.0, battery=1.0)
    base.update(kw)
    return Observation(**base)


def person_frame():
    th = np.full((120, 160), 20, np.float32)
    th[60:66, 20:140] = 36  # wide, low warm blob straight ahead
    return th, np.full((120, 160), 2.0, np.float32)


def test_card_format():
    c = Card(34.0, 'REPLAN', 'thermal', 'C2=310°C(.92)>250', 'old 6.1m→new 10.3m (+10s)', 'heat-no-go')
    assert str(c).startswith('[00:34] REPLAN trigger=thermal C2=310')
    assert str(c).endswith('| rule=heat-no-go')


def test_retreat_when_self_hot():
    b = Brain(12, 8, (0.6, 4.0))
    b.step(obs(self_temp_c=65))
    assert b.mode == 'RETREAT' and b.cards[-1].kind == 'RETREAT'


def test_retreat_when_fire_dragged_onto_robot():
    b = Brain(12, 8, (2.0, 4.0))
    b.step(obs(pose=(2.0, 4.0, 0.0)))
    i, j = b.grid.to_cell(2.0, 4.0)
    b.grid.heat[i - K:i + 2 * K, j - K:j + 2 * K] = 600
    b.step(obs(t=0.05, pose=(2.0, 4.0, 0.0)))
    assert b.mode == 'RETREAT'


def test_hold_not_crash_when_all_blocked():
    b = Brain(4, 4, (0.5, 0.5))
    b.grid.occ[:] = 0
    b.grid.heat[8 * K:, :] = 600  # cool pocket rows 0-7 (y<2 m), rest no-go, no frontiers
    b.grid.scanned[:] = True  # already looked at everything reachable
    for k in range(21):  # 1 s grace before HOLD
        cmd = b.step(obs(t=k * 0.05, pose=(0.5, 0.5, 0)))
    assert b.mode == 'HOLD' and b.cards[-1].kind == 'HOLD'
    assert abs(cmd.vx) < 1e-6 and abs(cmd.vy) < 1e-6


def test_no_card_says_clear():
    b = Brain(12, 8, (0.6, 4.0))
    for k in range(50):
        b.step(obs(t=k * 0.05))
    assert not any('clear' in str(c).lower() for c in b.cards)


def test_comms_loss_queues_and_continues():
    b = Brain(12, 8, (0.6, 4.0))
    cmd = b.step(obs(comms=False))
    assert b.mode == 'EXPLORE' and b.outbox and b.cards[-1].kind == 'COMMS'
    assert abs(cmd.vx) + abs(cmd.vy) + abs(cmd.wz) > 0   # driving or turning to look


def test_verify_requests_breath_then_pins():
    b = Brain(12, 8, (2.0, 4.0))
    th, dp = person_frame()
    cmd = None
    for k in range(4):
        cmd = b.step(obs(t=k * 0.05, pose=(2.0, 4.0, 0.0), thermal=th, depth=dp))
    assert b.mode == 'VERIFY' and cmd.want_breath_xy is not None
    for k in range(45):  # radar breathing samples
        b.step(obs(t=0.25 + k * 0.05, pose=(2.0, 4.0, 0.0), thermal=th, depth=dp, breath=0.9))
    assert any(c.kind == 'PIN' for c in b.cards)
    assert any(tr.state == 'pinned' for tr in b.tracker.tracks)


def test_no_breath_keeps_possible_not_dropped():
    b = Brain(12, 8, (2.0, 4.0))
    th, dp = person_frame()
    for k in range(4):
        b.step(obs(t=k * 0.05, pose=(2.0, 4.0, 0.0), thermal=th, depth=dp))
    for k in range(41):
        b.step(obs(t=0.25 + k * 0.05, pose=(2.0, 4.0, 0.0), thermal=th, depth=dp, breath=0.1))
    tr = [t for t in b.tracker.tracks if t.kind == 'warm'][0]
    assert tr.state in ('candidate', 'verify') and tr.verify_tries == 1  # kept, re-checked from another angle
    assert any(c.kind == 'POSSIBLE' and 'another angle' in c.change for c in b.cards)
    assert b._near(tr.xy, b._dist, avoid=tr.verify_from) is None or         math.dist(b.grid.to_world(*b._near(tr.xy, b._dist, avoid=tr.verify_from)), tr.verify_from) > 1.2


# ---------------- Task 9: should-tier
def test_gas_raises_cost():
    g = open_grid()
    base = cost_map(g)[8, 8]
    g.gas[8, 8] = 1000
    assert cost_map(g)[8, 8] > base + 1.5


def test_comms_lost_from_start_returns_when_done():
    b = Brain(4, 4, (0.5, 0.5))
    b.grid.occ[:] = 0
    b.grid.scanned[:] = True
    b.step(obs(pose=(0.5, 0.5, 0.0)))  # in radio range here -> last good comms cell
    for k in range(25):  # moved away, radio lost, nothing left to explore
        b.step(obs(t=0.05 * (k + 1), pose=(3.0, 3.0, 0.0), comms=False))
    assert b.mode == 'RETURN_COMMS' and b.outbox
    assert any(c.kind == 'COMMS' and 'returning' in c.change for c in b.cards)


def test_ic_feedback_rejects_and_logs(tmp_path):
    b = Brain(12, 8, (2.0, 4.0), feedback_path=str(tmp_path / 'fb.jsonl'))
    th, dp = person_frame()
    for k in range(3):
        b.step(obs(t=k * 0.05, pose=(2.0, 4.0, 0.0), thermal=th, depth=dp))
    tr = [t for t in b.tracker.tracks if t.kind == 'warm'][0]
    b.feedback(tr.id, False)
    assert tr.state == 'rejected' and b.cards[-1].kind == 'LEARN'
    assert (tmp_path / 'fb.jsonl').exists()


# ---------------------------------------------------------------- smart search + IC control
def test_voice_steers_search_toward_bearing():
    b = Brain(12, 8, (6.0, 4.0))
    b.step(obs(pose=(6.0, 4.0, 0.0)))
    b.step(obs(t=0.1, pose=(6.0, 4.0, 0.0), voices=[(math.pi / 2, 50.0)]))  # shout from the robot's left = north
    assert any(c.kind == 'HEAR' for c in b.cards)
    gx, gy = b.grid.to_world(*b.goal)
    assert abs(math.atan2(gy - 4.0, gx - 6.0) - math.pi / 2) < math.radians(30)  # heading for the voice


def test_voice_marks_track_responsive():
    b = Brain(12, 8, (2.0, 4.0))
    th, dp = person_frame()
    for k in range(4):
        b.step(obs(t=k * 0.05, pose=(2.0, 4.0, 0.0), thermal=th, depth=dp, voices=[(0.05, 55.0)]))
    assert any(tr.responsive for tr in b.tracker.tracks if tr.kind == 'warm')


def test_ic_stop_resume_recall():
    b = Brain(12, 8, (1.0, 4.0))
    b.grid.occ[:] = 0
    b.ic('STOP')
    cmd = b.step(obs(pose=(6.0, 4.0, math.pi)))
    assert b.mode == 'IC_STOP' and abs(cmd.vx) + abs(cmd.vy) < 1e-6 and b.cards[-1].kind == 'IC'
    b.ic('RECALL')
    b.step(obs(t=0.1, pose=(6.0, 4.0, math.pi)))
    assert b.mode == 'RECALL' and b.goal == b.start_cell
    b.step(obs(t=0.2, pose=(6.0, 4.0, math.pi), self_temp_c=70))  # safety gate beats any IC order
    assert b.mode == 'RETREAT'


def test_ic_search_area_restricts_goal():
    b = Brain(12, 8, (6.0, 4.0))
    b.ic('SEARCH', area=(9.0, 0.0, 12.0, 3.0))
    b.step(obs(pose=(6.0, 4.0, 0.0)))
    gx, gy = b.grid.to_world(*b.goal)
    assert 9.0 <= gx <= 12.0 and 0.0 <= gy <= 3.0


def _pinned(b, xy, responsive):
    tr = Track(len(b.tracker.tracks) + 1, 'warm', xy, deque([36.0]), deque([True]), 1.7, 0.3,
               breath=0.9, conf=0.9, state='pinned', responsive=responsive)
    b.tracker.tracks.append(tr)
    return tr


def test_priority_unresponsive_or_near_fire_is_p1():
    b = Brain(12, 8, (1.0, 4.0))
    b.fires = [(10.0, 6.0, 600.0)]
    near = _pinned(b, (9.0, 6.0), responsive=True)
    calm = _pinned(b, (3.0, 2.0), responsive=True)
    limp = _pinned(b, (3.0, 6.0), responsive=False)
    assert b.priority(near)[0] == 'P1' and b.priority(limp)[0] == 'P1' and b.priority(calm)[0] == 'P2'
    assert b.priority(near)[1] > b.priority(calm)[1]


def test_rescue_route_visits_highest_priority_first():
    b = Brain(12, 8, (1.0, 4.0))
    b.grid.occ[:] = 0
    b.fires = [(10.0, 6.0, 600.0)]
    _pinned(b, (3.0, 4.0), responsive=True)   # close but low priority
    hi = _pinned(b, (9.0, 6.0), responsive=False)
    b.step(obs(pose=(1.0, 4.0, 0.0)))
    first = b.rescue[0][0]
    assert b.rescue_order[first].id == hi.id


def test_adaptive_speed_fast_when_known_and_cool_slow_near_heat():
    b = Brain(12, 8, (1.0, 4.0))
    b.grid.occ[:] = 0
    b.grid.scanned[:] = True
    b.ic('RECALL')
    cmd = b.step(obs(pose=(8.0, 4.0, math.pi)))
    assert math.hypot(cmd.vx, cmd.vy) > 0.55
    i, j = b.grid.to_cell(7.0, 4.0)
    b.grid.heat[i - K:i + 2 * K, j - K:j + 2 * K] = 120
    cmd = b.step(obs(t=0.1, pose=(8.0, 4.0, math.pi)))
    assert math.hypot(cmd.vx, cmd.vy) < 0.3


def test_depth_edge_tells_furniture_from_wall():
    b = Brain(12, 8, (2.0, 4.0))
    dp = np.full((120, 160), 5.5, np.float32)
    dp[75:, 60:100] = 1.2   # low box 1.2 m ahead, far wall visible over its top
    b.step(obs(pose=(2.0, 4.0, 0.0), depth=dp))
    sem = b.semantic()
    i, j = b.grid.to_cell(3.3, 4.0)
    assert (sem[i - K:i + 2 * K, j - K:j + 3 * K] == 2).any()      # furniture
    i, j = b.grid.to_cell(8.0, 4.0)
    assert (sem[i - 2 * K:i + 3 * K, j - 2 * K:j + 3 * K] == 1).any()      # wall (tall, top never seen)


def test_speaker_evacuates_when_route_safe_else_shelters():
    b = Brain(12, 8, (1.0, 4.0))
    b.grid.occ[:] = 0
    tr = _pinned(b, (5.0, 4.0), responsive=True)
    b.step(obs(pose=(3.5, 4.0, 0.0)))
    assert tr.instruct == 'EVACUATE' and b.say_out and b.say_out[-1]['route']
    assert b.priority(tr)[0] == 'EVAC' and tr not in b.rescue_order

    b2 = Brain(12, 8, (1.0, 4.0))
    b2.grid.occ[:] = 0
    b2.grid.heat[:, 10 * K:13 * K] = 300          # wall of fire between the person and the door (x 2.5-3.25 m)
    b2.fires = [(2.9, 4.0, 600.0)]
    tr2 = _pinned(b2, (6.0, 4.0), responsive=True)
    b2.step(obs(pose=(4.5, 4.0, 0.0)))
    assert tr2.instruct == 'SHELTER' and b2.say_out[-1]['route'] is None
    assert any(c.kind == 'SAY' and 'stay put' in c.change for c in b2.cards)


def test_proximity_guard_stops_motion_into_close_obstacle():
    b = Brain(12, 8, (2.0, 4.0))
    rng = np.full(36, 6.0, np.float32)
    rng[0] = 0.3                                  # wall 0.3 m straight ahead (ray 0 = heading)
    cmd = b._guard(Command(0.4, 0.0, 0.0), obs(pose=(2.0, 4.0, 0.0), ranges=rng))
    assert cmd.vx <= 0.0                          # never pushes into it
    side = b._guard(Command(0.0, 0.4, 0.0), obs(pose=(2.0, 4.0, 0.0), ranges=rng))
    assert side.vy > 0.3                          # free directions untouched


def test_planner_keeps_robot_radius_from_walls():
    from brain import cost_map
    g = Grid(4, 4)
    g.occ[:] = 0
    g.occ[8 * K:9 * K, :] = 1                               # wall across the middle (y = 2.0-2.25 m)
    c = cost_map(g)
    assert not np.isfinite(c[8 * K - 1, 3 * K]) and not np.isfinite(c[9 * K, 3 * K])   # cells touching the wall are forbidden
    assert np.isfinite(c[6 * K, 3 * K])


def test_detector_learning_persists_across_missions(tmp_path):
    wfile = tmp_path / 'w.json'
    b = Brain(12, 8, (0.6, 4.0), feedback_path=str(tmp_path / 'fb.jsonl'), weights_path=str(wfile))
    tr = Track(1, 'warm', (3.0, 4.0), deque([55.0] * 5), deque([True] * 5), 0.4, 0.4)
    b.tracker.tracks.append(tr)
    before = b.cal.conf(tr)
    b.feedback(1, False)
    b2 = Brain(12, 8, (0.6, 4.0), feedback_path=str(tmp_path / 'fb.jsonl'), weights_path=str(wfile))  # next mission
    assert abs(b2.cal.conf(tr) - b.cal.conf(tr)) < 1e-5 and b2.cal.conf(tr) < before


def test_voice_not_matched_to_body_at_wrong_distance():
    b = Brain(12, 8, (2.0, 4.0))
    near = _pinned(b, (3.0, 4.0), responsive=False)        # unconscious body 1 m ahead
    b.step(obs(t=0.0, pose=(2.0, 4.0, 0.0), voices=[(0.0, 46.0)]))   # 46 dB ~ 16 m away, same bearing
    assert not near.responsive


def test_unanswered_evacuation_goes_back_to_p1():
    b = Brain(12, 8, (1.0, 4.0))
    b.grid.occ[:] = 0
    tr = _pinned(b, (5.0, 4.0), responsive=True)
    b.step(obs(t=0.0, pose=(3.5, 4.0, 0.0)))
    assert tr.instruct == 'EVACUATE'
    th, dp = person_frame()                               # thermal still sees the body where it was
    for k in range(1, 35):                                # 34 s later, still lying in the same place
        b.step(obs(t=float(k), pose=(3.5, 4.0, 0.0), thermal=th, depth=dp))
    assert tr.instruct == 'NO_RESPONSE' and b.priority(tr)[0] == 'P1'
    assert tr in b.rescue_order
    assert any(c.kind == 'SAY' and 'did not' in c.detail for c in b.cards)


def test_frontier_choice_prefers_big_unscanned_area_over_nearest():
    """Fast human search: go where one stop thermally scans the most floor, not merely the nearest edge."""
    b = Brain(12, 8, (1.0, 4.0))
    b.grid.occ[:] = 0
    b.grid.scanned[:] = True
    ys, xs = np.mgrid[0:b.grid.rows, 0:b.grid.cols]
    near = (xs >= 8 * K) & (xs <= 10 * K) & (ys >= 14 * K) & (ys <= 17 * K)        # small patch close to the robot (x 2-2.5 m)
    far = (xs >= 30 * K) & (xs <= 46 * K) & (ys >= 4 * K) & (ys <= 28 * K)         # big unscanned room far to the east
    b.grid.scanned[near | far] = False
    mask = (~b.grid.scanned) & (b.grid.occ == 0)
    here = b.grid.to_cell(1.0, 4.0)
    dist = np.hypot(ys - here[0], xs - here[1]).astype(float)
    nearest = np.unravel_index(np.argmin(np.where(mask, dist, np.inf)), dist.shape)
    pick = b._best_frontier(mask, dist)
    assert near[nearest]                                            # the old rule would take the small near patch
    assert far[pick]                                                # the gain/cost rule heads for the big room


# ---------------------------------------------------------------- regressions found by tracing missed people
def test_one_noisy_echo_does_not_close_a_doorway():
    g = Grid(6, 6)
    clear, noisy = np.full(36, 6.0), np.full(36, 6.0)
    noisy[0] = 1.5
    for r in (clear, clear, noisy, clear):
        integrate_ranges(g, (1.0, 3.0, 0.0), r)
    assert g.occ[g.to_cell(2.5, 3.0)] == 0


def test_planner_passes_a_one_metre_door():
    g = Grid(6, 4)
    g.occ[:] = 0
    g.occ[:, g.to_cell(3.0, 0)[1]] = 1
    a, b = g.to_cell(3.0, 1.5)[0], g.to_cell(3.0, 2.5)[0]
    g.occ[a:b, g.to_cell(3.0, 0)[1]] = 0
    assert astar(cost_map(g), g.to_cell(1.0, 1.0), g.to_cell(5.0, 3.0)) is not None


def test_pinned_person_is_never_moved_or_overwritten_by_a_neighbour():
    tr = Tracker()
    pin = Track(1, 'warm', (2.0, 0.0), deque([36.0]), deque([True]), 1.7, 0.4, breath=0.6, conf=0.95, state='pinned')
    other = Track(2, 'warm', (2.9, 0.0), deque([50.0]), deque([True]), 0.6, 0.5, breath=0.9, conf=0.5, state='verify')
    tr.tracks, tr._next = [other, pin], 3
    for k in range(20):
        tr.update([Blob('warm', (2.8, 0.2), 45.0, 0.6, 0.5)], k * 0.05, (0, 0, 0))
    assert [t.id for t in tr.tracks] == [1] and pin.state == 'pinned' and pin.xy == (2.0, 0.0)


def test_person_hidden_behind_a_wall_is_not_forgotten():
    b = Brain(12, 8, (2.0, 4.0))
    th, dp = person_frame()
    for k in range(4):
        b.step(obs(t=k * 0.05, pose=(2.0, 4.0, 0.0), thermal=th, depth=dp))
    tr = b.tracker.tracks[0]
    cold, wall = np.full((120, 160), 20, np.float32), np.full((120, 160), 0.8, np.float32)
    for k in range(10):
        b.step(obs(t=0.3 + k * 0.05, pose=(2.0, 4.0, 0.0), thermal=cold, depth=wall))
    assert tr in b.tracker.tracks and tr.state != 'rejected' and all(tr.hits)


def test_turns_to_look_at_open_floor_behind_the_camera():
    b = Brain(12, 8, (6.0, 4.0))
    b.grid.occ[:] = 0
    b.grid.scanned[:] = True
    b.grid.scanned[:, :b.grid.to_cell(5.0, 0)[1]] = False      # unseen floor to the west, robot faces east
    cmd = b.step(obs(pose=(6.0, 4.0, 0.0)))
    assert cmd.vx == cmd.vy == 0 and abs(cmd.wz) > 0.5


# ---------------------------------------------------------------- localisation
def test_pose_algebra_round_trip():
    from brain import compose, inverse
    p = (1.2, -3.4, 0.7)
    assert np.allclose(compose(p, inverse(p)), (0, 0, 0)) and np.allclose(compose((0, 0, 0), p), p)


def test_scan_matching_cancels_most_of_a_growing_odometry_error():
    import mujoco
    import scene
    import sensors
    from brain import ScanMatcher, compose
    L = scene.generate_layout(1000, 'care_home', 2)
    m, d = scene.load(L)
    s = sensors.Sensors(m, d, L, 0, False)
    b = Brain(12, 8, L.start)
    b.slam = ScanMatcher()
    n, drift = 240, None
    for k in range(n):                       # sweep left and right in the corridor while odometry slides away
        yaw = 0.8 * math.sin(k / 15)
        scene.set_robot_pose(m, d, 1.0 + 0.3 * k / n, 4.0, yaw)
        o = s.observe()
        drift = (0.35 * k / n, 0.25 * k / n, math.radians(4) * k / n)
        o.pose = compose(drift, (1.0 + 0.3 * k / n, 4.0, yaw))
        b.step(o)
    x, y, a = compose(b.slam.corr, o.pose)
    left = math.dist((x, y), (1.3, 4.0))
    raw = math.dist(o.pose[:2], (1.3, 4.0))
    assert left < 0.4 * raw, (left, raw)


# ---------------------------------------------------------------- heat and verification order
def test_paths_keep_away_from_a_known_fire():
    from brain import FIRE_KEEP_OUT
    g = Grid(8, 6)
    g.occ[:] = 0
    fire = (4.0, 3.0, 600.0)
    p = astar(cost_map(g, fires=[fire]), g.to_cell(1.0, 3.0), g.to_cell(7.0, 3.0))
    assert p and min(math.dist(g.to_world(*c), fire[:2]) for c in p) > FIRE_KEEP_OUT + 0.4


def test_robot_ringed_by_heat_still_gets_a_way_out():
    b = Brain(12, 8, (6.0, 4.0))
    b.grid.occ[:] = 0
    r = np.hypot(b._cx - 6.0, b._cy - 4.0)
    b.grid.heat[(r > 0.7) & (r < 1.2)] = 400
    cmd = b.step(obs(pose=(6.0, 4.0, 0.0), self_temp_c=70))
    assert b.mode == 'RETREAT' and math.dist(b.grid.to_world(*b.goal), (6.0, 4.0)) > 1.2
    assert abs(cmd.vx) + abs(cmd.vy) + abs(cmd.wz) > 0.1


def test_checks_the_near_likely_person_before_a_far_speck():
    b = Brain(12, 8, (2.0, 4.0))
    b.grid.occ[:] = 0
    b.step(obs(pose=(2.0, 4.0, 0.0)))
    speck = Track(8, 'warm', (10.0, 4.0), deque([33.0] * 5), deque([True] * 5), 0.3, 0.2, conf=0.73)
    body = Track(9, 'warm', (4.0, 5.0), deque([36.0] * 5), deque([True] * 5), 1.6, 0.4, conf=0.92)
    assert b._pick_verify([speck, body])[0] is body
    assert b._pick_verify([speck])[0] is None            # still floor to search: not worth an 8 m drive yet
    speck.responsive = True
    assert b._pick_verify([speck])[0] is speck           # but a voice is


def test_merged_track_does_not_block_all_later_checks():
    b = Brain(12, 8, (2.0, 4.0))
    b.verify_id = 77                                        # the track being checked was merged into another one
    th, dp = person_frame()
    for k in range(6):
        b.step(obs(t=k * 0.05, pose=(2.0, 4.0, 0.0), thermal=th, depth=dp))
    assert b.verify_id == b.tracker.tracks[0].id and b.mode == 'VERIFY'


def test_escape_route_never_goes_closer_to_the_fire():
    g = Grid(8, 6)
    g.occ[:] = 0
    fire = (4.0, 3.0, 600.0)
    here = (3.3, 3.0)                                       # already inside the keep-out ring
    c = cost_map(g, fires=[fire], escape_from=here)
    p = astar(c, g.to_cell(*here), g.to_cell(7.0, 3.0))
    assert p and min(math.dist(g.to_world(*q), fire[:2]) for q in p) >= 0.5


# ---------------------------------------------------------------- smoke
def test_person_is_still_located_when_smoke_blinds_the_depth_camera():
    from brain import CAM_FWD, CAM_H, fuse_depth
    fx = 80 / math.tan(math.radians(57) / 2)
    dist = 2.0
    th = np.full((120, 160), 20, np.float32)
    bottom = int(60 + CAM_H / dist * fx)                   # a body on the floor 2 m from the camera
    th[bottom - 16:bottom, 30:130] = 36
    blind = np.full((120, 160), np.nan, np.float32)
    ranges = np.full(36, 6.0)                              # the body is too low / too soft for this radar ray
    b = detect_blobs(th, fuse_depth(blind, ranges), (0, 0, 0), valid=np.isfinite(blind))[0]
    assert abs(b.xy[0] - (dist + CAM_FWD)) < 0.25


def test_smoke_does_not_let_the_camera_see_through_walls():
    b = Brain(12, 8, (2.0, 4.0))
    rng = np.full(36, 1.0, np.float32)                     # walls 1 m away all round, depth camera blind
    b.step(obs(pose=(2.0, 4.0, 0.0), depth=np.full((120, 160), np.nan, np.float32), ranges=rng))
    assert b.grid.scanned[b.grid.to_cell(2.8, 4.0)] and not b.grid.scanned[b.grid.to_cell(4.0, 4.0)]


def test_console_brain_gets_estimated_pose_not_the_truth():
    import drive
    import rig
    import scene
    import sensors
    L = scene.generate_layout(3)
    m, d = scene.load(L)
    drv = drive.Drive(m, d)
    r = rig.Rig(sensors.Sensors(m, d, L, 0, False), drv, anchor=L.start)
    scene.set_robot_pose(m, d, 3.0, 4.0, 0.0)              # moved by hand: wheels never turned
    assert math.dist(r.observe().pose[:2], L.start) < 0.05


def test_hot_air_triggers_retreat_before_the_robot_is_hot():
    b = Brain(12, 8, (2.0, 4.0))
    b.step(obs(pose=(2.0, 4.0, 0.0), air_c=150.0))
    assert b.mode == 'RETREAT'
