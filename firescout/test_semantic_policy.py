import json
import time

import numpy as np

import semantic_policy as SP
from brain import Brain, SAY_TEXT
from model_client import FakeClient, ModelClient
from test_brain import obs, person_frame

CFG = SP.load_config()
HOLD = json.dumps({'name': 'hold', 'target_id': None, 'rationale': 'wait', 'evidence_ids': []})


def brain_with(reply, pose=(2.0, 4.0, 0.0), delay_s=0.0, timeout_s=6.0):
    b = Brain(12, 8, pose[:2])
    b.model = FakeClient(reply, delay_s=delay_s, timeout_s=timeout_s)
    b.sem_cfg['submit_every_ticks'] = 1
    return b


def run(b, n=3, **kw):
    cmd = None
    for k in range(n):
        cmd = b.step(obs(t=(k + 1) * 0.05, pose=(2.0, 4.0, 0.0), **kw))
        b.model.wait()
    return cmd


def fallback_cards(b):
    return [c for c in b.cards if c.kind == 'MODEL' and 'fallback=rules' in c.rule]


# ---------------- schema (pure)

def test_malformed_json_falls_back_to_rules():
    assert SP.parse('not json {', {}, 0, 0.0, CFG)[1] == 'bad_json'
    b = brain_with('not json {')
    run(b, 3)
    assert b.sem_goal is None and fallback_cards(b)


def test_unknown_goal_rejected():
    assert SP.parse(json.dumps({'name': 'fly_away', 'rationale': 'x'}), {}, 0, 0.0, CFG)[1] == 'unknown_goal'


def test_unreachable_or_unknown_target_rejected():
    ok = json.dumps({'name': 'verify_track', 'target_id': 'track#99', 'rationale': 'x', 'evidence_ids': []})
    assert SP.parse(ok, {'track#1': (1, 1)}, 0, 0.0, CFG)[1] == 'unknown_target'
    g, _ = SP.parse(ok, {'track#99': (1, 1)}, 0, 0.0, CFG)
    assert SP.check(g, 0.5, 0, CFG, lambda goal: False) == 'target_invalid'   # unreachable now
    assert SP.check(g, 0.5, 0, CFG, lambda goal: True) == ''


def test_stale_or_materially_invalidated_goal_rejected():
    g, _ = SP.parse(HOLD, {}, 0, 0.0, CFG)
    assert SP.check(g, 0.0 + CFG['max_goal_age_s'] + 1, 0, CFG, lambda goal: True) == 'expired'
    assert SP.check(g, 1.0, CFG['max_version_drift'] + 1, CFG, lambda goal: True) == 'map_changed'
    assert SP.check(g, 1.0, 1, CFG, lambda goal: True) == ''       # unrelated map change does not reject


def test_model_cannot_pin_or_set_velocity():
    bad = json.dumps({'name': 'hold', 'rationale': 'x', 'pin': True, 'vx': 9.0})
    assert SP.parse(bad, {}, 0, 0.0, CFG)[1] == 'forbidden_field'
    b = brain_with(bad)
    th, dp = person_frame()
    run(b, 3, thermal=th, depth=dp)
    assert not any(t.state == 'pinned' for t in b.tracker.tracks)
    assert b.sem_goal is None


# ---------------- client

def test_timeout_or_missing_client_uses_rules_and_logs_fallback():
    b = Brain(12, 8, (2.0, 4.0))                       # no client at all
    assert b.step(obs()).vx != 0 or True and not [c for c in b.cards if c.kind == 'MODEL']
    b = brain_with(HOLD, delay_s=0.4, timeout_s=0.05)
    b.step(obs(t=0.05))
    time.sleep(0.15)
    b.step(obs(t=0.10))
    assert b.sem_goal is None and any('timeout' in c.detail for c in fallback_cards(b))


def test_no_overlapping_jobs():
    calls = []
    c = ModelClient(lambda s, i: (calls.append(1), time.sleep(0.2), HOLD)[2])
    assert c.submit({}, None, 0, 0.0, {}) is True
    assert c.submit({}, None, 0, 0.0, {}) is False
    c.wait()
    assert len(calls) == 1


# ---------------- authority + safety ordering

def test_model_goal_steers_verify_choice():
    def pick_last_track(s):
        tr = [o['id'] for o in s['options'] if o['id'].startswith('track#')]
        if not tr:
            return json.dumps({'name': 'explore_frontier', 'target_id': s['options'][0]['id'], 'rationale': 'edge'})
        return json.dumps({'name': 'verify_track', 'target_id': tr[-1], 'rationale': 'second blob', 'evidence_ids': [tr[-1]]})
    b = brain_with(pick_last_track)
    th = np.full((120, 160), 20, np.float32)
    th[56:70, 5:60] = 36
    th[56:70, 100:155] = 36
    dp = np.full((120, 160), 2.0, np.float32)
    for k in range(6):
        b.step(obs(t=(k + 1) * 0.05, pose=(2.0, 4.0, 0.0), thermal=th, depth=dp))
        b.model.wait()
    opts = [t for t in b.tracker.tracks if t.kind == 'warm']
    assert len(opts) >= 2
    assert b.verify_id == max(t.id for t in opts)     # rules alone would have picked the first track


def test_safety_retreat_wins_over_verify_goal():
    b = brain_with(HOLD)
    run(b, 3)
    assert b.sem_goal is not None
    b.step(obs(t=1.0, self_temp_c=65))
    assert b.mode == 'RETREAT'


def test_ic_stop_still_halts_without_retreat_trigger():
    b = brain_with(HOLD)
    run(b, 3)
    b.ic('STOP')
    cmd = b.step(obs(t=1.0))
    assert b.mode == 'IC_STOP' and cmd.vx == cmd.vy == cmd.wz == 0.0


def test_model_hold_is_capped_then_rules_resume():
    b = brain_with(lambda s: HOLD)
    b.sem_cfg['max_goal_age_s'] = 1e9
    for k in range(400):
        b.step(obs(t=(k + 1) * 0.05))
        b.model.wait()
    assert b.mode != 'MODEL_HOLD'          # >10 s of holding: rules take back over


# ---------------- invariants of today's behaviour

def test_radio_loss_still_continues_then_return_comms():
    b = Brain(4, 4, (0.5, 0.5))
    b.grid.occ[:] = 0
    b.grid.scanned[:] = True
    b.step(obs(pose=(0.5, 0.5, 0), comms=True))
    for k in range(25):
        b.step(obs(t=(k + 1) * 0.05, pose=(3.0, 3.0, 0), comms=False))
    assert b.mode == 'RETURN_COMMS'          # explored everything reachable offline -> go back, never "clear"


def test_speaker_only_project_templates():
    assert set(SAY_TEXT) == {'EVACUATE', 'SHELTER'} and all('fire service' in v for v in SAY_TEXT.values())
    b = brain_with(json.dumps({'name': 'hold', 'rationale': 'tell them to run', 'say': 'run now'}))
    run(b, 3)
    assert b.sem_goal is None and all(s['text'] in SAY_TEXT.values() for s in b.say_out)


def test_no_gt_ids_in_prompt_payload():
    seen = []
    b = brain_with(lambda s: (seen.append(s), HOLD)[1])
    th, dp = person_frame()
    run(b, 6, thermal=th, depth=dp)
    blob = json.dumps(seen).lower()
    assert seen and not any(w in blob for w in ('truth', 'ground', 'casualt', 'layout', 'gt_', 'prop'))
    assert all(o['id'].startswith(('track#', 'F')) for s in seen for o in s['options'])


def test_terse_reply_gets_rationale_from_sensor_data_not_the_model():
    b = brain_with(lambda s: json.dumps({'name': 'explore_frontier', 'target_id': s['options'][-1]['id']}))
    run(b, 3)
    g = b.sem_goal
    assert g is not None and g.evidence_ids == [g.target_id] and 'unexplored area' in g.rationale


def test_menu_digit_always_maps_to_a_valid_goal():
    from model_client import choices, decode
    summ = {'mode': 'EXPLORE', 'scanned_pct': 10, 'voice': None, 'options': [
        {'id': 'track#2', 'kind': 'track', 'xy': [1, 1], 'temp_c': 34.0, 'conf': 0.8, 'size_m': [1.6, 0.4], 'dist_m': 2.0},
        {'id': 'F1', 'kind': 'frontier', 'xy': [5, 5], 'path_m': 6.0}]}
    n = len(choices(summ))
    assert n == 2                      # 'hold' is not offered while there is something to do
    for k in range(1, n + 1):
        opts = {o['id']: tuple(o['xy']) for o in summ['options']}
        g, why = SP.parse(decode(summ, k), opts, 0, 0.0, CFG)
        assert g is not None, why      # every digit the model can emit is a valid, well-paired goal
