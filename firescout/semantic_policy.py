"""Goal policy for the local model: parse + validate only, no I/O besides the config file.
The model proposes WHAT to investigate next from a whitelist; code owns velocities, paths, PIN, retreat and speech.
Targets are ids the app handed to the model ('track#3', 'F2'); coordinates never come from the model."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
FORBIDDEN_FIELDS = {'vx', 'vy', 'wz', 'velocity', 'cmd', 'command', 'pin', 'confirm', 'say', 'speak', 'text', 'triage'}
BANNED_WORDS = ('unconscious', 'dead', 'dying', 'all clear', 'area clear', 'is clear', 'safe route', 'safest', 'optimal')


@dataclass
class SemanticGoal:
    name: str
    target_id: str | None
    xy: tuple[float, float] | None
    map_version: int      # stamped by the app at submit time, never by the model
    t: float              # sim time of the observation the model saw (app-stamped)
    rationale: str
    evidence_ids: list[str] = field(default_factory=list)
    req_id: int = 0


def load_config(path: str | None = None) -> dict:
    with open(path or os.path.join(HERE, 'policy_config.json')) as fh:
        return json.load(fh)


def parse(text: str, options: dict[str, tuple[float, float]], map_version: int, t: float, cfg: dict,
          req_id: int = 0) -> tuple[SemanticGoal | None, str]:
    """-> (goal, '') or (None, reason). options maps target ids offered to the model -> map xy."""
    try:
        s = (text or '').strip()
        s = re.sub(r'^```(?:json)?|```$', '', s, flags=re.M).strip()
        d = json.loads(s)
    except (ValueError, TypeError):
        return None, 'bad_json'
    if not isinstance(d, dict):
        return None, 'bad_json'
    if FORBIDDEN_FIELDS & {str(k).lower() for k in d}:
        return None, 'forbidden_field'
    name = d.get('name')
    if name not in cfg['whitelist']:
        return None, 'unknown_goal'
    tid = d.get('target_id')
    xy = None
    if name == 'hold':
        tid = None
    else:
        if not isinstance(tid, str) or tid not in options:
            return None, 'unknown_target'
        if (name == 'verify_track') != tid.startswith('track#'):
            return None, 'unknown_target'
        xy = options[tid]
    why = d.get('rationale', '')
    if not isinstance(why, str) or any(w in why.lower() for w in BANNED_WORDS):
        return None, 'bad_rationale'
    ev = d.get('evidence_ids', [])
    if not isinstance(ev, list) or not all(isinstance(e, str) for e in ev):
        return None, 'bad_json'
    return SemanticGoal(name, tid, xy, map_version, t, why[:200], ev[:6], req_id), ''


def check(goal: SemanticGoal, now: float, map_version: int, cfg: dict, target_ok) -> str:
    """'' if the goal is still usable, else the reason. target_ok(goal) revalidates the target on the live map."""
    if now - goal.t > cfg['max_goal_age_s']:
        return 'expired'
    if map_version - goal.map_version > cfg['max_version_drift']:
        return 'map_changed'
    if goal.name != 'hold' and not target_ok(goal):
        return 'target_invalid'
    return ''
