"""Single-flight async wrapper around a local model. infer(summary, image) -> str (raw JSON text).
One job at a time, a timeout that makes the brain fall back to rules, and nothing here touches MuJoCo:
callers pass copies. FakeClient is a TEST/OFFLINE double - the UI shows source=fake, never 'model'."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass


@dataclass
class Result:
    req_id: int
    text: str | None
    error: str       # '' | 'timeout' | 'error:<msg>'
    ms: float
    map_version: int
    t: float
    options: dict


class ModelClient:
    source = 'model'

    def __init__(self, infer, timeout_s: float = 6.0):
        self.infer, self.timeout_s = infer, timeout_s
        self._thread: threading.Thread | None = None
        self._res: Result | None = None
        self._pending = None        # (req_id, start, map_version, t, options)
        self._lock = threading.Lock()
        self._n = 0
        self.calls = 0

    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def submit(self, summary: dict, image, map_version: int, t: float, options: dict) -> bool:
        if self.busy() or self._pending is not None:
            return False
        self._n += 1
        self.calls += 1
        rid = self._n
        self._pending = (rid, time.monotonic(), map_version, t, options)

        def work():
            t0 = time.monotonic()
            try:
                text, err = self.infer(summary, image), ''
            except Exception as e:  # noqa: BLE001 - any model failure means rules take over
                text, err = None, f'error:{str(e)[:80]}'
            with self._lock:
                if self._pending and self._pending[0] == rid:
                    _, _, mv, tt, opts = self._pending
                    self._res = Result(rid, text, err, (time.monotonic() - t0) * 1e3, mv, tt, opts)
                    self._pending = None
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        return True

    def cancel(self) -> None:
        with self._lock:
            self._pending, self._res = None, None

    def take(self) -> Result | None:
        """A finished result, or a timeout result if the job ran too long (its late answer is discarded)."""
        with self._lock:
            if self._res is not None:
                r, self._res = self._res, None
                return r
            p = self._pending
            if p is not None and time.monotonic() - p[1] > self.timeout_s:
                self._pending = None
                return Result(p[0], None, 'timeout', (time.monotonic() - p[1]) * 1e3, p[2], p[3], p[4])
        return None

    def wait(self, timeout: float = 2.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)


class FakeClient(ModelClient):
    """Deterministic offline double for tests/CI. reply: str or callable(summary) -> str."""
    source = 'fake'

    def __init__(self, reply, delay_s: float = 0.0, timeout_s: float = 6.0):
        def infer(summary, image):
            time.sleep(delay_s)
            return reply(summary) if callable(reply) else reply
        super().__init__(infer, timeout_s)


def pick_first_candidate(summary: dict) -> str:
    """FakeClient policy for demos without weights: investigate the highest-confidence track, else a frontier."""
    tr = [o for o in summary['options'] if o['id'].startswith('track#')]
    if tr:
        best = max(tr, key=lambda o: o['conf'])
        return json.dumps({'name': 'verify_track', 'target_id': best['id'], 'evidence_ids': [best['id']],
                           'rationale': f"{best['id']} is the most body-like warm blob (conf {best['conf']:.2f})."})
    fr = [o for o in summary['options'] if o['id'].startswith('F')]
    if fr:
        return json.dumps({'name': 'explore_frontier', 'target_id': fr[0]['id'], 'evidence_ids': [fr[0]['id']],
                           'rationale': 'Nearest unexplored edge.'})
    return json.dumps({'name': 'hold', 'target_id': None, 'evidence_ids': [], 'rationale': 'Nothing to investigate.'})


PROMPT = """You are the mission planner of a small fire-service scout robot in a SIMULATION.
You only choose what to investigate next - never speed, steering, confirmations, speech or anyone's medical state.
A track is a warm blob the robot has seen; prefer the one most like a person (conf high, size about 1.7 x 0.5 m
lying or 0.5 x 1.7 m standing, 30-40 C), unless it is a radiator, pipe or pet-sized blob. A frontier is unexplored map.
For frontiers, weigh unseen floor against travel; prefer the direction of a voice; avoid ones close to a fire.
Checking a likely person usually beats exploring, unless that person is far away and big unseen areas are close.
Camera image attached: the robot's current view (thermal or night vision).
Choose exactly one option. Answer with its number only.
"""


def choices(summary: dict) -> list[tuple[str, str | None, str]]:
    """Closed menu for the model: (goal, target_id, one-line description). Numbered 1..n in the prompt, so the model
    answers with ONE token and cannot produce a malformed or mismatched goal."""
    out = []
    for o in summary['options']:
        if o['kind'] == 'track':
            out.append(('verify_track', o['id'], f"verify {o['id']}: warm blob {o['temp_c']:.0f}C, {o['size_m'][0]}x{o['size_m'][1]} m, "
                                                 f"person-likelihood {o['conf']:.2f}, {o['dist_m']} m away"))
        else:
            out.append(('explore_frontier', o['id'], f"explore {o['id']}: unexplored edge, {o['path_m']} m of travel"
                        + (f", {o['unseen_m2']} m2 of unseen floor there" if 'unseen_m2' in o else '')
                        + (f", {o['fire_m']} m from a fire" if o.get('fire_m', 99) < 4 else '')))
    if not out:       # waiting never finds anyone: only offered when there is nothing else to do
        out.append(('hold', None, 'hold position and wait'))
    return out[:9]


def choice_prompt(summary: dict) -> str:
    lines = [f'{i}) {d}' for i, (_, _, d) in enumerate(choices(summary), 1)]
    status = f"mode {summary['mode']}, {summary['scanned_pct']}% of the reachable floor scanned"
    if summary.get('voice'):
        status += f", a voice was heard at bearing {summary['voice']['bearing_deg']} deg"
    return PROMPT + status + '\nOptions:\n' + '\n'.join(lines) + '\nNumber:'


def decode(summary: dict, n: int) -> str:
    goal, tid, _ = choices(summary)[n - 1]
    return json.dumps({'name': goal, 'target_id': tid})


class LocalVLMClient(ModelClient):
    """Local Hugging Face VLM (Qwen3-VL-2B). Loads on a background thread; until loaded, submit() is refused so the
    brain keeps using rules. One forward pass, scored over the digit tokens of the menu: never invalid output."""
    source = 'model'
    _cache: dict = {}      # weights stay loaded between missions

    def __init__(self, model_name: str, timeout_s: float = 6.0):
        super().__init__(self._infer, timeout_s)
        self.model_name, self._m, self._proc, self.load_error = model_name, None, None, ''
        self._loading = True
        threading.Thread(target=self._load, daemon=True).start()

    def busy(self) -> bool:
        return self._loading or super().busy()

    def _load(self):
        try:
            if self.model_name in self._cache:
                self._proc, self._m, self._digits = self._cache[self.model_name]
                return
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            self._proc = AutoProcessor.from_pretrained(self.model_name)
            self._m = AutoModelForImageTextToText.from_pretrained(
                self.model_name, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map='cuda' if torch.cuda.is_available() else 'cpu')
            self._digits = [self._proc.tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(1, 10)]
            self._cache[self.model_name] = (self._proc, self._m, self._digits)
        except Exception as e:  # noqa: BLE001 - stay on rules, say why
            self.load_error = f'{type(e).__name__}: {str(e)[:100]}'
        finally:
            self._loading = False

    def _infer(self, summary, image):
        if self._m is None:
            raise RuntimeError(f'model not loaded ({self.load_error or "loading"})')
        import torch
        n = len(choices(summary))
        content = [{'type': 'text', 'text': choice_prompt(summary)}]
        if image is not None:
            from PIL import Image
            content.insert(0, {'type': 'image', 'image': Image.fromarray(image)})
        inputs = self._proc.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True,
                                                tokenize=True, return_dict=True, return_tensors='pt').to(self._m.device)
        with torch.no_grad():
            logits = self._m(**inputs).logits[0, -1]
        pick = int(torch.argmax(logits[self._digits[:n]])) + 1
        return decode(summary, pick)


def auto_mode() -> str:
    """'local' when this computer can run the AI planner (CUDA GPU + model already downloaded), else 'off'."""
    try:
        import torch
        from huggingface_hub import try_to_load_from_cache
        from semantic_policy import load_config
        ok = torch.cuda.is_available() and isinstance(try_to_load_from_cache(load_config()['model'], 'config.json'), str)
        return 'local' if ok else 'off'
    except ImportError:
        return 'off'


def make_client(mode: str, cfg: dict):
    """mode: 'off' (default) | 'fake' (offline double, labelled fake) | 'local' (real VLM)."""
    if mode == 'fake':
        return FakeClient(pick_first_candidate, delay_s=0.3, timeout_s=cfg['timeout_s'])
    if mode == 'local':
        return LocalVLMClient(cfg['model'], cfg['timeout_s'])
    return None
