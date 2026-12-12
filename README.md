<h1 align="center">FireScout</h1>

<p align="center">
  <b>An autonomous scout robot that searches a smoke-filled building for people before firefighters go in.</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white">
  <img alt="MuJoCo" src="https://img.shields.io/badge/simulator-MuJoCo-orange">
  <img alt="three.js" src="https://img.shields.io/badge/console-three.js-000000?logo=threedotjs&logoColor=white">
  <img alt="On-device" src="https://img.shields.io/badge/decisions-on--device-success">
  <img alt="Simulation only" src="https://img.shields.io/badge/status-simulation%20only-blue">
  <img alt="Hackathon" src="https://img.shields.io/badge/AgentVerse%202026-Robotics%20track-34D399">
</p>

<p align="center">
  <img src="docs/screenshots/console.jpg" width="900" alt="FireScout Incident Command console: a 3D cutaway of a care-home wing with the robot, people found, fire, routes, thermal camera feed and the decision log">
</p>

---

## Table of contents
- [What it does](#what-it-does)
- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [How the agent works](#how-the-agent-works)
- [Results](#results)
- [Fits the brief](#fits-the-brief)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Tech stack](#tech-stack)
- [Privacy and safety](#privacy-and-safety)
- [Honest limits](#honest-limits)
- [Real robot (estimate)](#real-robot-estimate)
- [Roadmap](#roadmap)
- [Credits](#credits)
- [Team](#team)
- [License](#license)

---

## What it does

Built for the **AgentVerse 2026 Robotics track**. Simulator: **MuJoCo** (physics, sensors, agent). Live view: a browser IC console (three.js) that only draws the MuJoCo state.

> **User:** a UK fire service Incident Commander (IC) and the breathing-apparatus (BA) crew about to enter.
> **Problem:** crews search blind in smoke, and survival falls as minutes pass. In ~1,000 recorded rescues, survival was ~75% when the victim was reached within 2 min of arrival and ~28% after 8 min (Fire Engineering tally; correlation). Existing robots are big, teleoperated and cost $75k–$210k (Spot, Thermite, Colossus).

FireScout is placed at the doorway while the crew puts on BA (2–5 min of otherwise dead time). It has **no floor plan**.

| | |
|---|---|
| **Maps** | The building, with radar and depth |
| **Finds** | People, with thermal + radar breathing + microphones |
| **Ranks** | Who to rescue first |
| **Talks** | To conscious people through its speaker: walk out if the way is safe, otherwise stay put and stay low |
| **Replans** | Live, around growing fire |
| **Reports** | Crew routes, an exit route and a **METHANE** report to the IC |

**Every decision runs on the robot. Nothing phones home.** The IC can STOP, RECALL or send it to a room at any time; its safety rules still win.

---

## Screenshots

| Plan view with the robot-built map | Robot and agent panel |
|---|---|
| ![Plan view](docs/screenshots/plan-and-map.jpg) | ![Robot and agent](docs/screenshots/robot-and-agent.jpg) |

| Panel | Shows |
|---|---|
| 3D view | building cutaway, real people (unconscious lying, awake standing / walking out / kneeling), growing particle fire + smoke banking down, the robot (sensor head, radar, mics, speaker, beacon) with its camera field of view, routes: robot's next move (cyan), **crew route in rescue order** (green arrows), exit (white), occupant walk-out (yellow), **fire no-go zones** (red), voice bearing (pink) |
| Rescue priority | P1 / P2 / possible per person with the reason (distance to fire, heat, CO, O2, calling or silent), and a "HANDLE FIRST" banner |
| Camera feeds | thermal (sees bodies through smoke), near-IR night vision, colour camera (blinded by smoke) |
| Robot-built map | what the robot mapped with radar + depth (walls white, furniture brown) over the hidden true plan (magenta), plus accuracy |
| Decision log | every action with the sensor reading and rule behind it |
| IC controls | STOP / RESUME / RECALL, search a room first, radio drop, ignite shelf or object, confirm / reject a person |
| Robot & agent | the robot with labelled sensors, spec, and the perceive, understand, decide, act, learn loop |

---

## How it works

```mermaid
flowchart LR
  subgraph SIM["MuJoCo simulation (Python, headless, real time)"]
    SC["scene.py<br/>building, fire, people"] --> SE["sensors.py<br/>thermal, radar, depth,<br/>mics, gas, self-temp"]
    SE --> BR["brain.py<br/>perceive, understand, decide,<br/>act, learn. 10 Hz, numpy only"]
    BR -- "drive, speak" --> SC
    BR --> RP["report.py<br/>METHANE"]
  end
  SIM -- "SSE /api/state (15 Hz)<br/>/feed/*.jpg camera feeds" --> UI["Browser IC console<br/>three.js, draws state only"]
  UI -- "POST /api/cmd<br/>STOP, RECALL, room, confirm / reject" --> BR
  UI -. "optional, off by default" .-> AI["AI advisory<br/>Gemini, needs GEMINI_API_KEY<br/>never used for decisions"]
```

MuJoCo stays the simulator: physics, every sensor and the agent run in Python. The browser **only draws** the state it is sent and sends IC commands back. Nothing in the browser decides anything.

---

## How the agent works

`brain.py`, numpy only, 10 Hz:

```
PERCEIVE   thermal 160x120 LWIR · 60 GHz radar ring (36 rays, 6 m) + breathing micro-motion · depth/IR camera
           4-mic array (voice bearing) · CO + O2 cells · self-temperature · battery · radio
UNDERSTAND 0.25 m map: walls (radar), furniture vs wall (depth: an object whose top edge is seen below 1.4 m),
           heat, CO, O2, scanned area · people vs decoys (radiator, hot pipe, pet): logistic confidence + tracker
DECIDE     fixed priority: safety gate (no-go > 250 C, self 60 C, battery) > IC order > second look at a possible
           person (move for line of sight, 1 s radar breathing, re-check from another angle) > head for a heard voice
           > explore unmapped / unscanned area. Speed adapts: 0.7 m/s on known cool routes, 0.2 m/s near heat/people.
           PIN only with two sensors (thermal >= 0.8 AND breathing >= 0.5). Never declares an area empty.
ACT        drive · speaker instruction to conscious people (evacuate if the measured route stays < 60 C and 1.5 m
           from fire, else shelter in place) · crew route in priority order · METHANE · decision cards
LEARN      IC confirm / reject -> one logistic-regression step, saved to feedback.jsonl
```

Rescue priority is for the BA crew, **not clinical triage** (UK guidance: extrication and triage stay medically led):
- **P1:** breathing and silent, or in a hazardous spot (< 3 m from fire, > 60 C, CO > 400 ppm, O2 < 17%)
- **P2:** breathing, calling out, survivable spot
- **Possible:** warm and body-shaped, breathing not yet confirmed (crew must check)

The longer design is in [`docs/firescout-design.md`](docs/firescout-design.md).

---

## Results

Simulated, on 30 procedurally generated floors the robot has never seen, against a wall-following crew baseline. Numbers below are copied from [`firescout/results.md`](firescout/results.md), which `eval.py` generates. They are simulation results, not real-world performance.

| Metric | Result |
|---|---|
| Time to first confirmed casualty, FireScout | 48 s (IQR 28–59), on 13 of 21 floors with casualties |
| Time to first casualty, wall-following crew baseline | 222 s (IQR 214–242) |
| Casualty recall (confirmed pins) | 14 / 37 = 38% (95% CI 24%–54%) |
| Pin precision | 14 / 15 = 93% (95% CI 70%–99%) |
| Unconfirmed "possible" casualties flagged for the crew | 90 |
| Heat-limit breaches (robot within 0.8 m of a fire) | 0 ticks |
| Any card or report claiming an area is clear | 0 (by design) |
| Thermal scan coverage (median) | 88% of mapped free space |
| Brain loop latency p50 / p95 (laptop CPU) | 2.6 / 40.4 ms |

Recall is low by design: the robot only confirms a person with two sensors and flags the rest as "possible" for the crew to check. The baseline assumes the crew enters after 150 s with no thermal camera, so a crew with a thermal imaging camera would be faster. Full table and assumptions are in `results.md`.

---

## Fits the brief

| Brief | FireScout |
|---|---|
| Perceive from at least one simulated sensor | 6 sensor types, all simulated with noise from MuJoCo renders and ray casts |
| Decide from what it senses, not a script | every decision is computed from its own map; nothing is scripted (the decision log shows why) |
| Act: move / communicate | drives, talks to occupants, reports routes and METHANE to the IC |
| Keep it on the device | whole loop on CPU, p50 ~3 ms (headless); no cloud call in the decision loop |
| People in control of physical actions | IC STOP / RECALL / room priority; the safety gate cannot be overridden |

---

## Getting started

### Requirements
- Python 3 with `mujoco`, `numpy` and `opencv-python`
- A modern browser for the console
- Optional: `google-genai` and a `GEMINI_API_KEY` for the "Ask AI" advisory button

### Install and run
```bash
pip install -r firescout/requirements.txt
cd firescout
python web.py                       # live IC console -> open http://localhost:8765  (pick a scenario, press Sound)
python run.py                       # fallback: native MuJoCo viewer + IC panel (scenario picker first)
python eval.py --n 30 --workers 8   # headless evaluation -> results.md
python -m pytest -q                 # tests
```

---

## Usage

1. Run `python web.py` and open `http://localhost:8765`.
2. Pick a scenario. The robot starts at the doorway and begins searching.
3. Watch **People found** for the rescue order, and the **Decide** panel for why the robot did each thing.
4. Take control any time: **STOP**, **Recall to entry**, **Resume search**, or choose a room to search first.
5. Confirm or reject a person the robot found. It learns from that (one logistic-regression step, saved to `feedback.jsonl`).
6. Open **METHANE** for the incident report and **Robot & agent** for the sensor spec.

---

## Project structure

```
.
├── firescout/
│   ├── scene.py            Building generator + MJCF, fire and people
│   ├── sensors.py          Sensor models (thermal, radar, depth, mics, gas)
│   ├── brain.py            The agent: perceive, understand, decide, act, learn
│   ├── report.py           METHANE report
│   ├── web.py + web/       Live IC console (three.js front end)
│   ├── run.py              Native MuJoCo viewer fallback
│   ├── audio.py            Voices
│   ├── humans.py / assets.py   Asset pipelines
│   ├── eval.py             Evaluation -> results.md
│   ├── test_*.py           Tests (brain, eval, report, scene, sensors)
│   └── assets/             Furniture and people meshes, textures, audio clips
├── docs/
│   ├── firescout-design.md Design
│   └── screenshots/        Console screenshots used in this README
└── README.md
```

---

## Tech stack

| Layer | Choice |
|---|---|
| Simulation | MuJoCo 3 (physics, rendered sensors, ray casts) |
| Agent | Python, numpy only, 10 Hz loop, runs on CPU |
| Vision helpers | OpenCV |
| Console | Plain HTML/JS with three.js (vendored), served by a small Python HTTP server with Server-Sent Events |
| Tests | pytest |
| Optional | Gemini "Ask AI" advisory (off unless a key is set) |

---

## Privacy and safety

- **On-device decisions:** the brain loop uses only its own sensors and map. Ground truth is used only by the sensor models, occupant behaviour and the evaluation scorer.
- **Safety gate:** no-go above 250 C, retreat at a robot body temperature of 60 C, low-battery return. It cannot be overridden, not even by the IC.
- **People stay in control:** STOP, RECALL and room priority are always available.
- **Never declares an area empty:** a "scanned, nothing detected" area still needs a human search.
- **Optional AI advisory:** the "Ask AI what this camera shows" button is off unless `GEMINI_API_KEY` is set. It is advisory only and is not used for any decision. The endpoint only accepts requests from the console page itself.

---

## Honest limits

- Simulation only. Sensor models are simple and documented in `sensors.py`; fire growth, smoke and heat are engineered models (no CFD). Voices are synthesised.
- One floor; no stairs or doors to open; the robot base is planar.
- Breathing detection needs line of sight within ~2.5 m; 60 GHz radar does not see through rubble.
- A "scanned, nothing detected" area still needs a human search.
- Confirmed-casualty recall is 38% in simulation (see [Results](#results)).

---

## Real robot (estimate)

Lepton 3.5 thermal (~$164 + ~$100 board) · 60 GHz radar (~$150–300) · depth + IR camera (~$100) · 4-mic array + 10 W speaker (~$60) · Jetson Orin Nano Super ($249) · CO/O2 cells (~$100–200) · tracked base, motors, battery (~$300–600) · heat shield (~$100–300). **≈ $1.3k–2.3k, 3–5 kg.** These are prototype estimates, not a built robot.

---

## Roadmap

- [x] Perceive, understand, decide, act, learn loop on simulated sensors
- [x] Live IC console with rescue priority, camera feeds, routes and a decision log
- [x] Talks to conscious people and hands the IC a METHANE report
- [x] Evaluation on 30 unseen floors against a wall-following baseline
- [ ] Raise confirmed-casualty recall without lowering pin precision
- [ ] Stairs and doors (the robot base is planar and works on one floor today)
- [ ] Real hardware prototype (everything so far is simulation)

---

## Credits

Furniture: **NVIDIA SimReady assets** (CC-BY-4.0), converted by `assets.py`. People: **Quaternius Universal Base Characters** (CC0), posed and clothed by `humans.py`. Rendering: three.js (MIT). Voices: Windows offline speech.

## Team

Built by [@IyadZuberi](https://github.com/IyadZuberi).

## License

No licence has been chosen yet, so all rights are reserved for now. Third-party assets keep their own licences (see [Credits](#credits)).
