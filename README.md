# Dual-Arm Dexterous Piano Robot

Two UR10e arms, each carrying a Shadow Dexterous Hand, sit at a full 88-key piano in a real-time [MuJoCo](https://mujoco.org) physics simulation. You drive them from a web page or over a plain HTTP API: move the end effectors, bend individual fingers, watch through eight cameras, and hear every key the fingers actually press.

![The web UI: overview camera, hand cameras, arm and finger controls, and the log of keys sounded](docs/screenshot.jpg)

## Features

- **Physical piano.** Every key is a hinged body with a spring and a 10 mm dip. A note sounds only when a fingertip pushes the key past 60 % of its travel, and its velocity comes from how fast the key was moving.
- **Two arms, two hands.** Each UR10e is driven in Cartesian space by resolved-rate inverse kinematics with speed limits and a clamped workspace. Each Shadow Hand exposes its 20 actuators, plus per-finger `press` / `release` / `lift` / `tap` strokes that travel straight down onto the key.
- **Eight cameras.** Overview, top, front, one on each palm, an overhead close-up that follows each hand, and a free orbit camera. Each is available as a JPEG snapshot or an MJPEG stream.
- **Sound in the browser.** Key events stream to the page over Server-Sent Events and a built-in synthesiser plays them.
- **Everything is an API call.** Each button on the page sends one HTTP request, so scripts and agents can do anything a person can.

## Quick start

You need Python 3 and git. Tested on macOS with Python 3.14 and MuJoCo 4.1.

```sh
git clone https://github.com/Hu-xiao-max/robot_skydive.git
cd robot_skydive
./run.sh
```

Then open <http://127.0.0.1:8000>.

On first run, `run.sh` creates a virtualenv, installs `mujoco`, `numpy` and `pillow`, and downloads the two robot models from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) into `third_party/`. Pass `--port` or `--host` to change where it listens.

The server has no authentication. It listens on `127.0.0.1` by default; only bind it to another address on a network you trust.

On a headless Linux machine, set `MUJOCO_GL=egl` so MuJoCo can render off-screen.

## HTTP API

Request and response bodies are JSON. `{L|R}` selects the left or right arm and hand.

| Request | What it does |
| --- | --- |
| `GET /api/state` | End-effector poses, joint angles, fingertip positions, the key under each fingertip, keys held down |
| `GET /api/info` | Frames, workspace limits, joint ranges, presets, and the position and frequency of all 88 keys |
| `GET /api/events` | Server-Sent Events stream of `key_on` / `key_off` |
| `POST /api/arm/{L\|R}/move` | Move the end effector: `x` `y` `z` (absolute, metres) or `dx` `dy` `dz` (relative); `rx` `ry` `rz` or `drx` `dry` `drz` (degrees); optional `speed` (m/s), `rot_speed` (deg/s), `wait` |
| `POST /api/arm/{L\|R}/home` | Return to the home pose |
| `POST /api/arm/{L\|R}/stop` | Stop where it is |
| `POST /api/hand/{L\|R}/finger` | `{"finger": "index", "action": "press" \| "release" \| "lift" \| "tap"}`, or a numeric `flex` from -1 (lifted) to 1 (key down). `tap` takes `duration_ms` |
| `POST /api/hand/{L\|R}/joints` | `{"targets": {"FFJ3": 0.4, ...}}` in radians, for any of the 20 hand actuators |
| `POST /api/hand/{L\|R}/preset` | `{"name": "ready" \| "open" \| "fist"}` |
| `GET /camera/{name}.jpg?w=960&h=540` | One frame. `name` is `overview`, `top`, `front`, `wrist_L`, `wrist_R`, `track_L`, `track_R` or `free`. Use `.mjpg` for a stream |
| `POST /api/camera/free` | Aim the orbit camera: `azimuth`, `elevation`, `distance`, `lookat` |
| `POST /api/reset` | Reset the simulation |

With `"wait": true`, a move returns once the arm has settled, and a tap returns once the finger is back up, so the next command is safe to send.

### Example: play two notes

At the home pose the right hand rests with its thumb on C4 and its pinky on G4.

```sh
# Tap D4 with the right index finger
curl -X POST 127.0.0.1:8000/api/hand/R/finger \
  -d '{"finger": "index", "action": "tap", "duration_ms": 300, "wait": true}'

# Shift the right hand one white key toward the treble (23.5 mm), then tap E4
curl -X POST 127.0.0.1:8000/api/arm/R/move -d '{"dx": 0.0235, "wait": true}'
curl -X POST 127.0.0.1:8000/api/hand/R/finger \
  -d '{"finger": "index", "action": "tap", "duration_ms": 300, "wait": true}'

# See where the fingertips are and grab a picture from above
curl 127.0.0.1:8000/api/state
curl -o top.jpg '127.0.0.1:8000/camera/top.jpg?w=960&h=540'
```

[examples/country-roads-events.jsonl](examples/country-roads-events.jsonl) is the `/api/events` log of a complete take played this way: 58 notes, each with its pitch, velocity and simulation time.

## Coordinate frame

World frame, in metres: **+X** toward the treble (the player's right), **+Y** away from the player toward the back of the keys, **+Z** up. The end effector is the palm frame of each hand. With all rotations at zero the palm faces down and the fingers point along +Y.

## Project layout

| Path | Contents |
| --- | --- |
| `server.py` | HTTP server, API routes, real-time simulation loop |
| `sim/scene.py` | Builds the piano and attaches the arms and hands |
| `sim/robot.py` | Arm and hand control, key sensing, events, state |
| `sim/cameras.py` | Camera rendering and frame delivery |
| `web/index.html` | The web UI and the piano synthesiser, in one file |
| `run.sh` | One-step launcher |

## Credits

- [MuJoCo](https://github.com/google-deepmind/mujoco) physics engine, by Google DeepMind.
- Robot models from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): the Universal Robots UR10e (BSD-3-Clause) and the Shadow Dexterous Hand (Apache-2.0). They are downloaded at first run, not redistributed here.
