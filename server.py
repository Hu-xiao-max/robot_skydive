#!/usr/bin/env python3
"""Dual-arm piano robot: MuJoCo simulation + web UI + HTTP API.

    python server.py            # then open http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from sim import cameras as camlib
from sim.robot import HOME_EE, SIDES, STROKE, PianoRobot

WEB = Path(__file__).resolve().parent / "web"
robot: PianoRobot = None
cams: camlib.Cameras = None
running = True


class ApiError(Exception):
    def __init__(self, msg, status=400):
        super().__init__(msg)
        self.status = status


def _num(d, key, scale=1.0):
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ApiError(f"{key!r} must be a finite number")
    return float(v) * scale


def _side(s):
    s = s.upper()
    if s not in SIDES:
        raise ApiError("arm/hand must be L or R", 404)
    return s


def _wait_settled(side, timeout):
    deadline = time.monotonic() + min(max(timeout, 0.1), 60.0)
    time.sleep(0.03)
    while time.monotonic() < deadline:
        with robot.lock:
            if robot.arm_settled(side):
                return True
        time.sleep(0.02)
    return False


def _wait_finger_up(side, finger, timeout):
    """Block until a finger has come back up off the keys (so the hand can be moved safely)."""
    deadline = time.monotonic() + min(max(timeout, 0.1), 30.0)
    while time.monotonic() < deadline:
        f = robot.state()["hands"][side]["fingers"][finger]
        if f["flex"] <= 0.0 and (f["height_mm"] is None or f["height_mm"] >= 6.0):
            return True
        time.sleep(0.02)
    return False


def arm_move(side, b):
    deg = math.pi / 180
    pos = [_num(b, k) for k in ("x", "y", "z")]
    dpos = [_num(b, k) or 0.0 for k in ("dx", "dy", "dz")]
    rot = [_num(b, k, deg) for k in ("rx", "ry", "rz")]
    drot = [_num(b, k, deg) or 0.0 for k in ("drx", "dry", "drz")]
    res = robot.move_arm(
        side, pos=pos if any(v is not None for v in pos) else None, dpos=dpos if any(dpos) else None,
        rot=rot if any(v is not None for v in rot) else None, drot=drot if any(drot) else None,
        lin_speed=_num(b, "speed"), ang_speed=_num(b, "rot_speed", deg))
    if b.get("wait"):
        res["settled"] = _wait_settled(side, _num(b, "timeout") or 15.0)
    res["arm"] = robot.state()["arms"][side]
    return res


def arm_home(side, b):
    robot.move_arm(side, pos=list(HOME_EE[side]), rot=[0.0, 0.0, 0.0])
    res = {}
    if b.get("wait"):
        res["settled"] = _wait_settled(side, _num(b, "timeout") or 15.0)
    res["arm"] = robot.state()["arms"][side]
    return res


def hand_joints(side, b):
    targets = b.get("targets")
    if not isinstance(targets, dict) or not targets:
        raise ApiError('expected {"targets": {"FFJ3": 0.4, ...}} in radians')
    try:
        robot.set_hand_joints(side, {k: _num(targets, k) for k in targets}, speed=_num(b, "speed"))
    except ValueError as e:
        raise ApiError(str(e))
    return {"hand": robot.state()["hands"][side]}


def hand_preset(side, b):
    try:
        robot.set_hand_preset(side, str(b.get("name", "")))
    except ValueError as e:
        raise ApiError(str(e))
    return {"hand": robot.state()["hands"][side]}


def hand_finger(side, b):
    finger, action = str(b.get("finger", "")), b.get("action")
    res = {}
    try:
        if action == "tap":
            ms = _num(b, "duration_ms")
            dur = min(max((ms if ms is not None else 250.0) / 1000.0, 0.03), 20.0)
            robot.tap_finger(side, finger, duration=dur, flex=_num(b, "flex") or 1.0, speed=_num(b, "speed"))
            if b.get("wait"):           # return only once the finger is back up
                time.sleep(dur)
                res["finger_up"] = _wait_finger_up(side, finger, 2.0)
        else:
            flex = {"press": 1.0, "release": 0.0, "lift": -1.0}.get(action, _num(b, "flex"))
            if flex is None:
                raise ApiError('give "action": "press" | "release" | "lift" | "tap", or a numeric "flex" (-1 = lifted, 0 = ready, 1 = key down)')
            robot.set_finger(side, finger, flex, speed=_num(b, "speed"))
    except ValueError as e:
        raise ApiError(str(e))
    if action == "release" and b.get("wait"):
        res["finger_up"] = _wait_finger_up(side, finger, 2.0)
    res["finger"] = robot.state()["hands"][side]["fingers"][finger]
    return res


POST_ROUTES = {("arm", "move"): arm_move, ("arm", "home"): arm_home,
               ("arm", "stop"): lambda s, b: (robot.stop_arm(s), {"arm": robot.state()["arms"][s]})[1],
               ("hand", "joints"): hand_joints, ("hand", "preset"): hand_preset, ("hand", "finger"): hand_finger}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "PianoRobot/1.0"

    def log_message(self, fmt, *args):      # keep the terminal quiet
        pass

    def _send(self, status, body, ctype):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status=200):
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _guard(self, fn):
        try:
            fn()
        except ApiError as e:
            self._json({"ok": False, "error": str(e)}, e.status)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except TimeoutError as e:
            self._json({"ok": False, "error": str(e)}, 503)
        except Exception as e:      # noqa: BLE001 - report instead of dropping the connection
            self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    # ------------------------------------------------------------------ GET
    def _get(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        path = url.path
        if path in ("/", "/index.html"):
            return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self._json(robot.state())
        if path == "/api/info":
            info = robot.info()
            info["cameras"] = camlib.DESCRIPTIONS
            return self._json(info)
        if path == "/api/camera/free":
            return self._json(cams.free)
        if path == "/api/events":
            return self._events(int(q.get("since", -1)))
        if path.startswith("/camera/"):
            name, _, ext = path[len("/camera/"):].rpartition(".")
            if name not in camlib.NAMES or ext not in ("jpg", "mjpg"):
                raise ApiError(f"unknown camera; valid: {camlib.NAMES} with .jpg or .mjpg", 404)
            try:
                w, h = int(q.get("w", 960)), int(q.get("h", 540))
            except ValueError:
                raise ApiError("w and h must be integers")
            if ext == "jpg":
                _, jpg = cams.get(name, w, h)
                return self._send(200, jpg, "image/jpeg")
            return self._mjpeg(name, w, h)
        raise ApiError("not found", 404)

    def _mjpeg(self, name, w, h):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        seq = 0
        while running:
            seq, jpg = cams.get(name, w, h, newer_than=seq)
            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
            self.wfile.write(jpg)
            self.wfile.write(b"\r\n")

    def _events(self, since):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if since < 0:
            since = robot.event_seq
        while running:
            with robot.event_cv:
                robot.event_cv.wait_for(lambda: robot.event_seq > since, timeout=10.0)
                evs = [e for e in robot.events if e["seq"] > since]
            if not evs:
                self.wfile.write(b": keepalive\n\n")
            for e in evs:
                since = e["seq"]
                self.wfile.write(f"data: {json.dumps(e)}\n\n".encode())
            self.wfile.flush()

    # ------------------------------------------------------------------ POST
    def _post(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 65536:
            raise ApiError("request body too large", 413)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            raise ApiError("request body must be JSON")
        if not isinstance(body, dict):
            raise ApiError("request body must be a JSON object")
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        if parts == ["api", "reset"]:
            robot.reset()
            return self._json({"ok": True})
        if parts == ["api", "camera", "free"]:
            kw = {k: _num(body, k) for k in ("azimuth", "elevation", "distance", "d_azimuth", "d_elevation", "d_distance", "zoom")}
            if body.get("reset"):
                kw.update(camlib.FREE_DEFAULT)
            elif body.get("lookat") is not None:
                if not (isinstance(body["lookat"], list) and len(body["lookat"]) == 3):
                    raise ApiError("lookat must be [x, y, z]")
                kw["lookat"] = [_num({"v": v}, "v") for v in body["lookat"]]
            return self._json({"ok": True, "camera": cams.set_free(**kw)})
        if len(parts) == 4 and parts[0] == "api" and (parts[1], parts[3]) in POST_ROUTES:
            res = POST_ROUTES[(parts[1], parts[3])](_side(parts[2]), body)
            return self._json({"ok": True, **res})
        raise ApiError("not found", 404)


def sim_loop():
    """Real-time physics plus on-demand camera rendering. Runs on the main thread (it owns OpenGL)."""
    dt = robot.dt
    wall0, step0 = time.perf_counter(), robot.steps
    while running:
        behind = int((time.perf_counter() - wall0) / dt) - (robot.steps - step0)
        if behind > 250:                    # fell far behind (laptop slept, etc.): don't try to catch up
            wall0, step0, behind = time.perf_counter(), robot.steps, 0
        with robot.lock:
            if behind > 0:
                robot.step(min(behind, 20))
            cams.render_due()
        time.sleep(0.001)


def main():
    global robot, cams, running
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    print("building simulation ...", flush=True)
    robot = PianoRobot()
    cams = camlib.Cameras(robot)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"ready: http://{args.host}:{args.port}   (Ctrl+C to stop)", flush=True)
    try:
        sim_loop()
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        httpd.shutdown()


if __name__ == "__main__":
    main()
