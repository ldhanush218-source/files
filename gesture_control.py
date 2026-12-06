#!/usr/bin/env python3
"""
Gesture control for "My Laboratory, My Home" 3D appliances.

Webcam + MediaPipe hand tracking → WebSocket (ws://localhost:8765) → every open appliance page.

    RIGHT hand
      open hand (5 fingers) ...... EXPLODE into parts
      fist (all closed) .......... ASSEMBLE

    LEFT hand
      fist + twist your wrist .... ROTATE (joystick: twist a little and hold; straighten or open to stop)
      thumb + index spread ....... SPEED UP   (pinch them together to slow down)

Run:   Mac: python3 gesture_control.py   Windows: py gesture_control.py   (add --camera 1 for another camera)
       or just double-click "Start My Lab.app" (Mac) / "Start My Lab.bat" (Windows)
Keys:  Q / Esc quit · R reset · I invert rotation · S swap left/right hands
Needs: pip install -r requirements.txt   (Python 3.9 - 3.12)
"""

import argparse
import asyncio
import json
import math
import os
import sys
import threading
import time
from collections import deque

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # Windows: fast camera open
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from websockets.asyncio.server import serve, broadcast

HOST, PORT = "localhost", 8765

# ── Tuning ──────────────────────────────────────────────────────────────────
EXPLODE_EASE = 0.12      # how quickly explode follows the right hand (0–1 per frame)
STABLE_FRAMES = 4        # a pose must hold this many frames before it counts
TWIST_DEADZONE = 8.0     # twist (degrees from where your fist started) that is ignored — the 'centre'
TWIST_SPEED = 4.0        # model turns this many degrees per second for each degree of twist past the centre
MAX_TURN = 200.0         # fastest turn, degrees per second
PINCH_CLOSED = 0.18      # thumb–index gap (in hand-sizes) that means speed 0
PINCH_OPEN = 1.05        # thumb–index gap that means speed 100
SPEED_EASE = 0.25
SEND_HZ = 30

# ── WebSocket server (background thread) ────────────────────────────────────
clients = set()
state = {"explode": 0, "speed": 0}
loop = asyncio.new_event_loop()


async def handler(ws):
    clients.add(ws)
    try:
        await ws.send(json.dumps(state))
        await ws.wait_closed()
    finally:
        clients.discard(ws)


def run_server():
    asyncio.set_event_loop(loop)

    async def main():
        async with serve(handler, HOST, PORT):
            await asyncio.Future()

    loop.run_until_complete(main())


def send(msg):
    if clients:
        loop.call_soon_threadsafe(broadcast, set(clients), json.dumps(msg))


# ── Hand geometry ───────────────────────────────────────────────────────────
TIPS, PIPS = [8, 12, 16, 20], [6, 10, 14, 18]


def pts(landmarks, w, h):
    return [(p.x * w, p.y * h) for p in landmarks.landmark]


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def fingers_up(p):
    """[thumb, index, middle, ring, pinky] → True if extended."""
    wrist, size = p[0], dist(p[0], p[9]) or 1
    thumb = dist(p[4], p[17]) > dist(p[3], p[17]) * 1.1 and dist(p[4], p[5]) > 0.45 * size
    others = [dist(p[t], wrist) > dist(p[q], wrist) * 1.12 for t, q in zip(TIPS, PIPS)]
    return [thumb] + others


def pose_of(up):
    if all(up):
        return "OPEN"
    if not any(up[1:]):          # index..pinky all folded
        return "FIST"
    return "NONE"


def knuckle_angle(p):
    """Angle (degrees) of the knuckle line index→pinky; turns when the wrist twists."""
    return math.degrees(math.atan2(p[17][1] - p[5][1], p[17][0] - p[5][0]))


class Stable:
    """Only report a pose after it has held for STABLE_FRAMES frames."""
    def __init__(self):
        self.hist, self.value = deque(maxlen=STABLE_FRAMES), "NONE"

    def update(self, pose):
        self.hist.append(pose)
        if len(self.hist) == STABLE_FRAMES and len(set(self.hist)) == 1:
            self.value = pose
        return self.value


# ── Minimal light overlay ───────────────────────────────────────────────────
def load_font(size, bold=False):
    for path in (["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else
                 ["/System/Library/Fonts/Helvetica.ttc", "C:/Windows/Fonts/arial.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


FONT, FONT_B = load_font(14), load_font(14, True)
SLATE, MUTED, GREEN, AMBER, BLUE = (51, 65, 85), (100, 116, 139), (22, 163, 74), (217, 119, 6), (37, 99, 235)
HAND_LINE = (235, 238, 242)            # light grey-white skeleton (BGR ≈ RGB here)


def draw_hand(frame, hand, conn, tint):
    for a, b in conn:
        cv2.line(frame, tuple(map(int, hand[a])), tuple(map(int, hand[b])), HAND_LINE, 1, cv2.LINE_AA)
    for p in hand:
        cv2.circle(frame, tuple(map(int, p)), 3, tint, -1, cv2.LINE_AA)


def draw_bar(frame, items):
    """One light status bar across the top. items: list of (text, rgb, bold)."""
    h, w = frame.shape[:2]
    top = frame[:44].copy()
    cv2.rectangle(top, (0, 0), (w, 44), (250, 250, 248), -1)
    cv2.addWeighted(top, 0.88, frame[:44], 0.12, 0, frame[:44])
    cv2.line(frame, (0, 44), (w, 44), (226, 232, 240), 1)
    img = Image.fromarray(cv2.cvtColor(frame[:44], cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    x = 16
    for text, color, bold in items:
        f = FONT_B if bold else FONT
        d.text((x, 22), text, font=f, fill=color, anchor="lm")
        x += int(d.textlength(text, font=f)) + (8 if text.endswith(":") else 26)
    frame[:44] = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# ── Main ────────────────────────────────────────────────────────────────────
VERSION = "camera-fix 3"   # printed at start, so you can tell which copy is running
DARK = 6          # average brightness below this = black picture (covered / blocked camera)
PROBE_TIMEOUT = 8 # seconds to wait for a picture from one camera before skipping it


def grab(cap, tries=20):
    """Read up to `tries` frames. Return a bright frame as soon as one arrives,
    else the last frame that came through (maybe black), else None."""
    got = None
    for _ in range(tries):
        ok, f = cap.read()
        if ok and f is not None and f.size:
            got = f
            if f.mean() > DARK:
                return f
        time.sleep(0.05)
    return got


def probe(index, backend, mjpg=False):
    """Open one camera and wait for a picture, in a helper thread with a time limit:
    some camera drivers open fine and then hang forever on the first read."""
    box = {"abandoned": False}

    def work():
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release(); return
        if mjpg:                                 # many USB webcams only send pictures in MJPG mode
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        f = grab(cap)
        if f is not None:                        # ask for a wider picture; fall back if not possible
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
            f = grab(cap, 10)
            if f is None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                f = grab(cap, 10)
        if f is None or box["abandoned"]:
            cap.release(); return
        box["cap"], box["frame"] = cap, f

    t = threading.Thread(target=work, daemon=True)
    t.start(); t.join(PROBE_TIMEOUT)
    if t.is_alive():
        box["abandoned"] = True                  # driver is stuck: leave it and try the next one
        return None, None, "no answer (driver stuck)"
    if "cap" not in box:
        return None, None, "no picture"
    return box["cap"], box["frame"], "ok"


BACKENDS = {"msmf": (cv2.CAP_MSMF, "Media Foundation", False), "dshow": (cv2.CAP_DSHOW, "DirectShow", False),
            "dshow-mjpg": (cv2.CAP_DSHOW, "DirectShow + MJPG", True), "auto": (cv2.CAP_ANY, "auto", False)}


def open_camera(index=None, backend=None):
    """Find a camera that really sends pictures (not just one that 'opens').
    Tries camera 0, 1, 2 (or only `index`); on Windows Media Foundation, then DirectShow.
    Returns a Camera or None."""
    if backend:
        order = [BACKENDS[backend]]
    elif sys.platform.startswith("win"):
        order = [BACKENDS["msmf"], BACKENDS["dshow"], BACKENDS["dshow-mjpg"]]
    else:
        order = [BACKENDS["auto"]]
    indices = [index] if index is not None else [0, 1, 2]
    dark = None                                  # a camera that works but shows black: last resort
    for i in indices:
        for be, name, mjpg in order:
            print(f"  trying camera {i} ({name})...", end=" ", flush=True)
            cap, f, why = probe(i, be, mjpg)
            if cap is None:
                print(why, flush=True); continue
            desc = f"camera {i} ({name}, {f.shape[1]}x{f.shape[0]})"
            if f.mean() > DARK:
                print("picture OK", flush=True)
                print(f"  using {desc}", flush=True)
                if dark: dark[0].release()
                return Camera(cap, desc)
            print("picture is black", flush=True)
            if dark is None: dark = (cap, desc)
            else: cap.release()
    if dark:
        print(f"  using {dark[1]} - but its picture is BLACK (see the tips in the camera window)", flush=True)
        return Camera(*dark)
    return None


class Camera:
    """Reads frames in a background thread, so a camera that stops sending
    can never freeze the window (it shows help instead)."""
    def __init__(self, cap, desc):
        self.cap, self.desc = cap, desc
        self.frame, self.fid, self.t = None, 0, time.time()
        self.alive = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.alive:
            ok, f = self.cap.read()
            if ok and f is not None and f.size:
                self.frame, self.fid, self.t = f, self.fid + 1, time.time()
            else:
                time.sleep(0.03)
        self.cap.release()

    def get(self):
        """(latest frame, its number, seconds since it arrived)"""
        return self.frame, self.fid, time.time() - self.t

    def release(self):
        self.alive = False


HELP_LINES = [
    "Check: camera privacy slider open?  Camera key (F8/F10/F12) on?",
    "Close Zoom / Teams / Camera app - only one app can use the camera.",
    "Windows: Settings > Privacy & security > Camera > allow desktop apps",
    "Mac: System Settings > Privacy & Security > Camera > Terminal on",
    "Other camera: run the start file with  --camera 1    |   Q = quit",
]


def message_frame(title, w=960, h=540):
    """A dark frame with a title and the help lines (shown instead of a blank window)."""
    img = np.full((h, w, 3), (38, 32, 28), np.uint8)
    cv2.putText(img, title, (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (80, 200, 255), 2, cv2.LINE_AA)
    for k, line in enumerate(HELP_LINES):
        cv2.putText(img, line, (40, 220 + k * 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
    return img


def overlay_help(frame, title):
    """Draw the help on top of a (black) camera picture."""
    h, w = frame.shape[:2]
    msg = message_frame(title, w, h)
    cv2.addWeighted(msg, 0.85, frame, 0.15, 0, frame)


def main():
    ap = argparse.ArgumentParser(description="Hand-gesture control for the 3D appliance pages")
    ap.add_argument("--camera", type=int, default=None, help="camera index (default: find one that works)")
    ap.add_argument("--backend", choices=sorted(BACKENDS), default=None,
                    help="camera method: msmf, dshow or dshow-mjpg (Windows), auto (default: try them in turn)")
    ap.add_argument("--swap-hands", action="store_true", help="use if the camera mixes up your left and right hand")
    args = ap.parse_args()
    swap = args.swap_hands

    threading.Thread(target=run_server, daemon=True).start()
    print(f"Gesture server running on ws://{HOST}:{PORT}")
    print("RIGHT: open hand = explode · fist = assemble")
    print("LEFT : fist + twist wrist = rotate · spread/pinch thumb+index = speed")
    print("Keys : Q quit · R reset · I invert rotation · S swap hands (if L/R tags are on the wrong hands)")

    print(f"Looking for a camera that sends a picture...  [{VERSION}]", flush=True)
    cam = open_camera(args.camera, args.backend)
    if cam is None:
        print("\nNo camera sent a picture. The window shows what to check; it keeps retrying.", flush=True)

    hands = mp.solutions.hands.Hands(model_complexity=1, max_num_hands=2,
                                     min_detection_confidence=0.6, min_tracking_confidence=0.5)
    conn = list(mp.solutions.hands.HAND_CONNECTIONS)
    win = "Gesture Control"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    explode = explode_target = speed = 0.0
    sent_explode = sent_speed = None
    right_pose, left_pose = Stable(), Stable()
    neutral, twist, acc_yaw, invert = None, 0.0, 0.0, 1.0
    last_send, last_t = 0.0, time.time()

    dark_since, last_fid, waiting_since = None, 0, time.time()
    while True:
        frame, fid, age = cam.get() if cam is not None else (None, 0, 99.0)
        if frame is None or age > 2.0:                   # nothing new from the camera for 2 s
            cv2.imshow(win, message_frame("No picture from the camera" + (" yet..." if frame is None else " - it stopped")))
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if time.time() - waiting_since > 4:          # look for a camera again
                cv2.imshow(win, message_frame("Looking for a camera again..."))
                cv2.waitKey(1)
                print("No picture - looking for a camera again...", flush=True)
                if cam is not None:
                    cam.release()
                cam = open_camera(args.camera, args.backend)
                waiting_since = time.time()
            continue
        waiting_since = time.time()
        if fid == last_fid:                              # no new frame yet: keep the window alive
            key = cv2.waitKey(5) & 0xFF
            if key in (ord("q"), 27):
                break
            continue
        last_fid = fid
        frame = cv2.flip(frame, 1)                       # mirror view (a new copy: safe from the reader thread)
        if frame.mean() < DARK:                          # black picture: covered or blocked camera
            dark_since = dark_since or time.time()
        else:
            dark_since = None
        h, w = frame.shape[:2]
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        right = left = None
        if res.multi_hand_landmarks:
            for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                is_right = (hd.classification[0].label == "Right") != swap
                if is_right: right = pts(lm, w, h)
                else: left = pts(lm, w, h)

        # RIGHT: open → explode, fist → assemble
        rp = right_pose.update(pose_of(fingers_up(right)) if right else "NONE")
        if right and rp == "OPEN": explode_target = 100.0
        elif right and rp == "FIST": explode_target = 0.0
        explode += (explode_target - explode) * EXPLODE_EASE

        # LEFT: fist + wrist twist → rotate (joystick) ; otherwise thumb–index gap → speed
        now = time.time(); dt = min(0.1, now - last_t); last_t = now
        lp = left_pose.update(pose_of(fingers_up(left)) if left else "NONE")
        if left and lp == "FIST":
            ang = knuckle_angle(left)
            if neutral is None:
                neutral = ang                                  # the angle your fist starts at = centre
            twist = (ang - neutral + 180) % 360 - 180          # degrees away from centre, unwrapped
            past = abs(twist) - TWIST_DEADZONE
            if past > 0:
                rate = min(MAX_TURN, past * TWIST_SPEED) * (1 if twist > 0 else -1)
                acc_yaw += rate * dt * invert
        else:
            neutral, twist = None, 0.0
            if left:
                size = dist(left[0], left[9]) or 1
                target = (dist(left[4], left[8]) / size - PINCH_CLOSED) / (PINCH_OPEN - PINCH_CLOSED) * 100
                speed += (max(0.0, min(100.0, target)) - speed) * SPEED_EASE

        # Send only what changed, ~30 times a second
        if now - last_send >= 1 / SEND_HZ:
            last_send = now
            msg = {}
            e, s = int(round(explode)), int(round(speed))
            if e != sent_explode: msg["explode"] = sent_explode = e
            if s != sent_speed: msg["speed"] = sent_speed = s
            if abs(acc_yaw) > 0.05:
                msg["dyaw"] = round(acc_yaw, 2); acc_yaw = 0.0
            if msg:
                state.update({k: v for k, v in msg.items() if k in state})
                send(msg)

        # Minimal overlay
        if right:
            draw_hand(frame, right, conn, (246, 130, 59))           # soft blue dots (BGR)
            cv2.putText(frame, "R", (int(right[0][0]) - 6, int(right[0][1]) + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (246, 130, 59), 2, cv2.LINE_AA)
        if left:
            draw_hand(frame, left, conn, (129, 197, 34))            # soft green dots (BGR)
            cv2.putText(frame, "L", (int(left[0][0]) - 6, int(left[0][1]) + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (129, 197, 34), 2, cv2.LINE_AA)
        r_txt = {"OPEN": "Explode", "FIST": "Assemble"}.get(rp, "—") if right else "not seen"
        if not left: l_txt = "not seen"
        elif lp == "FIST":
            l_txt = (f"Rotating {'▶' if twist > 0 else '◀'}  ({int(abs(twist))}°)" if abs(twist) > TWIST_DEADZONE
                     else f"Fist — twist to rotate  ({int(abs(twist))}°)")
        else: l_txt = f"Speed {int(speed)}%"
        draw_bar(frame, [
            ("●", GREEN if clients else AMBER, True),
            (f"{len(clients)} page{'s' if len(clients) != 1 else ''}" if clients else "waiting for pages", MUTED, False),
            ("Right:", SLATE, True), (f"{r_txt}  ·  {int(explode)}%", BLUE, False),
            ("Left:", SLATE, True), (l_txt, AMBER if l_txt.startswith("Rot") else GREEN, False),
        ])
        if dark_since and time.time() - dark_since > 1.5:
            overlay_help(frame, "The camera picture is black")
        cv2.imshow(win, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            explode = explode_target = speed = 0.0
        if key == ord("i"):
            invert = -invert
        if key == ord("s"):
            swap = not swap

    if cam is not None:
        cam.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
