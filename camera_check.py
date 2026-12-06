#!/usr/bin/env python3
"""
Camera check for "My Laboratory, My Home".

Tests every camera with every camera method, checks the Windows camera
settings, writes the results to camera_report.txt and shows the picture
from the first camera that works.

Run:  double-click "Camera Check.bat" (Windows)   or   python3 camera_check.py
"""
import os
import platform
import subprocess
import sys
import threading
import time

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # Windows: fast camera open
HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "camera_report.txt")
WIN = sys.platform.startswith("win")
TIMEOUT = 8          # seconds to wait for one camera before calling it stuck
DARK = 6             # average brightness at or below this = black picture
lines = []


def out(text=""):
    print(text, flush=True)
    lines.append(text)


def save_report():
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


out("CAMERA CHECK - My Laboratory, My Home")
out(time.strftime("%Y-%m-%d %H:%M"))
out(f"Python  {platform.python_version()}  ({sys.executable})")
out(f"System  {platform.platform()}")
try:
    import cv2
    import numpy as np
except Exception as e:                       # noqa: BLE001
    out(f"\nOpenCV could not be loaded: {e}")
    out("Install the libraries first:  py -3.12 -m pip install -r requirements.txt")
    save_report()
    sys.exit(1)
out(f"OpenCV  {cv2.__version__}")


# ---------- Windows settings ----------
def windows_settings():
    import winreg
    base = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"
    out("\nWINDOWS CAMERA SETTINGS  (Allow = good, Deny = blocked)")
    for hive, who in ((winreg.HKEY_LOCAL_MACHINE, "whole PC "), (winreg.HKEY_CURRENT_USER, "this user")):
        for sub, label in (("", "Camera access      "), ("\\NonPackaged", "Desktop apps access")):
            try:
                with winreg.OpenKey(hive, base + sub) as k:
                    value = winreg.QueryValueEx(k, "Value")[0]
            except OSError:
                value = "(not set = Allow)"
            out(f"  {label} ({who}): {value}")

    busy = []

    def walk(path):
        try:
            key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, path)
        except OSError:
            return
        with key:
            i = 0
            while True:
                try:
                    name = winreg.EnumKey(key, i)
                except OSError:
                    break
                i += 1
                if name == "NonPackaged":
                    walk(path + "\\" + name)
                    continue
                try:
                    with winreg.OpenKey(key, name) as app:
                        start = winreg.QueryValueEx(app, "LastUsedTimeStart")[0]
                        stop = winreg.QueryValueEx(app, "LastUsedTimeStop")[0]
                    if start and not stop:
                        busy.append(name.replace("#", "\\").split("\\")[-1])
                except OSError:
                    pass

    walk(base)
    out("  Apps using the camera right now: " + (", ".join(busy) if busy else "none"))

    try:
        ps = ("Get-PnpDevice -Class Camera,Image -PresentOnly -ErrorAction SilentlyContinue | "
              "ForEach-Object { $_.Status + '   ' + $_.FriendlyName }")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=25)
        devices = [d.strip() for d in r.stdout.splitlines() if d.strip()]
        out("  Camera devices (OK = working):" + ("" if devices else "  NONE FOUND"))
        for d in devices:
            out("    " + d)
    except Exception as e:                   # noqa: BLE001
        out(f"  Camera devices: could not list ({e})")


if WIN:
    try:
        windows_settings()
    except Exception as e:                   # noqa: BLE001
        out(f"  (could not read Windows settings: {e})")


# ---------- test each camera ----------
def probe(index, backend, mjpg):
    box = {}

    def work():
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            box["res"] = "not found"
            cap.release()
            return
        if mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        got, n = None, 0
        for _ in range(30):
            ok, f = cap.read()
            if ok and f is not None and f.size:
                got, n = f, n + 1
                if n >= 3 and f.mean() > DARK:
                    break
            time.sleep(0.05)
        cap.release()
        if got is None:
            box["res"] = "opens, but sends NO picture"
            return
        b = got.mean()
        box["res"] = f"PICTURE {got.shape[1]}x{got.shape[0]}, brightness {b:.0f}" + ("   <- BLACK" if b <= DARK else "   <- WORKS")
        box["good"] = b > DARK

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(TIMEOUT)
    if t.is_alive():
        return f"STUCK - no answer in {TIMEOUT} s (driver hangs)", False
    return box.get("res", "?"), box.get("good", False)


if WIN:
    methods = [("msmf", cv2.CAP_MSMF, "Media Foundation", False),
               ("dshow", cv2.CAP_DSHOW, "DirectShow", False),
               ("dshow-mjpg", cv2.CAP_DSHOW, "DirectShow + MJPG", True)]
else:
    methods = [("auto", cv2.CAP_ANY, "auto", False)]

out("\nCAMERA TESTS")
working, results = [], []
for i in range(4):
    for key, backend, name, mjpg in methods:
        res, good = probe(i, backend, mjpg)
        results.append(res)
        out(f"  camera {i}  {name:18}  {res}")
        if good:
            working.append((i, key, backend, name, mjpg))

# ---------- verdict ----------
out("\nRESULT")
if working:
    i, key, backend, name, mjpg = working[0]
    out(f"  Camera {i} works with {name}.")
    start = "Start My Lab.bat" if WIN else "./Start My Lab.command"
    out("  The start file finds it by itself. If it still does not, start it with:")
    out(f'    "{start}" --camera {i} --backend {key}')
else:
    out("  No camera sent a picture.")
    if any("STUCK" in r for r in results):
        out("  - A camera driver hangs: restart the PC; update the camera driver (Device Manager > Cameras).")
    if any("BLACK" in r for r in results):
        out("  - Picture is black: open the privacy slider / press the camera key (F8, F10 or F12).")
    if any("NO picture" in r for r in results) or any("BLACK" in r for r in results):
        out("  - Antivirus 'webcam protection' (Kaspersky, Avast, Norton, McAfee...) may block Python: allow it there.")
        out("  - Close every app that uses the camera (Zoom, Teams, Camera app, browser video calls).")
    if all(r == "not found" for r in results):
        out("  - Windows sees no usable camera: check Device Manager > Cameras, plug it in again, restart.")
    out("  - Settings > Privacy & security > Camera: turn ON 'Camera access' and 'Let desktop apps access your camera'.")
    out("  - Test the Windows Camera app: if it is black there too, the problem is the camera itself.")
save_report()
out(f"\nReport saved: {REPORT}")

# ---------- live preview of the working camera ----------
if working:
    i, key, backend, name, mjpg = working[0]
    cap = cv2.VideoCapture(i, backend)
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    title = f"Camera check - camera {i} ({name}) - press Q to close"
    end = time.time() + 15
    while time.time() < end:
        ok, f = cap.read()
        if ok and f is not None:
            f = cv2.flip(f, 1)
            cv2.putText(f, "This camera works! Press Q to close.", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 220, 80), 2, cv2.LINE_AA)
            cv2.imshow(title, f)
        if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()

if WIN:
    try:
        os.startfile(REPORT)                 # opens the report in Notepad, ready to copy
    except Exception:                        # noqa: BLE001
        pass
