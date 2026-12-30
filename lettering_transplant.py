#!/usr/bin/env python3
"""
lettering_transplant.py   (ONE FILE: window + command line)
=======================
Move the English lettering from B/W scans into the colour pages of the same manga
(cleaned or not: Japanese inside white bubbles is wiped first), without regenerating or redrawing any artwork.

No AI draws or repaints anything. Both versions contain the same drawing, so the
job is image registration (optional AI models only look for text and bubbles):

  1. match   every colour page to its English page (thumbnail shortlist, then
             SIFT + RANSAC verification; spreads are handled by joining two
             English pages)
  2. warp    the English page onto the colour page
  3. find    speech bubbles in the colour page (enclosed white regions)
  4. copy    only the English ink that falls inside those bubbles
             (optionally also loose dialogue sitting on the white page margin)

Everything outside the bubble masks is byte-identical to the colour page.

Sub-commands
------------
  pair   one colour page + one English page  -> one output image (good for tuning)
  match  scan folders, write matches.json (editable by hand)
  run    apply matches.json, write the finished pages
  auto   match + run
  (no sub-command)  open the window (needs tkinter)

Window:  python lettering_transplant.py          (no arguments opens the window)

Examples (Windows)
------------------
  python lettering_transplant.py pair ^
      --color "C:\\manga\\colour\\vol 1 - Clean\\012.jpg" ^
      --english "C:\\manga\\english\\vol 1\\p012.jpg" ^
      --out test.jpg --debug

  python lettering_transplant.py auto ^
      --color "C:\\manga\\colour" --color-glob "*Clean" ^
      --english "C:\\manga\\english" --english-glob "vol *" ^
      --out "C:\\manga\\finished" --workers 6

Requires: pip install opencv-python-headless numpy pillow   (pillow-avif-plugin for old Pillow + .avif)
"""
from __future__ import annotations

import argparse
import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # before numpy is loaded. One thread for its maths in every worker: 12 workers with 16 threads each only get in each other's way
    _os.environ.setdefault(_v, "1")
import csv
import hashlib
import json
import math
import os
import platform
import queue
import random
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

try:  # .avif support on older Pillow builds
    import pillow_avif  # noqa: F401
except Exception:
    pass
from PIL import Image

def _appdata_file(name: str) -> Path:
    """Per-user files (settings, hand adjustments) live in the user's app-data folder (Windows: %APPDATA%\\LetteringTransplant), not next to the
    script, so deleting or moving the program never deletes them. A copy left next to the script by an older version is copied over once."""
    base = os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    d = Path(base) / "LetteringTransplant"
    if Path(__file__).resolve().with_name("portable.txt").exists():  # portable version: everything stays in its own folder
        d = Path(__file__).resolve().parent / "data"
    new = d / name
    old = Path(__file__).resolve().with_name(name)
    try:
        d.mkdir(parents=True, exist_ok=True)
        if not new.exists() and old.exists():
            new.write_bytes(old.read_bytes())
    except OSError:
        return old
    return new


NUDGE_FILE = _appdata_file("lettering_transplant_nudges.json")

# ---------------------------------------------------------------- how strong is this PC, and how many workers should it use
GB_PER_WORKER = 0.64  # peak memory of one page being lettered (a 1520x2400 colour page plus its English page and masks)


def page_size(path) -> tuple:
    """(width, height) from the file's header, without decoding the picture. (0, 0) when it can't be read."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:  # noqa: BLE001
        fault()
        try:
            h, w = imread(path).shape[:2]
            return w, h
        except (Exception, SystemExit):  # noqa: BLE001
            fault()
            return 0, 0


ENGINE = 91  # goes up when pages come out differently: drafts made by an older version are then made again
WORK_H, WORK_W = 2400, 1520


def work_scale(w: int, h: int) -> float:
    """How much a page is enlarged (or reduced) while it is worked on. Every page is handled at about the same size, so the size of your files makes no difference; the result has the size of your page."""
    if not w or not h or os.environ.get("LT_NO_WORKSCALE"):
        return 1.0
    s = WORK_W / w if h > 2.2 * w else WORK_H / h
    return 1.0 if 0.8 <= s <= 1.15 else min(s, 4.0)


def page_gb(size) -> float:
    """Peak memory of one worker for a page of this size (measured: 1520x2400 = 0.51 GB, a double page 1.45 GB; a quarter is kept in hand for single ones). Counts the size the page is worked on at."""
    w, h = size
    if w and h:
        s = work_scale(w, h)
        w, h = w * s, h * s
    return (0.16 + 0.19 * (w * h / 1e6) if w > 1.15 * h else 0.15 + 0.134 * (w * h / 1e6)) if w and h else GB_PER_WORKER


def hardware_info() -> dict:
    """Logical cores and memory (total / free), read without any extra package."""
    info = {"cores": os.cpu_count() or 2, "ram_total_gb": None, "ram_free_gb": None, "os": platform.platform()}
    try:
        if os.name == "nt":
            import ctypes

            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MEMSTAT()
            m.dwLength = ctypes.sizeof(MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            info["ram_total_gb"], info["ram_free_gb"] = m.ullTotalPhys / 2**30, m.ullAvailPhys / 2**30
        else:
            if sys.platform == "darwin":
                tot = int(subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout) / 2**30
                vm = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=5).stdout
                pg = int(re.search(r"page size of (\d+)", vm).group(1))
                info["ram_total_gb"], info["ram_free_gb"] = tot, pg * sum(int(m) for m in re.findall(r"Pages (?:free|inactive|speculative|purgeable):\s+(\d+)", vm)) / 2**30
                return info
            kv = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, _, v = line.partition(":")
                kv[k] = float(v.split()[0]) / 2**20
            info["ram_total_gb"], info["ram_free_gb"] = kv.get("MemTotal"), kv.get("MemAvailable")
    except Exception:
        fault()
        pass
    return info


def recommend_workers(profile: str = "balanced", info: dict | None = None) -> int:
    """light = a quarter of the cores, balanced = half (you can still browse / watch a film), full = all but one.
    Every profile is also capped by free memory, because running out of RAM is what makes a PC crawl."""
    info = info or hardware_info()
    cores = max(1, int(info["cores"]))
    n = {"light": cores // 4, "balanced": cores // 2, "full": cores - 1}.get(profile, cores // 2)
    free = info.get("ram_free_gb")
    if free:
        n = min(n, int((free - 2.0) // GB_PER_WORKER))  # keep ~2 GB for Windows and your other programs
    return int(max(1, n))


def pc_report() -> str:
    """Plain-language summary of this PC for the GUI / command line."""
    i = hardware_info()
    L = [f"System:  {i['os']}", f"CPU:     {i['cores']} logical cores"]
    if i["ram_total_gb"]:
        L.append(f"Memory:  {i['ram_total_gb']:.1f} GB total, {i['ram_free_gb']:.1f} GB free right now")
    else:
        L.append("Memory:  could not be read")
    r = {k: recommend_workers(k, i) for k in ("light", "balanced", "full")}
    L += ["", f"Workers I suggest:   light {r['light']}  /  balanced {r['balanced']}  /  full speed {r['full']}",
          "  light     - barely noticeable, slowest",
          "  balanced  - good for browsing or watching a film while it runs (default)",
          "  full      - fastest, but the PC will feel busy"]
    if i["ram_free_gb"] and i["ram_free_gb"] < 4:
        L.append("\nLow free memory: close other programs (browsers especially) before a big run.")
    est = 178 * 1.1 / max(1, r["balanced"])  # rough minutes for a 178-page volume
    L.append(f"\nRough time for a 178-page volume at 'balanced': about {est:.0f} minutes.")
    return "\n".join(L)


def parse_workers(v: str) -> int:
    """--workers accepts a number or light / balanced / full / auto."""
    v = str(v).strip().lower()
    if v in ("light", "balanced", "full"):
        return recommend_workers(v)
    if v == "auto":
        return recommend_workers("balanced")
    return max(1, int(v))


def _worker_init():
    crash_log()
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)  # (numpy's remarks about empty selections in the notes)
    _worker_init_()


def _worker_init_():
    """Runs in every worker process: one OpenCV thread each (many workers x many threads each makes them fight for the CPU and
    runs far slower than it should) and below-normal priority, so the PC stays responsive for other work."""
    try:
        import multiprocessing as _mp
        if _mp.get_start_method(allow_none=True) == "spawn":  # Windows: a fresh process, so this is safe (after a fork it can hang)
            cv2.setNumThreads(1)
            cv2.ocl.setUseOpenCL(False)
    except Exception:
        fault()
        pass
    try:
        if "torch" in sys.modules:  # never import it just for this: torch alone costs every worker ~1 GB
            sys.modules["torch"].set_num_threads(1)
    except Exception:
        fault()
        pass
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
        else:
            os.nice(10)
    except Exception:
        fault()
        pass


def work_dir(out) -> Path:
    """Folder for everything that is not a finished page (matches.json, caches, reports,
    before/after images). It sits NEXT TO the output folder so the output folder holds
    only the typeset pages."""
    o = Path(out).resolve()
    return o.parent / (o.name + " - work files")
REUNITE_DEBUG = False
EGUIDE_DEBUG = False
REUNITE_MAX_MID = 0.50
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".jxl"}


_BIG_PX = 20000


def _chan(a, np_f, cv_f):
    """The largest / smallest of the three colour planes, in strips that fit the processor's cache."""
    if a.ndim != 3 or a.shape[2] != 3 or a.shape[0] * a.shape[1] < 2000 or a.dtype.char not in "?BhH" or min(a.strides) < 0:
        return np_f(a)
    v = a.view(np.uint8) if a.dtype == np.bool_ else a
    H, W = v.shape[:2]
    n = max(1, min(H, 40000 // W))
    out = np.empty((H, W), v.dtype)
    p = [np.empty((n, W), v.dtype) for _ in range(3)]
    for y in range(0, H, n):
        c = v[y:y + n]
        q = p if len(c) == n else [t[:len(c)] for t in p]
        for i in (0, 1, 2):
            cv2.extractChannel(c, i, q[i])
        o = out[y:y + n]
        cv_f(q[0], q[1], o)
        cv_f(o, q[2], o)
    return out.view(np.bool_) if a.dtype == np.bool_ else out


_PAGE: dict = {}  # answers kept while one page is worked on: "C" the colour page and "ge" the English page as they came in (nobody writes on them)


def _kept(key, make):
    if key not in _PAGE:
        _PAGE[key] = make()
    return _PAGE[key]


def max3(a):
    """a.max(axis=2)"""
    if a is _PAGE.get("C"):
        return _kept("max", lambda: _chan(a, None, cv2.max)).copy()
    return _chan(a, lambda v: v.max(axis=2), cv2.max)


def min3(a):
    """a.min(axis=2)"""
    if a is _PAGE.get("C"):
        return _kept("min", lambda: _chan(a, None, cv2.min)).copy()
    return _chan(a, lambda v: v.min(axis=2), cv2.min)


def any3(a):
    """a.any(axis=2)"""
    return max3(a) if a.dtype == np.bool_ else a.any(axis=2)


def all3(a):
    """a.all(axis=2)"""
    return min3(a) if a.dtype == np.bool_ else a.all(axis=2)


def sum_(a):
    """a.sum()"""
    if isinstance(a, np.ndarray):
        if a.dtype == np.bool_:
            return np.int64(np.count_nonzero(a))
        if a.dtype == np.uint8 and a.ndim == 2 and a.size > 2000:
            return np.uint64(int(cv2.sumElems(a)[0]))
    return a.sum()


def mean_(a):
    """a.mean()"""
    return np.float64(np.count_nonzero(a) / a.size) if isinstance(a, np.ndarray) and a.dtype == np.bool_ and a.size else a.mean()


def _box_of(m: np.ndarray):
    """x0, y0, x1, y1 round everything that is not 0 in a uint8 mask, or None when it is empty."""
    x, y, w, h = rect_(m)
    return (x, y, x + w, y + h) if w and h else None


def rect_(m):
    """cv2.boundingRect(m); on a big mask eight pixels are looked at in one go."""
    if not isinstance(m, np.ndarray) or m.ndim != 2 or m.dtype != np.uint8 or m.size < 200000 or m.shape[1] % 8 or not m.flags.c_contiguous:
        return cv2.boundingRect(m)
    v = m.view(np.uint64)
    ys = np.flatnonzero(np.bitwise_or.reduce(v, axis=1))
    if not len(ys):
        return 0, 0, 0, 0
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    xs = np.flatnonzero(np.bitwise_or.reduce(v[y0:y1], axis=0).view(np.uint8))
    return int(xs[0]), y0, int(xs[-1] - xs[0]) + 1, y1 - y0


def same_(a: np.ndarray, b: np.ndarray) -> bool:
    """np.array_equal(a, b)"""
    if a.shape != b.shape or a.dtype != b.dtype or a.nbytes % 8 or not (a.flags.c_contiguous and b.flags.c_contiguous):
        return np.array_equal(a, b)
    return bool((a.reshape(-1).view(np.uint64) == b.reshape(-1).view(np.uint64)).all())


def has_ids(lab: np.ndarray, st: np.ndarray, ids) -> np.ndarray:
    """np.isin(lab, ids) for a page of numbered pieces: only the part of the page where those pieces stand is looked at."""
    ids = np.asarray(ids).ravel()
    o = np.zeros(lab.shape, bool)
    if not ids.size:
        return o
    if ids.min() <= 0 or ids.max() >= len(st):
        return np.isin(lab, ids)
    b = st[ids]
    sl = (slice(int(b[:, 1].min()), int((b[:, 1] + b[:, 3]).max())), slice(int(b[:, 0].min()), int((b[:, 0] + b[:, 2]).max())))
    t = np.zeros(len(st), bool)
    t[ids] = True
    o[sl] = t[lab[sl]]
    return o


def near_colour(img: np.ndarray, col, tol: float) -> np.ndarray:
    """np.abs(img.astype(np.int16) - col).max(axis=2) <= tol"""
    col = np.asarray(col, np.float64).ravel()
    lo, hi = np.ceil(col - tol), np.floor(col + tol)
    if (lo > 255).any() or (hi < 0).any():
        return np.zeros(img.shape[:2], bool)
    return cv2.inRange(img, tuple(np.clip(lo, 0, 255)), tuple(np.clip(hi, 0, 255))) > 0


def nonzero_(a):
    """np.nonzero(a)"""
    if not (isinstance(a, np.ndarray) and a.ndim == 2 and a.size > _BIG_PX and a.dtype.char in "?B"):
        return np.nonzero(a)
    b = _box_of(a.view(np.uint8))
    if b is None:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    x0, y0, x1, y1 = b
    ys, xs = np.nonzero(a[y0:y1, x0:x1])
    if y0:
        ys += y0
    if x0:
        xs += x0
    return ys, xs


_KERN: dict = {}


def _kernel_plan(k: np.ndarray):
    """A big round brush as rows of growing width [(half width, [row offsets])], or None when OpenCV itself is as quick (small and square brushes)."""
    key = (k.shape, k.tobytes())
    if key in _KERN:
        return _KERN[key]
    h, w = k.shape
    plan = None
    if h % 2 and w % 2 and min(h, w) >= 9 and not k.all() and (k == k[::-1]).all() and (k == k[:, ::-1]).all():
        g: dict = {}
        for i, r in enumerate(k):
            n = np.count_nonzero(r)
            if n % 2 == 0 or not r[w // 2 - n // 2:w // 2 + n // 2 + 1].all():
                g = {}
                break
            g.setdefault(n // 2, []).append(i - h // 2)
        plan = sorted(g.items()) or None
    _KERN[key] = plan
    return plan


def _grow(a: np.ndarray, plan) -> np.ndarray:
    """Dilation with a brush from _kernel_plan: each row of the brush is the page made wider and shifted up or down, and the widening is carried over from row to row."""
    H, W = a.shape
    ry = max(abs(d) for _, ds in plan for d in ds)
    S = max(64, 2 * ry)
    p = cv2.copyMakeBorder(a, ry, ry, 0, 0, cv2.BORDER_CONSTANT, value=0)
    out = np.zeros((H, W), np.uint8)
    for y in range(0, H, S):
        n = min(S, H - y)
        cur, r, o = p[y:y + n + 2 * ry], 0, out[y:y + n]
        if not cv2.countNonZero(cur):
            continue
        for hw, ds in plan:
            if hw > r:
                cur, r = cv2.dilate(cur, np.ones((1, 2 * (hw - r) + 1), np.uint8)), hw
            for d in ds:
                cv2.max(o, cur[ry + d:ry + d + n], o)
    return out


def dilate_(a, k, **kw):
    """cv2.dilate(a, k)"""
    if kw or k is None or not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.uint8 or a.size < _BIG_PX:
        return cv2.dilate(a, k, **kw)
    b = _box_of(a)
    if b is None:
        return np.zeros_like(a)
    H, W = a.shape
    ry, rx = k.shape[0] // 2 + 1, k.shape[1] // 2 + 1
    x0, y0, x1, y1 = max(0, b[0] - rx), max(0, b[1] - ry), min(W, b[2] + rx), min(H, b[3] + ry)
    c = a[y0:y1, x0:x1]
    p = _kernel_plan(k)
    d = _grow(np.ascontiguousarray(c), p) if p else cv2.dilate(c, k)
    if c.shape == a.shape:
        return d
    o = np.zeros_like(a)
    o[y0:y1, x0:x1] = d
    return o


def erode_(a, k, **kw):
    """cv2.erode(a, k)"""
    if kw or k is None or not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.uint8 or a.size < _BIG_PX or k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0 or not k[k.shape[0] // 2, k.shape[1] // 2]:
        return cv2.erode(a, k, **kw)
    b = _box_of(a)
    if b is None:
        return np.zeros_like(a)
    H, W = a.shape
    x0, y0, x1, y1 = max(0, b[0] - 1), max(0, b[1] - 1), min(W, b[2] + 1), min(H, b[3] + 1)
    p = _kernel_plan(k)
    c = a[y0:y1, x0:x1]
    if p:  # the same as growing what is outside (beyond the page edge counts as inside)
        d = cv2.bitwise_not(_grow(cv2.bitwise_not(c), p))
    else:
        d = cv2.erode(c, k)
    if c.shape == a.shape:
        return d
    o = np.zeros_like(a)
    o[y0:y1, x0:x1] = d
    return o


def morph_(a, op, k, **kw):
    """cv2.morphologyEx(a, op, k)"""
    if kw or op not in (cv2.MORPH_CLOSE, cv2.MORPH_OPEN) or not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.uint8 or a.size < _BIG_PX or k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0:
        return cv2.morphologyEx(a, op, k, **kw)
    return erode_(dilate_(a, k), k) if op == cv2.MORPH_CLOSE else dilate_(erode_(a, k), k)


def components_(a, connectivity=8, **kw):
    """cv2.connectedComponentsWithStats(a, connectivity)"""
    if kw or not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.uint8 or a.size < _BIG_PX:
        return cv2.connectedComponentsWithStats(a, connectivity=connectivity, **kw)
    H, W = a.shape
    b = _box_of(a)
    if b is None:
        return cv2.connectedComponentsWithStats(a, connectivity=connectivity)
    x0, y0, x1, y1 = b[0] & ~1, b[1] & ~1, min(W, b[2] + 1), min(H, b[3] + 1)  # (from an even corner: the numbering goes by blocks of 2 x 2)
    if (x1 - x0) * (y1 - y0) > 0.7 * H * W:
        return cv2.connectedComponentsWithStats(a, connectivity=connectivity)
    n, lab, st, ce = cv2.connectedComponentsWithStats(a[y0:y1, x0:x1], connectivity=connectivity)
    L = np.zeros((H, W), np.int32)
    L[y0:y1, x0:x1] = lab
    n0, bx = int(st[0, 4]), [st[0, 0] + x0, st[0, 1] + y0, st[0, 0] + st[0, 2] + x0, st[0, 1] + st[0, 3] + y0] if st[0, 4] else [W, H, 0, 0]
    for q in ((0, 0, W, y0), (0, y1, W, H), (0, 0, x0, H), (x1, 0, W, H)):  # the ground: the strips round the part looked at belong to it too
        if q[2] > q[0] and q[3] > q[1]:
            bx = [min(bx[0], q[0]), min(bx[1], q[1]), max(bx[2], q[2]), max(bx[3], q[3])]
    st[1:, 0] += x0
    st[1:, 1] += y0
    ce[1:] += (x0, y0)
    tot = H * W - ((y1 - y0) * (x1 - x0) - n0)
    fg = st[1:, 4].astype(np.float64)
    ce[0] = ((H * (W * (W - 1) / 2) - float((ce[1:, 0] * fg).sum())) / tot, (W * (H * (H - 1) / 2) - float((ce[1:, 1] * fg).sum())) / tot) if tot else ce[0]
    st[0] = (bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1], tot)
    return n, L, st, ce


def labels_(a, connectivity=8, **kw):
    """cv2.connectedComponents(a, connectivity)"""
    if kw or not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.uint8 or a.size < _BIG_PX:
        return cv2.connectedComponents(a, connectivity=connectivity, **kw)
    H, W = a.shape
    b = _box_of(a)
    if b is None:
        return 1, np.zeros((H, W), np.int32)
    x0, y0 = b[0] & ~1, b[1] & ~1
    n, lab = cv2.connectedComponents(a[y0:b[3], x0:b[2]], connectivity=connectivity)
    L = np.zeros((H, W), np.int32)
    L[y0:b[3], x0:b[2]] = lab
    return n, L


_TR: dict = {"on": False, "L": [], "steps": [], "prev": None, "who": None, "t": 0.0, "faults": 0, "left": []}
_FAULTS: dict = {}  # (line, kind of error) -> [times, text]
_SECRET = re.compile(r"AIza[\w-]{20,}|AQ\.[\w-]{16,}|gh[pousr]_\w{20,}|github_pat_\w{20,}|sk-[\w-]{20,}")


def scrub(text: str) -> str:
    """Anything that looks like a key or token is blanked."""
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    return _SECRET.sub("[hidden key]", text.replace(k, "[hidden key]") if len(k) > 8 else text)


def tracing() -> bool:
    return _TR["on"] or bool(os.environ.get("LT_CLIP"))


def say(*a, **_kw) -> None:
    """One line of the page's own trace. Whatever it is given, it never raises: a note must not disturb the work."""
    try:
        s = " ".join(str(x) for x in a if x is not None and not (isinstance(x, str) and not x))
        if os.environ.get("LT_CLIP"):
            print(s, flush=True)
        if _TR["on"] and len(_TR["L"]) < 1500 and (not _TR["L"] or _TR["L"][-1] != s[:400]):
            _TR["L"].append(s[:400])
    except Exception:  # noqa: BLE001
        pass


def _brief(v) -> str:
    """A value in a few words."""
    try:
        if isinstance(v, np.ndarray):
            return f"array {v.shape} {v.dtype}" + (f" {v.min():g}..{v.max():g}" if v.size and v.size < 5e7 and v.dtype.kind in "buif" else "")
        if isinstance(v, (list, tuple, set, dict)):
            return f"{type(v).__name__} of {len(v)}: {str(v)[:70]}" if len(v) < 12 and not any(isinstance(q, (np.ndarray, list, dict)) for q in v) else f"{type(v).__name__} of {len(v)}"
        return repr(v)[:110]
    except Exception as e:  # noqa: BLE001
        return f"({type(e).__name__})"


def fault() -> None:
    """Called first thing wherever an error is caught: notes where it came from and what was in the variables of that line. Never raises."""
    try:
        import linecache
        et, ev, tb = sys.exc_info()
        if et is None or et.__name__ in ("PackageNotFoundError", "Empty"):
            return
        fr = []
        while tb:
            fr.append((tb.tb_frame, tb.tb_lineno))
            tb = tb.tb_next
        me = [q for q in fr if q[0].f_code.co_filename == __file__] or fr
        if et is FileNotFoundError and me[-1][0].f_code.co_name.lstrip("_").startswith("load"):
            return  # (settings that have not been saved yet)
        key = (me[-1][1], et.__name__)
        _TR["faults"] += _TR["on"]
        if key in _FAULTS:
            _FAULTS[key][0] += 1
            if _TR["on"]:
                say(f"ERROR again: {et.__name__} at line {key[0]}: {str(ev)[:160]}")
                return
        L = [f"ERROR {et.__name__}: {str(ev)[:400]}"]
        for f, n in fr[-7:]:
            L.append(f"   {Path(f.f_code.co_filename).name} line {n} in {f.f_code.co_name}: {linecache.getline(f.f_code.co_filename, n).strip()[:200]}")
        f, n = me[-1]
        seen = [w for w in dict.fromkeys(re.findall(r"[A-Za-z_]\w*", linecache.getline(f.f_code.co_filename, n))) if w in f.f_locals and not re.search(r"key|token|secret|passw", w, re.I)]
        for w in seen[:14]:
            L.append(f"      {w} = {_brief(f.f_locals[w])}")
        text = scrub("\n".join(L))
        _FAULTS.setdefault(key, [1, text])
        if _TR["on"]:
            for q in L:
                say(scrub(q))
        elif os.environ.get("LT_TRACE_DIR"):
            with open(Path(os.environ["LT_TRACE_DIR"]) / "_errors.txt", "a", encoding="utf-8") as fh:
                fh.write(time.strftime("%H:%M:%S ") + text + "\n")
    except Exception:  # noqa: BLE001
        pass


def mark(out: np.ndarray, what: str, first=None) -> None:
    """After a step: how long it took, and which part of the page it changed."""
    if not _TR["on"]:
        return
    try:
        now = time.perf_counter()
        if first is not None:
            _TR.update(prev=first.copy(), who=np.zeros(out.shape[:2], np.uint8), steps=[])
        if _TR["prev"] is None or _TR["prev"].shape != out.shape:
            return
        d = None if same_(out, _TR["prev"]) else max3(cv2.absdiff(out, _TR["prev"]))
        b = None if d is None else _box_of(d)
        n = cv2.countNonZero(d) if b else 0
        if n and len(_TR["steps"]) < 254:
            _TR["who"][b[1]:b[3], b[0]:b[2]][d[b[1]:b[3], b[0]:b[2]] > 0] = len(_TR["steps"]) + 1
            _TR["prev"][b[1]:b[3], b[0]:b[2]] = out[b[1]:b[3], b[0]:b[2]]
        _TR["steps"].append((what, now - _TR["t"], n, b))
        _TR["t"] = time.perf_counter()
    except Exception:  # noqa: BLE001
        fault()


def trace_spots(out: np.ndarray, C_in: np.ndarray, hits, text_layer: np.ndarray, skipped) -> None:
    """What became of every text the finder saw on the page."""
    if not _TR["on"] or _TR["who"] is None:
        return
    try:
        H, W = out.shape[:2]
        st, who = _TR["steps"], _TR["who"]
        say("--- every text on the page (x y w h) and what became of it")
        shown: list = []
        for q in sorted(hits or [], key=lambda t: -t[4] * t[5]):
            if q[0] not in ("text", "sfx") or q[1] < 0.3 or any(_over(z, q[2:6]) > 0.8 for z in shown):  # (its overlapping looks at the page find the same text more than once)
                continue
            shown.append(q[2:6])
            x, y, w, h = (int(v) for v in q[2:6])
            sl = (slice(max(0, y), max(0, y + h)), slice(max(0, x), max(0, x + w)))
            if out[sl].size == 0:
                continue
            inb = _in_box(q[2:6], hits, 0.7, 0.3)
            en = int(np.count_nonzero(text_layer[sl] > 0.3))
            wc = who[sl]
            ch = np.count_nonzero(wc) / wc.size
            v = "ENGLISH" if en > max(40, 0.01 * wc.size) else "UNTOUCHED, still Japanese" if ch < 0.01 else "WIPED, NO ENGLISH" if ch > 0.05 else "hardly changed, still Japanese"
            if v != "ENGLISH" and q[0] == "sfx" and not inb:
                v = "sound effect on the drawing, left on purpose"
            by = np.bincount(wc.ravel(), minlength=len(st) + 1)[1:]
            by = [f"{st[i][0]} {100 * by[i] / wc.size:.0f}%" for i in np.argsort(-by)[:4] if by[i] > 0.004 * wc.size]
            why = [s.get("why", "") for s in skipped or [] if isinstance(s, dict) and s.get("bbox") and _over(s["bbox"], (x, y, w, h)) > 0.5]
            say(f"{q[0]} {q[1]:.2f} ({x} {y} {w} {h}) {'in a bubble' if inb else 'no bubble'}: {v}" + (f" | changed by: {', '.join(by)}" if by else "") + (f" | bubble skipped: {'; '.join(dict.fromkeys(why))}" if why else ""))
            if "still Japanese" in v or "WIPED" in v:
                _TR["left"].append(v[:5])
    except Exception:  # noqa: BLE001
        fault()


def _over(a, b) -> float:
    """Share of box b that lies in box a."""
    i = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return i / max(1, b[2] * b[3])


def trace_begin(row: dict, C=None, E=None, opts=None) -> None:
    _TR.update(on=True, L=[], steps=[], prev=None, who=None, t=time.perf_counter(), t0=time.perf_counter(), faults=0, left=[])
    say(f"page:    {row.get('color')}")
    say(f"english: {' + '.join(str(q) for q in row.get('english') or [])}")
    try:
        M = np.array(row.get("M"), float)
        say(f"match:   {row.get('status')}, {row.get('inliers')} points agree, error {row.get('err')} px, scale {np.hypot(M[0, 0], M[1, 0]):.4f}, turn {np.degrees(np.arctan2(M[1, 0], M[0, 0])):.2f} deg, shift {M[0, 2]:.1f} {M[1, 2]:.1f}"
            + (", found on a blurred copy" if row.get("blurred") else "") + (f", likeness {row['like']}" if row.get("like") else ""))
        if row.get("tried"):
            say("tried:   " + ", ".join(f"{a}={b}" for a, b in row["tried"]))
        if C is not None:
            s = work_scale(C.shape[1], C.shape[0])
            say(f"size:    colour {C.shape[1]}x{C.shape[0]}, english {E.shape[1]}x{E.shape[0]}, worked on at {s:.3f}x  (places below are in that size: divide by {s:.3f} for pixels of the page)")
        say(f"build:   engine {ENGINE}, options {({k: v for k, v in (opts or {}).items() if k not in ('ai', 'nudge_path')})}")
    except Exception:  # noqa: BLE001
        fault()


def trace_end(rep=None) -> tuple:
    """(the text, the summary) of the page that was just made; tracing is off again."""
    try:
        say("--- steps: seconds, pixels changed, where")
        for w, s, n, b in _TR["steps"]:
            say(f"{s:6.2f}s {n:8d} px  {w}" + (f"  [{b[0]} {b[1]} {b[2] - b[0]} {b[3] - b[1]}]" if b else ""))
        if rep:
            for k, t in (("bubbles", "bubbles lettered"), ("skipped", "bubbles left alone"), ("clipped", "text may run past the bubble"), ("unplaced_english", "English text without a bubble"), ("text_left", "Japanese left")):
                v = rep.get(k) or []
                if isinstance(v, (list, tuple)) and v:
                    say(f"--- {t}: {len(v)}  (in pixels of the page)")
                    for u in v[:60]:
                        say("   " + str({a: b for a, b in u.items() if not isinstance(b, np.ndarray)} if isinstance(u, dict) else u))
    except Exception:  # noqa: BLE001
        fault()
    mb = None
    try:
        if os.name != "nt":
            import resource
            mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    except Exception:  # noqa: BLE001
        pass
    s = {"sec": round(time.perf_counter() - _TR.get("t0", 0), 1), "errors": _TR["faults"], "left": sum(q[0] != "W" for q in _TR["left"]), "empty": sum(q[0] == "W" for q in _TR["left"]),
         "bubbles": rep.get("accepted") if rep and isinstance(rep.get("accepted"), int) else None, "skipped": len(rep.get("skipped") or []) if rep else None, "mb": mb}
    t = scrub("\n".join(_TR["L"]))
    _TR.update(on=False, L=[], steps=[], prev=None, who=None)
    return t, s


def trace_file(folder, color) -> Path:
    p = Path(color)
    return Path(folder) / (re.sub(r'[<>:"/\\|?*]', "_", f"{p.parent.name}__{p.stem}")[-150:] + ".txt.gz")


def trace_save(row: dict, dst, rep, state: str) -> None:
    """Puts the page's trace on disk, and one line about it into the index."""
    if not _TR["on"]:
        return
    text, s = trace_end(rep)
    try:
        import gzip
        d = Path(os.environ["LT_TRACE_DIR"])
        with gzip.open(trace_file(d, row["color"]), "wt", encoding="utf-8", compresslevel=5) as fh:
            fh.write(text)
        with open(d / "_index.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"color": str(row["color"]), "dst": str(dst), "state": state, "at": round(time.time()), **s}, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        fault()


def trace_run(out_root, what: str) -> None:
    """Start of a run: where the traces go."""
    try:
        d = work_dir(Path(out_root)) / "trace"
        d.mkdir(parents=True, exist_ok=True)
        os.environ["LT_TRACE_DIR"] = str(d)
        if not _TR.get("run"):  # (matching and lettering in one go share their notes)
            for n in ("_errors.txt", "_crash.txt"):
                try:
                    (d / n).unlink(missing_ok=True)
                except OSError:
                    pass
        _TR["run"] = True
        with open(d / "_index.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"run": what, "at": round(time.time()), "engine": ENGINE}) + "\n")
        crash_log()
    except Exception:  # noqa: BLE001
        fault()


def crash_log() -> None:
    """If this process is brought down by a library, Python leaves word where it was."""
    try:
        import faulthandler
        if os.environ.get("LT_TRACE_DIR") and not _TR.get("crash"):
            _TR["crash"] = open(Path(os.environ["LT_TRACE_DIR"]) / "_crash.txt", "a", encoding="utf-8")
            faulthandler.enable(_TR["crash"])
    except Exception:  # noqa: BLE001
        pass


def trace_read(folder) -> tuple:
    """(pages of the last run {colour page: summary}, all pages ever traced here)."""
    last, every = {}, {}
    try:
        for ln in (Path(folder) / "_index.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                q = json.loads(ln)
            except ValueError:
                continue
            if "run" in q:
                if q["run"] == "letter":
                    last = {}
            elif q.get("color"):
                last[q["color"]] = every[q["color"]] = q
    except OSError:
        pass
    return last, every


def trace_text(folder, color) -> str:
    import gzip
    try:
        with gzip.open(trace_file(folder, color), "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except (OSError, EOFError) as e:
        return f"(no trace of this page: {type(e).__name__})"


def imread(path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        with Image.open(path) as im:
            img = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def imwrite(path, img, quality=95):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = False, None
    for attempt in range(4):  # a failed encode is nearly always a short memory shortage: free what we can, wait, try again
        try:
            ok, buf = cv2.imencode(ext, img, params)
        except Exception:  # noqa: BLE001
            fault()
            ok = False
        if ok:
            break
        import gc
        gc.collect()
        time.sleep(3 * (attempt + 1))
    if not ok:
        raise IOError(f"could not encode {path} (out of memory? use fewer workers)")
    buf.tofile(str(path))


_JQ = (16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
       18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99)
JPEG_FALLBACK_QUALITY = 95


def _jpeg_quality_of(table) -> tuple:
    """(quality 1-100, exact?) of a brightness table on the usual JPEG scale."""
    t = sorted(int(v) for v in table)
    best = (10 ** 9, 0)
    for q in range(100, 0, -1):
        k = 5000 // q if q < 50 else 200 - 2 * q
        c = sorted(min(255, max(1, (v * k + 50) // 100)) for v in _JQ)
        best = min(best, (sum(abs(x - y) for x, y in zip(c, t)), -q))
    return -best[1], best[0] == 0


def _jpeg_layout(im) -> tuple:
    """(tables per colour channel, sampling) of an opened JPEG. Sampling: 0 = full colour detail (4:4:4), 1 = 4:2:2, 2 = 4:2:0, None = a kind Pillow cannot write."""
    lay = im.layer
    tabs = [[int(v) for v in im.quantization[c[3]]] for c in lay[:3]]
    if len(lay) < 3:
        return tabs, 0
    f = tuple(x for c in lay[:3] for x in c[1:3])
    return tabs, {(1, 1, 1, 1, 1, 1): 0, (2, 1, 1, 1, 1, 1): 1, (2, 2, 1, 1, 1, 1): 2}.get(f)


def jpeg_recipe(src) -> dict | None:
    """How the JPEG `src` was saved, or None when it is no usable JPEG (PNG, missing, CMYK ...). Reads only the start of the file."""
    try:
        with Image.open(src) as im:
            if im.format not in ("JPEG", "MPO") or im.mode not in ("RGB", "L"):
                return None
            tabs, samp = _jpeg_layout(im)
            if any(len(t) != 64 or max(t) > 255 or min(t) < 1 for t in tabs):
                return None
            if len(tabs) < 3:
                tabs = [tabs[0]] * 3
            q, exact = _jpeg_quality_of(tabs[0])
            return {"tables": tabs, "sampling": 0 if samp is None else samp, "progressive": bool(im.info.get("progressive") or im.info.get("progression")),
                    "icc": im.info.get("icc_profile"), "quality": q, "exact": exact}
    except Exception:  # noqa: BLE001
        fault()
        return None


def _jpeg_same(im, r) -> bool:
    tabs, samp = _jpeg_layout(im)
    return tabs == r["tables"] and samp == r["sampling"]


def jpeg_bytes(img_bgr: np.ndarray, src=None) -> bytes:
    """The picture as a JPEG with the quality settings of `src`. Raises when the result does not carry exactly those settings."""
    import io
    from PIL import ImageFile
    r = jpeg_recipe(src) if src else None
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    ImageFile.MAXBLOCK = max(ImageFile.MAXBLOCK, im.width * im.height * 4)  # room for the whole page, so "optimize" cannot run out of buffer
    buf = io.BytesIO()
    if r is None:
        im.save(buf, "JPEG", quality=JPEG_FALLBACK_QUALITY, subsampling=0, optimize=True)
    else:
        t = r["tables"]
        kw = {"icc_profile": r["icc"]} if r["icc"] else {}
        im.save(buf, "JPEG", qtables=t[:1] if t[0] == t[1] == t[2] else t[:2] if t[1] == t[2] else t, subsampling=r["sampling"], progressive=r["progressive"], optimize=True, **kw)
    with Image.open(io.BytesIO(buf.getvalue())) as chk:
        good = chk.size == im.size and (_jpeg_same(chk, r) if r else _jpeg_layout(chk)[1] == 0 and _jpeg_quality_of(chk.quantization[0]) == (JPEG_FALLBACK_QUALITY, True))
    if not good:
        raise IOError("the saved JPEG does not have the quality settings of the colour page (please update Pillow: pip install -U pillow)")
    return buf.getvalue()


def save_page(path, img, src) -> None:
    """A finished page: JPEG with the settings of the colour page `src`; other formats as before."""
    path = Path(path)
    if path.suffix.lower() not in (".jpg", ".jpeg"):
        return imwrite(path, img)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = None
    for attempt in range(4):  # short of memory: free what we can, wait, try again
        try:
            data = jpeg_bytes(img, src)
            break
        except MemoryError:
            import gc
            gc.collect()
            time.sleep(3 * (attempt + 1))
    if data is None:
        raise IOError(f"could not encode {path} (out of memory? use fewer workers)")
    path.write_bytes(data)


def jpeg_summary(srcs) -> str:
    """'95: 1300 pages, 90: 2 pages' for the log."""
    cnt: dict = {}
    for p in srcs:
        r = jpeg_recipe(p) if p else None
        k = (0 if r is None else -r["quality"], f"{JPEG_FALLBACK_QUALITY} (its colour page is no JPEG or was not found)" if r is None else str(r["quality"]) if r["exact"] else f"about {r['quality']}")
        cnt[k] = cnt.get(k, 0) + 1
    return ", ".join(f"{k[1]}: {n} page(s)" for k, n in sorted(cnt.items()))


def natkey(p) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


def pages_in(folder: Path) -> list[Path]:
    return sorted((p for p in folder.rglob("*") if p.suffix.lower() in EXTS), key=natkey)


def collect_folders(roots: list[str], glob: str) -> list[Path]:
    out: list[Path] = []
    for r in roots:
        r = Path(r)
        if any(p.suffix.lower() in EXTS for p in r.glob("*")):
            out.append(r)
            continue
        for d in sorted(r.glob(glob), key=natkey):
            if d.is_dir() and pages_in(d):
                out.append(d)
    return out


_SEEN: list = []  # the feature points of the last few pictures: a doubtful page is compared with several others


def sift_feats(gray: np.ndarray, max_side: int = 1400, n: int = 3000):
    key = (hashlib.sha1(np.ascontiguousarray(gray)).digest(), gray.shape, max_side, n)
    for k, v in _SEEN:
        if k == key:
            return v
    v = _sift(gray, max_side, n)
    _SEEN.insert(0, (key, v))
    del _SEEN[12 if n <= 3000 else 2:]
    return v


def _sift(gray: np.ndarray, max_side: int, n: int):
    h, w = gray.shape
    s = min(1.0, max_side / max(h, w))
    g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    kp, des = cv2.SIFT_create(n).detectAndCompute(g, None)
    if des is None or len(kp) < 8:
        return np.zeros((0, 2), np.float32), None
    return np.float32([k.pt for k in kp]) / s, des


def _good_pairs(ds: np.ndarray, dd: np.ndarray, ratio: float) -> tuple:
    """Pairs whose nearest neighbour is clearly nearer than the second: cv2.BFMatcher().knnMatch(ds, dd, k=2) with the ratio test, as (rows of ds, rows of dd)."""
    if len(dd) < 2:
        return np.zeros(0, np.intp), np.zeros(0, np.intp)
    A, B = ds.astype(np.float32), dd.astype(np.float32)
    na, nb = np.einsum("ij,ij->i", A, A), np.einsum("ij,ij->i", B, B)
    qi, ti = [], []
    for i in range(0, len(A), 1024):
        d = nb[None, :] - 2.0 * (A[i:i + 1024] @ B.T)
        j = d.argmin(axis=1)
        k = np.arange(len(j))
        n1 = d[k, j] + na[i:i + 1024]
        d[k, j] = np.inf
        n2 = d.min(axis=1) + na[i:i + 1024]
        ok = np.sqrt(n1).astype(np.float64) < ratio * np.sqrt(n2).astype(np.float64)
        qi.append(np.flatnonzero(ok) + i)
        ti.append(j[ok])
    return np.concatenate(qi), np.concatenate(ti)


_SHARE = [1.0]  # of the last register(): which part of the matching points agreed on the place


def register(feats_src, feats_dst, ratio=0.75):
    """Return (M 2x3 mapping src->dst, inliers, median_err) or None."""
    ps, ds = feats_src
    pd, dd = feats_dst
    if ds is None or dd is None or len(ps) < 8 or len(pd) < 8:
        return None
    good, gt = _good_pairs(ds, dd, ratio)
    if len(good) < 12:
        return None
    src = np.float32(ps[good])
    dst = np.float32(pd[gt])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None:
        return None
    inl = inl.ravel().astype(bool)
    if sum_(inl) < 12:
        return None
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    angle = abs(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
    if not (0.2 < scale < 5.0) or angle > 5.0:  # pages are upright; anything else is a false match
        return None
    _SHARE[0] = float(np.count_nonzero(inl)) / len(inl)
    pts = np.hstack([src[inl], np.ones((sum_(inl), 1), np.float32)]) @ M.T
    err = float(np.median(np.linalg.norm(pts - dst[inl], axis=1)))
    return M, int(sum_(inl)), err


def register_gray(gray_src, gray_dst):
    """register() on two grey pages. Screentone/halftone dots in the B/W scan can swamp the matcher on pages
    with little line art (big plain areas), so when the plain attempt fails the same pair is retried after a
    blur that melts the dots but keeps outlines. Only used for placement; no pixel of the result is blurred."""
    r = register(sift_feats(gray_src), sift_feats(gray_dst))
    if r is not None:
        return r
    best = None
    for sig in (3, 5, 8):
        rr = register(sift_feats(cv2.GaussianBlur(gray_src, (0, 0), sig)), sift_feats(cv2.GaussianBlur(gray_dst, (0, 0), sig)))
        if rr is not None and (best is None or rr[1] > best[1]):
            best = rr
    return best


def unsqueeze_spread(E: np.ndarray, C: np.ndarray, M: np.ndarray):
    """Double pages of the colour edition are squeezed a little sideways (about 2%) compared with the English ones. Placement by move + turn + one scale cannot follow
    that: the text ends up tens of pixels out towards the edges. Measure both scales, stretch the English spread to match, and return it with its placement.
    Anything unclear returns the page and placement unchanged."""
    if C.shape[1] < 1.15 * C.shape[0] or E.shape[1] < 1.15 * E.shape[0]:
        return E, M
    try:
        ge, gc = cv2.cvtColor(E, cv2.COLOR_BGR2GRAY), cv2.cvtColor(C, cv2.COLOR_BGR2GRAY)
        ps, ds = sift_feats(ge, 2600, 9000)
        pd, dd = sift_feats(gc, 2600, 9000)
        if ds is None or dd is None:
            return E, M
        good, gt = _good_pairs(ds, dd, 0.75)
        if len(good) < 60:
            return E, M
        src = np.float32(ps[good])
        dst = np.float32(pd[gt])
        A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=8000, confidence=0.999)
        if A is None:
            return E, M
        n_aff = int(sum_(inl))
        n_old = int(sum_((np.linalg.norm(np.hstack([src, np.ones((len(src), 1), np.float32)]) @ np.asarray(M, np.float64).T - dst, axis=1) < 4.0)))
        sx, sy = float(np.hypot(A[0, 0], A[1, 0])), float(np.hypot(A[0, 1], A[1, 1]))
        in_x = src[inl.ravel() > 0][:, 0]
        if n_aff < 60 or n_aff < 1.1 * n_old or not (0.94 < sx / sy < 1.06) or np.ptp(in_x) < 0.5 * E.shape[1] \
                or abs(A[0, 1]) > 0.05 or abs(A[1, 0]) > 0.05:
            return E, M
        W2 = int(round(E.shape[1] * sx / sy))
        E2 = cv2.resize(E, (W2, E.shape[0]), interpolation=cv2.INTER_CUBIC if W2 >= E.shape[1] else cv2.INTER_AREA)
        k = W2 / float(E.shape[1])
        keep = inl.ravel() > 0
        s2 = src[keep] * np.float32([k, 1.0])
        M2, inl2 = cv2.estimateAffinePartial2D(s2, dst[keep], method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=8000, confidence=0.999)
        if M2 is None or int(sum_(inl2)) < 0.8 * n_aff:
            return E, M
        if tracing():
            say("UNSQUEEZE", "", "sx %.4f sy %.4f" % (sx, sy), "fits", n_old, "->", int(sum_(inl2)), "of", len(good))
        return E2, M2
    except Exception:  # noqa: BLE001
        fault()
        return E, M


def join_spread(right: np.ndarray, left: np.ndarray) -> np.ndarray:
    h = min(right.shape[0], left.shape[0])
    rs = lambda im: cv2.resize(im, (int(round(im.shape[1] * h / im.shape[0])), h), interpolation=cv2.INTER_AREA)
    return np.hstack([rs(left), rs(right)])  # right-to-left reading: page 1 on the right


def _white(img: np.ndarray, thr: int) -> np.ndarray:
    if img is _PAGE.get("Cw"):  # (the page with its bubbles wiped, asked for again and again)
        return _kept(("white", thr), lambda: _white_(img, thr)).copy()
    return _white_(img, thr)


def _white_(img: np.ndarray, thr: int) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return ((min3(img) >= thr) & (hsv[..., 1] < 40)).astype(np.uint8)


class _Packed:
    """A list of (page-sized mask, area, filled area) that keeps only each mask's own rectangle and rebuilds the page-sized mask when it is asked for.
    A page has hundreds of these masks, nearly all of them empty space."""

    def __init__(self, H: int, W: int, items=()):
        self.H, self.W, self._it = H, W, list(items)

    def add_crop(self, x: int, y: int, crop: np.ndarray, a: int, f: int) -> None:
        self._it.append((x, y, crop, a, f))

    def _full(self, q):
        m = np.zeros((self.H, self.W), np.uint8)
        x, y, crop = q[0], q[1], q[2]
        m[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
        return m, q[3], q[4]

    def __len__(self):
        return len(self._it)

    def __iter__(self):
        for q in self._it:
            yield self._full(q)

    def keep(self, test) -> "_Packed":
        return _Packed(self.H, self.W, [q for q in self._it if test(q)])


class _Shapes:
    """White shapes (page-sized mask, area, filled area), kept as cut-outs. `each` hands them out one by one and marks in the two sets which of them are boxed / merged."""

    def __init__(self, items, boxed, merged):
        self.shape, self._it = items[0][0].shape if items else (0, 0), []
        for q in items:
            x, y, w, h = rect_(q[0])
            self._it.append((x, y, q[0][y:y + h, x:x + w].copy(), q[1], q[2], id(q[0]) in boxed, id(q[0]) in merged))
        boxed.clear()
        merged.clear()

    def each(self, boxed=None, merged=None):
        for x, y, c, a, f, bx, mg in self._it:
            m = np.zeros(self.shape, np.uint8)
            m[y:y + c.shape[0], x:x + c.shape[1]] = c
            for s, on in ((boxed, bx), (merged, mg)):
                if s is not None:
                    s.clear()
                    if on:
                        s.add(id(m))
            yield m, a, f

    __iter__ = each


_CANDS: list = []  # the last few answers of _bubble_candidates


def _bubble_candidates(img: np.ndarray, thr: int, min_frac=0.00025, max_frac=0.10, notch_fill=True, packed=False):
    """Enclosed white regions (hole-filled). Yields (mask_uint8, comp_area, filled_area)."""
    H, W = img.shape[:2]
    key = (hashlib.sha1(np.ascontiguousarray(img)).digest(), H, W, thr, min_frac, max_frac, notch_fill)
    for k_, it_ in _CANDS:
        if k_ == key:
            p_ = _Packed(H, W, it_)
            return p_ if packed else list(p_)
    W0 = _white(img, thr)
    W0 = morph_(W0, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # cut hairline leaks
    n, lab, stats, _ = components_(W0, connectivity=4)
    out = _Packed(H, W)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        touches = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
        if area < min_frac * H * W or area > (max_frac if touches else 0.25) * H * W:
            continue
        comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        filled = np.zeros_like(comp)
        cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
        if notch_fill:
            k = int(np.clip(0.12 * min(w, h), 7, 19)) | 1
            pad = k + 2
            fp = cv2.copyMakeBorder(filled, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            closed = morph_(fp, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            closed = closed[pad:-pad, pad:-pad]
            if sum_(closed) - sum_(filled) <= min(0.04 * sum_(filled), 700):
                filled = closed
        out.add_crop(int(x), int(y), filled, int(area), int(sum_(filled)))
    _CANDS.insert(0, (key, list(out._it)))
    del _CANDS[4:]
    return out if packed else list(out)


def load_nudges(path=None) -> dict:
    """Hand adjustments: {colour page file name: [{"x":..,"y":..,"dx":..,"dy":..}, ...]}"""
    p = Path(path) if path else NUDGE_FILE
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("pages", {})
    except Exception:  # noqa: BLE001
        fault()
        return {}


def save_nudges(pages: dict, path=None) -> None:
    p = Path(path) if path else NUDGE_FILE
    pages = {k: v for k, v in pages.items() if v}
    p.write_text(json.dumps({"version": 1, "pages": pages}, ensure_ascii=False, indent=1), encoding="utf-8")


_NUDGE_MEMO: dict = {}


def _nudges_for(path) -> dict:
    p = Path(path) if path else NUDGE_FILE
    try:
        mt = p.stat().st_mtime
    except OSError:
        return {}
    hit = _NUDGE_MEMO.get(str(p))
    if hit and hit[0] == mt:
        return hit[1]
    data = load_nudges(p)
    _NUDGE_MEMO[str(p)] = (mt, data)
    return data


def text_blocks(layer: np.ndarray):
    """Group the painted lettering into blocks (one per bubble's text). Returns (labels, stats, centres)."""
    txt = layer > 0.05
    if not txt.any():
        return None, [], []
    grown = dilate_(txt.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab, st, _ = components_(grown, connectivity=8)
    blocks = []
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        if sum_((txt & (lab == i))) < 6:
            continue
        blocks.append({"id": i, "cx": int(x + w / 2), "cy": int(y + h / 2), "w": int(w), "h": int(h)})
    return lab, blocks, txt


def apply_nudges(out: np.ndarray, layer: np.ndarray, covered: np.ndarray, nudges: list):
    """Hand adjustments: move a block of lettering by (dx, dy). It can only move within bubble interior that was
    already painted, so it can never land on artwork; an oversized request is shrunk until it fits.
    Modifies `out` in place. Returns (list of text blocks, list of moves actually made)."""
    H, W = layer.shape
    lab_b, blocks, _txt = text_blocks(layer)
    blocks_out = [{k: b[k] for k in ("cx", "cy", "w", "h")} for b in blocks]
    applied = []
    for nd in nudges or []:
        _tol = 160 if nd.get("xr") else 60  # one piece of a block that spans two lobes: the block's own centre is further away
        cands = [b for b in blocks if abs(b["cx"] - nd["x"]) <= _tol and abs(b["cy"] - nd["y"]) <= _tol]
        if not cands:
            continue
        b = min(cands, key=lambda q: (q["cx"] - nd["x"]) ** 2 + (q["cy"] - nd["y"]) ** 2)
        _bm = ((lab_b == b["id"]) & (layer > 0.005)).astype(np.uint8)
        _nb, _lb, _sb, _ = components_(_bm, connectivity=8)
        _keepb = np.zeros(_nb, bool)
        _keepb[1:] = _sb[1:, cv2.CC_STAT_AREA] >= 30  # scraps of a few pixels (dust, thin stray dashes) are not lettering: they never travel with the block
        _ltb = _keepb & (_sb[:, cv2.CC_STAT_AREA] >= 60) & (_sb[:, cv2.CC_STAT_HEIGHT] >= 11) & (_sb[:, cv2.CC_STAT_WIDTH] >= 5)
        _kb0 = dilate_((_ltb[_lb]).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0
        for _q in range(1, _nb):  # ... but a full stop, a dot of "...", an i-dot IS lettering: a small, dark, compact blob always travels
            if _keepb[_q] and max(_sb[_q, 2], _sb[_q, 3]) > 150 and _sb[_q, 4] < 0.12 * int(_sb[_q, 2]) * int(_sb[_q, 3]) + 6 * max(_sb[_q, 2], _sb[_q, 3]):
                _qm = (_lb[_sb[_q, 1]:_sb[_q, 1] + _sb[_q, 3], _sb[_q, 0]:_sb[_q, 0] + _sb[_q, 2]] == _q).astype(np.uint8)
                if float(cv2.distanceTransform(np.pad(_qm, 1), cv2.DIST_L2, 3).max()) < 5.0:
                    _keepb[_q] = False  # a long thin line is a piece of an outline, not lettering
                continue
            if not _keepb[_q] and _sb[_q, cv2.CC_STAT_AREA] >= 6:
                _qx, _qy, _qw, _qh, _qa = [int(v) for v in _sb[_q]]
                if max(_qw, _qh) <= 2.2 * min(_qw, _qh) and _qa >= 0.5 * _qw * _qh and float(layer[_qy:_qy + _qh, _qx:_qx + _qw].max()) >= 0.5 and (_kb0[_qy + _qh // 2, _qx + _qw // 2]):
                    _keepb[_q] = True
        _bm = _keepb[_lb]
        if nd.get("xr"):
            _bm[:, :int(nd["xr"][0])] = False
            _bm[:, int(nd["xr"][1]) + 1:] = False
        ys_b, xs_b = nonzero_(_bm)
        if len(ys_b) == 0:
            continue
        vals = layer[ys_b, xs_b].copy()
        sx = sy = 0
        for f in (1.0, 0.75, 0.5, 0.25, 0.0):
            sx, sy = int(round(nd["dx"] * f)), int(round(nd["dy"] * f))
            y2, x2 = ys_b + sy, xs_b + sx
            if (y2 >= 0).all() and (y2 < H).all() and (x2 >= 0).all() and (x2 < W).all() and mean_(covered[y2, x2]) >= 0.995:
                break
        if sx == 0 and sy == 0:
            continue
        _by0, _by1, _bx0, _bx1 = int(ys_b.min()), int(ys_b.max()) + 1, int(xs_b.min()), int(xs_b.max()) + 1
        _pap = dilate_((layer[_by0:_by1, _bx0:_bx1] > 0.005).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        _pap &= covered[_by0:_by1, _bx0:_bx1]
        _pp = out[_by0:_by1, _bx0:_bx1][_pap]
        _paper = None
        if len(_pp) >= 50:
            _md = np.median(_pp, axis=0)
            if _md.min() < 250:
                if mean_((np.abs(_pp.astype(np.float32) - _md).max(1) > 8)) > 0.04:
                    continue
                _paper = _md
        if _paper is not None:
            _wm = np.zeros((H, W), np.uint8)
            _wm[ys_b, xs_b] = 1
            _wm = (dilate_(_wm, np.ones((7, 7), np.uint8)) > 0) & covered & ~((layer > 0.005) & (_wm == 0))
            out[_wm] = _paper.astype(np.uint8)
        else:
            out[ys_b, xs_b] = 255  # wipe the block where it was ...
        out[y2, x2] = (out[y2, x2].astype(np.float32) * (1.0 - vals[:, None])).astype(np.uint8)  # ... and lay it down again
        applied.append({"x": nd["x"], "y": nd["y"], "moved": [sx, sy], "asked": [nd["dx"], nd["dy"]], "block": [b["cx"], b["cy"]]})
    return blocks_out, applied


def _put_patch(dst: np.ndarray, src: np.ndarray, y0: int, x0: int, sc: float, cx: float, cy: float, dx: int, dy: int, nearest: bool = False) -> None:
    """Lay `src` (cut out of the page at y0, x0) into `dst`, scaled by sc about (cx, cy) and moved by (dx, dy); overlapping pixels keep the larger value."""
    h, w = src.shape[:2]
    if sc != 1.0:
        src = cv2.resize(src, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
        ty, tx = int(round(cy + (y0 - cy) * sc + dy)), int(round(cx + (x0 - cx) * sc + dx))
    else:
        ty, tx = y0 + dy, x0 + dx
    sh, sw = src.shape[:2]
    Hh, Ww = dst.shape[:2]
    ya, xa = max(0, ty), max(0, tx)
    yb, xb = min(Hh, ty + sh), min(Ww, tx + sw)
    if yb <= ya or xb <= xa:
        return
    piece = src[ya - ty:yb - ty, xa - tx:xb - tx]
    dst[ya:yb, xa:xb] = np.maximum(dst[ya:yb, xa:xb], piece)


def _at_shifts(dt0: np.ndarray, px: np.ndarray, py: np.ndarray, DX: np.ndarray, DY: np.ndarray, Hh: int, Ww: int) -> np.ndarray:
    """dt at the points (px, py) for each shift (DX, DY), 0 outside. dt0 is dt with a border of one pixel of 0 round it."""
    ux, ix = np.unique(DX, return_inverse=True)
    uy, iy = np.unique(DY, return_inverse=True)
    fx = np.clip(np.rint(px[None, :] + ux[:, None]), -1, Ww).astype(np.intp) + 1
    fy = (np.clip(np.rint(py[None, :] + uy[:, None]), -1, Hh).astype(np.intp) + 1) * dt0.shape[1]
    return dt0.ravel().take(fy[iy] + fx[ix])


def fit_blocks(Tw: np.ndarray, inw: np.ndarray, gap: float = 6.0, max_shift: int = 40,
               scales=(1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.80)) -> list:
    """Fit-and-centre for the lettering inside one bubble. Tw = the lettering's ink, inw = the bubble's usable interior (both windows of the page).
    Every block of lettering is placed where it has the most room from the bubble's outline (equal gaps on opposite sides, which is what the eye
    calls centred); when even the best place leaves less than `gap` px to the outline, the block is made a little smaller (never below 80 %).
    Returns one plan per block: {m, cx, cy, sc, dx, dy}; only blocks that really move or shrink are listed."""
    grown = dilate_(Tw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab = labels_(grown, connectivity=8)
    blocks = []
    for i in range(1, n):
        m = (lab == i) & Tw
        if int(sum_(m)) >= 15:
            blocks.append(m)
    if not blocks:
        return []
    multi = len(blocks) > 1
    cur = Tw.copy()
    plans = []
    order = sorted(range(len(blocks)), key=lambda i: (int(mean_(nonzero_(blocks[i])[0]) // 80), mean_(nonzero_(blocks[i])[1])))
    Hh, Ww = Tw.shape
    for i in order:
        m = blocks[i]
        others = cur & ~m
        free = inw & ~(dilate_(others.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) if multi else inw
        fp = cv2.copyMakeBorder(free.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dt = cv2.distanceTransform(fp, cv2.DIST_L2, 3)[1:-1, 1:-1]
        if dt.max() < 20:
            continue  # a thin strip, not a speech bubble
        ys, xs = nonzero_(m)
        if len(ys) > 4000:
            sel = np.linspace(0, len(ys) - 1, 4000).astype(int)
            ys_s, xs_s = ys[sel], xs[sel]
        else:
            ys_s, xs_s = ys, xs
        cx = (np.percentile(xs, 0.5) + np.percentile(xs, 99.5)) / 2.0
        cy = (np.percentile(ys, 0.5) + np.percentile(ys, 99.5)) / 2.0
        kk = max(1, int(0.015 * len(ys_s)))
        SY = 10 if multi else max_shift

        dt0 = cv2.copyMakeBorder(np.asarray(dt), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)

        def evaluate(sc, DX, DY):
            px = (xs_s - cx) * sc + cx
            py = (ys_s - cy) * sc + cy
            vals = _at_shifts(dt0, px, py, DX, DY, Hh, Ww)
            c = np.partition(vals, kk, axis=1)[:, kk]
            f0 = (vals <= 0.5).mean(axis=1)
            mean = np.minimum(vals.mean(axis=1), 60.0)
            return c, f0, mean

        def best_for(sc):
            gx, gy = np.meshgrid(np.arange(-max_shift, max_shift + 1, 3), np.arange(-SY, SY + 1, 3))
            DX, DY = gx.ravel().astype(float), gy.ravel().astype(float)
            c, f0, mean = evaluate(sc, DX, DY)
            sco = c + 0.12 * mean - 0.03 * np.hypot(DX, DY) - np.where(f0 > 0.002, 1e3 * f0 + 100, 0)
            j = int(np.argmax(sco))
            gx2, gy2 = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
            DX2, DY2 = DX[j] + gx2.ravel(), DY[j] + gy2.ravel()
            c2, f02, mean2 = evaluate(sc, DX2, DY2)
            sco2 = c2 + 0.12 * mean2 - 0.03 * np.hypot(DX2, DY2) - np.where(f02 > 0.002, 1e3 * f02 + 100, 0)
            j2 = int(np.argmax(sco2))
            c0, f00, m0 = evaluate(sc, np.zeros(1), np.zeros(1))
            sco0 = float(c0[0] + 0.12 * m0[0] - (1e3 * f00[0] + 100 if f00[0] > 0.002 else 0))
            if sco0 >= float(sco2[j2]) - 1.0 - 0.03 * np.hypot(DX2[j2], DY2[j2]):
                return 0, 0, float(c0[0]), float(f00[0])
            return int(DX2[j2]), int(DY2[j2]), float(c2[j2]), float(f02[j2])

        dx, dy, c, f0 = best_for(1.0)
        plan = (1.0, dx, dy) if (f0 <= 0.002 and c >= gap) else None
        if plan is None:
            cand = [(c, 1.0, dx, dy)] if f0 <= 0.002 else []
            for sc in scales[1:]:
                dx2, dy2, c2, f02 = best_for(sc)
                if f02 > 0.002:
                    continue
                cand.append((c2, sc, dx2, dy2))
                if c2 >= gap:
                    plan = (sc, dx2, dy2)
                    break
            if plan is None and cand:
                bc = max(cand, key=lambda t: (round(t[0]), t[1]))
                plan = (bc[1], bc[2], bc[3])
        if plan is None:
            continue
        sc, dx, dy = plan
        if sc != 1.0 or dx or dy:
            M_ = np.array([[sc, 0, cx * (1 - sc) + dx], [0, sc, cy * (1 - sc) + dy]], np.float32)
            nm = cv2.warpAffine(m.astype(np.uint8), M_, (Ww, Hh), flags=cv2.INTER_NEAREST) > 0
            cur = (cur & ~m) | nm
        if sc != 1.0 or abs(dx) >= 3 or abs(dy) >= 3:
            plans.append({"m": m, "cx": cx, "cy": cy, "sc": sc, "dx": dx, "dy": dy})
        else:
            pass
    return plans




def refit_lossy(Tw: np.ndarray, inw: np.ndarray, plans: list, trust: np.ndarray, loss_max: float = 0.01, other: np.ndarray | None = None) -> tuple:
    """Second look at a fit: any block of lettering that would still lose ink at the bubble's edge is placed again so that EVERY letter is whole: first by
    position alone, then a little smaller (never below 60 %). `trust` marks the ink that certainly is lettering (it lies inside the English page's own bubble).
    Returns (plans, changed)."""
    Hh, Ww = Tw.shape
    letters = Tw & trust
    grown = dilate_(letters.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab = labels_(grown, connectivity=8)
    items = []
    for i in range(1, n):
        m = (lab == i) & letters
        if int(sum_(m)) < 15:
            continue
        p = next((q for q in plans if float(sum_((q["m"] & m))) >= 0.5 * float(sum_(m))), None)
        items.append([m, p])
    if not items:
        return plans, False

    def _pts(m, p):
        ys, xs = nonzero_(m)
        if p is None:
            return ys, xs
        return np.rint((ys - p["cy"]) * p["sc"] + p["cy"] + p["dy"]).astype(int), np.rint((xs - p["cx"]) * p["sc"] + p["cx"] + p["dx"]).astype(int)

    def _mask(m, p):
        y, x = _pts(m, p)
        ok = (y >= 0) & (y < Hh) & (x >= 0) & (x < Ww)
        r = np.zeros((Hh, Ww), np.uint8); r[y[ok], x[ok]] = 1
        return r

    def _loss(m, p):
        y, x = _pts(m, p)
        ok = (y >= 0) & (y < Hh) & (x >= 0) & (x < Ww)
        return 1.0 - float(sum_(inw[y[ok], x[ok]])) / max(1, len(y))
    changed = False

    def _place(m, free):
        """Biggest size, then roomiest spot, at which the whole mask m lies inside `free`."""
        dt = cv2.distanceTransform(cv2.copyMakeBorder(free, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 3)[1:-1, 1:-1]
        dt0 = cv2.copyMakeBorder(dt, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cn, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pt = np.concatenate([c.reshape(-1, 2) for c in cn]).astype(np.float64)
        if len(pt) > 1500:
            pt = pt[np.linspace(0, len(pt) - 1, 1500).astype(int)]
        cx, cy = (pt[:, 0].min() + pt[:, 0].max()) / 2.0, (pt[:, 1].min() + pt[:, 1].max()) / 2.0
        ih, iw = nonzero_(free)
        if len(ih) == 0:
            return None
        rx = int(min(110, max(20, (iw.max() - iw.min()) * 0.5))); ry = int(min(110, max(20, (ih.max() - ih.min()) * 0.35)))
        need = 5.0 if min(iw.max() - iw.min(), ih.max() - ih.min()) >= 110 else 2.5
        best = None
        for sc in (1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.79, 0.76, 0.73, 0.70, 0.67, 0.64, 0.60):
            gx, gy = np.meshgrid(np.arange(-rx, rx + 1, 4), np.arange(-ry, ry + 1, 4))
            DX, DY = gx.ravel(), gy.ravel()
            px, py = (pt[:, 0] - cx) * sc + cx, (pt[:, 1] - cy) * sc + cy

            def ev(DX, DY):
                r = np.empty(len(DX))
                for a in range(0, len(DX), 400):
                    r[a:a + 400] = _at_shifts(dt0, px, py, DX[a:a + 400], DY[a:a + 400], Hh, Ww).min(axis=1)
                return r
            c = ev(DX, DY)
            j = int(np.argmax(c - 0.02 * np.hypot(DX, DY)))
            gx2, gy2 = np.meshgrid(np.arange(-3, 4), np.arange(-3, 4))
            D2x, D2y = DX[j] + gx2.ravel(), DY[j] + gy2.ravel()
            c2 = ev(D2x, D2y)
            j2 = int(np.argmax(c2 - 0.02 * np.hypot(D2x, D2y)))
            if best is None or c2[j2] > best[0]:
                best = (float(c2[j2]), sc, int(D2x[j2]), int(D2y[j2]))
            if c2[j2] >= need:
                best = (float(c2[j2]), sc, int(D2x[j2]), int(D2y[j2]))
                break
        if best is None or best[0] < min(2.0, need * 0.6):
            return None
        return {"m": m, "cx": cx, "cy": cy, "sc": best[1], "dx": best[2], "dy": best[3]}

    def _trusted(m):  # most of the block already lies in this bubble: it is this bubble's lettering, not a neighbour's
        return float(sum_((m & inw))) >= 0.55 * float(sum_(m))
    failed = False
    mixed = (Tw | other if other is not None else Tw) & ~letters
    for it in items:  # ink that is not clearly a letter in the middle of the lettering: pulling the block apart would tear a word
        _yy, _xx = nonzero_(it[0])
        if float(sum_(mixed[max(0, _yy.min() - 4):_yy.max() + 5, max(0, _xx.min() - 4):_xx.max() + 5])) > 0.04 * float(sum_(it[0])):
            return plans, False
        if other is not None:  # a letter fused with the English bubble's outline stands right beside the block (the T of a word): do not leave it behind
            _sd = (other & ~letters)[max(0, _yy.min() - 2):_yy.max() + 3, max(0, _xx.min() - 45):_xx.max() + 46]
            _sdt = cv2.distanceTransform(cv2.copyMakeBorder(_sd.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 3)
            if tracing():
                say("SIDE", int(sum_(_sd)), int(sum_((_sdt >= 3.4))), round(float(_sdt.max()), 1), "loss", round(_loss(*it), 3))
            if _loss(*it) > loss_max and _loss(*it) < 0.05 and int(sum_((_sdt >= 3.4))) >= 12:
                return plans, False
    if len(items) >= 2:  # blocks that were placed on top of each other
        _acc = np.zeros((Hh, Ww), np.uint8); _o0 = np.zeros((Hh, Ww), np.uint8)
        for it in items:
            _mk = dilate_(_mask(*it), np.ones((3, 3), np.uint8))
            if int(sum_((_acc & _mk))) > 8 and _trusted(it[0]):
                failed = True
            _acc |= _mk
    for it in items:
        m, p = it
        if _loss(m, p) <= loss_max or not _trusted(m) or int(sum_(m)) < 60:
            continue
        oth = np.zeros((Hh, Ww), np.uint8)
        for m2, p2 in items:
            if m2 is not m:
                oth |= _mask(m2, p2)
        q = _place(m, (inw & ~(dilate_(oth, np.ones((13, 13), np.uint8)) > 0)).astype(np.uint8))
        if q is None:
            failed = True
            continue
        it[1] = q
        changed = True
    if failed:  # the pieces are in each other's way: fit all of the bubble's lettering together, keeping its arrangement
        good = [it for it in items if _trusted(it[0])]
        if len(good) >= 2:
            mm = np.zeros((Hh, Ww), bool)
            for it in good:
                mm |= it[0]
            q = _place(mm, inw.astype(np.uint8))
            if q is not None:
                for it in good:
                    it[1] = dict(q)
                changed = True
    if not changed:
        return plans, False
    new = [dict(it[1], m=it[0]) for it in items if it[1] is not None]
    for q in plans:  # pieces that are not letters keep the plan they had
        rest = q["m"] & ~letters
        if rest.any():
            new.append(dict(q, m=rest))
    return new, True


def small_signs(out: np.ndarray, C_in: np.ndarray, cands: list, fills: list, alpha: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, text_layer: np.ndarray) -> int:
    """Little white price tags / name plates with black handwriting that runs into their frame, so the ordinary pass can only clean half of it. The inside of the tag is
    found from its straight frame lines, cleaned with flat white, and the English words are laid down whole (made smaller if the tag is smaller).
    Only tags where some of the handwriting would otherwise still be standing are touched."""
    H, W = out.shape[:2]
    done = 0
    seen = np.zeros((H, W), bool)
    for full in cands:
        x, y, w, h = rect_(full)
        ar = int(sum_((full > 0)))
        if not (1500 <= ar <= 20000 and 50 <= w <= 260 and 35 <= h <= 160) or ar < 0.35 * w * h:
            continue
        P = 24
        sl = (slice(max(0, y - P), min(H, y + h + P)), slice(max(0, x - P), min(W, x + w + P)))
        fs = full[sl] > 0
        if mean_(seen[sl][fs]) > 0.3:
            continue
        c = C_in[sl].astype(np.int16)
        mn, mx = min3(c), max3(c)
        dark = ((mx < 150) & (mx - mn < 50)).astype(np.uint8)
        col = ((mx - mn) >= 28).astype(np.uint8)
        ln = morph_(dark, cv2.MORPH_OPEN, np.ones((1, 41), np.uint8)) | morph_(dark, cv2.MORPH_OPEN, np.ones((31, 1), np.uint8))
        for sh in (-1, 1):  # a frame line drawn a little askew
            for L, vert in ((41, False), (31, True)):
                k = np.zeros((3, L) if not vert else (L, 3), np.uint8)
                for t in range(L):
                    r = int(round(1 + sh * (t / (L - 1) * 2 - 1)))
                    if vert:
                        k[t, r] = 1
                    else:
                        k[r, t] = 1
                ln |= morph_(dark, cv2.MORPH_OPEN, k)
        bar = (dilate_(ln, np.ones((3, 3), np.uint8)) > 0) | (morph_(col, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0)
        for f in fills:  # a speech bubble lying over the tag
            fz = f[sl] > 0
            if fz.any() and int(sum_(fz)) and float(sum_((fz & fs))) < 0.3 * sum_(fs):
                bar |= dilate_(fz.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        n, lab = labels_((~bar).astype(np.uint8), connectivity=4)
        cnt = np.bincount(lab[fs], minlength=n); cnt[0] = 0
        if n < 2 or cnt.max() < 0.6 * sum_(fs):
            continue
        ins = lab == int(cnt.argmax())
        if ins[0].any() or ins[-1].any() or ins[:, 0].any() or ins[:, -1].any():  # open on one side (hair or a hand lies across the frame): keep to the tag's own outline there
            _hc, _ = cv2.findContours(fs.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            _hm = np.zeros(fs.shape, np.uint8); cv2.fillPoly(_hm, [cv2.convexHull(max(_hc, key=cv2.contourArea))], 1)
            n, lab = labels_((~bar & (_hm > 0)).astype(np.uint8), connectivity=4)
            cnt = np.bincount(lab[fs], minlength=n); cnt[0] = 0
            if n < 2 or cnt.max() < 0.6 * sum_(fs):
                continue
            ins = lab == int(cnt.argmax())
        iy, ix = nonzero_(ins)
        iw, ih = ix.max() - ix.min() + 1, iy.max() - iy.min() + 1
        cn, _ = cv2.findContours(ins.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(max(cn, key=cv2.contourArea)))
        if sum_(ins) < 0.72 * hull or sum_(ins) > 2.2 * ar:
            continue
        rim = (dilate_(ins.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (dilate_(ins.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        lnd = dilate_(ln, np.ones((7, 7), np.uint8)) > 0
        frame = float(mean_(lnd[rim])) if rim.any() else 0.0
        if tracing():
            say("TAGTRY", "", x, y, w, h, "frame", round(frame, 2), "rect", round(float(sum_(ins)) / (iw * ih), 2))
        if frame < 0.62 or sum_(ins) < 0.8 * iw * ih or iw > 170 or ih > 100:  # a name plate has a straight ruled frame; a speech bubble has not
            continue
        paper = mn >= 225
        ndk, ldk, sdk, _ = components_((dark > 0).astype(np.uint8) & ins.astype(np.uint8), connectivity=8)
        deep = erode_(np.pad(ins.astype(np.uint8), 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0
        hw = sum(1 for i in range(1, ndk) if sdk[i, 4] >= 10 and mean_(deep[ldk == i]) > 0.6)  # handwriting well inside the tag (an emptied bubble has none)
        if hw < 4 or float(mean_(paper[ins])) < 0.5 or float(mean_((paper | (dilate_(dark, np.ones((5, 5), np.uint8)) > 0))[ins])) < 0.93:
            continue
        o = out[sl].astype(np.int16)
        same = (max3(np.abs(o - c)) <= 40) & (dark > 0) & ins & ~(dilate_((text_layer[sl] > 0.25).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if int(sum_(same)) < 40:
            continue
        X0, Y0 = sl[1].start + ix.min(), sl[0].start + iy.min()
        eb = (slice(max(0, Y0 - 34), min(H, Y0 + ih + 14)), slice(max(0, X0 - 22), min(W, X0 + iw + 22)))
        ids = np.unique(lab_ink[eb]); ids = ids[ids > 0]
        let = []
        for i in ids:
            lx, ly, lw, lh, la = (int(v) for v in st_ink[i][:5])
            if 5 <= lh <= 48 and 2 <= lw <= 60 and la >= 12 and lx >= eb[1].start and ly >= eb[0].start and lx + lw <= eb[1].stop and ly + lh <= eb[0].stop:
                let.append(int(i))
        if len([i for i in let if st_ink[i, 3] >= 9]) < 4:
            continue
        mhh = float(np.median([st_ink[i, 3] for i in let if st_ink[i, 3] >= 9]))
        let = [i for i in let if st_ink[i, 3] <= 1.6 * mhh and st_ink[i, 2] <= 2.0 * mhh and not (st_ink[i, 3] < 0.35 * mhh and st_ink[i, 2] > mhh)]
        if len(let) < 4:
            continue
        bx0 = min(st_ink[i, 0] for i in let); by0 = min(st_ink[i, 1] for i in let)
        bx1 = max(st_ink[i, 0] + st_ink[i, 2] for i in let); by1 = max(st_ink[i, 1] + st_ink[i, 3] for i in let)
        es = (slice(max(0, by0 - 2), min(H, by1 + 2)), slice(max(0, bx0 - 2), min(W, bx1 + 2)))
        m = dilate_(np.isin(lab_ink[es], let).astype(np.uint8), np.ones((3, 3), np.uint8))
        al = (alpha[es] * m).astype(np.float32)
        room = erode_(np.pad(ins.astype(np.uint8), 1), np.ones((5, 5), np.uint8))[1:-1, 1:-1]
        best = None
        for sc in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6):
            a2 = al if sc == 1.0 else cv2.resize(al, (max(1, int(al.shape[1] * sc)), max(1, int(al.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            ah, aw = a2.shape
            if ah > room.shape[0] or aw > room.shape[1]:
                continue
            bad = cv2.matchTemplate((1 - room).astype(np.float32), (a2 > 0.3).astype(np.float32), cv2.TM_CCORR)
            ok = bad < 0.5
            if ok.any():
                yy, xx = nonzero_(ok)
                cx, cy = float(mean_(ix)) - aw / 2.0, float(mean_(iy)) - ah / 2.0
                j = int(np.argmin((xx - cx) ** 2 + (yy - cy) ** 2))
                best = (a2, int(yy[j]), int(xx[j]), sc)
                break
        if best is None:
            continue
        a2, py, px, sc = best
        lay = np.zeros(ins.shape, np.float32)
        lay[py:py + a2.shape[0], px:px + a2.shape[1]] = a2
        fillm = (dilate_(ins.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~(dilate_(ln, np.ones((1, 1), np.uint8)) > 0) & (ins | ((mx - mn) < 28)) & ((mn > 60) | ins)
        paper_c = np.median(C_in[sl][ins & paper], axis=0)
        out[sl][fillm] = (paper_c[None, :] * (1.0 - lay[fillm][:, None])).astype(np.uint8)
        text_layer[sl][fillm] = lay[fillm]
        nd2, ld2, sd2, _ = components_(((dark > 0) & (dilate_(ln, np.ones((3, 3), np.uint8)) == 0)).astype(np.uint8), connectivity=8)
        nin = dilate_(ins.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        for i in range(1, nd2):  # the ends of strokes that run into the frame
            if sd2[i, 4] <= 250 and max(sd2[i, 2], sd2[i, 3]) <= 40:
                q_ = ld2 == i
                if nin[q_].any() and not col[dilate_(q_.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0].any():
                    r_ = (dilate_(q_.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (ln == 0) & (lay < 0.02)
                    out[sl][r_] = paper_c.astype(np.uint8)
        seen[sl] |= ins
        done += 1
        if tracing():
            say("TAG", "", int(X0), int(Y0), int(iw), int(ih), "letters", len(let), "scale", sc)
    return done


def _fit_words(al: np.ndarray, room: np.ndarray, want: tuple, scales=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55)):
    """Largest size at which every bit of the lettering `al` lies inside `room`; of all such spots the one nearest to `want` (centre x, centre y). None when it does not fit."""
    for sc in scales:
        a2 = al if sc == 1.0 else cv2.resize(al, (max(1, int(round(al.shape[1] * sc))), max(1, int(round(al.shape[0] * sc)))), interpolation=cv2.INTER_AREA)
        ah, aw = a2.shape
        if ah > room.shape[0] or aw > room.shape[1]:
            continue
        bad = cv2.matchTemplate((1 - room).astype(np.float32), (a2 > 0.3).astype(np.float32), cv2.TM_CCORR)
        ok = bad < 0.5
        if ok.any():
            yy, xx = nonzero_(ok)
            j = int(np.argmin((xx + aw / 2.0 - want[0]) ** 2 + (yy + ah / 2.0 - want[1]) ** 2))
            return a2, int(yy[j]), int(xx[j]), sc
    return None


def divided_signs(out: np.ndarray, C_in: np.ndarray, cands: list, alpha: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, text_layer: np.ndarray) -> int:
    """A small white sign whose inside is ruled into cells (a name on top, two names below). The lines inside the frame are dividers and stay; each cell is wiped white and gets
    its own English word. Used only where the Japanese is still standing and every cell with Japanese in it has an English word to go there."""
    import itertools
    log_ = tracing()
    H, W = out.shape[:2]
    done = 0
    seen = np.zeros((H, W), bool)
    for full in cands:
        x, y, w, h = rect_(full)
        ar = int(sum_((full > 0)))
        if not (600 <= ar <= 20000 and 50 <= w <= 260 and 16 <= h <= 160):
            continue
        P = 34
        sl = (slice(max(0, y - P), min(H, y + h + P)), slice(max(0, x - P), min(W, x + w + P)))
        fs = full[sl] > 0
        if mean_(seen[sl][fs]) > 0.3:
            continue
        c = C_in[sl].astype(np.int16)
        mn, mx = min3(c), max3(c)
        dark = ((mx < 170) & (mx - mn < 60)).astype(np.uint8)
        ln = morph_(dark, cv2.MORPH_OPEN, np.ones((1, 31), np.uint8)) | morph_(dark, cv2.MORPH_OPEN, np.ones((13, 1), np.uint8))
        for sh in (-1, 1):
            for L, vert in ((31, False), (13, True)):
                k = np.zeros((3, L) if not vert else (L, 3), np.uint8)
                for t in range(L):
                    r = int(round(1 + sh * (t / (L - 1) * 2 - 1)))
                    k[(t, r) if vert else (r, t)] = 1
                ln |= morph_(dark, cv2.MORPH_OPEN, k)
        bar = dilate_(ln, np.ones((3, 3), np.uint8)) > 0
        n, lab, st, _ = components_((~bar).astype(np.uint8), connectivity=4)
        for i in range(1, n):
            cx, cy, cw, ch, ca = (int(v) for v in st[i])
            if ca < 700 or cw < 50 or ch < 24 or cx <= 0 or cy <= 0 or cx + cw >= lab.shape[1] or cy + ch >= lab.shape[0] or ca < 0.7 * cw * ch or cw > 260 or ch > 160:
                continue
            box_ = np.zeros(bar.shape, np.uint8); box_[cy + 3:cy + ch - 3, cx + 3:cx + cw - 3] = 1
            nl_, ll_, sl_, _ = components_((bar & (box_ > 0)).astype(np.uint8), connectivity=8)
            for j in range(1, nl_):  # a cross / T of lines is one piece: take its long rows and columns
                m_ = ll_ == j
                rows, cols = m_[:, cx:cx + cw].sum(axis=1), m_[cy:cy + ch].sum(axis=0)
                for r_ in nonzero_(rows >= 0.5 * cw)[0]:
                    bar[r_, cx:cx + cw] = True
                hy = nonzero_(rows >= 0.5 * cw)[0]
                for c_ in nonzero_(cols >= max(10, 0.28 * ch))[0]:
                    ys_ = nonzero_(m_[cy:cy + ch, c_])[0] + cy
                    if cols[c_] < 0.8 * (np.ptp(ys_) + 1):
                        continue
                    up = cy if not len(hy) or ys_.min() < hy.min() - 3 else int(hy.max())
                    dn = cy + ch if not len(hy) or ys_.max() > hy.max() + 3 else int(hy.min())
                    if len(hy) or cols[c_] >= 0.6 * ch:
                        bar[up:dn, c_] = True
        n, lab, st, _ = components_((~bar).astype(np.uint8), connectivity=4)
        cells = []
        for i in range(1, n):
            cx, cy, cw, ch, ca = (int(v) for v in st[i])
            if ca < 200 or cw < 16 or ch < 9 or cx <= 0 or cy <= 0 or cx + cw >= lab.shape[1] or cy + ch >= lab.shape[0]:
                continue
            m = lab == i
            if float(mean_((mn[m] >= 215))) < 0.4 or ca < 0.7 * cw * ch:
                continue
            cells.append((i, ca))
        cells = sorted(cells, key=lambda t: -t[1])[:7]
        best = None
        for r in range(2, len(cells) + 1):
            for sub in itertools.combinations(cells, r):
                u = np.isin(lab, [i for i, _ in sub]).astype(np.uint8)
                uy, ux = nonzero_(u)
                bw_, bh_ = int(np.ptp(ux)) + 1, int(np.ptp(uy)) + 1
                v = morph_(np.pad(u, 12), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))[12:-12, 12:-12]
                if float(sum_(v)) >= 0.93 * bw_ * bh_ and sum_(u) >= 0.6 * bw_ * bh_ and (best is None or sum_(v) > sum_(best[1])) and bw_ <= 260 and bh_ <= 160 and (u.astype(bool) & fs).any():
                    best = (sub, v)
        if log_ and len(cells) > 1:
            say('CELLTRY', "", x, y, w, h, [st[i].tolist() for i, _ in cells], best is not None)
        if best is None:
            continue
        sub, v = best
        if log_:
            say('   best', len(sub), int(sum_(v)))
        rim = (dilate_(np.pad(v, 8), np.ones((9, 9), np.uint8))[8:-8, 8:-8] > 0) & (dilate_(v, np.ones((3, 3), np.uint8)) == 0)
        if log_:
            say('   rim', round(float(mean_((dilate_(ln, np.ones((7, 7), np.uint8)) > 0)[rim])), 2))
        if float(mean_((dilate_(ln, np.ones((7, 7), np.uint8)) > 0)[rim])) < 0.8:
            continue
        vy, vx = nonzero_(v)
        X0, Y0, X1, Y1 = sl[1].start + vx.min(), sl[0].start + vy.min(), sl[1].start + vx.max() + 1, sl[0].start + vy.max() + 1
        o = out[sl].astype(np.int16)
        ids = np.unique(lab_ink[max(0, Y0 - 12):Y1 + 12, max(0, X0 - 12):X1 + 12]); ids = ids[ids > 0]
        let = [int(i) for i in ids if 7 <= st_ink[i, 3] <= 48 and 2 <= st_ink[i, 2] <= 120 and st_ink[i, 4] >= 12 and X0 - 12 <= st_ink[i, 0] + st_ink[i, 2] / 2 <= X1 + 12 and Y0 - 12 <= st_ink[i, 1] + st_ink[i, 3] / 2 <= Y1 + 12]
        if len(let) < 4:
            continue
        mh = float(np.median([st_ink[i, 3] for i in let]))
        let = [i for i in let if 0.5 * mh <= st_ink[i, 3] <= 1.7 * mh and st_ink[i, 2] <= 6 * mh and (st_ink[i, 2] <= 1.3 * mh or st_ink[i, 4] >= 0.33 * st_ink[i, 2] * st_ink[i, 3])]  # (small bold letters often run together into one piece)
        jobs, ok_all, still = [], True, 0
        dts = {i: cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 3) for i, _ in sub}
        own = {i: [] for i, _ in sub}
        for q in let:
            qy, qx = int(st_ink[q, 1] + st_ink[q, 3] / 2) - sl[0].start, int(st_ink[q, 0] + st_ink[q, 2] / 2) - sl[1].start
            if 0 <= qy < lab.shape[0] and 0 <= qx < lab.shape[1]:
                own[min(dts, key=lambda i: dts[i][qy, qx])].append(q)
        for i, _ca in sub:
            m = lab == i
            jp = (dark > 0) & m
            still += int(sum_((jp & (max3(np.abs(o - c)) <= 40))))
            if int(sum_(jp)) < 15 and not own[i]:
                continue
            if len(own[i]) < 2 and not (own[i] and st_ink[own[i][0], 2] >= 1.8 * mh):
                ok_all = False
                break
            es = (slice(max(0, min(st_ink[q, 1] for q in own[i]) - 2), min(H, max(st_ink[q, 1] + st_ink[q, 3] for q in own[i]) + 2)),
                  slice(max(0, min(st_ink[q, 0] for q in own[i]) - 2), min(W, max(st_ink[q, 0] + st_ink[q, 2] for q in own[i]) + 2)))
            al = (alpha[es] * dilate_(np.isin(lab_ink[es], own[i]).astype(np.uint8), np.ones((3, 3), np.uint8))).astype(np.float32)
            my, mx_ = nonzero_(m)
            fit = _fit_words(al, m.astype(np.uint8), ((mx_.min() + mx_.max() + 1) / 2.0, (my.min() + my.max() + 1) / 2.0))
            if fit is None:
                ok_all = False
                break
            jobs.append((m, jp, fit))
        if log_:
            say('   sign letters', len(let), 'own', [len(q) for q in own.values()], 'ok', ok_all, 'jobs', len(jobs), 'still', still)
        if not ok_all or not jobs or still < 40:
            continue
        for m, jp, (a2, py, px, sc) in jobs:
            lay = np.zeros(m.shape, np.float32)
            lay[py:py + a2.shape[0], px:px + a2.shape[1]] = a2
            wipe = (dilate_(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (ln == 0)
            pc = np.median(C_in[sl][m & (mn >= 225)], axis=0)
            out[sl][wipe] = (pc[None, :] * (1.0 - lay[wipe][:, None])).astype(np.uint8)
            text_layer[sl][wipe] = lay[wipe]
        seen[sl] |= v > 0
        done += 1
        if tracing():
            say("CELLS", "", int(X0), int(Y0), int(X1 - X0), int(Y1 - Y0), "cells", len(jobs), "scales", [j[2][3] for j in jobs])
    return done


def _rewrap(al: np.ndarray, room: np.ndarray, want: tuple, least: float):
    """The same words set in other lines (the scan's own letters, only moved), for a box of another shape than the English one. Same answer as _fit_words, or None when nothing larger than `least` fits."""
    m = (al > 0.3).astype(np.uint8)
    n, lab, st, _ = components_(m, connectivity=8)
    cs = [tuple(int(v) for v in st[i, :5]) for i in range(1, n) if st[i, 4] >= 5]
    hs = [c[3] for c in cs if c[4] >= 25]
    if len(hs) < 4:
        return None
    mh = float(np.percentile(hs, 60))
    rows = []
    for c in sorted([c for c in cs if c[3] >= 0.6 * mh], key=lambda c: c[1] + c[3] / 2):
        cy = c[1] + c[3] / 2
        if rows and abs(cy - rows[-1]["cy"]) < 0.5 * mh:
            rows[-1]["c"].append(c)
            rows[-1]["cy"] = float(np.mean([q[1] + q[3] / 2 for q in rows[-1]["c"]]))
        else:
            rows.append({"cy": cy, "c": [c]})
    if not rows or any(max(q[3] for q in r_["c"]) > 1.9 * mh for r_ in rows) or any(b["cy"] - a["cy"] < 0.8 * mh for a, b in zip(rows, rows[1:])):
        return None
    for c in cs:  # stops, dots and commas go with the nearest line
        if c[3] < 0.6 * mh:
            r_ = min(rows, key=lambda q: abs(q["cy"] - (c[1] + c[3] / 2)))
            if abs(r_["cy"] - (c[1] + c[3] / 2)) > 0.95 * mh:
                return None
            r_["c"].append(c)
    words = []
    for r_ in rows:
        r_["c"].sort()
        cur = None
        for c in r_["c"]:
            if cur is not None and c[0] - cur[2] <= 0.3 * mh:
                cur[1], cur[2], cur[3] = min(cur[1], c[1]), max(cur[2], c[0] + c[2]), max(cur[3], c[1] + c[3])
            else:
                cur = [c[0], c[1], c[0] + c[2], c[1] + c[3], r_["cy"]]
                words.append(cur)
    if not 2 <= len(words) <= 40:
        return None
    if any(al[max(0, w[1] - 1):w[3] + 1, max(0, w[0] - 1):w[2] + 1].shape[0] < 3 for w in words):
        return None
    gap, step = 0.45 * mh, (float(np.median([b["cy"] - a["cy"] for a, b in zip(rows, rows[1:])])) if len(rows) > 1 else 1.35 * mh)
    step = min(max(step, 1.2 * mh), 1.6 * mh)
    ws = [w[2] - w[0] for w in words]
    best, seen_ = None, set()
    for lim in sorted({int(sum(ws[i:j]) + gap * (j - i - 1)) + 1 for i in range(len(ws)) for j in range(i + 1, min(len(ws), i + 6) + 1)}):
        if lim < max(ws):
            continue
        lines, cur, cw = [], [], 0.0
        for w, v in zip(words, ws):
            if cur and cw + gap + v > lim:
                lines.append(cur); cur, cw = [], 0.0
            cw += v + (gap if cur else 0)
            cur.append(w)
        lines.append(cur)
        key = tuple(len(q) for q in lines)
        if key in seen_ or len(seen_) > 12:
            continue
        seen_.add(key)
        up = int(max(w[4] - w[1] for w in words)) + 3
        dn = int(max(w[3] - w[4] for w in words)) + 3
        wid = [int(sum(w[2] - w[0] for w in q) + gap * (len(q) - 1)) for q in lines]
        big = np.zeros((int(up + dn + step * (len(lines) - 1)) + 2, max(wid) + 6), np.float32)
        for k, q in enumerate(lines):
            x = 2 + (max(wid) - wid[k]) // 2
            for w in q:
                a, b, c_, d = max(0, w[0] - 1), max(0, w[1] - 1), min(al.shape[1], w[2] + 1), min(al.shape[0], w[3] + 1)
                y = int(round(up + step * k - (w[4] - b)))
                t = big[max(0, y):y + d - b, x:x + c_ - a]
                np.maximum(t, al[b:d, a:c_][:t.shape[0], :t.shape[1]], out=t)
                x += int(w[2] - w[0] + gap)
        f = _fit_words(big, room, want, scales=[q for q in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5) if q > max(least, best[3] if best else 0)])
        if f is not None:
            best = f
    return best


def _in_box(b, hits, share=0.75, low=0.3) -> bool:
    """Is this place inside a speech bubble / text box the finder sees?"""
    x, y, w, h = b
    x1, y1, need = x + w, y + h, share * w * h
    for q in hits or ():
        if q[0] == "bubble" and q[1] >= low:
            u, v = min(x1, q[2] + q[4]) - max(x, q[2]), min(y1, q[3] + q[5]) - max(y, q[3])
            if (u * v if u > 0 and v > 0 else 0) >= need:
                return True
    return False


def leave_sfx(out: np.ndarray, C_in: np.ndarray, hits, text_layer: np.ndarray, boxes: list, keep: np.ndarray) -> int:
    """Sound effects on the drawing stay exactly as they are on the colour page. `boxes` = (x, y, w, h, area) of the text boxes and bubbles: whatever is inside one of those counts as its text, not as a sound effect."""
    H, W = out.shape[:2]
    n = 0
    for k, p, x, y, w, h in hits or []:
        if k != "sfx" or p < 0.3 or _in_box((x, y, w, h), hits, 0.6, 0.5):
            continue
        for bx_, by_, bw_, bh_, m_ in boxes:  # a text box is about the size of its words; a white panel or sky is much bigger
            if m_ <= max(5 * w * h, 0.02 * H * W) and max(0, min(x + w, bx_ + bw_) - max(x, bx_)) * max(0, min(y + h, by_ + bh_) - max(y, by_)) >= 0.6 * w * h:
                break
        else:
            k = None
        if k is not None:
            continue
        g = int(max(60, 0.8 * max(w, h)))  # whole words go, also the letters that stand out beyond the Japanese
        sl = (slice(max(0, y - g), min(H, y + h + g)), slice(max(0, x - g), min(W, x + w + g)))
        bad = any3((out[sl] != C_in[sl])) & ~keep[sl]
        for bx_, by_, bw_, bh_, m_ in boxes:
            if m_ <= 0.02 * H * W and int(sum_((text_layer[by_:by_ + bh_, bx_:bx_ + bw_] > 0.3))) > 40:  # a bubble next to it keeps its words
                bad[max(0, by_ - sl[0].start):max(0, by_ + bh_ - sl[0].start), max(0, bx_ - sl[1].start):max(0, bx_ + bw_ - sl[1].start)] = False
        _, lb_ = labels_(dilate_(bad.astype(np.uint8), np.ones((25, 25), np.uint8)))
        ids_ = np.unique(lb_[max(0, y - sl[0].start):y + h - sl[0].start, max(0, x - sl[1].start):x + w - sl[1].start])
        bad &= np.isin(lb_, ids_[ids_ > 0])
        if bad.any():  # a letter that is only partly in a bubble's (square) frame goes whole, unless it belongs to the bubble's own words
            df_ = max3(np.abs(out[sl].astype(np.int16) - C_in[sl]))
            nl_, ll_, sl_, _ = components_(((max3(out[sl]) < 140) & (df_ > 60)).astype(np.uint8), connectivity=8)
            tw_ = np.zeros(bad.shape, bool)
            for q in hits:
                if q[0] == "text" and q[1] >= 0.4:
                    tw_[max(0, q[3] - 20 - sl[0].start):max(0, q[3] + q[5] + 20 - sl[0].start), max(0, q[2] - 20 - sl[1].start):max(0, q[2] + q[4] + 20 - sl[1].start)] = True
            tt_ = np.maximum(1, np.bincount(ll_.ravel(), minlength=nl_))
            go_ = (np.bincount(ll_[bad], minlength=nl_) > 0) & (np.bincount(ll_[tw_], minlength=nl_) / tt_ < 0.2)
            go_[0] = False
            bad |= (dilate_(go_[ll_].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (df_ > 0) & ~tw_
            out[sl][bad] = C_in[sl][bad]
            text_layer[sl][bad] = 0
            n += 1
        if tracing():
            say("SFX", "", (x, y, w, h), round(p, 2), "put back", int(sum_(bad)))
    return n


def drop_half_words(out: np.ndarray, C_in: np.ndarray, hits, text_layer: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, ge: np.ndarray, sure=None) -> list:
    """Outside the text boxes: whole words or nothing. Lettering that was laid down with letters cut through goes away again and the page is as it was. Returns the places."""
    H, W = out.shape[:2]
    put = (max3(out) < 140) & (max3(cv2.absdiff(out, C_in)) > 60)  # new black on the page
    if not hits or not put.any():
        return []
    n, grp, sg, _ = components_(dilate_(put.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))), connectivity=8)
    back = []
    cnt = np.bincount(lab_ink[max3(out) < 140], minlength=len(st_ink)).astype(np.float64)  # (an English stroke may lie on an old black one)
    for g in range(1, n):
        x, y, w, h = (int(v) for v in sg[g, :4])
        if _in_box((x + 14, y + 14, max(1, w - 28), max(1, h - 28)), hits, 0.5):
            continue  # text boxes have their own check (rescue_bubbles)
        sl = (slice(y, y + h), slice(x, x + w))
        ids = np.unique(lab_ink[sl][put[sl] & (grp[sl] == g)])
        p_ = put[sl] & (grp[sl] == g)
        if sure is not None and float(mean_(sure[sl][p_])) > 0.5:
            continue  # laid down as whole lines (pale_words, dark_words)
        if float(mean_((max3(C_in[sl]) < 130)[grp[sl] == g])) > 0.4:
            continue  # a dark panel (dark_words lays whole labels)
        there = float(mean_((ge[sl][p_] < 170)))  # moved lettering does not lie on its place on the English page
        if tracing() and there < 0.9:
            say("HALF skip", "", (x, y, w, h), round(there, 2))
        if there < 0.9 or sum_(p_) < 60:
            continue
        cut = 0
        for i in ids:
            if i == 0 or not (12 <= st_ink[i, 3] <= 130 and st_ink[i, 4] >= 40):
                continue
            cut += 0.08 < cnt[i] / st_ink[i, 4] < 0.88
        if tracing():
            say("HALF?", "", (x, y, w, h), "there", round(there, 2), "letters", len(ids), "cut", cut)
        if cut >= max(1, 0.12 * len(ids)):
            P = 200  # all that was changed for these words, the wiped Japanese too
            w_ = (slice(max(0, y - P), min(H, y + h + P)), slice(max(0, x - P), min(W, x + w + P)))
            ch = any3((out[w_] != C_in[w_]))
            if sure is not None:
                ch &= ~sure[w_]
            for q in hits:
                if q[0] == "bubble" and q[1] >= 0.4:
                    ch[max(0, q[3] - w_[0].start):max(0, q[3] + q[5] - w_[0].start), max(0, q[2] - w_[1].start):max(0, q[2] + q[4] - w_[1].start)] = False
            _, l_ = labels_(dilate_(ch.astype(np.uint8), np.ones((15, 15), np.uint8)))
            i_ = np.unique(l_[(grp[w_] == g) & put[w_]])
            m = ch & np.isin(l_, i_[i_ > 0])
            out[w_][m] = C_in[w_][m]
            text_layer[w_][m] = 0
            back.append((x, y, w, h, "only part of the English fits here, left as it was"))
    return back


def give_back_colour(out: np.ndarray, C_in: np.ndarray, hits, text_layer: np.ndarray, placed=None) -> int:
    """Coloured drawing (hair beside a bubble, say) that was wiped although no words stood there: it is put back. A coloured letter stands free on white and is no drawing."""
    if not hits:
        return 0
    H, W = out.shape[:2]
    c = C_in.astype(np.int16)
    sat = max3(c) - min3(c)
    ch = max3(cv2.absdiff(C_in, out)) > 24
    t = np.zeros((H, W), bool)
    for q in hits:
        if q[0] in ("text", "sfx") and q[1] >= 0.2:
            t[max(0, q[3] - 8):q[3] + q[5] + 8, max(0, q[2] - 8):q[2] + q[4] + 8] = True
    if placed is not None:
        t |= placed
    m0 = ch & (sat > 60) & (text_layer <= 0.02) & ~t
    n, lb, st, _ = components_(dilate_(m0.astype(np.uint8), np.ones((9, 9), np.uint8)), connectivity=8)
    done = 0
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        sl = (slice(max(0, y - 14), y + h + 14), slice(max(0, x - 14), x + w + 14))
        g = lb[sl] == i
        if int(sum_((m0[sl] & g))) < 60:
            continue
        rg = (dilate_(g.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~g
        if not rg.any() or float(mean_((min3(c[sl]) >= 225)[rg])) > 0.8:
            continue
        z = dilate_(g.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        z &= (text_layer[sl] <= 0.02) & ~t[sl]
        out[sl][z] = C_in[sl][z]
        done += 1
    if done and tracing():
        say("COLOUR", "", done)
    return done


def _board_rows(m: np.ndarray, hmin: int = 16, hmax: int = 110, H_: float = 0) -> list:
    """Letters `m` put together to rows and cells: [(x0, y0, x1, y1), ...]. A gap wider than a letter is high starts a new cell."""
    n, lb, st, _ = components_(m.astype(np.uint8), connectivity=8)
    ok = [st[i, :4].astype(int) for i in range(1, n) if st[i, 4] >= 6 and st[i, 3] <= hmax and st[i, 2] <= 2.6 * hmax]
    tall = [q for q in ok if q[3] >= hmin]
    if not tall:
        return []
    H_ = H_ or float(np.percentile([q[3] for q in tall], 70))
    ok = [q for q in ok if q[3] <= 1.45 * H_ and q[2] <= 2.6 * H_]
    prof = np.zeros(m.shape[0] + 1)
    for q in ok:
        if q[3] >= 0.5 * H_:
            prof[q[1] + q[3] // 4:q[1] + q[3] - q[3] // 4 + 1] += 1
    rows, y = [], 0
    while y < len(prof):
        if prof[y] > 0:
            z = y
            while z < len(prof) and prof[z] > 0:
                z += 1
            rows.append(((y + z) / 2.0)); y = z
        y += 1
    cells = []
    for cy in rows:
        rw = sorted([q for q in ok if abs(q[1] + q[3] / 2.0 - cy) <= 0.55 * H_], key=lambda q: q[0])
        cur = None
        for q in rw:
            if cur is not None and q[0] - cur[2] <= 0.75 * H_:
                cur = [min(cur[0], q[0]), min(cur[1], q[1]), max(cur[2], q[0] + q[2]), max(cur[3], q[1] + q[3])]
                cells[-1] = cur
            else:
                cur = [q[0], q[1], q[0] + q[2], q[1] + q[3]]
                cells.append(cur)
    return [tuple(int(v) for v in c) for c in cells if c[3] - c[1] >= 0.55 * H_]


def board_cells(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray, text_layer: np.ndarray) -> list:
    """A lit board or list on black (names, numbers, scores): letters of one bright colour on a black field on this page, white letters on black on the English page. Every cell of the
    list is matched with the cell at the same place of the English one and lettered in the board's own colour. All of its cells, or none. Returns the boxes done."""
    H, W = out.shape[:2]
    log = tracing()
    c = C_in.astype(np.int16)
    mx = max3(c)
    done = []
    bs = [[q[2], q[3], q[2] + q[4], q[3] + q[5]] for q in hits or [] if q[0] == "text" and q[1] >= 0.2 and q[4] >= 24 and q[5] >= 24]
    use = []
    for b in bs:  # only places that stand on black on both pages
        z = (slice(max(0, b[1] - 6), b[3] + 6), slice(max(0, b[0] - 6), b[2] + 6))
        if float(mean_((mx[z] < 60))) >= 0.45 and float(mean_((ge[z] < 90))) >= 0.4:
            use.append(b)
    again = True
    while again:  # one list comes in many overlapping places
        again, res = False, []
        for b in use:
            for q in res:
                if min(b[2], q[2]) - max(b[0], q[0]) > -120 and min(b[3], q[3]) - max(b[1], q[1]) > -60:
                    q[:] = [min(b[0], q[0]), min(b[1], q[1]), max(b[2], q[2]), max(b[3], q[3])]
                    again = True
                    break
            else:
                res.append(list(b))
        use = res
    for X0, Y0, X1, Y1 in use:
        P = 90
        w_ = (slice(max(0, Y0 - P), min(H, Y1 + P)), slice(max(0, X0 - P), min(W, X1 + P)))
        oy, ox = w_[0].start, w_[1].start
        cc = c[w_]
        inn = np.zeros(cc.shape[:2], bool)
        inn[max(0, Y0 - oy):Y1 - oy, max(0, X0 - ox):X1 - ox] = True
        bub = np.zeros(cc.shape[:2], bool)
        for q in hits:  # (white bubbles only: the board itself can pass for one)
            if q[0] == "bubble" and q[1] >= 0.3 and float(mean_((mx[max(0, q[3]):q[3] + q[5], max(0, q[2]):q[2] + q[4]] < 60))) < 0.4:
                bub[max(0, q[3] - oy):max(0, q[3] + q[5] - oy), max(0, q[2] - ox):max(0, q[2] + q[4] - ox)] = True
        br = inn & ~bub & (mx[w_] >= 170)
        if int(sum_(br)) < 400:
            continue
        ink = np.median(cc[br], axis=0)
        if log:
            say("BOARD ink", "", (X0, Y0, X1 - X0, Y1 - Y0), ink.tolist(), round(float(mean_((max3(np.abs(cc - ink)) <= 80)[br])), 2))
        if ink.max() - ink.min() < 90:
            continue  # (white letters: dark_words does those)
        near = max3(np.abs(cc - ink)) <= 80
        if float(mean_(near[br])) < 0.6:
            continue
        a9, b9 = (near & inn & ~bub).astype(np.uint8), (ge[w_] >= 170).astype(np.uint8)
        if a9.any() and float(mean_(dilate_(b9, np.ones((5, 5), np.uint8))[a9 > 0])) > 0.8 and float(mean_((dilate_(b9, np.ones((5, 5), np.uint8)) > 0)[inn])) < 0.75:
            continue  # the same letters on both pages (a name painted on a train): nothing to put in
        J = _board_rows(near & ~bub)
        J = [q for q in J if inn[(q[1] + q[3]) // 2, (q[0] + q[2]) // 2] or max(0, min(q[2], X1 - ox) - max(q[0], X0 - ox)) > 0 or q[2] - q[0] < 120]
        ew = ge[w_] >= 170
        n, lb, st, _ = components_(ew.astype(np.uint8), connectivity=8)
        ew = np.isin(lb, [i for i in range(1, n) if st[i, 3] <= 110 and st[i, 2] <= 130 and st[i, 4] >= 0.16 * st[i, 2] * st[i, 3]])  # (no rays)
        E = _board_rows(ew, H_=float(np.median([q[3] - q[1] for q in J])) if J else 0)
        raw = ge[w_] >= 170
        ew = ew.copy()
        cut_, was_ = set(), {}
        for k_, e in enumerate(E):  # a last or first letter that touches a ray had been left out with it
            h_, e0_ = e[3] - e[1], e
            ko_ = np.ones((max(3, int(0.11 * h_)),) * 2, np.uint8)
            th9_ = lambda m_: morph_(np.pad(m_, 6).astype(np.uint8), cv2.MORPH_OPEN, ko_)[6:-6, 6:-6] > 0  # (a ray is thinner than a letter)
            for lf in (False, True):
                xs_ = nonzero_(th9_(ew[e[1]:e[3], e[0]:e[2]]).any(axis=0))[0]
                if not len(xs_):
                    break
                a0_, a1_ = e[0] + int(xs_[0]), e[0] + int(xs_[-1]) + 1
                x_, x2_ = (max(0, a0_ - int(0.95 * h_)), a0_) if lf else (a1_, a1_ + int(0.95 * h_))
                q = th9_(raw[e[1]:e[3], x_:x2_] & ~ew[e[1]:e[3], x_:x2_])
                nr_ = q[:, -int(0.45 * h_):] if lf else q[:, :int(0.45 * h_)]
                if q.size and float(mean_(nr_.any(axis=1))) >= 0.5:
                    ew[e[1]:e[3], x_:x2_] |= dilate_(q.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & raw[e[1]:e[3], x_:x2_]
                    xs = nonzero_(q.any(axis=0))[0]
                    e = (min(a0_, x_ + int(xs[0])), e[1], max(a1_, x_ + int(xs[-1]) + 1), e[3])
                    x_, x2_ = (max(0, e[0] - int(0.45 * h_)), e[0]) if lf else (e[2], e[2] + int(0.45 * h_))
                    q = th9_(raw[e[1]:e[3], x_:x2_] & ~ew[e[1]:e[3], x_:x2_])
                    if q.size and float(mean_(q.any(axis=1))) >= 0.8:
                        cut_.add(e)
            E[k_] = e
            was_[e] = e0_
        if len(J) < 2 or len(E) < 2:
            continue
        pairs, bad = [], []
        for q in J:
            h_, best = q[3] - q[1], None
            for e in E:
                if abs((e[1] + e[3]) - (q[1] + q[3])) > 1.0 * h_ or not 0.5 * h_ <= e[3] - e[1] <= 1.7 * h_:
                    continue
                d = min(abs(e[0] - q[0]), abs((e[0] + e[2]) - (q[0] + q[2])) / 2.0)
                ov = min(e[2], q[2]) - max(e[0], q[0])
                if ov < 0.3 * min(e[2] - e[0], q[2] - q[0]) and d > 0.8 * h_:
                    continue
                if best is None or d < best[0]:
                    best = (d, e)
            (pairs.append((q, best[1])) if best else bad.append(q))
        if log:
            say("BOARD", "", (X0, Y0, X1 - X0, Y1 - Y0), ink.tolist(), "cells", len(J), "english", len(E), [(e[0] + ox, e[1] + oy, e[2] - e[0], e[3] - e[1]) for e in E][:24], "pairs", len(pairs), "bad", [(q[0] + ox, q[1] + oy, q[2] - q[0], q[3] - q[1]) for q in bad][:6])
        mh_ = float(np.median([q[3] - q[1] for q in J]))
        bad = [q for q in bad if q[3] - q[1] >= 0.7 * mh_]  # (a heading that the frame cuts through stays as it is)
        j_ = {}
        for q, e in pairs:  # a name with a gap in it
            j_[e] = (min(q[0], j_[e][0]), min(q[1], j_[e][1]), max(q[2], j_[e][2]), max(q[3], j_[e][3])) if e in j_ else q
        pairs = [(q, e) for e, q in j_.items()]
        if len(pairs) < 2 or bad or any(q[3] - q[1] > 2.2 * (e[3] - e[1]) for q, e in pairs):
            continue
        def same_(q, e):  # a number is the same on both pages: it stays
            if q[2] - q[0] < 0.9 * (q[3] - q[1]):
                return True
            e = was_.get(e, e)
            if e[2] - e[0] > 1.33 * (q[2] - q[0]) and abs(e[0] - q[0]) <= 0.5 * (q[3] - q[1]):  # (a ray behind the number)
                e = (e[0], e[1], e[0] + int(1.02 * (q[2] - q[0])), e[3])
            if not 0.75 <= (q[2] - q[0]) / max(1, e[2] - e[0]) <= 1.33:
                return False
            a_ = near[q[1]:q[3], q[0]:q[2]].astype(np.float32)
            b_ = cv2.resize(ew[e[1]:e[3], e[0]:e[2]].astype(np.float32), (a_.shape[1], a_.shape[0]), interpolation=cv2.INTER_AREA)
            a_, b_ = cv2.GaussianBlur(a_, (0, 0), 2) , cv2.GaussianBlur(b_, (0, 0), 2)
            a_, b_ = a_ - mean_(a_), b_ - mean_(b_)
            v_ = float(sum_((a_ * b_)) / (np.sqrt(sum_((a_ ** 2)) * sum_((b_ ** 2))) + 1e-6))
            if log:
                say("BOARD same?", "", (q[0] + ox, q[1] + oy), round(v_, 2))
            return v_ >= 0.4
        all_ = pairs
        pairs = [(q, e) for q, e in pairs if not same_(q, e)]
        if log:
            say("BOARD cut", "", [q for q, e in pairs if e in cut_])
        if not pairs or any(e in cut_ for q, e in pairs):
            continue
        stay = [q for q, e in all_ if (q, e) not in pairs]
        plan, ok = [], True
        for q, e in pairs:
            m = ew[e[1]:e[3], e[0]:e[2]]
            a = np.clip((ge[w_][max(0, e[1] - 2):e[3] + 2, max(0, e[0] - 2):e[2] + 2].astype(np.float32) - 40.0) / 190.0, 0, 1)
            m = m & (dilate_(morph_(np.pad(m, 6).astype(np.uint8), cv2.MORPH_OPEN, np.ones((max(3, int(0.11 * m.shape[0])),) * 2, np.uint8)), np.ones((5, 5), np.uint8))[6:-6, 6:-6] > 0)
            keep = dilate_(np.pad(m, 2)[:a.shape[0], :a.shape[1]].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            a = a * keep
            mid = abs((e[0] + e[2]) - (q[0] + q[2])) / 2.0 < abs(e[0] - q[0])
            px = int(round((q[0] + q[2] - a.shape[1]) / 2.0)) if mid else q[0] - 2
            py = int(round((q[1] + q[3] - a.shape[0]) / 2.0))
            if py < 0 or px < 0 or py + a.shape[0] > cc.shape[0] or px + a.shape[1] > cc.shape[1]:
                ok = False; break
            if (bub & (min3(cc) >= 200))[py:py + a.shape[0], px:px + a.shape[1]].any():
                ok = False; break
            plan.append((q, a, py, px))
        for i in range(len(plan)):  # two cells may not run into each other
            for j in range(i):
                A, B = plan[i], plan[j]
                if min(A[3] + A[1].shape[1], B[3] + B[1].shape[1]) - max(A[3], B[3]) > -4 and min(A[2] + A[1].shape[0], B[2] + B[1].shape[0]) - max(A[2], B[2]) > 4:
                    ok = False
            for q in stay:
                if min(plan[i][3] + plan[i][1].shape[1], q[2]) - max(plan[i][3], q[0]) > -4 and min(plan[i][2] + plan[i][1].shape[0], q[3]) - max(plan[i][2], q[1]) > 4:
                    ok = False
        if log:
            say("BOARD ok" if ok else "BOARD cells collide", "")
        if not ok:
            continue
        o, tl = out[w_], text_layer[w_]
        fld = np.zeros(cc.shape[:2], bool)
        for q, a, py, px in plan:
            fld[max(0, min(q[1], py) - 8):max(q[3], py + a.shape[0]) + 8, max(0, min(q[0], px) - 8):max(q[2], px + a.shape[1]) + 8] = True
        jj = _merge9(fld, inn) & ~bub
        o[jj] = C_in[w_][jj]  # what an earlier pass had put there comes off
        tl[jj] = 0
        dk = mx[w_] < 60
        ground = np.median(cc[inn & dk], axis=0)
        wp = np.zeros(cc.shape[:2], np.uint8)
        far = max3(np.abs(cc - ground)) > 24
        for q, a, py, px in plan:
            z = (slice(max(0, q[1] - 5), q[3] + 5), slice(max(0, q[0] - 5), q[2] + 5))
            wp[z] |= (dilate_((near[z]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & far[z]
        o[wp > 0] = ground.astype(np.uint8)
        for q, a, py, px in plan:
            z = (slice(py, py + a.shape[0]), slice(px, px + a.shape[1]))
            o[z] = (o[z].astype(np.float32) * (1 - a[..., None]) + ink.astype(np.float32) * a[..., None]).astype(np.uint8)
        done.append((X0, Y0, X1, Y1))
    return done


def _merge9(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a | b


def table_cells(out: np.ndarray, C_in: np.ndarray, ge: np.ndarray, alpha: np.ndarray, text_layer: np.ndarray) -> int:
    """A list set in ruled cells, one below the other (a menu): each cell that both pages have at the same place is made white and gets the lettering of the same English cell whole."""
    H, W = ge.shape

    def cells(m):
        n, _l, st, _ = components_(m.astype(np.uint8), connectivity=4)
        return [tuple(int(v) for v in q[:4]) for q in st[1:n] if q[2] >= 160 and 24 <= q[3] <= 110 and q[2] >= 3.5 * q[3] and q[4] >= 0.45 * q[2] * q[3]]

    a, b = cells(min3(C_in) >= 215), cells(ge >= 200)
    pairs = []
    for q in a:
        for p in b:
            i = max(0, min(q[0] + q[2], p[0] + p[2]) - max(q[0], p[0])) * max(0, min(q[1] + q[3], p[1] + p[3]) - max(q[1], p[1]))
            if i >= 0.7 * (q[2] * q[3] + p[2] * p[3] - i):
                pairs.append((q, p))
                break
    done = 0
    for q, p in pairs:
        col = [t for t, _ in pairs if abs(t[0] - q[0]) <= 0.06 * q[2] + 6 and abs(t[2] - q[2]) <= 0.08 * q[2] + 6 and abs(t[3] - q[3]) <= 0.35 * q[3]]
        col.sort(key=lambda t: t[1])
        run, best = [], []
        for t in col:  # one directly below the other
            run = run + [t] if run and 0 < t[1] - run[-1][1] - run[-1][3] <= 14 else [t]
            if q in run and len(run) > len(best):
                best = list(run)
        if len(best) < 3:
            continue
        c = C_in[q[1]:q[1] + q[3], q[0]:q[0] + q[2]]
        w = min3(c) >= 215
        jp = ~w[3:-3, 3:-3]
        en = alpha[p[1] + 3:p[1] + p[3] - 3, p[0] + 3:p[0] + p[2] - 3].astype(np.float32).copy()
        if not 40 <= int(sum_(jp)) <= 0.45 * jp.size or not 40 <= int(sum_((en > 0.4))) <= 0.5 * en.size:
            continue
        en[en < 0.06] = 0
        n, lb, st, _ = components_((en > 0).astype(np.uint8), connectivity=8)
        for k in range(1, n):  # the cell's own rule at the edge is no lettering
            if st[k, 2] > 0.6 * en.shape[1] or (st[k, 3] <= 4 and (st[k, 1] == 0 or st[k, 1] + st[k, 3] == en.shape[0])) or (st[k, 2] <= 4 and (st[k, 0] == 0 or st[k, 0] + st[k, 2] == en.shape[1])):
                en[lb == k] = 0
        o = (slice(q[1] + 2, q[1] + q[3] - 2), slice(q[0] + 2, q[0] + q[2] - 2))
        hh, ww = q[3] - 4, q[2] - 4
        sc = min(1.0, hh / en.shape[0], ww / en.shape[1])
        if sc < 1.0:
            en = cv2.resize(en, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        paper = np.median(c[w], axis=0)
        lay = np.zeros((hh, ww), np.float32)
        y, x = (hh - en.shape[0]) // 2, min(max(0, p[0] - q[0] + 1), ww - en.shape[1])
        if y < 0 or x < 0:
            continue
        lay[y:y + en.shape[0], x:x + en.shape[1]] = en
        out[o] = (paper[None, None] * (1.0 - lay[..., None])).astype(np.uint8)
        text_layer[o] = lay
        done += 1
    if done and tracing():
        say("CELLS", "", done)
    return done


def _put_in(dt: np.ndarray, pts, size, want, scales=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65)):
    """Where a piece of lettering fits: its own place when it stands free there, otherwise the roomiest place, a little smaller if it has to be.
    dt = distance to the walls, pts = (rows, columns) of its ink, size = (height, width), want = (row, column) of its own place. Returns (row, column, scale) or None."""
    h, w = dt.shape
    for sc in scales:
        ph, pw = int(round(size[0] * sc)), int(round(size[1] * sc))
        if ph >= h or pw >= w or ph < 6 or pw < 6:
            continue
        py, px = (pts[0] * sc).astype(int), (pts[1] * sc).astype(int)
        oy, ox = int(want[0] + (size[0] - ph) / 2), int(want[1] + (size[1] - pw) / 2)
        fine = 5.0 if sc > 0.8 else 3.5
        if 0 <= ox <= w - pw - 1 and 0 <= oy <= h - ph - 1 and float(dt[py + oy, px + ox].min()) >= fine:
            return oy, ox, sc
        best = (fine - 0.01, None)
        for ty in range(0, h - ph, 3):
            for tx in range(0, w - pw, 3):
                if float(dt[py[::4] + ty, px[::4] + tx].min()) > best[0]:
                    c = float(dt[py + ty, px + tx].min())
                    if c > best[0] or c > 12 and best[1] is None:
                        best = (min(c, 14.0), (ty, tx))
        if best[1] is not None:
            return best[1][0], best[1][1], sc
    return None


def english_blocks(ge: np.ndarray, C_in: np.ndarray, light: bool = False):
    """_english_blocks, worked out once a page."""
    if C_in is _PAGE.get("C") and ge is _PAGE.get("ge"):
        return _kept(("blocks", bool(light)), lambda: _english_blocks(ge, C_in, light))
    return _english_blocks(ge, C_in, light)


def _english_blocks(ge: np.ndarray, C_in: np.ndarray, light: bool = False):
    """The blocks of English lettering of a page, read off the English page itself: strokes the size of letters that the colour page does not have at that place, standing together on
    plain paper. `light`: white letters on black. Returns (blocks, labels, stats); a block is (x, y, w, h, [stroke numbers])."""
    g = 255 - ge if light else ge
    cd = min3(255 - C_in) < 90 if light else max3(C_in) < 140
    n, l, s, _ = components_((g < 115).astype(np.uint8), connectivity=8)
    ld = cv2.bitwise_and(l, l, mask=dilate_(cd.astype(np.uint8), np.ones((5, 5), np.uint8)))
    on = np.bincount(ld[ld > 0], minlength=n) / np.maximum(1, s[:, 4])
    ok = (s[:, 3] >= 9) & (s[:, 3] <= 150) & (s[:, 2] <= 170) & (s[:, 2] >= 3) & (s[:, 4] >= 26) & (on < 0.8)
    ok[0] = False
    L = ok[l]
    m, b, t, _ = components_(dilate_(L.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))), connectivity=8)
    out = []
    for i in range(1, m):
        x, y, w, h = (int(v) for v in t[i][:4])
        q = (slice(y, y + h), slice(x, x + w))
        ids = np.unique(l[q][(b[q] == i) & L[q]])
        if len(ids) < 3:
            continue
        med = float(np.median(s[ids, 3]))
        k = [int(j) for j in ids if 0.4 * med <= s[j, 3] <= 2.2 * med]
        if len(k) < 3 or len(k) < 0.6 * len(ids) or float(np.median(s[k, 4] / (s[k, 2] * s[k, 3]).astype(np.float32))) < 0.18:
            continue
        mk = np.isin(l[q], k)
        pap = g[q][(b[q] == i) & (dilate_(mk.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)]
        if len(pap) < 40 or float(np.median(pap)) < 215:
            continue
        out.append((x, y, w, h, k))
    return out, l, s


def letters_there(out: np.ndarray, C_in: np.ndarray, block, l: np.ndarray, light: bool = False):
    """_letters_there; not worked out again as long as nothing has changed round the block."""
    kb = _PAGE.get(("blocks", bool(light)))
    if C_in is not _PAGE.get("C") or kb is None or l is not kb[1]:
        return _letters_there(out, C_in, block, l, light)
    x, y, w, h, k = block
    s = out[max(0, y - 130):y + h + 130, max(0, x - 70):x + w + 70]
    return _kept(("there", light, x, y, w, h, tuple(k), hashlib.sha1(np.ascontiguousarray(s)).digest()), lambda: _letters_there(out, C_in, block, l, light))


def _letters_there(out: np.ndarray, C_in: np.ndarray, block, l: np.ndarray, light: bool = False):
    """How many letters of this block are on the page (it may have been moved, or made smaller): (letters found, row, column, scale) of its best place."""
    H, W = out.shape[:2]
    x, y, w, h, k = block
    q = (slice(y, y + h), slice(x, x + w))
    P, Q = 130, 70
    wy, wx = max(0, y - P), max(0, x - Q)
    s = (slice(wy, min(H, y + h + P)), slice(wx, min(W, x + w + Q)))
    dk = (min3(255 - out[s]) < 110) if light else (max3(out[s]) < 150)
    if light:
        dk = min3(out[s]) > 190
    new = (dk & (max3(cv2.absdiff(out[s], C_in[s])) > 40)).astype(np.float32)
    if new.sum() < 40:
        return 0, y, x, 1.0, 0.0
    t = np.isin(l[q], k).astype(np.float32)
    nw = cv2.resize(new, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    best = (-1.0, y, x, 1.0)
    for sc in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65):
        th = cv2.resize(t, None, fx=0.5 * sc, fy=0.5 * sc, interpolation=cv2.INTER_AREA)
        if th.shape[0] > nw.shape[0] or th.shape[1] > nw.shape[1] or min(th.shape) < 3:
            continue
        _, v, _, p = cv2.minMaxLoc(cv2.matchTemplate(nw, th, cv2.TM_CCORR))
        v = v / (float((th * th).sum()) + 1e-3)
        if v > best[0] + 0.02:
            best = (v, p[1] * 2 + wy, p[0] * 2 + wx, sc)
        if best[0] > 0.93:
            break
    near = dilate_(dk.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    got = 0
    for j in k:
        yy, xx = nonzero_(l[q] == j)
        Y = np.clip((yy * best[3]).round().astype(int) + best[1] - wy, 0, near.shape[0] - 1)
        X = np.clip((xx * best[3]).round().astype(int) + best[2] - wx, 0, near.shape[1] - 1)
        got += float(mean_(near[Y, X])) > 0.8
    return got, best[1], best[2], best[3], best[0]


def whole_labels(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray, laid=None) -> tuple:
    """Every block of English lettering is on the page as a whole, or not at all. A block of which only some letters arrived (a sign, a menu, a footnote, a word beside a letter
    of the old one) is laid down again: the flat patch of paper it belongs to is emptied to its own measured colour and gets the whole lettering. Where that cannot be done cleanly
    the page goes back to how it was. A framed patch that still has nothing but Japanese is done the same way. Returns (done, put back) boxes."""
    H, W = out.shape[:2]
    done, back = [], []
    said = np.zeros((H, W), bool)
    for q in hits or []:
        if q[0] != "bubble" and q[1] >= 0.2:
            said[max(0, q[3] - 8):q[3] + q[5] + 8, max(0, q[2] - 8):q[2] + q[4] + 8] = True
    CL, CH = min3(C_in), max3(C_in)
    for light in (False, True):
        blocks, l, st = english_blocks(ge, C_in, light)
        info = []
        for b in blocks:
            got, py, px, sc, fit = letters_there(out, C_in, b, l, light)
            n = len(b[4])
            home = sc == 1.0 and abs(py - b[1]) <= 6 and abs(px - b[0]) <= 6
            state = "full" if got >= n - (n > 10) - (n > 24) or fit > 0.84 and (not home or n <= 4) else "none" if got <= 0.15 * n or not home else "part"
            if state == "none":  # a letter or two that stand alone at their own place
                nk = (max3(out[b[1]:b[1] + b[3], b[0]:b[0] + b[2]]) < 150 if not light else min3(out[b[1]:b[1] + b[3], b[0]:b[0] + b[2]]) > 190) & (max3(cv2.absdiff(out[b[1]:b[1] + b[3], b[0]:b[0] + b[2]], C_in[b[1]:b[1] + b[3], b[0]:b[0] + b[2]])) > 40)
                lq = l[b[1]:b[1] + b[3], b[0]:b[0] + b[2]]
                alone = sum(float(mean_(nk[lq == v])) > 0.8 for v in b[4])
                if alone >= max(1, 0.1 * n) and float(sum_(nk & ~np.isin(lq, b[4]) & (dilate_(np.isin(lq, b[4]).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0))) < 0.5 * float(sum_(nk)):
                    state, got, py, px, sc = "part", alone, b[1], b[0], 1.0
            if tracing() and state != "full":
                say("BLOCK", "", b[:4], state, got, n, "ink %.2f at" % fit, py, px, sc, "light" if light else "dark")
            info.append([b, state, got, py, px, sc])
        seen = np.zeros((H, W), bool)
        for b, state, got, py, px, sc in info:
            x, y, w, h, k = b
            if state == "full" or seen[y + h // 2, x + w // 2]:
                continue
            res = _one_label(out, C_in, ge, hits, said, CL, CH, b, info, l, st, light, state)
            if tracing():
                say("LABEL?", "", (x, y, w, h), "light" if light else "dark", state, got, len(k), "->", res if isinstance(res, str) else "done")
            if not isinstance(res, str):
                done.append(res)
                seen[res[1]:res[1] + res[3], res[0]:res[0] + res[2]] = True
                if laid is not None:
                    laid[res[1]:res[1] + res[3], res[0]:res[0] + res[2]] |= any3(out != C_in)[res[1]:res[1] + res[3], res[0]:res[0] + res[2]]
                continue
            if state != "part" or got < 1:
                continue
            zz = (slice(max(0, y - 16), y + h + 16), slice(max(0, x - 16), x + w + 16))
            old = said[zz] & ((max3(C_in[zz]) < 130) if not light else (min3(C_in[zz]) > 170)) & (max3(cv2.absdiff(out[zz], C_in[zz])) <= 40) & ~(dilate_(((ge[zz] < 130) if not light else (ge[zz] > 125)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            whl = said[zz] & ((max3(C_in[zz]) < 130) if not light else (min3(C_in[zz]) > 170)) & ~(dilate_(((ge[zz] < 130) if not light else (ge[zz] > 125)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            if int(sum_(old)) < max(60, 0.15 * float(sum_(whl))) and (got >= 0.85 * len(k) or len(k) > 8):
                continue  # none of the old lettering is left there: a word short of a letter reads better than Japanese
            if res == "it has its English already" and (got >= 5 and int(sum_(old)) < 0.35 * float(sum_(whl)) or got >= 3 and int(sum_(old)) < 0.05 * float(sum_(whl))):
                continue  # the bubble is lettered; what is missing of the block stands outside it
            oh_ = out[py:py + h, px:px + w]
            if oh_.shape[:2] != (h, w):
                oh_ = out[y:y + h, x:x + w]
            nk_ = dilate_(((max3(oh_) < 150) if not light else (min3(oh_) > 190)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            lq_ = l[y:y + h, x:x + w]
            have = [v for v in k if float(mean_(nk_[lq_ == v])) > 0.8]
            miss = [v for v in k if v not in have]
            if tracing():
                say("HAVE", "", (x, y, w, h), [int(st[v, 3]) for v in have], [int(st[v, 3]) for v in miss], int(sum_(old)), int(sum_(whl)))
            if len(have) >= 4 and miss and float(np.median(st[miss, 3])) > 1.3 * float(np.median(st[have, 3])):
                continue  # what is missing is a sound effect in larger letters beside it: another word
            y0, y1, x0, x1 = max(0, min(y, py) - 60), min(H, max(y + h, py + int(h * sc)) + 60), max(0, min(x, px) - 60), min(W, max(x + w, px + int(w * sc)) + 60)
            s = (slice(y0, y1), slice(x0, x1))
            ch = any3(out[s] != C_in[s])
            safe = np.zeros(ch.shape, bool)  # other lettering that is all there keeps its place
            for b2, st2, _, py2, px2, sc2 in info:
                if st2 == "full":
                    a0, a1, c0, c1 = py2 - 6 - y0, py2 + int(b2[3] * sc2) + 6 - y0, px2 - 6 - x0, px2 + int(b2[2] * sc2) + 6 - x0
                    if a1 > 0 and c1 > 0 and a0 < ch.shape[0] and c0 < ch.shape[1]:
                        safe[max(0, a0):a1, max(0, c0):c1] = True
            own = np.zeros(ch.shape, np.uint8)
            own[max(0, py - 4 - y0):py + int(h * sc) + 4 - y0, max(0, px - 4 - x0):px + int(w * sc) + 4 - x0] = 1
            own[max(0, y - 4 - y0):y + h + 4 - y0, max(0, x - 4 - x0):x + w + 4 - x0] = 1
            nl, lc = labels_(dilate_(ch.astype(np.uint8), np.ones((9, 9), np.uint8)), connectivity=8)
            ids = np.unique(lc[(own > 0) & ch])
            keep = np.unique(lc[safe & ch])
            ids = [int(v) for v in ids if v and v not in keep]
            m = ch & np.isin(lc, ids)
            if keep.size and np.isin(keep, np.unique(lc[(own > 0) & ch])).any() or got > 0.75 * len(k) and any(st2 == "full" and abs(b2[0] - x) < 200 and abs(b2[1] - y) < 200 for b2, st2, *_ in info):
                say("NOBACK", "", (x, y, w, h), got, len(k)) if tracing() else None
                continue  # it hangs together with lettering that is all there: nothing is torn out of it
            if m.any():
                nr_ = dilate_(m.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
                ol_ = np.zeros(m.shape, bool)
                ol_[zz[0].start - y0:zz[0].start - y0 + old.shape[0], zz[1].start - x0:zz[1].start - x0 + old.shape[1]] = old
                if int(sum_((ol_ & nr_))) < 60 and len(k) > 8:
                    continue  # the old lettering that stands is another one, further off
                out[s][m] = C_in[s][m]
                back.append((x, y, w, h, "only part of the English fits here, left as it was"))
    return done, back


def lj_box(lab: np.ndarray, st: np.ndarray, ids) -> tuple:
    """The window that holds these pieces."""
    x0, y0 = int(st[ids, 0].min()), int(st[ids, 1].min())
    return slice(y0, int((st[ids, 1] + st[ids, 3]).max())), slice(x0, int((st[ids, 0] + st[ids, 2]).max()))


def _one_label(out, C_in, ge, hits, said, CL, CH, b, info, l, st_all, light, state):
    """Lays one block of English (and the others on the same patch of paper) into the flat patch it stands on. Returns its box, or why not."""
    H, W = out.shape[:2]
    x, y, w, h, k = b
    asp, ful = [], []
    for v in k:
        t = st_all[v]
        r_ = cv2.minAreaRect(np.argwhere(l[t[1]:t[1] + t[3], t[0]:t[0] + t[2]] == v).astype(np.float32))[1]
        asp.append((max(r_) + 1) / (min(r_) + 1))
        ful.append(float(t[4]) / ((r_[0] + 1) * (r_[1] + 1)))
    if tracing() and float(np.median(asp)) > 2.0:
        say("SHAPE", "", (x, y, w, h), [round(float(v), 1) for v in asp], [round(v, 2) for v in ful])
    if float(np.median(asp)) > 2.6 and min(asp) > 1.7 and min(ful) > 0.55:
        return "ticks, no letters"
    P = 24
    s0 = (slice(max(0, y - P), min(H, y + h + P)), slice(max(0, x - P), min(W, x + w + P)))
    px_ = C_in[s0].reshape(-1, 3)
    key = (px_ >> 3).astype(np.int32)
    key = key[:, 0] * 1024 + key[:, 1] * 32 + key[:, 2]
    hist = np.bincount(key, minlength=32768)
    c = int(hist.argmax())
    near = np.abs(px_.astype(np.int16) - (np.array([c // 1024, c // 32 % 32, c % 32]) * 8 + 4)).max(1) <= 14
    if float(mean_(near)) < 0.25:
        return "no plain paper"
    col = np.median(px_[near], axis=0)
    if light != (col.max() < 150):
        return "paper of the other kind"
    X0, X1, Y0, Y1 = max(0, x - 700), min(W, x + w + 700), max(0, y - 700), min(H, y + h + 700)
    s1 = (slice(Y0, Y1), slice(X0, X1))
    sim = (max3(np.abs(C_in[s1].astype(np.int16) - col.astype(np.int16)).astype(np.uint8)) <= 20).astype(np.uint8)
    n, lab, stt, _ = components_(sim, connectivity=4)
    v = lab[y - Y0:y + h - Y0, x - X0:x + w - X0]
    v = v[v > 0]
    if not len(v):
        return "no patch"
    i = int(np.bincount(v).argmax())
    fx, fy, fw, fh, fa = (int(t) for t in stt[i])
    if fx <= 0 or fy <= 0 or fx + fw >= X1 - X0 or fy + fh >= Y1 - Y0 or fw * fh > 0.10 * H * W:
        return "an open patch"
    cts, _ = cv2.findContours(np.pad((lab[fy:fy + fh, fx:fx + fw] == i).astype(np.uint8), 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    big = max(cts, key=cv2.contourArea)
    E = 12
    F = np.zeros((fh + 2 * E, fw + 2 * E), np.uint8)
    cv2.drawContours(F, [big], -1, 1, -1, offset=(E - 1, E - 1))
    solid = cv2.contourArea(big) / max(1.0, cv2.contourArea(cv2.convexHull(big)))
    if solid < 0.45:
        return "not a box or a bubble"
    F = F > 0
    oy, ox = Y0 + fy - E, X0 + fx - E
    if oy < 0 or ox < 0 or oy + F.shape[0] > H or ox + F.shape[1] > W:
        return "at the page edge"
    s = (slice(oy, oy + F.shape[0]), slice(ox, ox + F.shape[1]))
    fh, fw = F.shape
    area = float(sum_(F))
    mine = [q for q in info if q[0][0] + q[0][2] / 2 - ox >= 0 and q[0][1] + q[0][3] / 2 - oy >= 0 and q[0][0] + q[0][2] / 2 - ox < fw and q[0][1] + q[0][3] / 2 - oy < fh
            and F[int(q[0][1] + q[0][3] / 2 - oy), int(q[0][0] + q[0][2] / 2 - ox)]]
    if not any(q[0] is b for q in mine):
        return "beside the patch"
    if any(q[1] == "full" and (state == "none" or len(q[0][4]) >= 5) for q in mine):
        return "its bubble has its English"
    if sum(q[0][2] * q[0][3] for q in mine) < 0.10 * area:
        return "a large patch"
    ci, oi, gi = C_in[s], out[s], ge[s]
    gg = 255 - gi if light else gi
    far = max3(np.abs(ci.astype(np.int16) - col.astype(np.int16)).astype(np.uint8))
    if solid < 0.80:  # a spiky or a cut one has to have a drawn outline all round
        edge = (dilate_(F.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~F
        if float(mean_(dilate_(far, np.ones((9, 9), np.uint8))[edge] > 80)) < 0.85:
            return "not a box or a bubble"
    paper = far <= 26
    ink = F & ~paper
    nj, lj, sj, _ = components_(ink.astype(np.uint8), connectivity=8)
    eb = (gg < 130) & F
    ed = dilate_(eb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ne, le, se, _ = components_(eb.astype(np.uint8), connectivity=8)
    strong = dilate_((ink & (far > 60)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    B = np.zeros((fh, fw), np.uint8)  # where the blocks stand
    for q in mine:
        bx, by, bw, bh, bk = q[0]
        B[max(0, by - oy - 34):max(0, by + bh - oy + 34), max(0, bx - ox - 14):max(0, bx + bw - ox + 14)] = 1
    es = np.zeros(ne, bool)
    for v in range(1, ne):
        vx, vy, vw, vh, va = (int(t) for t in se[v])
        q = (slice(vy, vy + vh), slice(vx, vx + vw))
        m = le[q] == v
        if float(mean_(strong[q][m])) >= 0.8:
            t = np.unique(lj[q][m & ink[q]])
            t = t[t > 0]
            tot = int(sj[t, 4].sum()) if len(t) else 0
            twin = tot > 0 and float(mean_(ed[lj_box(lj, sj, t)][np.isin(lj[lj_box(lj, sj, t)], t)])) >= 0.7
            es[v] = twin and va >= 0.45 * tot and (va >= 30 or not sum_(B[q][m]))
        if not es[v] and not B[q][m].any():
            es[v] = True
    base = es[le] & eb
    based = dilate_(base.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    J = np.zeros((fh, fw), bool)
    art = np.zeros((fh, fw), bool)
    sd = said[s]
    for v in range(1, nj):
        vx, vy, vw, vh, va = (int(t) for t in sj[v])
        q = (slice(vy, vy + vh), slice(vx, vx + vw))
        m = lj[q] == v
        if float(mean_(based[q][m])) > 0.55:
            art[q] |= m
        elif float(mean_(sd[q][m])) >= 0.5 or va < 60:
            J[q] |= m
        else:
            art[q] |= m
    st_j = float(mean_((max3(cv2.absdiff(oi, ci)) <= 40)[J])) if J.any() else 1.0  # how much of the Japanese still stands
    if state == "none" and st_j < 0.35:
        nk = ((max3(oi) < 150) if not light else (min3(oi) > 190)) & (max3(cv2.absdiff(oi, ci)) > 40) & F
        _, _, sk, _ = components_(nk.astype(np.uint8), connectivity=8)
        if int(sum_((sk[1:, 4] >= 24) & (np.maximum(sk[1:, 2], sk[1:, 3]) >= 9))) >= 2:
            return "it has its English already"
    if st_j < 0.35:
        nk = ((max3(oi) < 150) if not light else (min3(oi) > 190)) & (max3(cv2.absdiff(oi, ci)) > 40) & F
        nz, lz, sz, _ = components_(nk.astype(np.uint8), connectivity=8)
        if sum(1 for v in range(1, nz) if sz[v][4] >= 24 and max(sz[v][2], sz[v][3]) >= 9 and float(mean_(ed[lz == v])) < 0.85) >= 3:
            return "it has its English already"
    if sum_(J) < 60:
        return "no Japanese in it"
    if tracing():
        say("SAME", "", (x, y, w, h), "%.2f" % float(mean_(ed[J])))
    if float(mean_(ed[J])) > 0.72:
        return "the same strokes on both pages: a drawing"
    if float(sum_(art & erode_(F.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool))) > 0.05 * area:
        return "a drawing in it"
    if float(sum_(J)) > 0.42 * area:
        return "only the rim of letters"
    rim = (dilate_(F.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~F
    jt = dilate_(J.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    jc = np.median(ci[J], axis=0)
    over = rim & jt & (max3(np.abs(ci.astype(np.int16) - jc.astype(np.int16)).astype(np.uint8)) <= 40) & ~based
    if sum_(over) > 25:
        return "a Japanese letter reaches over the edge"
    gx0, gx1, gy0, gy1 = max(0, ox - 30), min(W, ox + fw + 30), max(0, oy - 30), min(H, oy + fh + 30)
    big_ = np.zeros((gy1 - gy0, gx1 - gx0), np.uint8)
    big_[oy - gy0:oy - gy0 + fh, ox - gx0:ox - gx0 + fw] = J
    inF = np.zeros(big_.shape, bool)
    inF[oy - gy0:oy - gy0 + fh, ox - gx0:ox - gx0 + fw] = F
    cg = C_in[gy0:gy1, gx0:gx1]
    lik = (max3(np.abs(cg.astype(np.int16) - jc.astype(np.int16)).astype(np.uint8)) <= 45) & ~inF & ~(dilate_(((ge[gy0:gy1, gx0:gx1] > 125) if light else (ge[gy0:gy1, gx0:gx1] < 130)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    nn, ln, sn, _ = components_(lik.astype(np.uint8), connectivity=8)
    nearJ = dilate_(big_, np.ones((61, 15), np.uint8)) > 0
    for v in range(1, nn):
        if sn[v][4] >= 60 and 12 <= max(sn[v][2], sn[v][3]) <= 80 and min(sn[v][2], sn[v][3]) >= 5 and sum_(nearJ & (ln == v)) > 20:
            return "the next letter stands outside it"
    tx_ = False
    for q in hits or []:
        a0, a1, c0, c1 = max(0, q[3]), min(H, q[3] + q[5]), max(0, q[2]), min(W, q[2] + q[4])
        if q[1] < 0.25 or a1 <= a0 or c1 <= c0:
            continue
        i0, i1, i2, i3 = max(a0, oy), min(a1, oy + fh), max(c0, ox), min(c1, ox + fw)
        if i1 <= i0 or i3 <= i2:
            continue
        part = J[i0 - oy:i1 - oy, i2 - ox:i3 - ox]
        if sum_(part) < 40:
            continue
        if q[0] == "bubble":
            tx_ |= q[4] * q[5] < 2.2 * fh * fw
            continue
        tx_ |= q[0] == "text"
        if q[0] == "text" and q[1] >= 0.4:
            hull = cv2.convexHull(big + np.array([[E - 1, E - 1]]))
            Fh = np.zeros((fh, fw), np.uint8)
            cv2.drawContours(Fh, [hull], -1, 1, -1)
            if float(sum_(Fh[i0 - oy:i1 - oy, i2 - ox:i3 - ox])) < 0.68 * (a1 - a0) * (c1 - c0):
                return "a word goes on outside it"
        inside = np.zeros((a1 - a0, c1 - c0), bool)
        inside[i0 - a0:i1 - a0, i2 - c0:i3 - c0] = F[i0 - oy:i1 - oy, i2 - ox:i3 - ox]
        inside = dilate_(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        cw = C_in[a0:a1, c0:c1]
        same = max3(np.abs(cw.astype(np.int16) - jc.astype(np.int16)).astype(np.uint8)) <= 45
        same &= ~inside & ~(dilate_(((ge[a0:a1, c0:c1] > 125) if light else (ge[a0:a1, c0:c1] < 130)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if sum_(same) > max(40, 0.08 * float(sum_(part))):
            return "a word goes on outside it"
    if not tx_:
        return "a sound effect on the drawing"
    ep = (gg >= 205)[F & ~ed]
    if len(ep) < 50 or float(mean_(ep)) < 0.85:
        return "other paper on the English page"
    if len([v for v in range(1, ne) if not es[v] and se[v][4] >= 26]) < 3:
        return "no English in it"
    room = F & ~(dilate_(art.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    dt = cv2.distanceTransform(np.pad(room, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    known_ = set(t for q in mine for t in q[0][4])
    ok_ = ~es
    ok_[0] = False
    ok_ &= se[:, 4] >= 5
    Ls = ok_[le] & eb
    if (Ls[0].any() or Ls[-1].any() or Ls[:, 0].any() or Ls[:, -1].any()) or float(sum_(Ls & ~(erode_(F.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))) > 12:
        whole = set()
        for q in mine:
            whole.update(q[0][4])
        ux0, ux1 = min(q[0][0] for q in mine), max(q[0][0] + q[0][2] for q in mine)
        uy0, uy1 = min(q[0][1] for q in mine), max(q[0][1] + q[0][3] for q in mine)
        U = np.isin(l[uy0:uy1, ux0:ux1], list(whole))
        a0, a1, c0, c1 = max(uy0, oy), min(uy1, oy + fh), max(ux0, ox), min(ux1, ox + fw)
        inner = np.isin(le, [v for v in range(1, ne) if ok_[v]])[a0 - oy:a1 - oy, c0 - ox:c1 - ox]
        U[a0 - uy0:a1 - uy0, c0 - ux0:c1 - ux0] |= inner & (erode_(np.pad(F, 1).astype(np.uint8), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0)[a0 - oy:a1 - oy, c0 - ox:c1 - ox]
    else:
        yy_, xx_ = nonzero_(Ls)
        uy0, uy1, ux0, ux1 = int(yy_.min()) + oy, int(yy_.max()) + 1 + oy, int(xx_.min()) + ox, int(xx_.max()) + 1 + ox
        U = Ls[uy0 - oy:uy1 - oy, ux0 - ox:ux1 - ox].copy()
    mh_ = float(np.median([st_ for q in mine for st_ in [q[0][3]]])) if not ok_.any() else float(np.median(se[ok_, 3]))
    for v in range(1, ne):  # a letter taken for drawing: the word would come out with a hole
        if es[v] and 0.6 * mh_ <= se[v][3] <= 1.5 * mh_ and se[v][2] <= 1.6 * mh_ and se[v][4] >= 40:
            cx_, cy_ = se[v][0] + se[v][2] / 2 + ox, se[v][1] + se[v][3] / 2 + oy
            if ux0 - 1.3 * mh_ < cx_ < ux1 + 1.3 * mh_ and uy0 - 1.8 * mh_ < cy_ < uy1 + 1.8 * mh_:
                return "a letter of it is not sure"
    v0, v1, v2, v3 = int(max(0, uy0 - 1.7 * mh_)), int(min(H, uy1 + 1.7 * mh_)), int(max(0, ux0 - 1.2 * mh_)), int(min(W, ux1 + 1.2 * mh_))
    wn = l[v0:v1, v2:v3]
    wd = dilate_(((CL[v0:v1, v2:v3] > 165) if light else (CH[v0:v1, v2:v3] < 140)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    mis = 0
    for v in np.unique(wn):
        if v and not v in known_ and 0.6 * mh_ <= st_all[v, 3] <= 1.5 * mh_ and 0.25 * mh_ <= st_all[v, 2] <= 1.6 * mh_ and 0.2 * st_all[v, 2] * st_all[v, 3] <= st_all[v, 4] <= 0.85 * st_all[v, 2] * st_all[v, 3]:
            mv = wn == v
            cy_, cx_ = (int(t.mean()) for t in nonzero_(mv))
            iy, ix_ = cy_ + v0 - oy, cx_ + v2 - ox
            if (0 <= iy < fh and 0 <= ix_ < fw and F[iy, ix_]) or float(mean_(wd[mv])) > 0.8 and float(mean_(wd[nonzero_(mv)[0].min():nonzero_(mv)[0].max() + 1, nonzero_(mv)[1].min():nonzero_(mv)[1].max() + 1])) < 0.9:
                continue
            mis += 1
    if mis >= 1:
        return "some of the English stands outside it"
    g2 = (255 - ge if light else ge)[uy0:uy1, ux0:ux1]
    for v in known_:
        a0, a1, c0, c1 = max(st_all[v, 1], uy0), min(st_all[v, 1] + st_all[v, 3], uy1), max(st_all[v, 0], ux0), min(st_all[v, 0] + st_all[v, 2], ux1)
        if a1 <= a0 or c1 <= c0 or float(sum_(U[a0 - uy0:a1 - uy0, c0 - ux0:c1 - ux0] & (l[a0:a1, c0:c1] == v))) < 0.7 * st_all[v, 4]:
            return "a letter of it is not in the patch"
    uy, ux = nonzero_(U)
    kk = np.linspace(0, len(uy) - 1, min(900, len(uy))).astype(int)
    kk = np.unique(np.concatenate([kk, [int(np.argmin(ux)), int(np.argmax(ux)), int(np.argmin(uy)), int(np.argmax(uy))]]))
    put = _put_in(np.minimum(dt, 40), (uy[kk], ux[kk]), U.shape, (uy0 - oy, ux0 - ox))
    if put is None:
        return "no room"
    ty, tx, sc = put
    um = dilate_(U.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    al = np.clip((225.0 - g2.astype(np.float32)) / 195.0, 0, 1) * um
    if sc != 1.0:
        al = cv2.resize(al, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    ah, aw = min(al.shape[0], fh - ty), min(al.shape[1], fw - tx)
    al = al[:ah, :aw]
    core = ci[J & (erode_(J.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)]
    tone = np.array([255.0] * 3) if light else np.zeros(3)
    if light and len(core) > 60:
        md = np.median(core, axis=0)
        if float(mean_(np.abs(core.astype(np.float32) - md).max(1) < 40)) > 0.6 and md.max() - col.max() > 90:
            tone = md
    wipe = (dilate_(J.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & F & ~(dilate_(art.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    keep_ = oi.copy()
    ch = any3(oi != ci) & F
    oi[ch] = ci[ch]
    nw_, lw_, sw_, _ = components_(wipe.astype(np.uint8), connectivity=8)
    fill = []
    for v in range(1, nw_):
        vx, vy, vw, vh, va = (int(t) for t in sw_[v])
        q = (slice(max(0, vy - 6), vy + vh + 6), slice(max(0, vx - 6), vx + vw + 6))
        m = lw_[q] == v
        ring = (dilate_(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~wipe[q] & F[q] & ~art[q]
        rc = ci[q][ring].astype(np.float32)
        if len(rc) < 12:
            fill.append((q, m, col.astype(np.uint8)))
            continue
        d_ = np.percentile(rc, 88, axis=0) - np.percentile(rc, 12, axis=0)
        if d_.max() > 26:
            oi[...] = keep_
            return "shaded paper"
        fill.append((q, m, np.median(rc, axis=0).astype(np.uint8)))
    for q, m, cc_ in fill:
        oi[q][m] = cc_
    t = oi[ty:ty + ah, tx:tx + aw].astype(np.float32)
    oi[ty:ty + ah, tx:tx + aw] = (t * (1 - al[..., None]) + tone[None, None, :] * al[..., None] + 0.5).astype(np.uint8)
    ow = np.zeros((fh, fw), np.uint8)
    ow[ty:ty + ah, tx:tx + aw] = 1
    ow = dilate_(ow, np.ones((41, 41), np.uint8)) > 0
    lw9 = dilate_(U.astype(np.uint8), np.ones((1, 1), np.uint8))
    nu, lu, su, _ = components_(lw9, connectivity=8)
    fin = (max3(oi) < 160) if not light else (max3(oi) > max(150, col.max() + 60))
    lost = 0
    for v in range(1, nu):
        if su[v][4] < 26:
            continue
        yy, xx = nonzero_(lu == v)
        yy, xx = (yy * sc + ty).astype(int), (xx * sc + tx).astype(int)
        in_ = (yy < fh) & (xx < fw)
        lost += float(sum_(fin[yy[in_], xx[in_]])) < 0.62 * len(yy)
    if lost or float(mean_(ow[J])) < 0.5:
        oi[...] = keep_
        return "letters would be lost" if lost else "the English stands beside the old lettering"
    hl = np.zeros((fh, fw), np.uint8)
    cv2.drawContours(hl, [cv2.convexHull(big + np.array([[E - 1, E - 1]]))], -1, 1, -1)
    hl = (dilate_(hl, np.ones((9, 9), np.uint8)) > 0) & ~wipe & sd
    od = hl & (max3(np.abs(ci.astype(np.int16) - jc.astype(np.int16)).astype(np.uint8)) <= 55) & (max3(cv2.absdiff(oi, ci)) <= 40) & ~ed & ~(dilate_(art.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    nh, _, sh, _ = components_(od.astype(np.uint8), connectivity=8)
    if any(int(t[4]) >= 50 and max(int(t[2]), int(t[3])) >= 10 and min(int(t[2]), int(t[3])) >= 4 for t in sh[1:]):
        oi[...] = keep_
        return "an old letter would be left beside it"
    cj = ci[J]
    sj_ = cj.max(1).astype(np.int16) - cj.min(1)
    jh_ = np.median(cj[sj_ >= np.percentile(sj_, 65)], axis=0)  # the core of the strokes, not their soft rim
    if float(jh_.max() - jh_.min()) > 90:
        jy, jx = np.nonzero(J)
        g_ = int(max(24, 0.8 * max(jy.max() - jy.min(), jx.max() - jx.min())))
        wy = slice(max(0, s[0].start + int(jy.min()) - g_), s[0].start + int(jy.max()) + g_)
        wx = slice(max(0, s[1].start + int(jx.min()) - g_), s[1].start + int(jx.max()) + g_)
        od = (max3(np.abs(C_in[wy, wx].astype(np.int16) - jh_.astype(np.int16)).astype(np.uint8)) <= 45) & (max3(cv2.absdiff(out[wy, wx], C_in[wy, wx])) <= 40)
        nh, lh, sh, _ = components_(od.astype(np.uint8), connectivity=8)
        for v in range(1, nh):
            t = sh[v]
            if int(t[4]) >= 60 and 14 <= max(int(t[2]), int(t[3])) <= 3 * g_ and min(int(t[2]), int(t[3])) >= 4:
                m_ = lh == v
                rm = (dilate_(m_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~(dilate_(m_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                if rm.any() and float(mean_(min3(C_in[wy, wx])[rm] > 200)) > 0.8:  # it stands on white, like a letter
                    oi[...] = keep_
                    return "an old letter would be left beside it"
    mask = np.zeros((fh, fw), np.uint8)
    mask[ty:ty + ah, tx:tx + aw] = al > 0.02
    left = (max3(np.abs(oi.astype(np.int16) - col.astype(np.int16)).astype(np.uint8)) > 60) & (dilate_(mask, np.ones((3, 3), np.uint8)) == 0) & (erode_(np.pad(F, 1).astype(np.uint8), np.ones((7, 7), np.uint8))[1:-1, 1:-1] > 0) & ~(dilate_(art.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    nl, _, sl, _ = components_(left.astype(np.uint8), connectivity=8)
    if any(int(t[4]) >= 16 for t in sl[1:]):
        oi[...] = keep_
        return "scraps would be left"
    return ox + E, oy + E, fw - 2 * E, fh - 2 * E


def fill_letters(out: np.ndarray, C_in: np.ndarray, ge: np.ndarray, hits=None) -> int:
    """A word that lost a letter or two (one that stood on a ray of a glow, on a line, beside a stroke of the old lettering) gets them back, at their place between the others."""
    H, W = out.shape[:2]
    put = 0
    for light in (False, True):
        blocks, l, st = english_blocks(ge, C_in, light)
        g = 255 - ge if light else ge
        for b in blocks:
            x, y, w, h, k = b
            got, py, px, sc, fit = letters_there(out, C_in, b, l, light)
            n = len(k)
            if n < 5 or got == n or got < 0.7 * n or fit < 0.6:
                continue
            if hits and not any(q[1] >= 0.25 and q[2] - 30 <= x + w / 2 <= q[2] + q[4] + 30 and q[3] - 30 <= y + h / 2 <= q[3] + q[5] + 30 for q in hits):
                continue
            med = float(np.median(st[k, 3]))
            dk = (min3(out) > 190) if light else (max3(out) < 150)
            jobs = []
            for j in k:
                jx, jy, jw, jh = (int(v) for v in st[j][:4])
                if not 0.55 * med <= jh <= 1.6 * med:
                    continue
                s0 = (slice(max(0, jy - 2), min(H, jy + jh + 2)), slice(max(0, jx - 2), min(W, jx + jw + 2)))
                m = dilate_((l[s0] == j).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                a = np.clip((225.0 - g[s0].astype(np.float32)) / 195.0, 0, 1) * m
                core = (l[s0] == j).astype(np.float32)
                if sc != 1.0:
                    a = cv2.resize(a, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                    core = cv2.resize(core, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
                ty, tx = int(round(py + (s0[0].start - y) * sc)), int(round(px + (s0[1].start - x) * sc))
                if ty < 0 or tx < 0 or ty + a.shape[0] > H or tx + a.shape[1] > W:
                    continue
                t = (slice(ty, ty + a.shape[0]), slice(tx, tx + a.shape[1]))
                c = core > 0.5
                if not c.any():
                    continue
                nd = dilate_(dk[max(0, ty - 2):ty + a.shape[0] + 2, max(0, tx - 2):tx + a.shape[1] + 2].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                nd = nd[ty - max(0, ty - 2):, tx - max(0, tx - 2):][:a.shape[0], :a.shape[1]]
                if nd.shape == c.shape and float(mean_(nd[c])) > 0.8:
                    continue  # it is there
                gnd = (max3(out[t]) if light else min3(out[t]))
                around = dilate_(c.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                bad = (gnd > 130) if light else (max3(out[t]) < 120)
                if float(mean_(bad[around])) > 0.30 or (float(np.median(gnd[around])) > 110 if light else float(np.median(gnd[around])) < 110):
                    continue  # something else stands there
                t2 = (slice(max(0, ty - 10), ty + a.shape[0] + 10), slice(max(0, tx - 10), tx + a.shape[1] + 10))
                if int(sum_((max3(C_in[t2]) < 120) & (max3(out[t2]) < 120) & (dilate_((ge[t2] < 140).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0))) > 30:
                    continue  # the old lettering still stands there
                pl = gnd[around & ~c]
                if not light and len(pl) and float(np.median(min3(out[t])[around & ~c])) < 175:
                    continue
                if len(pl) < 12 or np.percentile(pl, 85) - np.percentile(pl, 15) > 40:
                    continue  # not plain paper
                t3 = (slice(max(0, ty - 12), ty + a.shape[0] + 12), slice(max(0, tx - 12), tx + a.shape[1] + 12))
                fr = dilate_(((g[t3] < 140) | (dk[t3])).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
                pc = np.median(out[t][around & ~c].reshape(-1, 3), axis=0)
                if int(sum_(fr)) > 40 and float(mean_(max3(np.abs(out[t3].astype(np.int16) - pc.astype(np.int16)).astype(np.uint8))[fr] > 45)) > 0.45:
                    continue  # a light spot in the drawing, no paper
                jobs.append((t, a))
            if not jobs or got + len(jobs) < n - (n > 12):
                continue  # the word would not be whole with them either
            for t, a in jobs:
                o = out[t].astype(np.float32)
                out[t] = (o * (1 - a[..., None]) + (255.0 if light else 0.0) * a[..., None] + 0.5).astype(np.uint8)
            put += len(jobs)
            if tracing():
                say("LETTER", "", (x, y, w, h), "had", got, "of", n, "added", len(jobs))
    return put


def no_mixture(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray, undo: bool = True) -> list:
    """No place may show half of the old lettering beside the new: where only a part of a Japanese text was taken out, all of it comes back and the English laid there goes away.
    (A furigana or a speck that was left is wiped instead, when it stands free on paper.) Returns the places."""
    H, W = out.shape[:2]
    back = []
    diff = max3(cv2.absdiff(out, C_in)) > 40
    ed = dilate_((ge < 130).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    part = []
    whole = []  # English that is all there is never taken away again
    for light in (False, True):
        blocks, lb, _ = english_blocks(ge, C_in, light)
        for b in blocks:
            got, py, px, sc, fit = letters_there(out, C_in, b, lb, light)
            if got >= len(b[4]) - (len(b[4]) > 10) - (len(b[4]) > 24) or fit > 0.84:
                whole.append((px, py, px + int(b[2] * sc), py + int(b[3] * sc)))
            elif got > 0.15 * len(b[4]):
                part.append((px, py, px + int(b[2] * sc), py + int(b[3] * sc)))
    for q in sorted(hits or [], key=lambda v: -v[1]):
        if q[0] == "bubble" or q[1] < 0.35:
            continue
        x0, y0, x1, y1 = max(0, q[2] - 4), max(0, q[3] - 4), min(W, q[2] + q[4] + 4), min(H, q[3] + q[5] + 4)
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        s = (slice(y0, y1), slice(x0, x1))
        c, o = C_in[s], out[s]
        if not diff[s].any():
            continue
        lum = min3(c)
        bg = cv2.medianBlur(c, 5)
        bg = cv2.resize(cv2.medianBlur(cv2.resize(bg, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), 15), (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        ink = max3(cv2.absdiff(c, bg)) > 70
        n, l, st, _ = components_(ink.astype(np.uint8), connectivity=8)
        if n < 2:
            continue
        a = st[:, 4].astype(np.float32)
        chg = np.bincount(l.ravel(), weights=(max3(cv2.absdiff(o, c)) > 40).ravel().astype(np.float32), minlength=n) / np.maximum(a, 1)
        eng = np.bincount(l.ravel(), weights=ed[s].ravel().astype(np.float32), minlength=n) / np.maximum(a, 1)
        ok = (a >= 24) & (np.minimum(st[:, 2], st[:, 3]) >= 3) & (np.maximum(st[:, 2], st[:, 3]) <= 150) & (eng < 0.75)
        ok[0] = False
        if ok.sum() < 2:
            continue
        tot = float(a[ok].sum())
        stand = ok & (chg < 0.2)  # letters that still stand there as they were
        S = float(a[stand].sum())
        same = max3(cv2.absdiff(o, c)) <= 40
        fresh = dilate_(((max3(o) < 150) & ~same | (min3(o) > 190) & ~same & (lum < 110)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        rag = ok[l] & ~stand[l] & same & ~fresh & ~ed[s]  # pieces of letters that were cut
        nr, lr_, sr_, _ = components_(rag.astype(np.uint8), connectivity=8)
        cut = float(sum(int(v[4]) for v in sr_[1:] if v[4] >= 14))
        laid = float(sum_(((min3(o) < 150) & ~same & ed[s])))
        wf = 1.0 - (S + cut) / max(1.0, tot)
        if S + cut < 30 or wf < 0.08:
            continue
        if (S + cut) < 0.45 * tot and laid > 60:
            hue = np.bincount(l.ravel(), weights=(max3(c).astype(np.float32) - lum).ravel(), minlength=n) / np.maximum(a, 1)
            if float(np.median(hue[ok])) > 60:
                stand = stand & (hue > 30)  # black strokes among coloured letters: the outline of the bubble
            rest = np.zeros(ink.shape, np.uint8)
            rest[(stand & (eng < 0.35) & (st[:, 0] > 1) & (st[:, 1] > 1) & (st[:, 0] + st[:, 2] < ink.shape[1] - 1) & (st[:, 1] + st[:, 3] < ink.shape[0] - 1))[l]] = 1
            thin = lambda t: max(int(t[2]), int(t[3])) >= 40 and min(int(t[2]), int(t[3])) <= 8  # a ruled line of the page is no letter
            for v in np.nonzero(stand)[0]:
                if thin(st[v]):
                    rest[l == v] = 0
            if not rest.any() and nr < 2:
                continue
            for v in range(1, nr):
                if sr_[v][4] >= 6 and not thin(sr_[v]):
                    rest[lr_ == v] = 1
            grow = (dilate_(rest, np.ones((7, 7), np.uint8)) > 0) & ~(dilate_((~same & (max3(o) < 170)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            grow &= ~(dilate_(((max3(o) < 170) & (dilate_(rest, np.ones((3, 3), np.uint8)) == 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)  # outlines and drawing beside it stay whole
            nw, lw, sw, _ = components_(grow.astype(np.uint8), connectivity=8)
            fine, jobs = True, []
            for v in range(1, nw):
                vx, vy, vw, vh, va = (int(t) for t in sw[v])
                w1 = (slice(max(0, vy - 6), vy + vh + 6), slice(max(0, vx - 6), vx + vw + 6))
                m1 = lw[w1] == v
                rg = (dilate_(m1.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~grow[w1] & ~(dilate_((max3(o[w1]) < 150).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                rc = o[w1][rg].astype(np.float32)
                if len(rc) < 0.4 * float(sum_(dilate_(m1.astype(np.uint8), np.ones((9, 9), np.uint8)))) - 0.4 * va or len(rc) < 20:
                    fine = False
                    break
                if (np.percentile(rc, 90, axis=0) - np.percentile(rc, 10, axis=0)).max() > 11:
                    fine = False
                    break
                jobs.append((w1, m1, np.median(rc, axis=0).astype(np.uint8)))
            if tracing():
                say("REST", "", (x0, y0, x1 - x0, y1 - y0), "stands %.0f cut %.0f of %.0f" % (S, cut, tot), "wiped" if fine and jobs else "not on plain paper")
            if fine and jobs:
                for w1, m1, cc in jobs:
                    o[w1][m1] = cc
                diff[s] = max3(cv2.absdiff(o, c)) > 40
                continue
        if not undo or laid > 60 and not any(min(x1, b[2]) > max(x0, b[0]) and min(y1, b[3]) > max(y0, b[1]) for b in part):
            continue
        if S + cut < 0.12 * tot or any(min(x1, b[2]) - max(x0, b[0]) > 0.4 * min(x1 - x0, b[2] - b[0]) and min(y1, b[3]) - max(y0, b[1]) > 0.4 * min(y1 - y0, b[3] - b[1]) for b in whole):
            continue  # specks: not worth tearing up the lettering
        if q[0] == "sfx" and laid < max(60, 0.1 * tot) and S + cut > 0.7 * tot:
            continue  # a sound effect that stays; what changed there belongs to a bubble it runs into
        if tracing():
            say("MIX?", "", q[0], (x0, y0, x1 - x0, y1 - y0), "stands %.0f cut %.0f of %.0f laid %.0f" % (S, cut, tot, laid))
        P = 60
        w = (slice(max(0, y0 - P), min(H, y1 + P)), slice(max(0, x0 - P), min(W, x1 + P)))
        ch = any3(out[w] != C_in[w])
        nl, lc = labels_(dilate_(ch.astype(np.uint8), np.ones((11, 11), np.uint8)), connectivity=8)
        ins = np.zeros(ch.shape, bool)
        ins[y0 - w[0].start:y1 - w[0].start, x0 - w[1].start:x1 - w[1].start] = True
        ids = [v for v in np.unique(lc[ins & ch]) if v]
        m = np.zeros(ch.shape, bool)
        spoil = False
        for v in ids:
            z = ch & (lc == v)
            if float(sum_(z & ins)) < 0.30 * float(sum_(z)):
                spoil = True  # most of that change belongs to something beside it
                continue
            m |= z
        for p in hits:
            if p is q or p[0] == "bubble" or p[1] < 0.3:
                continue
            a0, a1, c0, c1 = max(0, p[3] - w[0].start), min(ch.shape[0], p[3] + p[5] - w[0].start), max(0, p[2] - w[1].start), min(ch.shape[1], p[2] + p[4] - w[1].start)
            if a1 > a0 and c1 > c0 and float(sum_(m[a0:a1, c0:c1] & ~ins[a0:a1, c0:c1])) > 200:
                spoil = True
                break
        if tracing():
            say("MIXED", "", (x0, y0, x1 - x0, y1 - y0), "%.2f" % wf, "stays, it hangs together with its neighbour" if spoil else "all put back")
        if spoil or not m.any():
            continue
        out[w][m] = C_in[w][m]
        diff[w] = max3(cv2.absdiff(out[w], C_in[w])) > 40
        back.append((x0, y0, x1 - x0, y1 - y0, "only part of the English fits here, left as it was"))
    return back


def by_difference(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray) -> list:
    """Letters that touch the line round them (shout bubbles, bursts) and asides on plain paper. Both pages show the same drawing, so what only the Japanese page has is a Japanese
    letter and what only the English page has is an English one; the outline is on both and is never touched. Returns the boxes that were lettered."""
    H, W = ge.shape
    if not hits:
        return []
    bl, l, st = english_blocks(ge, C_in)
    if not bl:
        return []
    done = []
    new = np.zeros(len(st), bool)
    for b in bl:
        new[b[4]] = True
    chg = max3(cv2.absdiff(out, C_in)) > 40
    k3, k5, k7 = (np.ones((n, n), np.uint8) for n in (3, 5, 7))
    inter = lambda a, b: max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    for b in bl:
        x, y, w, h, k = b
        me = (x, y, w, h)

        def no(why):
            if tracing():
                say("DIFF", "", me, why)
        mine = [q for q in hits if q[1] >= 0.3 and inter(q[2:6], me) > 0.25 * min(q[4] * q[5], w * h)]
        if not mine:
            no("no Japanese text here")
            continue
        asp = []
        for v in k:
            t = st[v]
            r_ = cv2.minAreaRect(np.argwhere(l[t[1]:t[1] + t[3], t[0]:t[0] + t[2]] == v).astype(np.float32))[1]
            asp.append(((max(r_) + 1) / (min(r_) + 1), float(t[4]) / ((r_[0] + 1) * (r_[1] + 1))))
        if float(np.median([q[0] for q in asp])) > 2.6 and min(q[0] for q in asp) > 1.7 and min(q[1] for q in asp) > 0.55:
            no("ticks, no letters")
            continue
        k0 = list(k)
        for b2 in bl:  # all the English of this text, not one line of it
            if b2 is b:
                continue
            cx, cy = b2[0] + b2[2] / 2, b2[1] + b2[3] / 2
            if any(q[0] != "sfx" and q[2] - 10 <= cx <= q[2] + q[4] + 10 and q[3] - 10 <= cy <= q[3] + q[5] + 10 for q in mine):
                k = list(k) + [v for v in b2[4] if v not in k]
                x1_, y1_ = max(x + w, b2[0] + b2[2]), max(y + h, b2[1] + b2[3])
                x, y = min(x, b2[0]), min(y, b2[1])
                w, h = x1_ - x, y1_ - y
        X0, Y0 = max(0, min([x] + [q[2] for q in mine]) - 44), max(0, min([y] + [q[3] for q in mine]) - 44)
        X1, Y1 = min(W, max([x + w] + [q[2] + q[4] for q in mine]) + 44), min(H, max([y + h] + [q[3] + q[5] for q in mine]) + 44)
        if (X1 - X0) * (Y1 - Y0) > 0.2 * H * W:
            no("too large")
            continue
        s = (slice(Y0, Y1), slice(X0, X1))
        c, o, g, lab = C_in[s].astype(np.int16), out[s], ge[s], l[s]
        fh, fw = g.shape
        bx = np.zeros((fh, fw), bool)
        ps, pt = max([q[1] for q in mine if q[0] == "sfx"] or [0]), max([q[1] for q in mine if q[0] != "sfx"] or [0])
        if ps >= 0.5 and pt < 0.3:
            no("a sound effect on the drawing (finder)")
            continue
        for q in mine:
            if q[0] != "bubble" or len(mine) == 1:
                bx[max(0, q[3] - Y0 - 6):q[3] + q[5] - Y0 + 6, max(0, q[2] - X0 - 6):q[2] + q[4] - X0 + 6] = True
        if not bx.any():
            continue
        px = c[bx & (c.min(2) > 170)]
        if len(px) < 0.3 * int(sum_(bx)):
            no("no light paper")
            continue
        ky = (px[:, 0] >> 3) * 1024 + (px[:, 1] >> 3) * 32 + (px[:, 2] >> 3)
        kv = int(np.bincount(ky).argmax())
        pap = np.median(px[np.abs(px - (np.array([kv // 1024, kv // 32 % 32, kv % 32]) * 8 + 4)).max(1) <= 12], axis=0)
        off = np.abs(c - pap[None, None].astype(np.int16)).max(2)
        ink = off > 55
        hgt = float(np.median(st[k, 3]))
        ei = g < 185
        nl, ls, ss, _ = components_(ei.astype(np.uint8), connectivity=8)  # faint handwriting too
        L = np.isin(lab, k)
        bl_ = dilate_(bx.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        sat = c.max(2) - c.min(2)
        cand = bx & ink & (sat > 70)
        hue = False
        tone = np.zeros((fh, fw), bool)
        cov = np.bincount(ls.ravel(), weights=(dilate_(ink.astype(np.uint8), k3) > 0).ravel().astype(np.float32), minlength=nl) / np.maximum(1, ss[:, 4])
        mk = np.bincount(ls.ravel(), weights=new[lab].ravel().astype(np.float32), minlength=nl)
        nw = ((cov < 0.62) & (ss[:, 3] <= 2.4 * hgt) & (ss[:, 2] <= 3.2 * hgt)) | ((mk > 20) & (ss[:, 2] <= 6 * hgt) & (cov < 0.8))
        nw[0] = False
        nd = dilate_((ei & ~nw[ls]).astype(np.uint8), k7) > 0
        if int(sum_(cand)) >= 120:
            pc = c[cand]
            ky = (pc[:, 0] >> 5) * 64 + (pc[:, 1] >> 5) * 8 + (pc[:, 2] >> 5)
            kv = int(np.bincount(ky).argmax())
            jc = np.median(pc[np.abs(pc - (np.array([kv // 64, kv // 8 % 8, kv % 8]) * 32 + 16)).max(1) <= 30], axis=0)
            vj = pap.astype(np.float32) - jc.astype(np.float32)
            nj = float(np.linalg.norm(vj)) + 1e-6
            vv = pap.astype(np.float32)[None, None] - c.astype(np.float32)
            pj = (vv @ (vj / nj)).astype(np.float32)  # how far from the paper towards the colour of the letters, and how far off that way
            pp = np.sqrt(np.maximum((vv * vv).sum(2) - pj * pj, 0))
            tone = (pp <= np.maximum(16.0, 0.26 * pj)) & (pj > 14) & (pj < 1.3 * nj)
            like = ink & (sat > 45) & (np.abs(c - jc[None, None].astype(np.int16)).max(2) <= 85) | ink & tone & (pj > 0.5 * nj)
            dark = bx & (c.max(2) < 120) & ~nd
            hue = int(sum_(like & bx)) >= 0.6 * int(sum_(cand)) and int(sum_(dark)) < 0.5 * int(sum_(like & bx))
        J = like if hue else ink & ~nd
        whole = np.zeros((fh, fw), bool)
        if not hue:  # black letters that stand free are taken whole, also where an English stroke happens to run the same way
            ni, li, si, _ = components_(ink.astype(np.uint8), connectivity=8)
            ib = np.bincount(li[dilate_(bx.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0], minlength=ni) / np.maximum(1, si[:, 4])
            en = np.bincount(li.ravel(), weights=(dilate_(ei.astype(np.uint8), k3) > 0).ravel().astype(np.float32), minlength=ni) / np.maximum(1, si[:, 4])
            ie = dilate_(ink.astype(np.uint8), k5) > 0
            ie7 = dilate_(ei.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            for v in np.nonzero((ib > 0.9) & ((si[:, 4] > 0.12 * si[:, 2] * si[:, 3]) | (si[:, 2] < 50) & (si[:, 3] < 50)) & (si[:, 4] >= 20) & (si[:, 2] <= 200) & (si[:, 3] <= (0.95 * h if h > 400 else 420)))[0]:
                if v == 0:
                    continue
                if max(si[v, 2], si[v, 3]) > 45 and max(si[v, 2], si[v, 3]) > 5 * min(si[v, 2], si[v, 3]) and float(mean_(ie7[li == v])) > 0.5:
                    continue  # a line that both pages have, a little shifted
                w_ = (slice(max(0, si[v, 1] - 2), si[v, 1] + si[v, 3] + 2), slice(max(0, si[v, 0] - 2), si[v, 0] + si[v, 2] + 2))
                same = ei[w_] & (dilate_((li[w_] == v).astype(np.uint8), k5) > 0)
                if en[v] < 0.85 or int(sum_(ei[w_] & ~ie[w_])) > 0.2 * int(si[v, 4]) or int(sum_(same)) < 0.6 * int(si[v, 4]):
                    J[w_] |= li[w_] == v
                    whole[w_] |= li[w_] == v
        n, lj, sj, _ = components_(J.astype(np.uint8), connectivity=8)
        if n < 2:
            no("nothing to take away")
            continue
        inb = np.bincount(lj[bl_], minlength=n) / np.maximum(1, sj[:, 4])
        in0 = np.bincount(lj[bx], minlength=n) / np.maximum(1, sj[:, 4])
        dt = cv2.distanceTransform(J.astype(np.uint8), cv2.DIST_L2, 3)
        thick = np.zeros(n, np.float32)
        np.maximum.at(thick, lj.ravel(), dt.ravel())
        ok = (inb >= 0.6) & (sj[:, 4] >= 8) & (hue | (np.bincount(lj[whole], minlength=n) > 0.5 * sj[:, 4]) | (thick >= 1.6) | (sj[:, 4] < 60))
        ok[0] = False
        blk = dilate_(((c.max(2) < 120) & ~J).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        jnear = dilate_((J & ~blk).astype(np.uint8), k5) > 0  # (nor do its neighbours)
        raw = np.ones(n, np.float32)
        plain = np.ones(n, np.float32)  # a letter stands on the paper, a piece of the drawing among other colours
        for v in np.nonzero(((sj[:, 4] >= 30) & (inb > 0.05)) | ok)[0]:
            if v == 0:
                continue
            w_ = (slice(max(0, sj[v, 1] - 6), sj[v, 1] + sj[v, 3] + 6), slice(max(0, sj[v, 0] - 6), sj[v, 0] + sj[v, 2] + 6))
            m = lj[w_] == v
            rg = (dilate_(m.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~(dilate_(m.astype(np.uint8), k5) > 0)
            rw_ = float(mean_(off[w_][rg & ~jnear[w_]] <= 26)) if (rg & ~jnear[w_]).any() else 1.0
            rg &= ~blk[w_] & ~jnear[w_]  # (a line it touches does not count, nor do its neighbours)
            plain[v] = float(mean_(off[w_][rg] <= 26)) if rg.any() else 1.0
            raw[v] = rw_
            if rw_ < 0.25:
                plain[v] = 0.0
        ok &= plain > 0.7
        big = ok & (sj[:, 4] >= 60) & (hue | (thick >= 1.6)) & (in0 > 0.3)
        if not big.any():
            no("nothing to take away")
            continue
        way = ((off <= 40) | ok[lj] | tone & (dilate_(ok[lj].astype(np.uint8), k7) > 0)) & (dilate_(bx.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0)
        nw_, lw, _, _ = components_(way.astype(np.uint8), connectivity=4)
        bw = np.bincount(lw[big[lj]], minlength=nw_)
        bw[0] = 0
        room = np.isin(lw, np.nonzero(bw > 0.03 * bw.sum())[0])
        if len(k) > len(k0):  # (only what stands on the same paper)
            rk_ = dilate_(room.astype(np.uint8), k3) > 0
            k = [v for v in k if v in k0 or float(mean_(rk_[lab == v])) > 0.6 and float(mean_(chg[s][lab == v])) < 0.6]
            L = np.isin(lab, k)
            hgt = float(np.median(st[k, 3]))
            x, y = int(st[k, 0].min()), int(st[k, 1].min())
            w, h = int((st[k, 0] + st[k, 2]).max()) - x, int((st[k, 1] + st[k, 3]).max()) - y
        inr = np.bincount(lj[dilate_(room.astype(np.uint8), k7) > 0], minlength=n) / np.maximum(1, sj[:, 4])
        for v in np.nonzero(ok & (sj[:, 2] * sj[:, 3] > 5000) & (sj[:, 4] < 0.16 * sj[:, 2] * sj[:, 3]))[0]:
            if int(sum_(ok & (sj[:, 0] > sj[v, 0]) & (sj[:, 1] > sj[v, 1]) & (sj[:, 0] + sj[:, 2] < sj[v, 0] + sj[v, 2]) & (sj[:, 1] + sj[:, 3] < sj[v, 1] + sj[v, 3]))) >= 2 or ~hue and float(mean_(nd[lj == v])) > 0.3:
                ok[v] = big[v] = False  # a frame round the letters
        if hue:  # the rest of them, a little out of the box
            ok |= (inr > 0.5) & ((plain > 0.6) | (plain > 0.3) & (sj[:, 4] < 400)) & (np.bincount(lj[dilate_(big[lj].astype(np.uint8), np.ones((41, 41), np.uint8)) > 0], minlength=n) > 0.5 * sj[:, 4]) & (sj[:, 4] >= 8)
            ok[0] = False
        ok &= inr > 0.5
        big &= ok
        bad = (sj[:, 4] >= 60) & (thick >= 1.6) & (in0 > 0.05) & ~ok & (plain > 0.7) & (raw > 0.6)
        bad[0] = False
        if not big.any() or int(sj[bad, 4].sum()) > 0.15 * int(sj[big, 4].sum()):
            no("the letters run out of the place")
            continue
        if hue:  # and what stands between them in the same colour
            hv = np.zeros((fh, fw), np.uint8)
            cv2.fillConvexPoly(hv, cv2.convexHull(np.argwhere(ok[lj])[:, ::-1].astype(np.int32)), 1)
            hv = dilate_(hv, k5) > 0
            ok |= (np.bincount(lj[hv], minlength=n) >= 0.8 * sj[:, 4]) & (np.bincount(lj[nd], minlength=n) < 0.5 * sj[:, 4])
            ok[0] = False
        if tracing() and hue:
            for v in np.nonzero(~ok & (sj[:, 4] >= 25) & (in0 > 0.3))[0]:
                say("DROP", "", me, [int(q) for q in sj[v]], "inb %.2f in0 %.2f plain %.2f inr %.2f" % (inb[v], in0[v], plain[v], inr[v]))
        J = ok[lj]
        if float(mean_(chg[s][J])) > 0.35:
            no("done already %.2f" % float(mean_(chg[s][J])))
            continue
        if not hue:
            jc = np.median(c[dt * J >= min(2.0, float(dt[J].max()))], axis=0)
        J0 = J.copy()
        blk0 = (c.max(2) < 120) & (sat < 60)
        line = ink & ~J & ~tone if hue else ink & ~J & nd
        nq, lq, sq, _ = components_(line.astype(np.uint8), connectivity=8)
        hold = np.bincount(lq.ravel(), weights=(dilate_(J.astype(np.uint8), k5) > 0).ravel().astype(np.float32), minlength=nq) / np.maximum(1, sq[:, 4])
        crumb = (sq[:, 4] < 90) & (hold > 0.75) & ((np.bincount(lq[nd], minlength=nq) < 0.5 * sq[:, 4]) | (np.bincount(lq[blk0], minlength=nq) < 0.3 * sq[:, 4]))
        crumb[0] = False
        J = J | crumb[lq]
        line &= ~crumb[lq]
        lin3, lin9 = (dilate_(line.astype(np.uint8), np.ones((q_, q_), np.uint8)) > 0 for q_ in (3, 9))
        ring = (dilate_(J.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~(dilate_(J.astype(np.uint8), k5) > 0) & ~lin9 & room & ~tone
        if not ring.any():
            no("no paper round them")
            continue
        pap = np.median(c[ring], axis=0)
        fr = float(mean_(off[ring] <= 26))
        off = np.abs(c - pap[None, None].astype(np.int16)).max(2)
        fr = min(fr, float(mean_(off[ring] <= 18)) + 0.03)
        if fr < 0.9:
            no("paper not plain %.2f" % fr)
            continue
        wipe = J | (dilate_(J.astype(np.uint8), k7) > 0) & (off > 6) & (tone & ~(dilate_((blk0 & line).astype(np.uint8), k3) > 0) | ~lin3) & ~line & (off < (255 if hue else 140))
        nearj = dilate_(J.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        J8 = (off > 12) & ~wipe & ~line & nearj & room & ((tone if hue else ~nd & (off < 120)))
        nr, lr, sr, _ = components_(J8.astype(np.uint8), connectivity=8)
        for v in range(1, nr):
            if int(sr[v, 4]) <= (260 if hue else 40):
                m = lr == v
                rg = (dilate_(m.astype(np.uint8), k7) > 0) & ~m & ~wipe
                if not rg.any() or float(mean_(off[rg] <= 14)) > 0.85:
                    wipe |= dilate_(m.astype(np.uint8), k3) > 0
        wipe &= ~line & ~(nd & (c.max(2) < 150) & ~J0)  # the dark line both pages have stays
        stay = int(sum_(like & room & nearj & ~wipe & ~lin9)) if hue else 0
        stay += int(sum_((off > 40) & (c.max(2) > 130) & (dilate_(J.astype(np.uint8), k7) > 0) & ~wipe & ~lin9))  # the filling of two-coloured letters
        if hue and int(sum_((sat > 60) & (off > 40) & (c.max(2) > 130) & ~tone & ~wipe & (dilate_(J.astype(np.uint8), k7) > 0))) > 0.3 * int(sum_(J)):
            no("letters of two colours")
            continue
        sf_ = ~(dilate_(((c.max(2) < 150) & ~J).astype(np.uint8), k3) > 0) | J
        _, l2, _, _ = components_(sf_.astype(np.uint8), connectivity=4)
        w2 = np.bincount(l2[J])
        w2[0] = 0
        r2 = (dilate_(J.astype(np.uint8), np.ones((35, 35), np.uint8)) > 0) & ~(dilate_(J.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & (l2 == int(w2.argmax())) & ~lin9
        f2 = float(mean_(off[r2] <= 26)) if int(sum_(r2)) > 200 else 1.0
        if f2 < 0.9:
            no("a white edge round the letters, no paper %.2f" % f2)
            continue
        far_ = float(mean_(~(dilate_(bx.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)[J]))
        art_ = float(mean_((dilate_((ei & ~nw[ls]).astype(np.uint8), k3) > 0)[J]))
        old_ = float(mean_(chg[s][J]))
        if tracing():
            say("SAFE", "", me, "far %.2f art %.2f nd %.2f old %.2f" % (far_, art_, float(mean_(nd[J])), old_))
        if art_ > 0.2:
            no("the drawing would suffer %.2f" % art_)
            continue
        if not hue:
            nk, lk, sk, _ = components_(ink.astype(np.uint8), connectivity=8)
            sh_ = np.bincount(lk[wipe], minlength=nk) / np.maximum(1, sk[:, 4])
            bk_ = np.bincount(lk[bx], minlength=nk) / np.maximum(1, sk[:, 4])
            shr = np.bincount(lk[nd], minlength=nk) / np.maximum(1, sk[:, 4])
            half = (sh_ > 0.1) & (sh_ < 0.85) & (sh_ * sk[:, 4] > 30) & (sk[:, 4] < 6000)
            stand = (sh_ <= 0.1) & (bk_ > 0.6) & (sk[:, 4] >= 25) & (sk[:, 4] < 4000) & (shr < 0.6) & (np.bincount(lk[dilate_(room.astype(np.uint8), k7) > 0], minlength=nk) > 0.4 * sk[:, 4])
            half[0] = stand[0] = False
            if half.any() or int(sk[stand, 4].sum()) > 30:
                no("a Japanese stroke would be left %s" % [tuple(int(q) for q in sk[v]) + (round(float(sh_[v]), 2),) for v in np.nonzero(half | stand)[0][:4]])
                continue
            tch = int(sum_((dilate_(wipe.astype(np.uint8), k5) > 0) & ink & ~wipe & (c.max(2) < 130))) / max(1, int(sum_(J)))
            if tracing():
                say("TOUCH", "", me, "%.3f" % tch, [tuple(int(q) for q in sk[v]) + (round(float(sh_[v]), 2),) for v in np.nonzero(half | stand)[0][:4]])
            if tch > 0.018:
                no("the text stands partly on something dark %.2f" % tch)
                continue
        if float(mean_(nd[J])) > 0.4:
            no("part of the drawing")
            continue
        rest_ = ((inb > 0.5) & (sj[:, 4] >= 40) & ~ok & (thick >= 1.6))
        rest_[0] = False
        lf_ = rest_[lj] & room & ~wipe & (~nd if not hue else (pj > 0.7 * nj))
        stay += int(sum_(lf_))
        if stay > max(30, 0.03 * int(sum_(J))):
            no("a Japanese letter would be left %d of %d" % (stay, int(sum_(J))))
            continue
        new_o = o.copy()
        if chg[s].any():  # scraps an earlier step left at this very place: as on the Japanese page first
            jy, jx = np.nonzero(J)
            bx0, by0, bx1, by1 = min(int(jx.min()), x - X0) - 24, min(int(jy.min()), y - Y0) - 24, max(int(jx.max()), x + w - X0) + 24, max(int(jy.max()), y + h - Y0) + 24
            nx_, lx_, sx_, _ = components_(dilate_(chg[s].astype(np.uint8), k5), connectivity=8)
            fit_ = (sx_[:, 0] >= bx0) & (sx_[:, 1] >= by0) & (sx_[:, 0] + sx_[:, 2] <= bx1) & (sx_[:, 1] + sx_[:, 3] <= by1) & (np.bincount(lx_[dilate_(room.astype(np.uint8), k7) > 0], minlength=nx_) > 0.8 * sx_[:, 4])
            fit_[0] = False
            if int(sum_(fit_[lx_] & chg[s])) > 0.12 * int(sum_(np.isin(lab, k))):
                no("English stands there already")
                continue
            new_o[fit_[lx_]] = C_in[s][fit_[lx_]]
        new_o[wipe] = pap.astype(np.uint8)
        lft = np.abs(new_o.astype(np.int16) - pap[None, None].astype(np.int16)).max(2)
        yy, xx = np.nonzero(J)
        jb = (int(xx.min()), int(yy.min()), int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1))
        de = cv2.distanceTransform(L.astype(np.uint8), cv2.DIST_L2, 3)
        pen = float(np.median([de[lab == v].max() for v in k])) / hgt
        tint = hue
        sfx = (ps > 0 and (tint or ps > pt) or tint and float(np.median(thick[big])) >= 3.0) and pen > 0.075 or ps > pt + 0.25
        if sfx and float(pap.min()) < 238:
            no("a sound effect on the drawing (no white paper)")
            continue
        if sfx:
            G = 260
            t = (slice(max(0, Y0 - G), min(H, Y1 + G)), slice(max(0, X0 - G), min(W, X1 + G)))
            oy, ox = Y0 - t[0].start, X0 - t[1].start
            wd = C_in[t].copy()
            wd[oy:oy + fh, ox:ox + fw] = new_o
            pw = (np.abs(wd.astype(np.int16) - pap[None, None].astype(np.int16)).max(2) <= 30).astype(np.uint8)
            verdict = "a sound effect on the drawing"
            for kk in (5,) if ps > pt + 0.25 else (5, 9, 13, 19):  # a burst has gaps in its line
                pe = erode_(pw, np.ones((kk, kk), np.uint8))
                nz, lz, sz, _ = components_(pe, connectivity=4)
                v = lz[oy:oy + fh, ox:ox + fw][J]
                v = v[v > 0]
                if len(v) < 0.3 * int(sum_(J)):
                    break
                i = int(np.bincount(v).argmax())
                a = [int(q) for q in sz[i]]
                e_ = kk // 2 + 1
                open_ = a[0] <= e_ and t[1].start > 0 or a[1] <= e_ and t[0].start > 0 or a[0] + a[2] >= pe.shape[1] - e_ and t[1].stop < W or a[1] + a[3] >= pe.shape[0] - e_ and t[0].stop < H
                m = (lz[a[1]:a[1] + a[3], a[0]:a[0] + a[2]] == i).astype(np.uint8)
                rat = a[4] / max(1, jb[2] * jb[3])
                sides = sorted((float(mean_(m[:6].any(0))), float(mean_(m[-6:].any(0))), float(mean_(m[:, :6].any(1))), float(mean_(m[:, -6:].any(1)))))
                far = int(sum_((max3(np.abs(wd[a[1]:a[1] + a[3], a[0]:a[0] + a[2]].astype(np.int16) - jc[None, None].astype(np.int16)).astype(np.uint8)) <= 50) & (cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0) & (m == 0))) if tint else 0
                if tracing():
                    say("DIFFSFX", "", me, kk, "open", bool(open_), "ratio", round(rat, 2), "sides", [round(q, 2) for q in sides], "pen", round(pen, 3), "far", far)
                if open_ or rat > (1.7 if ps > pt + 0.25 else 3.2):
                    continue
                if sides[3] > 0.78 and sides[2] > 0.6:
                    verdict = "a sound effect in an open panel"
                    break
                verdict = "more of the Japanese stands in the bubble" if far > 60 else ""
                break
            if not verdict:  # nothing outside of the bubble is touched
                cs_, _ = cv2.findContours(np.pad(m, 20), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                bb = np.zeros((m.shape[0] + 40, m.shape[1] + 40), np.uint8)
                cv2.drawContours(bb, cs_, -1, 1, -1)
                bb = cv2.morphologyEx(bb, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
                bb = dilate_(bb, np.ones((kk + 4, kk + 4), np.uint8))
                fld = np.zeros((pw.shape[0] + 80, pw.shape[1] + 80), np.uint8)
                fld[a[1] + 20:a[1] + 20 + bb.shape[0], a[0] + 20:a[0] + 20 + bb.shape[1]] = bb
                out_b = fld[40 + oy:40 + oy + fh, 40 + ox:40 + ox + fw] == 0
                if int(sum_(out_b & J)) > 0.05 * int(sum_(J)):
                    verdict = "the letters reach out of the bubble"
                new_o[out_b] = o[out_b]
                wipe = wipe & ~out_b
                lft = np.abs(new_o.astype(np.int16) - pap[None, None].astype(np.int16)).max(2)
            if verdict == "a sound effect on the drawing" and float(pap.min()) >= 243 and pt >= 0.3 and ps <= pt + 0.25:  # a burst that is open somewhere: a line all round the letters, close by, on white
                hull = cv2.convexHull(np.argwhere(J)[:, ::-1].astype(np.int32))[:, 0]
                cen = hull.mean(0)
                per = np.concatenate([np.linspace(hull[i], hull[(i + 1) % len(hull)], 9)[:-1] for i in range(len(hull))])
                ang = np.arctan2(per[:, 1] - cen[1], per[:, 0] - cen[0])
                lim = int(max(30, 0.95 * min(jb[2], jb[3])))
                hit_ = []
                for d in range(48):
                    th = -math.pi + 2 * math.pi * d / 48
                    p0 = per[int(np.abs(np.angle(np.exp(1j * (ang - th)))).argmin())]
                    rr = np.arange(2, lim)
                    ry, rx = (p0[1] + oy + rr * math.sin(th)).astype(int), (p0[0] + ox + rr * math.cos(th)).astype(int)
                    in__ = (ry >= 0) & (rx >= 0) & (ry < wd.shape[0]) & (rx < wd.shape[1])
                    hit_.append(bool((~in__).any() or (wd[ry[in__], rx[in__]].max(1) < 130).any()))
                if tracing():
                    say("DIFFRAY", "", me, round(sum(hit_) / 48, 2), "bubble", [round(q[1], 2) for q in mine if q[0] == "bubble"], "text", round(pt, 2), "sfx", round(ps, 2))
                if sum(hit_) >= 0.85 * 48:
                    verdict = ""
            if verdict:
                no(verdict)
                continue
        nb = cv2.morphologyEx(np.pad(L.astype(np.uint8), 30), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))[30:-30, 30:-30] > 0
        nb = dilate_(nb.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
        oth = (lft > 55) & ~((dilate_(J.astype(np.uint8), k7) > 0) & tone)
        od = dilate_(oth.astype(np.uint8), k5) > 0
        rm_ = dilate_(room.astype(np.uint8), k5) > 0
        nf, lf, sf, _ = components_((ei & ~od & rm_).astype(np.uint8), connectivity=8)
        in_ = np.bincount(lf.ravel(), weights=nb.ravel().astype(np.float32), minlength=nf) / np.maximum(1, sf[:, 4])
        cl = np.bincount(lf.ravel(), weights=(dilate_(oth.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0).ravel().astype(np.float32), minlength=nf) / np.maximum(1, sf[:, 4])
        df = cv2.distanceTransform((lf > 0).astype(np.uint8), cv2.DIST_L2, 3)
        tf = np.zeros(nf, np.float32)
        np.maximum.at(tf, lf.ravel(), df.ravel())
        good = (sf[:, 4] >= 4) & ((sf[:, 3] <= 2.6 * hgt) | (sf[:, 3] <= 1.15 * h) & (sf[:, 2] <= 2.6 * hgt)) & ~((cl > 0.6) & (tf < 1.7))
        good[0] = False
        L = (good & (in_ > 0.85))[lf]
        free = ~(dilate_(oth.astype(np.uint8), k3) > 0)
        for _ in range(6):  # and the faint ones of the same text: from letter to letter, never across a line
            g_ = L.astype(np.uint8)
            for _s in range(max(4, int(0.45 * hgt))):
                g_ = dilate_(g_, k3) & free
            nid = np.unique(lf[(g_ > 0) & (lf > 0)])
            nid = [v for v in nid if good[v] and (sf[v, 3] >= 0.35 * hgt or sf[v, 4] < 200)]
            L2 = L | np.isin(lf, nid)
            if int(sum_(L2)) == int(sum_(L)):
                break
            L = L2
        ly_, lx__ = np.nonzero(L)
        zone_ = bx.copy()
        if len(ly_):
            zone_[max(0, int(ly_.min()) - 14):int(ly_.max()) + 14, max(0, int(lx__.min()) - 14):int(lx__.max()) + 14] = True
            zone_[max(0, int(ly_.min()) - int(1.3 * hgt)):int(ly_.max()) + int(1.6 * hgt), max(0, int(lx__.min())):int(lx__.max())] = True
        zin = np.bincount(lf[zone_ & (dilate_(room.astype(np.uint8), k3) > 0)], minlength=nf) / np.maximum(1, sf[:, 4])
        L |= (good & (zin > 0.85) & (sf[:, 4] >= 12) & (tf >= 1.3))[lf]
        for _ in range(2):  # back to the line where a letter touches it
            L = (dilate_(L.astype(np.uint8), k3) > 0) & ei & free | L
        nb = nb | (dilate_(L.astype(np.uint8), k7) > 0)
        kept = float(mean_((dilate_(L.astype(np.uint8), k3) > 0)[np.isin(lab, k)]))
        one = [v for v in k if float(mean_((dilate_(L.astype(np.uint8), k3) > 0)[lab == v])) < 0.55]
        if one:
            no("a letter would be missing %d of %d" % (len(one), len(k)))
            continue
        lost = (lf > 0) & nb & ~(dilate_(L.astype(np.uint8), k3) > 0) & (tf >= 1.7)[lf]
        if kept < 0.8 or int(sum_(lost)) > max(40, 0.04 * int(sum_(L))):
            no("a letter of the English runs into the drawing %.2f %d" % (kept, int(sum_(lost))))
            continue
        dl = dilate_(((c.max(2) < 120) & ~wipe).astype(np.uint8), k5) > 0
        cd = np.bincount(ls.ravel(), weights=dl.ravel().astype(np.float32), minlength=nl) / np.maximum(1, ss[:, 4])
        fo = np.zeros(nl, np.float32)
        np.maximum.at(fo, ls.ravel(), cv2.distanceTransform(ei.astype(np.uint8), cv2.DIST_L2, 3).ravel())
        hl_ = np.bincount(ls.ravel(), weights=(dilate_(L.astype(np.uint8), k3) > 0).ravel().astype(np.float32), minlength=nl) / np.maximum(1, ss[:, 4])
        by = dilate_(L.astype(np.uint8), np.ones((5, 2 * int(0.7 * hgt) + 1), np.uint8)) > 0
        by |= dilate_(L.astype(np.uint8), np.ones((2 * int(1.2 * hgt) + 1, 3), np.uint8)) > 0
        nby = np.bincount(ls[by], minlength=nl)
        lt = (ss[:, 3] >= 0.6 * hgt) & (ss[:, 3] <= 1.7 * hgt) & (ss[:, 2] <= 2.2 * hgt) & (ss[:, 2] >= 0.15 * hgt) & (cd < 0.6) & (hl_ < 0.7) & ((nby > 0) | (hl_ > 0.05)) & (fo >= 1.4)
        lt[0] = False
        if lt.any():
            no("a letter of the English stands on the drawing %s" % [tuple(int(q) for q in ss[v]) + (round(float(hl_[v]), 2), round(float(cd[v]), 2)) for v in np.nonzero(lt)[0][:3]])
            continue
        dk = float(np.percentile(g[L], 15))
        al = np.clip((240.0 - g.astype(np.float32)) / max(60.0, 222.0 - dk), 0, 1) * (dilate_(L.astype(np.uint8), k5) > 0) * ~(oth & ~(dilate_(L.astype(np.uint8), k3) > 0))
        yy, xx = np.nonzero(al > 0.03)
        a0, a1, b0, b1 = int(yy.min()), int(yy.max()) + 1, int(xx.min()), int(xx.max()) + 1
        A = al[a0:a1, b0:b1]
        wall = lft > 30
        dw = cv2.distanceTransform((~np.pad(wall, 1, constant_values=True)).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        R = None
        hm = A > 0.4
        if a0 >= 0 and float(mean_(wall[a0:a1, b0:b1][hm])) <= (0.04 if sfx and pt >= 0.8 else 0.03) and int(sum_(wall[a0:a1, b0:b1] & hm)) < (max(60, 0.03 * int(sum_(hm))) if sfx and pt >= 0.8 else 60):
            R = (0.0, a0, b0, A, 1.0)  # its own place is free
        for sc in () if R else (1.0,):
            T = A if sc == 1.0 else cv2.resize(A, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            py, px_ = np.nonzero(T > 0.4)
            th, tw = T.shape
            cy, cx = int(a0 + (A.shape[0] - th) / 2), int(b0 + (A.shape[1] - tw) / 2)
            best = None
            for dy in range(-36, 37, 3):
                for dx in range(-36, 37, 3):
                    ty, tx = cy + dy, cx + dx
                    if ty < 0 or tx < 0 or ty + th > fh or tx + tw > fw:
                        continue
                    d = dw[py[::3] + ty, px_[::3] + tx]
                    m = float(d.min())
                    if m >= 3.0:
                        cst = math.hypot(dx, dy) - 3.0 * min(m, 7.0)
                        if best is None or cst < best[0]:
                            best = (cst, ty, tx, T)
            if best is not None:
                R = best + (sc,)
                break
        if R is None or R[-1] < 1.0:
            no("the English does not fit")
            continue
        _, ty, tx, T, sc = R
        if abs(tx + T.shape[1] / 2 - jb[0] - jb[2] / 2) > 0.5 * max(jb[2], T.shape[1]) or abs(ty + T.shape[0] / 2 - jb[1] - jb[3] / 2) > 0.5 * max(jb[3], T.shape[0]):
            no("it stands beside the Japanese")
            continue
        q = (slice(ty, ty + T.shape[0]), slice(tx, tx + T.shape[1]))
        new_o[q] = np.clip(new_o[q].astype(np.float32) * (1 - T[..., None]) + 0.5, 0, 255).astype(np.uint8)
        out[s] = new_o
        chg[s] = max3(cv2.absdiff(new_o, C_in[s])) > 40
        no("DONE scale %.2f %s sfx%d pt%.1f ps%.1f f2 %.2f" % (sc, "hue" if hue else "black", sfx, pt, ps, f2))
        ux0, uy0 = min(jb[0], tx), min(jb[1], ty)
        done.append((X0 + ux0, Y0 + uy0, max(jb[0] + jb[2], tx + T.shape[1]) - ux0, max(jb[1] + jb[3], ty + T.shape[0]) - uy0))
    return done


def still_left(out: np.ndarray, C_in: np.ndarray, ge: np.ndarray, left) -> list:
    """The list of places left in Japanese, without those that have been lettered since and those that never were Japanese (a lone "!", an eye: the same on both pages)."""
    keep, seen = [], []
    for q in left:
        x, y, w, h = (int(v) for v in q[:4])
        s = (slice(max(0, y), max(0, y + h)), slice(max(0, x), max(0, x + w)))
        c = C_in[s]
        if c.size == 0 or w * h < 40:
            continue
        if any(max(0, min(x + w, a[0] + a[2]) - max(x, a[0])) * max(0, min(y + h, a[1] + a[3]) - max(y, a[1])) > 0.7 * max(w * h, a[2] * a[3]) for a in seen):
            continue  # said already
        dk = max3(c) < 130
        sat = (max3(c).astype(np.int16) - min3(c)) > 90
        chg = max3(cv2.absdiff(out[s], c)) > 60
        e = ge[s] < 150
        k = np.ones((7, 7), np.uint8)
        ink = dk if int(sum_(dk)) >= 0.02 * dk.size else sat
        n = int(sum_(ink))
        if n >= 30 and str(q[4]).startswith(("not on one", "words", "no ", "the English", "only part")):
            if float(mean_(chg[ink])) > 0.75:
                continue
            if not chg.any() and int(sum_(e)) >= 30 and float(mean_((dilate_(e.astype(np.uint8), k) > 0)[dk | sat])) > 0.93 and float(mean_((dilate_((dk | sat).astype(np.uint8), k) > 0)[e])) > 0.93:
                continue
        seen.append((x, y, w, h))
        keep.append(q)
    return keep


def give_back_ground(out: np.ndarray, C_in: np.ndarray, hits) -> int:
    """The last step: plain pale ground of the colour page that a wipe turned white gets its own colour back (the page's own pixels; the
    letters on it stay), and a white patch at the edge of the page where no lettering was found is taken out again."""
    H, W = out.shape[:2]
    if C_in.shape != out.shape:
        return 0
    S = 2
    sz = (W // S, H // S)
    c, o = cv2.resize(C_in, sz, interpolation=cv2.INTER_AREA), cv2.resize(out, sz, interpolation=cv2.INTER_AREA)
    k3, k5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
    flat = cv2.morphologyEx(cv2.medianBlur(c, 5), cv2.MORPH_GRADIENT, k5).max(axis=2) <= 14  # no stroke, no edge of the drawing
    flat = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_OPEN, k5)
    diff = np.abs(c.astype(np.int16) - o).max(axis=2) > 24
    fixed = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(diff.astype(np.uint8), k3), connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 60 or not (x <= 1 or y <= 1 or x + w >= sz[0] - 1 or y + h >= sz[1] - 1) or w * h > 0.03 * sz[0] * sz[1]:
            continue
        if any(q[2] < (x + w + 8) * S and q[2] + q[4] > (x - 8) * S and q[3] < (y + h + 8) * S and q[3] + q[5] > (y - 8) * S for q in hits or []):
            continue
        m = lab[y:y + h, x:x + w] == i
        if float(np.mean(flat[y:y + h, x:x + w][m])) < 0.9:
            continue
        s_ = (slice(max(0, y * S - 4), (y + h) * S + 4), slice(max(0, x * S - 4), (x + w) * S + 4))
        out[s_] = C_in[s_]
        fixed += a
    cm, om = c.min(axis=2).astype(np.int16), o.min(axis=2).astype(np.int16)
    pale = (flat > 0) & (cm >= 185)
    even = cv2.morphologyEx(cv2.medianBlur(o, 5), cv2.MORPH_GRADIENT, k3).max(axis=2) <= 14  # bare ground in the result too
    dif = np.abs(c.astype(np.int16) - o).max(axis=2)
    m = (pale & even & (om >= 200) & (dif >= 2)).astype(np.uint8)
    seed = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    if not seed.any():
        return fixed
    n, lab, st, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    keep = np.zeros(n, np.uint8)
    for i in range(1, n):
        z = lab == i
        keep[i] = st[i, 4] >= 150 and float(np.percentile(dif[z], 90)) >= 6
    seed = keep[lab]
    if not seed.any():
        return fixed
    kn = pale.astype(np.float32)
    bg, todo = c.astype(np.float32), ~pale
    for r_ in (7, 15, 31):
        w_ = cv2.blur(kn, (r_, r_))
        v_ = cv2.blur(c.astype(np.float32) * kn[..., None], (r_, r_))
        z = todo & (w_ > 0.12)
        bg[z] = (v_ / np.maximum(w_, 1e-6)[..., None])[z]
        todo &= ~z
    el = lambda q_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (q_, q_))  # noqa: E731
    top = cv2.morphologyEx(o, cv2.MORPH_CLOSE, el(15)).astype(np.float32)  # the ground that lies there now, seen through the letters
    line = cv2.dilate(((om < 170) & (cm < 170)).astype(np.uint8), k3) > 0
    free = ~line & ~todo & (top.min(axis=2) >= 200) & (np.abs(top - bg).max(axis=2) <= 60)
    zone = seed.copy()
    for _ in range(12):
        z = cv2.dilate(zone, k5) & free.astype(np.uint8)
        if np.array_equal(z, zone):
            break
        zone = z
    a = cv2.resize(cv2.blur((zone > 0).astype(np.float32), (3, 3)) * (zone > 0), (W, H), interpolation=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(a.max(axis=1) > 0)[0], np.nonzero(a.max(axis=0) > 0)[0]
    if not len(ys):
        return fixed
    q = (slice(int(ys[0]), int(ys[-1]) + 1), slice(int(xs[0]), int(xs[-1]) + 1))
    a, u = a[q][..., None], out[q].astype(np.float32)
    bg, top = (cv2.resize(t_, (W, H), interpolation=cv2.INTER_LINEAR)[q] for t_ in (bg, top))
    px = (cv2.resize(cv2.erode((pale & ~(cv2.dilate((om < 200).astype(np.uint8), k5) > 0)).astype(np.uint8), k3), (W, H), interpolation=cv2.INTER_NEAREST) > 0)[q][..., None]
    rel = u / np.maximum(top, 1.0)
    new = np.where(px, C_in[q], bg * np.where(rel > 0.93, 1.0, rel))  # the page's own pixels where it was bare, else its ground under the letters
    out[q] = (u * (1 - a) + new * a + 0.5).clip(0, 255).astype(np.uint8)
    return fixed + int(np.count_nonzero(a > 0.5))


NOW_ENGLISH = "now English (one colour all round it) - please look"
NOW_WHITE = "now English (white where the Japanese was, not coloured in) - please look"


def near_(m: np.ndarray, r: float) -> np.ndarray:
    """All that lies within r pixels of the mask."""
    if not m.any():
        return np.zeros(m.shape, bool)
    return cv2.distanceTransform((~m.astype(bool)).astype(np.uint8), cv2.DIST_L2, 5) <= r


def one_colour(out: np.ndarray, C_in: np.ndarray, ge: np.ndarray, left, hits) -> tuple:
    """Captions on the drawing that stayed Japanese - only where ONE colour lies all the way round every character and its white edge: that same colour
    goes over them (the page's own pixels from right beside them) and the English comes from the scan. Anything else stays as it is: another colour
    beside one character, a pattern, something of the drawing under it, an English letter that cannot be had whole, a sound effect.
    Returns (places done, why the others were not)."""
    H, W = ge.shape
    boxes = [[int(q[0]), int(q[1]), int(q[0] + q[2]), int(q[1] + q[3])] for q in left]
    go = True
    while go:  # the columns of one caption
        go = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] - 40 < b[2] and b[0] - 40 < a[2] and a[1] - 24 < b[3] and b[1] - 24 < a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    go = True
                    break
            if go:
                break
    done, why = [], []
    for b in boxes:
        r = "a sound effect"
        ar = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        line = b[2] - b[0] > 3.5 * (b[3] - b[1]) and b[3] - b[1] < 140          # a title or a footnote: one long line
        seen = lambda k, low, sh: any(h[0] == k and h[1] >= low and max(0, min(b[2], h[2] + h[4]) - max(b[0], h[2])) * max(0, min(b[3], h[3] + h[5]) - max(b[1], h[3])) > sh * ar for h in hits or [])  # noqa: E731
        if not seen("sfx", 0, 0.4) or line and seen("text", 0.3, 0.5):
            r = _one_colour(out, C_in, ge, b, H, W, False, line)
            if isinstance(r, str) and r != "the same on both pages" and seen("text", 0.3, 0.5):
                r2 = _one_colour(out, C_in, ge, b, H, W, True, line)          # a coloured title on plain white
                r = r2 if not isinstance(r2, str) else r
        if isinstance(r, str):
            why.append((b, r))
        else:
            done.append(r)
    B = [b for b, r in why if r != "a sound effect"]
    for h in sorted(hits or [], key=lambda h: -h[4] * h[5]):
        if h[0] == "text" and h[1] >= 0.5:
            b = [max(0, int(h[2])), max(0, int(h[3])), min(W, int(h[2] + h[4])), min(H, int(h[3] + h[5]))]
            if min(b[2] - b[0], b[3] - b[1]) > 20 and not any(min(b[2], c[2]) - max(b[0], c[0]) > 0 and min(b[3], c[3]) - max(b[1], c[1]) > 0 for c in B + [d[:2] + (d[0] + d[2], d[1] + d[3]) for d in done]):
                B.append(b)
    used = set()
    for k in range(len(B)):
        if k in used:
            continue
        try:
            r = _no_colour(out, C_in, ge, B, k, hits)
        except Exception:  # noqa: BLE001
            fault()
            continue
        if isinstance(r, str):
            why.append((B[k], "on the drawing: " + r))
            continue
        used |= set(r[0])
        done.append((*r[1], NOW_WHITE))
        q = [B[i] for i in r[0]]
        why = [w for w in why if w[0] not in q]
    return done, why


def _one_colour(out, C_in, ge, b, H, W, tinted=False, line=False):
    m_, mx = 190, 900 if line else 190
    X0, Y0, X1, Y1 = max(0, b[0] - mx), max(0, b[1] - m_), min(W, b[2] + mx), min(H, b[3] + m_)
    c, e = out[Y0:Y1, X0:X1], ge[Y0:Y1, X0:X1]
    x, y, w, h = b[0] - X0, b[1] - Y0, b[2] - b[0], b[3] - b[1]
    S = e.shape
    bz = np.zeros(S, bool)
    bz[max(0, y - 8):y + h + 8, max(0, x - 8):x + w + 8] = True
    if float(mean_(max3(cv2.absdiff(c, C_in[Y0:Y1, X0:X1]))[bz] > 40)) > 0.02:
        return "lettered already"
    cc = cv2.connectedComponentsWithStats
    fr = near_(bz, 22) & ~near_(bz, 6)
    if float(mean_(max3(c)[fr] < 125)) > 0.8:
        return _one_dark(out, c, e, bz, fr, b, X0, Y0)
    cd, ed = max3(cv2.GaussianBlur(c, (0, 0), 0.8)) < min(125.0, 0.62 * float(np.median(max3(c)[fr]))), e < 125  # (print dots of a mid tone are not strokes)
    if tinted:
        if float(np.median(min3(c)[fr])) < 240:
            return "coloured letters, not on white"
        cd = min3(cv2.GaussianBlur(c, (0, 0), 0.8)) < 185
    n2, l2, s2, _ = cc(ed.astype(np.uint8), connectivity=8)
    L, maybe = np.zeros(S, bool), []
    cds = near_(cd & ~bz, 2.5)
    for i in range(1, n2):
        X, Y, ww, hh, a = (int(v) for v in s2[i])
        if a < 4 or hh > (1.6 * h if line else 84) or ww > (3 * h if line else 110):
            continue
        q = (slice(max(0, Y - 5), Y + hh + 5), slice(max(0, X - 5), X + ww + 5))
        m = l2[q] == i
        if float(mean_(cds[q][m])) > 0.55:
            continue
        r = near_(m, 3.5) & ~near_(m, 1.5)
        f = float(mean_(e[q][r] > 185))
        if f > 0.72:
            L[q] |= m
        elif f > 0.25:
            maybe.append((q, m, hh))
    if int(sum_(L)) < 150:
        return "no English"
    g = near_(near_(L, 22), 0.5)
    k, g, gs, _ = cc(g.astype(np.uint8), connectivity=8)
    best = None
    for i in range(1, k):
        z = L & (g == i)
        if int(sum_(z)) < 120:
            continue
        ys, xs = np.nonzero(z)
        d = max(0, int(xs.min()) - (x + w), x - int(xs.max())) + max(0, int(ys.min()) - (y + h), y - int(ys.max()))
        if best is None or (d, -len(ys)) < best[:2]:
            best = (d, -len(ys), i)
    if best is None or best[0] > 50:
        return "no English near"
    if line:                                                      # every word that stands in line with it
        rows, on = [], {best[2]}
        for i in range(1, k):
            ys, xs = np.nonzero(L & (g == i))
            if len(ys) and y - 0.35 * h <= (ys.min() + ys.max()) / 2 <= y + 1.35 * h and np.ptp(ys) < 1.5 * h:
                rows.append((int(xs.min()), int(xs.max()), i))
        for _ in rows:
            for a0, a1, i in rows:
                if i not in on and any(j in on and max(a0 - c1, c0 - a1) < 1.2 * h + 20 for c0, c1, j in rows):
                    on.add(i)
        L &= np.isin(g, list(on))
    else:
        L &= g == best[2]
    zone = near_(L, 24)
    for q, m, hh in maybe:
        if float(mean_(zone[q][m])) > 0.95:
            L[q] |= m
    n3, l3, s3, _ = cc(L.astype(np.uint8), connectivity=8)  # a small line of the drawing beside them, on another colour, is no letter
    hs = [int(v) for v in s3[1:, 3] if v >= 10] or [20]
    gnd = np.median(c[fr].astype(np.int16), axis=0)
    for i in range(1, n3):
        if s3[i, 3] < 0.6 * np.median(hs) and s3[i, 4] >= 7:
            X, Y, ww, hh, a = (int(v) for v in s3[i])
            q = (slice(max(0, Y - 7), Y + hh + 7), slice(max(0, X - 7), X + ww + 7))
            m = l3[q] == i
            z = near_(m, 6) & ~near_(m, 2) & ~cd[q]
            if z.any() and float(mean_(np.abs(c[q][z].astype(np.int16) - gnd).max(axis=1) > 40)) > 0.8:
                L[q] &= ~m
    ys, xs = np.nonzero(L)
    if not len(ys):
        return "no English"
    if (xs.min() <= 3 and X0 > 0) or (ys.min() <= 3 and Y0 > 0) or (xs.max() >= S[1] - 4 and X1 < W) or (ys.max() >= S[0] - 4 and Y1 < H) or xs.min() <= 1 or ys.min() <= 1:
        return "the English is cut"
    el = near_(L, 2.5)
    n, lab, st, _ = cc(cd.astype(np.uint8), connectivity=8)
    J = np.zeros(S, bool)
    ex, ez = near_(ed & ~el, 3), near_(bz, 30)
    for i in range(1, n):
        X, Y, ww, hh, a = (int(v) for v in st[i])
        if a < 4 or not ez[Y:Y + hh, X:X + ww].any():
            continue
        q = (slice(Y, Y + hh), slice(X, X + ww))
        m = lab[q] == i
        same = float(mean_(ex[q][m]))
        inb = float(mean_(bz[q][m]))
        if same >= 0.6:
            continue  # the drawing: on both pages
        if inb > 0.8 and same < 0.4 or inb <= 0.8 and max(ww, hh) <= 60 and float(mean_(ez[q][m])) > 0.95 and same < 0.35:
            J[q] |= m
        elif inb > (0.5 if tinted else 0.1):
            return "it hangs together with the drawing"
    if int(sum_(J)) < 80:
        return "no black Japanese"
    if int(sum_(J & near_(L, 3))) > 0.6 * int(sum_(J)) and int(sum_(L & near_(J, 3))) > 0.6 * int(sum_(L)):
        return "the same on both pages"
    if int(sum_(cv2.morphologyEx((near_(L, 4) & cd & ~J & ~near_(ed & ~el, 5)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))) > 25:
        return "Japanese would stay under it"
    cj = near_(cd & ~J, 3)
    for i in np.unique(l2[near_(L, 13) & ed & ~L]):
        X, Y, ww, hh, a = (int(v) for v in s2[i])
        q = (slice(Y, Y + hh), slice(X, X + ww))
        z = (l2[q] == i) & near_(L, 30)[q]
        if i and a >= 4 and int(sum_(z & ~cj[q])) > max(6, 0.12 * int(sum_(z))):
            return "letters missing"
    miss = ed & ~near_(cd & ~J, 4) & ~el & near_(L, 30)
    if int(sum_(cv2.morphologyEx(miss.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))) > 12:
        return "letters missing"
    R = 6 if tinted else 11                                       # (no white edge to take away on white)
    both = cd & near_(ed & ~el, 3) & ~J
    keep = near_(both, 1.5)
    hole = near_(J, R) & ~keep
    bare = (~hole & ~near_(cd, 4)).astype(np.float32)  # the ground alone, smoothed without the letters and lines beside it
    wide = cv2.GaussianBlur(c.astype(np.float32) * bare[..., None], (0, 0), 2.5) / np.maximum(cv2.GaussianBlur(bare, (0, 0), 2.5), 1e-3)[..., None]
    soft, fine = cv2.medianBlur(c, 9).astype(np.int16), cv2.GaussianBlur(c, (0, 0), 1.6).astype(np.int16)
    k, gl, gs, _ = cc(near_(J, 5).astype(np.uint8), connectivity=8)
    lz, todo_, meds = near_(L, 10), [], []
    for i in range(1, k):
        X, Y, ww, hh, a = (int(v) for v in gs[i])
        q = (slice(max(0, Y - 60), Y + hh + 60), slice(max(0, X - 60), X + ww + 60))
        m = (gl[q] == i) & J[q]
        if not m.any():
            continue
        ds = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        free = ~hole[q] & ~near_(both[q], 4)
        rg = None
        for far in (17, 22, 30):
            rg = (ds <= far) & free
            if int(sum_(rg)) >= 250:
                break
        if int(sum_(rg)) < 120:
            return "no room round a character"
        med = np.median(soft[q][rg], axis=0)
        if float(mean_(np.abs(soft[q][rg] - med).max(axis=1) <= 18)) < 0.97 or float(mean_(np.abs(fine[q][rg] - med).max(axis=1) <= 30)) < 0.97:
            return "more than one colour"
        zz = (ds <= 32) & free & (bare[q] > 0)
        if zz.any() and float(mean_(np.abs(wide[q][zz] - np.median(wide[q][zz], axis=0)).max(axis=1) > 13)) > 0.04:
            return "a pattern"
        t = cv2.blur(e[q], (5, 5)).astype(np.int16)
        z, zr = (ds <= R) & ~lz[q] & ~near_(both[q], 5), rg & ~lz[q]          # (a frame line that both pages have is nothing hidden)
        if int(sum_(z)) > 60 and int(sum_(zr)) > 60 and float(mean_(np.abs(t - float(np.median(t[zr])))[z] > 45)) > 0.03:
            return "something is drawn under it"
        meds.append(med)
        todo_.append((q, (ds <= R) & hole[q], (ds <= 34) & free & (np.abs(soft[q] - med).max(axis=2) <= 18) & (np.abs(fine[q] - med).max(axis=2) <= 30), med))
    if not meds:
        return "no black Japanese"
    if float(np.ptp(np.stack(meds), axis=0).max()) > 16:
        return "more than one colour"
    new, gone = c.copy(), np.zeros(S, bool)
    for q, ho, ok, med in todo_:
        t = ho & ~gone[q]
        o, sz, okf = new[q], (ho.shape[1], ho.shape[0]), ok.astype(np.uint8)
        for r in range(6, 58, 4):
            if not t.any():
                break
            for dy, dx in ((0, r), (0, -r), (r, 0), (-r, 0)):
                A = np.float32([[1, 0, dx], [0, 1, dy]])
                z = t & (cv2.warpAffine(okf, A, sz) > 0)
                if z.any():
                    o[z] = cv2.warpAffine(c[q], A, sz)[z]
                    t &= ~z
        o[t] = med
        gone[q] |= ho
    a = np.clip((225 - e.astype(np.float32)) / 200, 0, 1) * near_(L, 2.5)
    col = np.zeros(3)
    if tinted:                                                    # in the colour of the old title
        px = c[J & ~near_(~J, 2)]
        px = px if len(px) > 60 else c[J]
        col = np.median(px, axis=0)
        if col.max() - col.min() < 40:
            col = np.zeros(3)                                     # black, only thin
        elif float(mean_(np.abs(px.astype(np.int16) - col).max(axis=1) <= 40)) < 0.7:
            return "letters of more than one colour"
    new = np.clip(new * (1 - a[..., None]) + col * a[..., None] + 0.5, 0, 255).astype(np.uint8)
    out[Y0:Y1, X0:X1] = new
    return (b[0], b[1], b[2] - b[0], b[3] - b[1], int(xs.min()) + X0, int(ys.min()) + Y0, int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1, None if tinted else L, X0, Y0)      # (coloured letters stand on white: no edge)


def boxes_(lb, n):
    """Where each number of a label picture lies (rows, columns); None where a number is not there."""
    ys, xs = np.nonzero(lb)
    v, big = lb[ys, xs], 1 << 30
    y0, x0, y1, x1 = np.full(n, big), np.full(n, big), np.zeros(n, int), np.zeros(n, int)
    np.minimum.at(y0, v, ys)
    np.minimum.at(x0, v, xs)
    np.maximum.at(y1, v, ys + 1)
    np.maximum.at(x1, v, xs + 1)
    return [(slice(int(y0[i]), int(y1[i])), slice(int(x0[i]), int(x1[i]))) if y1[i] else None for i in range(1, n)]


def _no_colour(out, C_in, ge, B, k_, hits):
    """A caption on the drawing with more than one colour round it: the Japanese goes, and its white edge with it where ONE colour lies round that
    white edge (then that colour stands there). Where there is more than one, nothing is coloured in: it stays white. All of the English or nothing.
    (B: every place that stayed Japanese, k_: the one in hand; places whose English hangs together go together.)"""
    H, W = ge.shape
    on, P, txt, sfx = [k_], 260, np.zeros((H, W), bool), np.zeros((H, W), bool)
    for t in hits or []:
        if t[1] >= 0.25:
            x, y, w, h = (max(0, int(v)) for v in t[2:6])
            (sfx if t[0] == "sfx" else txt)[y:y + h, x:x + w] = True
    if float(mean_(txt[B[k_][1]:B[k_][3], B[k_][0]:B[k_][2]])) < 0.5:
        return "a sound effect"
    cc = cv2.connectedComponentsWithStats
    ring = lambda z: near_(z, 4) & ~near_(z, 1.5)  # noqa: E731

    def both_(la, na, lb, nb_, ma, mb):
        """For each piece: how much of it has ink on the other page - and how much of the pieces it meets there has ink on this one."""
        n1, n2 = np.maximum(np.bincount(la.ravel(), minlength=na), 1), np.maximum(np.bincount(lb.ravel(), minlength=nb_), 1)
        c1 = np.bincount(la[near_(mb, 2.5)], minlength=na) / n1
        c2 = np.bincount(lb[near_(ma, 2.5)], minlength=nb_) / n2
        t = (la > 0) & (lb > 0)
        p, q = la[t], lb[t]
        w1, w2 = np.bincount(p, minlength=na), np.bincount(q, minlength=nb_)
        return c1, np.where(w1 > 0, np.bincount(p, c2[q], minlength=na) / np.maximum(w1, 1), 1), c2, np.where(w2 > 0, np.bincount(q, c1[p], minlength=nb_) / np.maximum(w2, 1), 1)

    def alike(m, o):
        """The same piece on the other page (a line of the drawing), or only other ink that happens to lie there?"""
        a, best = max(1, int(sum_(m))), False
        rim = near_(m, 4) & ~near_(m, 1.5)
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
            t = np.roll(o, (dy, dx), (0, 1))
            if int(sum_(m & t)) >= 0.7 * a and int(sum_(t & rim)) <= 0.3 * int(sum_(rim)):
                best = True
                break
        return best

    also, fin = [], set()                                         # (fin: the texts beside it that are in English by now)
    for i, t in enumerate(B):
        q = (slice(t[1], t[3]), slice(t[0], t[2]))
        if i != k_ and out[q].size and float(mean_(max3(cv2.absdiff(out[q], C_in[q])) > 40)) > 0.02:
            fin.add(i)
    for _ in range(5):
        t = [B[i] for i in on] + also
        b = [min(q[0] for q in t), min(q[1] for q in t), max(q[2] for q in t), max(q[3] for q in t)]
        X0, Y0, X1, Y1 = max(0, b[0] - P), max(0, b[1] - P), min(W, b[2] + P), min(H, b[3] + P)
        c, e = out[Y0:Y1, X0:X1], ge[Y0:Y1, X0:X1]
        S = e.shape
        bz, oth, gone = np.zeros(S, bool), [], np.zeros(S, bool)
        for i, t in enumerate(B):
            q = (slice(max(0, t[1] - Y0 - 8), max(0, t[3] - Y0 + 8)), slice(max(0, t[0] - X0 - 8), max(0, t[2] - X0 + 8)))
            if i in on:
                bz[q] = True
            elif i in fin:
                gone[q] = True
            elif bz[q].size:
                oth.append((i, q))
        bz0 = bz.copy()
        gone &= ~bz
        for t in also:
            bz[max(0, t[1] - Y0 - 8):max(0, t[3] - Y0 + 8), max(0, t[0] - X0 - 8):max(0, t[2] - X0 + 8)] = True
        was = max3(cv2.absdiff(c, C_in[Y0:Y1, X0:X1])) > 40
        if float(mean_(was[bz])) > 0.02:
            return "lettered already"
        mn, dk, ed = min3(c), max3(c) < 118, e < 120
        n, lab, st, _ = cc(dk.astype(np.uint8), connectivity=8)
        ne, l2, s2, _ = cc(ed.astype(np.uint8), connectivity=8)
        c1, r1, c2, r2 = both_(lab, n, l2, ne, dk, ed)
        far, J, lt_ = near_(bz, 14), np.zeros(S, bool), cv2.blur(e, (3, 3)) > 110
        for i in range(1, n):
            X, Y, ww, hh, a = (int(v) for v in st[i])
            if a < 4 or max(ww, hh) > 420:
                continue
            q = (slice(max(0, Y - 7), Y + hh + 7), slice(max(0, X - 7), X + ww + 7))
            m = lab[q] == i
            if float(mean_(far[q][m])) < 0.9:
                continue
            if a > 300 and float(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5).max()) > 11:
                continue
            z = near_(m, 4.5) & ~near_(m, 2)
            f, inb = float(mean_(mn[q][z] > 205)), float(mean_(bz[q][m]))
            zz = z & ~near_(dk[q], 1.5)                           # (bare there: then the other page is bare there as well)
            if c1[i] >= 0.75 and r1[i] >= 0.65 and float(mean_(lt_[q][zz if zz.any() else z])) > 0.87 and (a > 2500 or alike(m, ed[q])):
                continue                                          # a line of the drawing: on both pages
            if inb > 0.8 and f > 0.25 or a >= 20 and f > 0.7:
                J[q] |= m
        snd = sfx[Y0:Y1, X0:X1] & ~txt[Y0:Y1, X0:X1] & ~bz
        art, lit = near_(dk & ~J, 2.5), max3(c) > 135
        C, D = [], []
        for i in range(1, ne):
            X, Y, ww, hh, a = (int(v) for v in s2[i])
            if a < 8 or hh > 150 or ww > 190 or gone[Y + hh // 2, X + ww // 2]:
                continue
            q = (slice(max(0, Y - 6), Y + hh + 6), slice(max(0, X - 6), X + ww + 6))
            m = l2[q] == i
            z = ring(cv2.drawContours(np.zeros(m.shape, np.uint8), cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1) > 0)
            sm = float(mean_(art[q][m])) if float(mean_(lit[q][z])) > 0.5 else 0.0
            zz = z & ~near_(ed[q], 1.5)
            if r2[i] < 0.65 or zz.any() and float(mean_(~dk[q][zz])) < 0.87:
                sm = 0.0                                          # a line of the drawing, or Japanese, that only lies under a letter
            (D if snd[Y + hh // 2, X + ww // 2] else C).append((q, m, float(mean_(e[q][z] > 200)), hh, X + ww / 2, Y + hh / 2, a, X, Y, ww, sm, c2[i]))
        nb = near_(bz, 110)
        sel = [t for t in C if t[2] > 0.85 and 14 <= t[3] <= 130 and t[6] >= 40 and t[10] < 0.5 and nb[int(t[5]), int(t[4])]]
        if len(sel) < 2:
            return "no English"
        med = float(np.median([t[3] for t in sel]))
        sel = [t for t in sel if 0.55 * med <= t[3] <= 2.4 * med]
        G = np.zeros(S, np.uint8)
        for t in sel:
            G[t[8]:t[8] + t[3], t[7]:t[7] + t[9]] = 1
        n, gl, gs, _ = cc(cv2.dilate(G, np.ones((int(med * 1.3) | 1, int(med * 1.6) | 1), np.uint8)))
        nz = near_(bz, 20)
        near = [i for i in range(1, n) if (nz & (gl == i)).any()]
        if not near:
            return "no English near"
        zone = np.isin(gl, near)
        more = [i for i, q in oth if float(mean_(zone[q])) > 0.03]
        for t in hits:                                            # the English reaches over a text of the finder that is in no list
            if t[0] != "sfx" and t[1] >= 0.25:
                q = [max(0, int(t[2])), max(0, int(t[3])), min(W, int(t[2] + t[4])), min(H, int(t[3] + t[5]))]
                u = (slice(max(0, q[1] - Y0), max(0, q[3] - Y0)), slice(max(0, q[0] - X0), max(0, q[2] - X0)))
                if bz[u].size and float(mean_(zone[u])) > 0.05 and float(mean_(bz[u])) < 0.85 and float(mean_(was[u])) < 0.02 and q not in also and float(mean_(near_(dk[u] & (max3(c)[u] < 90), 20))) > 0.5:
                    also.append(q)
                    more = more or [on[0]]
        if not more:
            break
        on += [i for i in more if i not in on]
    else:
        return "too many together"
    L = np.zeros(S, bool)
    for t in C:
        if float(mean_(zone[t[0]][t[1]])) > 0.9 and t[3] <= 2.4 * med and t[10] < 0.75 and (t[2] > 0.7 or t[2] > 0.4 and t[6] >= 30):
            L[t[0]] |= t[1]
    for _ in range(3):                                            # the dots and marks at its ends
        z = near_(L, 1.1 * med)
        for t in C:
            if t[2] > 0.8 and t[11] < 0.6 and t[3] <= 2.4 * med and float(mean_(z[t[0]][t[1]])) > 0.9:
                L[t[0]] |= t[1]
    dots = [t for t in C if t[2] > 0.8 and t[6] >= 12 and max(t[3], t[9]) < 0.45 * med]
    z = near_(L, 1.9 * med)
    for t in dots:                                                # "..." in a line of its own
        if z[int(t[5]), int(t[4])] and t[10] < 0.6 and sum(1 for u in dots if u is not t and abs(u[5] - t[5]) < 0.15 * med and abs(u[4] - t[4]) < med) > 0:
            L[t[0]] |= t[1]
    for _ in range(9):                                            # letters of the same lines that were taken for the drawing or for a sound effect
        z, k = near_(L, 0.7 * med), 0
        for t in C + D:
            if snd[int(t[5]), int(t[4])] and not any(abs(u[5] - t[5]) < 0.35 * med and abs(u[4] - t[4]) < 1.6 * med and abs(u[3] - t[3]) < 0.3 * med and float(mean_(L[u[0]][u[1]])) > 0.5 for u in C if u is not t):
                continue
            if t[2] > 0.6 and 0.72 * med <= t[3] <= 1.4 * med and t[6] >= 0.05 * med * med and float(mean_(z[t[0]][t[1]])) > 0.3 and float(mean_(L[t[0]][t[1]])) < 0.5 and not alike(t[1], dk[t[0]] & ~J[t[0]]):
                L[t[0]] |= t[1]
                k += 1
                if snd[int(t[5]), int(t[4])]:
                    C.append(t)
        if not k:
            break
    tall = [t for t in C if t[3] > 1.45 * med and float(mean_(L[t[0]][t[1]])) > 0.5]
    for t in tall:                                                # one big letter alone is a piece of a sound effect
        if sum(1 for u in tall if u is not t and abs(u[5] - t[5]) < 0.3 * t[3] and abs(u[3] - t[3]) < 0.25 * t[3]) < 1:
            L[t[0]] &= ~t[1]
    th = cv2.distanceTransform(L.astype(np.uint8), cv2.DIST_L2, 5)
    n, l3, st, _ = cc(L.astype(np.uint8), connectivity=8)
    pk = np.zeros(n)
    np.maximum.at(pk, l3[L], th[L])
    big_ = [i for i in range(1, n) if st[i, 3] >= 0.6 * med]
    if len(big_) >= 4:
        pen = float(np.median(pk[big_]))
        for i in range(1, n):
            if pk[i] > 1.75 * pen and pk[i] > 5 and pk[i] > 0.19 * st[i, 3]:
                L[l3 == i] = False                                # black ground caught between the white edges of the letters
                ed = ed & ~(l3 == i)
        C = [t for t in C if float(mean_(ed[t[0]][t[1]])) > 0.5]
    if int(sum_(L)) < 120:
        return "no English"
    op = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0  # noqa: E731
    big = np.zeros(S, bool)                                       # black grounds and masses - not thick or joined letters with their white edge
    for i in range(1, ne):
        X, Y, ww, hh, a = (int(v) for v in s2[i])
        if a > 400:
            q = (slice(max(0, Y - 6), Y + hh + 6), slice(max(0, X - 6), X + ww + 6))
            m = l2[q] == i
            if float(mean_(e[q][ring(m)] > 200)) < 0.6:
                big[q] |= m
    solid = near_(cv2.morphologyEx(big.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0, 5) | near_(max3(c) < 60, 60) & (cv2.blur(e, (41, 41)) < 90)

    def white(z, low, sz, only=False):
        """Those pieces of it that have white all round, as letters have."""
        n, lb, st, _ = cc(z.astype(np.uint8), connectivity=8)
        o = np.zeros(S, bool)
        for i in range(1, n):
            X, Y, ww, hh, a = (int(v) for v in st[i])
            if a >= sz * med * med:
                q = (slice(max(0, Y - 6), Y + hh + 6), slice(max(0, X - 6), X + ww + 6))
                m = lb[q] == i
                if alike(m, dk[q] & ~J[q]):
                    continue
                if only or (big[q] & near_(m, 1.5)).any():                # it hangs on a black ground: a letter only when it has the height and the pen of one
                    t = float(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5).max())
                    if not (0.65 * med <= hh <= 1.4 * med and 0.2 * med < ww <= (5 if only else 1.6) * med and 0.55 * pen < t < 1.5 * pen and float(mean_(e[q][ring(m)] > 200)) > (0.62 if only else 0.8)):
                        continue
                if float(mean_(e[q][m])) < 60 and float(mean_(e[q][ring(m)] > 200)) > low:  # (letters are black, clouds are not)
                    o[q] |= m
        return o

    pale = near_(mn > 215, 5)
    z = op(dk & bz & ~J & ~near_(ed & ~L, 4.5)) & pale            # strokes that hang together with the drawing
    x0, y0, x1, y1 = B[k_]
    if any(t[0] == "bubble" and t[1] >= 0.5 and max(0, min(x1, t[2] + t[4]) - max(x0, t[2])) * max(0, min(y1, t[3] + t[5]) - max(y0, t[3])) > 0.6 * (x1 - x0) * (y1 - y0) for t in hits):
        z[...] = False                                            # (in a bubble that would be its outline)
    J |= near_(z, 2) & dk & ~near_(ed & ~L, 3)
    z = dk & bz & ~J & ~near_(cv2.morphologyEx(dk.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0, 3)
    n, l3, st, _ = cc(z.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        X, Y, ww, hh, a = (int(v) for v in st[i])
        if a >= 60 and max(ww, hh) < 120:
            q = (slice(max(0, Y - 7), Y + hh + 7), slice(max(0, X - 7), X + ww + 7))
            m = l3[q] == i
            f = float(mean_(mn[q][near_(m, 4.5) & ~near_(m, 2)] > 205))
            if f > 0.45 and not alike(m, ed[q]):
                J[q] |= m
    pen = float(np.median(pk[big_])) if big_ else 0
    z = op(ed & ~near_(cv2.morphologyEx(ed.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0, 3) & near_(L, 0.8 * med) & ~near_(L, 1.5))
    n, l3, st, _ = cc(z.astype(np.uint8), connectivity=8)
    for i in range(1, n):                                         # whole letters that lie over lines of the drawing
        X, Y, ww, hh, a = (int(v) for v in st[i])
        if 0.7 * med <= hh <= 1.35 * med and 0.25 * med < ww <= 1.6 * med:
            q = (slice(max(0, Y - 6), Y + hh + 6), slice(max(0, X - 6), X + ww + 6))
            m = l3[q] == i
            t = float(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5).max())
            if 0.55 * pen < t < 1.6 * pen and float(mean_(e[q][ring(m)] > 200)) > 0.75 and not alike(m, dk[q] & ~J[q]):
                L[q] |= near_(m, 2) & ed[q]
    z = white(op(ed & ~solid & near_(L, 0.6 * med) & ~near_(L, 1.5) & ~near_(dk & ~J, 4)), 0.62, 0.02)
    L |= near_(z, 2) & ed & ~near_(dk & ~J, 2.5)
    oth = np.zeros(S, bool)                                       # what belongs to other texts
    for t in hits:
        x, y, w, h = (int(v) for v in t[2:6])
        q = (slice(max(0, y - Y0), max(0, y + h - Y0)), slice(max(0, x - X0), max(0, x + w - X0)))
        if oth[q].size and float(mean_(bz[q])) < 0.5:
            oth[q] = True
    oth &= ~bz
    n, l3, st, _ = cc((dk & ~J & ~oth).astype(np.uint8), connectivity=8)
    for _ in range(4):                                            # its characters outside the finder's box
        z, k = near_(J, 0.45 * med + 6), 0
        for i in range(1, n):
            X, Y, ww, hh, a = (int(v) for v in st[i])
            if a < 12 or max(ww, hh) > 90 or a < 0.12 * ww * hh or not z[Y:Y + hh, X:X + ww].any():
                continue
            q = (slice(max(0, Y - 7), Y + hh + 7), slice(max(0, X - 7), X + ww + 7))
            m = l3[q] == i
            if (z[q] & m).any() and not (J[q] & m).any() and float(mean_(mn[q][near_(m, 4.5) & ~near_(m, 2)] > 205)) > 0.8 and not alike(m, ed[q]):
                J[q] |= m
                k += 1
        if not k:
            break
    old = dk & ~J & near_(L, 2.5)                                 # Japanese that is not cleaned here lies under the English?
    if old.any():
        n, l3, st, _ = cc((dk & ~J).astype(np.uint8), connectivity=8)
        bad = area = 0
        for i in np.unique(l3[old]):
            X, Y, ww, hh, a = (int(v) for v in st[i])
            if i and a >= 40 and 10 <= max(ww, hh) <= 90:
                q = (slice(max(0, Y - 7), Y + hh + 7), slice(max(0, X - 7), X + ww + 7))
                m = l3[q] == i
                if float(mean_(mn[q][near_(m, 4.5) & ~near_(m, 2)] > 205)) > 0.8 and not alike(m, ed[q]):
                    bad += 1
                    area += a
        if bad >= 2 and area > 0.04 * int(sum_(J)):
            return "other Japanese lies under it"
    n, l3, st, _ = cc(((max3(c).astype(np.int16) - mn > 100) & (mn < 120) & ~near_(J, 3)).astype(np.uint8), connectivity=8)
    z, k = near_(L, 3), 0
    seen_ = near_((txt | sfx)[Y0:Y1, X0:X1] & ~bz0, 6)             # (only where the finder sees another text: branches and hair are coloured too)
    for i in range(1, n):                                         # and coloured letters in their white edge?
        X, Y, ww, hh, a = (int(v) for v in st[i])
        if a >= 40 and 9 <= max(ww, hh) <= 110 and z[Y:Y + hh, X:X + ww].any():
            q = (slice(max(0, Y - 7), Y + hh + 7), slice(max(0, X - 7), X + ww + 7))
            m = l3[q] == i
            if (z[q] & m).any() and float(mean_(seen_[q][m])) > 0.5 and float(mean_(mn[q][near_(m, 5.5) & ~near_(m, 3)] > 205)) > 0.75 and float(mean_(e[q][m & ~near_(L[q], 5)] > 225)) > 0.8:
                k += a
    if x1 - x0 > 3 * (y1 - y0) and int(sum_((max3(c).astype(np.int16) - mn > 100) & (mn < 120) & ~near_(J, 2) & bz0)) > 0.5 * int(sum_(J & bz)):
        return "coloured letters"                                 # a title: only its small black signs are black
    if k > max(150, 0.05 * int(sum_(L))):
        return "coloured letters under it"
    ys, xs = np.nonzero(L)
    if (xs.min() <= 3 and X0 > 0) or (ys.min() <= 3 and Y0 > 0) or (xs.max() >= S[1] - 4 and X1 < W) or (ys.max() >= S[0] - 4 and Y1 < H) or min(xs.min(), ys.min()) <= 1:
        return "the English is cut"
    if int(sum_(J & bz)) < 60:
        return "no black Japanese"
    if med < 17 or med < 21 and b[3] - b[1] < 130 or int(sum_(L)) < 0.25 * int(sum_(J)):
        return "letters missing"
    if float(mean_(mn[near_(J, 3.5) & ~near_(J, 1.5)] > 190)) < 0.45:
        return "coloured letters"
    n, l3, st, _ = cc(((max3(c).astype(np.int16) - mn > 110) & (mn < 90) & near_(bz, 1)).astype(np.uint8), connectivity=8)
    t, eb = 0, cv2.blur(e, (7, 7))
    for i in range(1, n):
        X, Y, ww, hh, a = (int(v) for v in st[i])
        if 40 <= a and max(ww, hh) < 160:
            q = (slice(max(0, Y - 7), Y + hh + 7), slice(max(0, X - 7), X + ww + 7))
            m = l3[q] == i
            t += a * (float(mean_((eb[q][m] > 60) & (eb[q][m] < 235))) < 0.5 and float(mean_(mn[q][near_(m, 5.5) & ~near_(m, 3)] > 205)) > 0.6)
    if t > 0.35 * int(sum_(J)):
        return "coloured letters"
    ys, xs = np.nonzero(bz)
    n, _, st, _ = cc(dk.astype(np.uint8), connectivity=8)
    bub = any(t[0] == "bubble" and t[1] >= 0.15 and max(0, min(x1, t[2] + t[4]) - max(x0, t[2])) * max(0, min(y1, t[3] + t[5]) - max(y0, t[3])) > 0.5 * (x1 - x0) * (y1 - y0) for t in hits)
    if bub and any(v[0] <= xs.min() + 12 and v[1] <= ys.min() + 12 and v[0] + v[2] >= xs.max() - 12 and v[1] + v[3] >= ys.max() - 12 and v[2] < np.ptp(xs) + 130 and v[3] < np.ptp(ys) + 160 and v[4] < 0.12 * v[2] * v[3] for v in st[1:]):
        return "a bubble"
    n, _, st, _ = cc(J.astype(np.uint8), connectivity=8)
    if bub and any(v[2] > 90 and v[3] > 90 and v[4] < 0.12 * v[2] * v[3] for v in st[1:]):
        return "a bubble"
    if float(mean_(near_(J, 20)[bz0])) < 0.45:
        return "coloured letters too"
    if float(np.median(max3(c)[J])) > 75:
        return "coloured letters"
    if int(sum_(J & near_(L, 1))) > 0.75 * int(sum_(J)) and int(sum_(L & near_(J, 1))) > 0.75 * int(sum_(L)):
        return "the same on both pages"
    z = near_(L, 0.7 * med)
    if any(t[2] > 0.75 and t[3] >= 0.72 * med and t[6] >= 0.05 * med * med and t[3] <= 2.4 * med and t[10] < 0.75 and float(mean_(z[t[0]][t[1]])) > 0.9 and float(mean_(L[t[0]][t[1]])) < 0.5 for t in C):
        return "letters missing"
    if white(op(near_(L, 0.6 * med) & ed & ~solid & ~near_(L, 1.5) & ~near_(dk & ~J, 4)), 0.56, 0.05, True).any():
        return "letters missing"
    if int(sum_(op(bz & dk & ~near_(J, 1.5) & ~near_(ed & ~L, 5)) & pale)) > 20 + 0.02 * int(sum_(J)):
        return "some Japanese would stay"
    n, l3, st, _ = cc((dk & bz & ~near_(J, 1.5)).astype(np.uint8), connectivity=8)
    k = 0
    for i in range(1, n):
        X, Y, ww, hh, a = (int(v) for v in st[i])
        if a >= 60 and max(ww, hh) <= 130:
            q = (slice(max(0, Y - 7), Y + hh + 7), slice(max(0, X - 7), X + ww + 7))
            m = l3[q] == i
            if float(mean_(mn[q][near_(m, 4.5) & ~near_(m, 2)] > 205)) > 0.6 and not alike(m, ed[q]):
                k += a
    if k > 0.05 * int(sum_(J)) and k > 150:
        return "some Japanese would stay"
    z = np.zeros(S, np.uint8)                                     # outlined letters: something other than white or black in them
    cv2.drawContours(z, cv2.findContours((J & bz).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1)
    z = (z > 0) & ~near_(J, 1.5)
    if int(sum_(z & (mn < 190))) > 0.5 * int(sum_(J & bz)):
        return "coloured letters"
    z = near_(J, 3)
    if float(mean_(z[near_(L, 1)])) < 0.03 and not (near_(L, 0.5 * med) & z).any():
        return "the English is elsewhere"
    J2 = near_(J, 3)
    white = (mn > 222) & near_(J, 9)
    n, gl, gs, _ = cc(cv2.morphologyEx(J.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))), connectivity=8)
    k = n
    for i in range(1, n):                                         # a whole column hangs together: one character at a time
        X, Y, ww, hh, a = (int(v) for v in gs[i])
        t = int(round(max(ww, hh) / max(1, min(ww, hh), 0.8 * med)))
        if t > 1:
            q = (slice(Y, Y + hh), slice(X, X + ww))
            m = gl[q] == i
            u = (np.arange(hh)[:, None] * t // hh if hh > ww else np.arange(ww)[None] * t // ww) * np.ones(m.shape, int)
            gl[q][m & (u > 0)] = (k + u - 1)[m & (u > 0)]
            k += t - 1
    if k > n:
        n = k
        gs = [(0, 0, 0, 0, 0)] + [(int(t[1].start), int(t[0].start), int(t[1].stop - t[1].start), int(t[0].stop - t[0].start), 1) if t else (0, 0, 0, 0, 0) for t in boxes_(gl, n)]
    _, lb = cv2.distanceTransformWithLabels((gl == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    own = np.zeros(lb.max() + 1, int)
    own[lb[gl > 0]] = gl[gl > 0]
    own = own[lb]
    edge = near_(white, 2.5) | J2                                 # the white edge with its soft rim
    soft, new, cols = cv2.medianBlur(c, 7).astype(np.int16), c.copy(), 0
    for i in range(1, n):
        X, Y, ww, hh, a = (int(v) for v in gs[i])
        q = (slice(max(0, Y - 40), Y + hh + 40), slice(max(0, X - 40), X + ww + 40))
        o_ = own[q] == i
        ho = o_ & J2[q]
        if not gs[i][4] or not ho.any():
            continue
        big = near_(o_ & edge[q], 1.5) & ~near_(J[q] & ~o_, 3) | ho
        rg = near_(big, 9) & ~near_(edge[q], 2)
        if int(sum_(rg)) < 60:
            rg = near_(big, 18) & ~near_(edge[q], 2)
        o = new[q]
        if int(sum_(rg)) >= 60:
            md = np.median(soft[q][rg], axis=0)
            if float(mean_(np.abs(soft[q][rg] - md).max(axis=1) <= 26)) >= 0.92:
                o[big] = md
                cols += 1
                continue
        o[ho | o_ & white[q]] = 255
    r = float(np.clip(0.22 * med, 4, 9))
    a = np.clip(r + 0.5 - cv2.distanceTransform((~L).astype(np.uint8), cv2.DIST_L2, 5), 0, 1)[..., None]
    k = (np.clip((225 - e.astype(np.float32)) / 190, 0, 1) * near_(L, 2.5))[..., None]
    new = np.clip((new * (1 - a) + 255 * a) * (1 - k) + 0.5, 0, 255).astype(np.uint8)
    z, was, hs, k = max3(new) < 150, max3(cv2.absdiff(new, c)) > 40, [], []
    was = near_(was, 3)
    for t in C + D:                                               # whole letters in its lines that did not come along?
        q, m = t[0], t[1]
        if t[6] >= 40 and 14 <= t[3] <= 150 and t[2] > 0.6:
            f = float(mean_(z[q][m]))
            if f > 0.7 and float(mean_(dk[q][m])) < 0.6 and float(mean_(was[q][m])) > 0.3:
                hs.append(t)
            elif f < 0.5:
                k.append(t)
    if hs:
        m_, z = float(np.median([t[3] for t in hs])), np.zeros(S, bool)
        for t in hs:
            z[max(0, t[8] - int(0.1 * m_)):t[8] + t[3] + int(0.1 * m_), max(0, t[7] - int(1.3 * m_)):t[7] + t[9] + int(1.3 * m_)] = True
        k = sum(1 for t in k if 0.65 * m_ <= t[3] <= 1.5 * m_ and t[9] <= 1.7 * m_ and z[int(t[5]), int(t[4])])
        if k > 0.1 * len(hs) or k > 2 and k > 0.05 * len(hs):
            return "letters would be missing"
    out[Y0:Y1, X0:X1] = new
    ys, xs = np.nonzero(L)
    return on, (b[0], b[1], b[2] - b[0], b[3] - b[1], int(xs.min()) + X0, int(ys.min()) + Y0, int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1, None, X0, Y0)


def _one_dark(out, c, e, bz, fr, b, X0, Y0):
    """The same on a dark ground: there the white edges themselves are the lettering's outline, on both pages."""
    S = e.shape
    cc = cv2.connectedComponentsWithStats
    ci = c.astype(np.int16)
    med = np.median(ci[fr], axis=0)
    cl = np.abs(cv2.GaussianBlur(c, (0, 0), 0.8).astype(np.int16) - med).max(axis=2) > 34
    te = float(np.median(e[fr & ~cl])) if (fr & ~cl).any() else 255.0
    if te > 70:
        return "the English ground is not dark"
    el = e > te + 50
    bzz = near_(bz, 6)
    J, L = np.zeros(S, bool), np.zeros(S, bool)
    n, lab, st, _ = cc(cl.astype(np.uint8), connectivity=8)
    eel = near_(el, 3)
    for i in range(1, n):
        X, Y, ww, hh, a = (int(v) for v in st[i])
        q = (slice(Y, Y + hh), slice(X, X + ww))
        m = lab[q] == i
        f = float(mean_(bzz[q][m]))
        if f > 0.85:
            J[q] |= m
        elif f > 0.02:
            return "it hangs together with the drawing"
    if int(sum_(J)) < 150:
        return "no Japanese"
    v = ci[J & ~near_(~J, 2)]  # lettering is black and white; a light of another colour belongs to the drawing
    if len(v) and float(mean_((v.max(axis=1) - v.min(axis=1) > 40) & (np.abs(v - med).max(axis=1) > 40))) > 0.12:
        return "more than one colour"
    rest = near_(cl & ~J, 3)
    n, lab, st, _ = cc(el.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        X, Y, ww, hh, a = (int(v) for v in st[i])
        q = (slice(Y, Y + hh), slice(X, X + ww))
        m = lab[q] == i
        f = float(mean_(rest[q][m]))
        if a < 6 or f > 0.6:
            continue
        if f > 0.02 or min(X, Y) < 2 or X + ww > S[1] - 2 or Y + hh > S[0] - 2:
            if float(mean_(near_(bz, 40)[q][m])) > 0.05:
                return "the English hangs together with the drawing"
            continue
        L[q] |= m
    if int(sum_(L)) < 150:
        return "no English"
    k, g, gs, _ = cc(near_(L, 24).astype(np.uint8), connectivity=8)
    best = None
    for i in range(1, k):
        z = L & (g == i)
        ys, xs = np.nonzero(z)
        if len(ys) < 150:
            continue
        x, y = b[0] - X0, b[1] - Y0
        d = max(0, int(xs.min()) - (x + b[2] - b[0]), x - int(xs.max())) + max(0, int(ys.min()) - (y + b[3] - b[1]), y - int(ys.max()))
        if best is None or (d, -len(ys)) < best[:2]:
            best = (d, -len(ys), i)
    if best is None or best[0] > 50:
        return "no English near"
    L &= g == best[2]
    if int(sum_(L & near_(J, 3))) > 0.85 * int(sum_(L)) and int(sum_(J & near_(L, 3))) > 0.85 * int(sum_(J)):
        return "the same on both pages"
    body = cv2.morphologyEx(L.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)) > 0
    if not 0.12 < float(mean_(e[body] < 110)) < 0.7 and float(np.median(e[L])) < 200:
        return "no English"
    wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    if cv2.morphologyEx((L & (e > 120)).astype(np.uint8), cv2.MORPH_OPEN, wide).any() or cv2.morphologyEx((cv2.GaussianBlur(e, (0, 0), 3) > 120).astype(np.uint8) & body.astype(np.uint8), cv2.MORPH_OPEN, np.ones((41, 41), np.uint8)).any() and cv2.morphologyEx(((cv2.GaussianBlur(e, (0, 0), 3) > 200) & body).astype(np.uint8), cv2.MORPH_OPEN, wide).any():
        return "a light patch in the drawing"
    hole = near_(cv2.morphologyEx(J.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)) > 0, 4)
    for z in (hole, body):
        rg = near_(z, 14) & ~near_(z, 3) & ~hole
        if int(sum_(rg)) < 150 or float(mean_(np.abs(cv2.medianBlur(c, 5).astype(np.int16) - med).max(axis=2)[rg] <= 20)) < 0.97:
            return "more than one colour"
    if float(mean_((e > te + 50)[hole & ~near_(body, 8)])) > 0.02:
        return "something is drawn under it"
    new = c.astype(np.float32)
    new[hole] = med
    a = (near_(L, 1.5) | body).astype(np.float32)[..., None]
    v = np.repeat(e.astype(np.float32)[..., None], 3, axis=2)
    v = np.maximum(v, 0)
    rim = (near_(L, 2.5) & ~(cv2.erode(body.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))[..., None]
    w = np.clip((v - te) / max(1.0, 255 - te), 0, 1)
    v = np.where(rim, med * (1 - w) + 255 * w, v)  # the rim runs out into the colour of the page
    new = new * (1 - a) + v * a
    out[Y0:Y0 + S[0], X0:X0 + S[1]] = np.clip(new + 0.5, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(L)
    return (b[0], b[1], b[2] - b[0], b[3] - b[1], int(xs.min()) + X0, int(ys.min()) + Y0, int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1, None, X0, Y0)


_EDGES: dict = {}  # the white edges of the page in hand


def white_edges(out: np.ndarray, C_in: np.ndarray, ge: np.ndarray, sure=()) -> int:
    """Dark letters that the program put on a coloured ground get a white edge; on white (a white box, a white bubble) they need none."""
    H, W = out.shape[:2]
    g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    ink = (max3(out) < 125).astype(np.uint8)
    own = np.zeros((H, W), bool)
    for d in sure:
        z = d[8]
        if z is None:
            continue  # (these came with their white edge)
        own[d[10]:d[10] + z.shape[0], d[9]:d[9] + z.shape[1]] |= z
    was = max3(C_in) < 125
    both = cv2.connectedComponentsWithStats((own | (ink > 0) & ~near_(own, 2.5)).astype(np.uint8), connectivity=8)
    n, lab, st, _ = both
    cand = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 7 or h > 90 or w > 120:
            continue
        q = (slice(max(0, y - 12), y + h + 12), slice(max(0, x - 12), x + w + 12))
        m = lab[q] == i
        s = float(mean_(own[q][m])) > 0.5
        if not s and float(mean_(was[q][m])) > 0.45:
            continue  # it was there before: the drawing, or Japanese
        m = cv2.drawContours(np.zeros(m.shape, np.uint8), cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1) > 0  # (seen from outside)
        ds = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        r1 = (ds > 2) & (ds <= 4) & (ink[q] == 0)
        if not r1.any():
            continue
        px = out[q][r1]
        med = np.median(px, axis=0)
        cand.append((q, m, h, s, med, float(mean_(np.abs(px.astype(np.int16) - med).max(axis=1) <= 30)), x + w / 2, y + h / 2))
    if not cand:
        return 0
    big = [c for c in cand if c[2] >= 14]
    lab = both = was = g = None
    alpha = np.zeros((H, W), np.float32)
    k = 0
    for c in cand:
        q, m, h, s, med, f, cx, cy = c
        if not s:
            mates = sum(1 for d in big if d is not c and abs(d[6] - cx) < 90 and abs(d[7] - cy) < 60 and 0.6 < d[2] / max(1, max(h, 14)) < 1.7)
            if mates < 2 or f < 0.7:
                continue
        if med.min() >= 232 and (f > 0.8 or not s):
            continue  # on white already
        if not s and (med.min() < 110 or med.min() >= 226):
            continue  # (the hole in a coloured letter; next to white)
        near = [d[2] for d in big if abs(d[6] - cx) < 120 and abs(d[7] - cy) < 90] or [h]
        r = float(np.clip(0.22 * np.median(near), 4, 9))
        ds = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        alpha[q] = np.maximum(alpha[q], np.clip(r + 0.5 - ds, 0, 1))
        k += 1
    if not k:
        return 0
    line = near_((max3(C_in) < 110) & (ge < 130) & (ink > 0) & ~near_(own, 3), 1.5)
    x, y, w, h = rect_((alpha > 0).astype(np.uint8))
    src = out[y:y + h, x:x + w].copy()
    for a0 in range(0, h, 256):
        b0, b1 = max(0, a0 - 24), min(h, a0 + 280)
        q, r = (slice(y + b0, y + b1), slice(x, x + w)), slice(a0 - b0, min(a0 + 256, h) - b0)
        al = (alpha[q] * ~line[q])[r][..., None]
        if not al.any():
            continue
        o = src[b0:b1]
        top = cv2.morphologyEx(o, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))[r].astype(np.float32)
        o, core, on = o[r].astype(np.float32), near_(ink[q] > 0, 2.0)[r][..., None], ink[q][r][..., None] > 0
        white = np.where(core, 255 * np.clip((np.clip(o / np.maximum(top, 1), 0, 1) - 0.05) / 0.85, 0, 1), 255.0)
        white = np.where(on, o, white)  # the letters keep their own colour
        out[y + a0:min(y + a0 + 256, y + h), x:x + w] = np.clip(o * (1 - al) + white * al + 0.5, 0, 255).astype(np.uint8)
    _EDGES["m"] = alpha > 0
    return k


def whole_bubbles(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray, taken=None) -> list:
    """A closed white bubble or box is finished as a whole or not at all: when Japanese is still standing in it, or English letters are missing from it, it is emptied and the
    whole of its English lettering is laid down again. Colour does not matter: a coloured sound effect inside a bubble is lettered like any other word. Strokes that stand in
    the same place on the English page are drawing (or punctuation both have) and stay. Returns the boxes that were done."""
    H, W = out.shape[:2]
    lo = min3(C_in)
    ng, lg, sg, _ = components_((ge >= 225).astype(np.uint8), connectivity=4)
    n, lab, st, _ = components_((lo >= 236).astype(np.uint8), connectivity=4)
    done = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 1400 or w < 34 or h < 40 or a > 0.06 * H * W or x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        hh = [q for q in hits or [] if q[1] >= 0.3 and max(0, min(x + w, q[2] + q[4]) - max(x, q[2])) * max(0, min(y + h, q[3] + q[5]) - max(y, q[3])) >= 0.6 * q[4] * q[5]]
        if not hh:
            continue
        s = (slice(y, y + h), slice(x, x + w))
        F = np.zeros((h + 2, w + 2), np.uint8)
        cts, _ = cv2.findContours(np.pad((lab[s] == i).astype(np.uint8), 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(F, [max(cts, key=cv2.contourArea)], -1, 1, -1)
        inn = erode_(F, np.ones((7, 7), np.uint8))[1:-1, 1:-1] > 0
        F = F[1:-1, 1:-1] > 0
        area = int(sum_(F))
        bub = any(q[0] == "bubble" and max(0, min(x + w, q[2] + q[4]) - max(x, q[2])) * max(0, min(y + h, q[3] + q[5]) - max(y, q[3])) >= 0.5 * max(w * h, q[4] * q[5]) for q in hits)
        hull = cv2.contourArea(cv2.convexHull(max(cts, key=cv2.contourArea)))
        s2 = (slice(max(0, y - 5), y + h + 5), slice(max(0, x - 5), x + w + 5))
        F2 = np.zeros((s2[0].stop - s2[0].start, s2[1].stop - s2[1].start), np.uint8)
        F2[y - s2[0].start:y - s2[0].start + h, x - s2[1].start:x - s2[1].start + w] = F
        ring = ((dilate_(F2, np.ones((7, 7), np.uint8)) > 0) & (F2 == 0))[:C_in[s2].shape[0], :C_in[s2].shape[1]]
        drawn = float(mean_(lo[s2][ring] < 170))
        near_ = erode_(lo[s2], np.ones((9, 9), np.uint8))
        edge_ = (dilate_(F2, np.ones((3, 3), np.uint8)) > 0) & (F2 == 0)
        lined = float(mean_(near_[edge_[:near_.shape[0], :near_.shape[1]]] < 170))  # how much of the edge has a drawn line; a glow or a shaded wall fades away without one
        if drawn < 0.3 or lined < 0.8 or area < 0.75 * hull and int(sum_((lo[s] < 170) & F)) > 0.35 * area:
            continue  # no outline round it, or no more than the white rim of the letters themselves
        if not bub:
            if not any(q[0] == "text" for q in hh) and not (area >= 0.95 * cv2.contourArea(cv2.convexHull(max(cts, key=cv2.contourArea))) and h < 0.7 * w):
                continue  # a sound effect on a pale background: on the drawing, it stays
            if area < 0.86 * hull or drawn < 0.55:
                continue
        e0, e1, e2, e3 = min(30, y), min(30, H - y - h), min(30, x), min(30, W - x - w)
        F = np.pad(F, ((e0, e1), (e2, e3)))
        inn = np.pad(inn, ((e0, e1), (e2, e3)))
        x, y, w, h = x - e2, y - e0, w + e2 + e3, h + e0 + e1
        s = (slice(y, y + h), slice(x, x + w))
        Fg = dilate_(F.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        said = np.zeros((h, w), bool)
        half = False
        for q in hits:
            a0, a1, b0, b1 = max(0, q[2] - x), min(w, q[2] + q[4] - x), max(0, q[3] - y), min(h, q[3] + q[5] - y)
            if q[1] < 0.3 or a1 <= a0 or b1 <= b0:
                continue
            said[max(0, b0 - 6):b1 + 6, max(0, a0 - 6):a1 + 6] = True
        cw = min(81, 2 * (min(w, h) // 3) + 1)  # the bays of the shape: a letter that touches the outline cuts one into it
        bay = morph_(np.pad(F, cw).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cw, cw)))[cw:-cw, cw:-cw] > 0
        ed0 = (ge[s] < 150).astype(np.uint8)
        n0, l0, s0, _ = components_(ed0, connectivity=8)
        big0 = np.zeros(n0, bool)  # the outline as the English page draws it: long strokes, or strokes that leave the window
        for v in range(1, n0):
            big0[v] = s0[v][0] <= 1 or s0[v][1] <= 1 or s0[v][0] + s0[v][2] >= w - 1 or s0[v][1] + s0[v][3] >= h - 1 or s0[v][2] > 0.6 * w or s0[v][3] > 0.6 * h
        line = dilate_(big0[l0].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        loose = ~F & (lo[s] < 185) & ~line
        nb_, lb_, sb_, _ = components_(loose.astype(np.uint8), connectivity=8)
        inb = np.bincount(lb_[bay & loose], minlength=nb_)
        more = np.zeros((h, w), np.uint8)
        for v in range(1, nb_):
            bx, by, bw_, bh_, ba = (int(t) for t in sb_[v])
            if inb[v] < 25 or min(bw_, bh_) < 4:
                continue
            m = lb_[by:by + bh_, bx:bx + bw_] == v
            g4 = (slice(max(0, by - 5), by + bh_ + 5), slice(max(0, bx - 5), bx + bw_ + 5))
            rim4 = (dilate_((lb_[g4] == v).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (dilate_((lb_[g4] == v).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0) & ~line[g4]
            wh4 = float(mean_(lo[s][g4][rim4] >= 225)) if rim4.any() else 0.0
            sd4 = float(mean_(said[by:by + bh_, bx:bx + bw_][m]))
            if tracing():
                say("HANGS", (x, y, w, h), (bx, by, bw_, bh_, ba), int(inb[v]), round(wh4, 2), round(sd4, 2))
            if wh4 >= 0.5 and sd4 >= 0.6 and max(bw_ / w, bh_ / h) < 0.7 and bx > 0 and by > 0 and bx + bw_ < w and by + bh_ < h:
                more[by:by + bh_, bx:bx + bw_] |= m.astype(np.uint8)  # a letter that hangs on the outline
            elif inb[v] >= 60 and wh4 >= 0.35 and sd4 >= 0.4:
                half = True
        if more.any() and not half:
            F = F | ((dilate_(more, np.ones((5, 5), np.uint8)) > 0) & ~line)
            inn = erode_(np.pad(F, 1).astype(np.uint8), np.ones((7, 7), np.uint8))[1:-1, 1:-1] > 0
            area = int(sum_(F))
        if half:
            if tracing():
                say("WHOLE", (x, y, w, h), "the Japanese sticks out of it")
            continue
        ci, oi, gi = C_in[s], out[s], ge[s]
        cl, ol = lo[s], min3(oi)
        same = max3(cv2.absdiff(oi, ci)) <= 24
        eb = gi < 120
        ne, le, se, _ = components_((eb & F).astype(np.uint8), connectivity=8)
        jb = (cl < 170) & F
        nj, lj, sj, _ = components_(jb.astype(np.uint8), connectivity=8)
        ed = dilate_(eb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        jd = dilate_((cl < 150).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        jr, jap, art = [], 0, np.zeros((h, w), bool)
        for v in range(1, nj):
            vx, vy, vw, vh, va = (int(t) for t in sj[v])
            q = (slice(vy, vy + vh), slice(vx, vx + vw))
            m = lj[q] == v
            if va < 8:
                continue
            fit = float(mean_(ed[q][m]))
            rim = float(mean_(inn[q][m]))
            grow = (slice(max(0, vy - 3), vy + vh + 3), slice(max(0, vx - 3), vx + vw + 3))
            tt = np.unique(le[grow][dilate_((lj[grow] == v).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0])
            twin = sum(int(se[t][4]) for t in tt if t)
            back = 0.0
            if fit >= 0.72 and 0.5 * va <= twin <= 1.7 * va + 12:  # and the other way round: the English stroke has to lie on this one, all of it
                near = dilate_(np.pad((lj[max(0, vy - 8):vy + vh + 8, max(0, vx - 8):vx + vw + 8] == v), 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                tw = np.isin(le[max(0, vy - 8):vy + vh + 8, max(0, vx - 8):vx + vw + 8], tt[tt > 0])
                back = float(sum_((tw & near))) / max(1, twin)
            hue = float(np.median((max3(ci[q]).astype(np.int16) - cl[q])[m]))
            if back >= 0.85 and tt.size:  # lying on each other by chance is not the same stroke: the ends have to agree as well
                bx = np.array([se[t][:4] for t in tt if t])
                e4 = (bx[:, 0].min(), bx[:, 1].min(), (bx[:, 0] + bx[:, 2]).max(), (bx[:, 1] + bx[:, 3]).max())
                if max(abs(e4[0] - vx), abs(e4[1] - vy), abs(e4[2] - vx - vw), abs(e4[3] - vy - vh)) > 5 or hue > 60 or float(mean_(said[q][m])) >= 0.5:
                    back = 0.0
            blk = m & (max3(ci[q]) < 90)
            nblk = int(sum_(blk))
            if nblk >= 40 and float(mean_(ed[q][blk])) >= 0.6 and twin >= 0.5 * nblk and va > 1.6 * nblk:
                back = 1.0  # a coloured thing with the black outline the English page has too: a drawing
            if back >= 0.85 and va >= 60 or float(mean_(said[q][m])) < 0.5 and va >= 90:  # the same stroke, or no lettering at all (a leaf, a drop)
                art[q] |= m
                continue
            jr.append((q, m, va, rim, float(mean_(same[q][m]))))
        gv = lg[s][F & (lg[s] > 0)]
        if len(gv) < 0.4 * area:
            continue
        gk = int(np.bincount(gv).argmax())
        gx, gy, gw, gh, ga = (int(t) for t in sg[gk])
        G = None
        if gk and gw * gh <= 2.2 * w * h + 4000 and gx > 1 and gy > 1 and gx + gw < W - 1 and gy + gh < H - 1:
            G = np.zeros((gh + 2, gw + 2), np.uint8)
            gct, _ = cv2.findContours(np.pad((lg[gy:gy + gh, gx:gx + gw] == gk).astype(np.uint8), 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(G, [max(gct, key=cv2.contourArea)], -1, 1, -1)
            G = G[1:-1, 1:-1] > 0
            if int(sum_((G[max(0, y - gy):max(0, y + h - gy), max(0, x - gx):max(0, x + w - gx)]))) < 0.75 * int(sum_(G)):
                G = None
        if G is None:  # its bubble is open there, or runs into another: the place of ours is looked at
            G, gx, gy, gw, gh = F, x, y, w, h
        sgk = (slice(gy, gy + gh), slice(gx, gx + gw))
        artf = np.zeros((H, W), bool) if art.any() else None
        if artf is not None:
            artf[s] = art
        npx = ((ge[sgk] < 120) & G).astype(np.uint8)
        nq, lq, sq, _ = components_(npx, connectivity=8)
        nodg = dilate_((erode_(np.pad(G, 1).astype(np.uint8), np.ones((5, 5), np.uint8))[1:-1, 1:-1] == 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        er = []
        for v in range(1, nq):
            vx, vy, vw, vh, va = (int(t) for t in sq[v])
            q = (slice(vy, vy + vh), slice(vx, vx + vw))
            m = lq[q] == v
            qf = (slice(vy + gy, vy + gy + vh), slice(vx + gx, vx + gx + vw))
            if va < 8 or artf is not None and float(mean_(artf[qf][m])) > 0.3:
                continue
            if float(mean_(nodg[q][m])) > 0.05:
                body = float(cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 3).max())
                if va < 60 or body < 4.0 and max(vw, vh) > 50:
                    continue
                er = None  # a letter runs into the outline there
                break
            er.append((q, m, va, 1.0, max(vw, vh)))
        if er is None:
            if tracing():
                say("WHOLE", (x, y, w, h), "an English letter runs into the outline")
            continue
        big = [q for q in er if q[2] >= 40 and q[4] >= 11]
        if len(big) < 2 or not jr:
            continue
        japan = sum(q[2] for q in jr)
        stay = sum(q[2] for q in jr if q[4] >= 0.6)
        eng = sum(q[2] for q in er)
        new = int(sum_(((ol < 120) & ~same & F)))
        ok, why = eng >= 150 and japan >= 150, "little"
        nl = 0
        if new:
            nn, _, sn, _ = components_(((ol < 120) & ~same & F).astype(np.uint8), connectivity=8)
            nl = int(sum_((sn[1:, 4] >= 40) & (np.maximum(sn[1:, 2], sn[1:, 3]) >= 11)))
        stuck = stay >= max(90, 0.12 * japan) and not (new >= 0.5 * eng and stay < 0.5 * japan)  # all its words are in: what is left is a sound effect beside it
        short = nl > 0 and (nl <= 0.65 * len(big) and eng > 1.42 * new)
        if tracing() and (stuck or short):
            say("WHOLE", (x, y, w, h), "japanese", japan, "still", stay, "english", eng, "laid", new, "letters", len(big), nl, "ok", ok, why, "rim", [round(q[3], 1) for q in jr if q[3] < 0.95][:4])
        there = np.concatenate([min3(out[gy + q[0][0].start:gy + q[0][0].stop, gx + q[0][1].start:gx + q[0][1].stop])[q[1]] for q in er])
        if float(mean_(there < 150)) > 0.85 and stay < 1.3 * eng:
            continue  # both pages have the very same mark there ("!", "...")
        if not ok or not stuck:
            continue
        rest = F & ~art
        for q, m, *_ in jr:
            rest[q] &= ~m
        if float(mean_(cl[rest] >= 200)) < 0.93:
            continue
        pap = cl[(erode_(np.pad(rest, 1).astype(np.uint8), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0) & said]
        if len(pap) < 100 or float(np.percentile(pap, 15)) < 247:
            if tracing():
                say("WHOLE", (x, y, w, h), "the paper is tinted")
            continue
        if float(mean_((ge[s] >= 225)[F & ~(dilate_(eb.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)])) < 0.88:
            continue  # the English page has no white paper there
        soft = int(sum_(((ge[sgk] < 175) & G)))
        if soft > 2.4 * max(1, int(sum_(npx))):
            continue  # thin or faint writing on the English page: it would come out in pieces
        if any(q[3] < 0.35 and q[2] > 200 and q[4] >= 0.6 for q in jr):
            continue  # a stroke that runs into the outline: part of the drawing
        ink = np.zeros((gh, gw), np.uint8)
        for q, m, *_ in er:
            ink[q] |= m.astype(np.uint8)
        iy, ix = nonzero_(ink)
        ix0, ix1, iy0, iy1 = max(0, int(ix.min()) - 3), min(gw, int(ix.max()) + 4), max(0, int(iy.min()) - 3), min(gh, int(iy.max()) + 4)
        ink = dilate_(ink, np.ones((5, 5), np.uint8))[iy0:iy1, ix0:ix1]
        pic = np.where((ink > 0) & (G[iy0:iy1, ix0:ix1]), np.clip((ge[sgk][iy0:iy1, ix0:ix1].astype(np.float32) - 20) * 255.0 / 205.0, 0, 255), 255).astype(np.uint8)
        room = F & ~(dilate_(art.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        dt = cv2.distanceTransform(np.pad(room, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
        put = None
        for sc in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
            p = pic if sc == 1.0 else cv2.resize(pic, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            ph, pw = p.shape
            if ph >= h or pw >= w:
                continue
            py, px = nonzero_(p < 130)
            if len(py) < 30:
                break
            k = np.linspace(0, len(py) - 1, min(700, len(py))).astype(int)
            k = np.unique(np.concatenate([k, [int(np.argmin(px)), int(np.argmax(px)), int(np.argmin(py)), int(np.argmax(py))]]))
            py, px = py[k], px[k]
            ox, oy = gx + ix0 - x + (pic.shape[1] - pw) // 2, gy + iy0 - y + (pic.shape[0] - ph) // 2
            fine = 6.0 if sc > 0.8 else 4.0
            if 0 <= ox <= w - pw and 0 <= oy <= h - ph and float(dt[py + oy, px + ox].min()) >= fine:
                put = (p, ox, oy, sc)
                break
            best = (fine - 0.01, None)
            for ty in range(0, h - ph + 1, 3):
                for tx in range(0, w - pw + 1, 3):
                    c = float(dt[py[::3] + ty, px[::3] + tx].min())
                    if c > best[0]:
                        c = float(dt[py + ty, px + tx].min())
                        if c > best[0]:
                            best = (c, (tx, ty))
            if best[1] is not None:
                put = (p, best[1][0], best[1][1], sc)
                break
        if tracing():
            say("WHOLE", (x, y, w, h), "put", None if put is None else put[1:])
        if put is None:
            continue
        wipe = np.zeros((h, w), np.uint8)
        for q, m, *_ in jr:
            wipe[q] |= m.astype(np.uint8)
        wipe |= ((ol < 235) & ~same & F).astype(np.uint8)
        wipe = (dilate_(wipe, np.ones((9, 9), np.uint8)) > 0) & F & ~(dilate_(art.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        wipe &= ~((erode_(np.pad(F, 1).astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1] == 0) & (cl < 236))
        keep_ = oi.copy()
        oi[wipe] = 255
        if more.any():  # colour of the letter that lay on the outline itself: the line is black there, as the English page has it
            tip = (dilate_(more, np.ones((41, 41), np.uint8)) > 0) & line & (max3(ci).astype(np.int16) - cl > 60) & said
            oi[tip] = gi[tip][:, None]
        p, ox, oy, _ = put
        t = oi[oy:oy + p.shape[0], ox:ox + p.shape[1]]
        np.minimum(t, p[..., None], out=t)
        mine_ = np.zeros((h, w), np.uint8)
        mine_[oy:oy + p.shape[0], ox:ox + p.shape[1]] = p < 235
        left_ = (min3(oi) < 165) & (erode_(np.pad(F, 1).astype(np.uint8), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0) & ~(dilate_(mine_, np.ones((3, 3), np.uint8)) > 0) & ~line & (said | ~art)
        nl_, _, sl_, _ = components_(left_.astype(np.uint8), connectivity=8)
        if any(int(t[4]) >= 18 for t in sl_[1:]):
            oi[...] = keep_  # something of the old lettering would be left standing beside the new: then rather nothing
            if tracing():
                say("WHOLE", (x, y, w, h), "taken back: scraps")
            continue
        if taken is not None:
            taken[s] |= F
        done.append((x, y, w, h))
    return done


def settle_words(out: np.ndarray, C_in: np.ndarray, keep=(), fresh=(), hits=None) -> int:
    """The very last look at where the lettering stands: every block of new lettering on white paper is measured again on the finished page, whichever step put it
    there, and moved until the gaps to the bubble's walls are even: left and right along its own lines, above and below along its own columns. Every tried place is
    measured afresh (a bubble leans and its spikes reach in at other heights). A place that brings the lettering close to the outline costs more than one that is a little
    off the middle. `keep`: places (x, y) of lettering moved by hand, which stays where it is. Changes `out`; returns how many blocks were moved."""
    H, W = out.shape[:2]
    g = max3(out)
    lo = min3(out)
    ink = (lo < 200).astype(np.uint8)
    n, lab, st, _ = components_(ink, connectivity=8)
    if n < 2:
        return 0
    dif = max3(cv2.absdiff(out, C_in)) > 40
    cnt = np.bincount(lab.ravel(), minlength=n).astype(np.float32)
    chg = np.bincount(lab.ravel(), weights=dif.ravel().astype(np.float32), minlength=n) / np.maximum(cnt, 1)
    col = np.bincount(lab.ravel(), weights=((g.astype(np.int16) - lo) > 40).ravel().astype(np.float32), minlength=n) / np.maximum(cnt, 1)
    let = (chg >= 0.3) & (col < 0.15) & (st[:, 2] < 260) & (st[:, 3] < 200) & (st[:, 4] >= 8)
    let[0] = False
    L = let[lab]
    if not L.any():
        return 0
    nb, lb, sb, _ = components_(dilate_(L.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))), connectivity=8)
    soft = dilate_(L.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    white = (lo >= 240) | soft
    nr, lr, sr, _ = components_(white.astype(np.uint8), connectivity=4)
    owner: dict = {}
    blocks = []
    for i in range(1, nb):
        x, y, w, h = (int(v) for v in sb[i][:4])
        m = (lb[y:y + h, x:x + w] == i) & L[y:y + h, x:x + w]
        ys, xs = nonzero_(m)
        if len(ys) < 60:
            continue
        ys, xs = ys + y, xs + x
        r = int(np.bincount(lr[ys, xs]).argmax())
        q = lr[ys, xs] == r
        if r == 0 or mean_(q) < 0.97:
            continue
        ys, xs = ys[q], xs[q]
        blocks.append([ys, xs, r])
        owner.setdefault(r, []).append(len(blocks) - 1)
    for r, ids in owner.items():
        if r == 0:
            continue
        if len(ids) < 2 or len(ids) > 12:
            continue
        rx, ry, rw, rh = (int(v) for v in sr[r][:4])
        reg = lr[ry:ry + rh, rx:rx + rw] == r
        again = True
        while again:
            again = False
            for a in list(ids):
                for b in list(ids):
                    if a >= b or a not in ids or b not in ids:
                        continue
                    ya, xa, yb, xb = blocks[a][0] - ry, blocks[a][1] - rx, blocks[b][0] - ry, blocks[b][1] - rx
                    pa, pb = (int(ya.min() + ya.max()) // 2, int(xa.min() + xa.max()) // 2), (int(yb.min() + yb.max()) // 2, int(xb.min() + xb.max()) // 2)
                    if abs(pa[0] - pb[0]) >= abs(pa[1] - pb[1]):  # one above the other
                        lo_, hi_ = (a, b) if pa[0] < pb[0] else (b, a)
                        c0, c1 = int((blocks[lo_][0] - ry).max()), int((blocks[hi_][0] - ry).min())
                        run = reg
                        at = (pa[1] + pb[1]) // 2
                    else:
                        lo_, hi_ = (a, b) if pa[1] < pb[1] else (b, a)
                        c0, c1 = int((blocks[lo_][1] - rx).max()), int((blocks[hi_][1] - rx).min())
                        run = reg.T
                        at = (pa[0] + pb[0]) // 2

                    def wide(j):
                        if not 0 <= j < run.shape[0] or not 0 <= at < run.shape[1] or not run[j, at]:
                            return 0
                        z = nonzero_(~run[j])[0]
                        k = int(np.searchsorted(z, at))
                        return (int(z[k]) if k < len(z) else run.shape[1]) - (int(z[k - 1]) if k > 0 else -1)
                    inside = any(q[0].min() >= p_[0].min() - 6 and q[0].max() <= p_[0].max() + 6 and q[1].min() >= p_[1].min() - 6 and q[1].max() <= p_[1].max() + 6 for q, p_ in (((ya, xa), (yb, xb)), ((yb, xb), (ya, xa))))
                    if c1 - c0 > 90 and not inside:
                        continue
                    neck = min([wide(j) for j in range(min(c0, c1), max(c0, c1) + 1, 2)] or [0])
                    p0, p1 = (pa[0], pb[0]) if run is reg else (pa[1], pb[1])
                    ov = min(ya.max(), yb.max()) - max(ya.min(), yb.min())
                    tiny = min((int(np.ptp(q[0])), int(np.ptp(q[1]))) for q in ((ya, xa), (yb, xb)))
                    tail = run is not reg and c1 - c0 <= 45 and ov > 0.6 * tiny[0] and tiny[0] < 70 and tiny[1] < 90 and neck > 0  # a "!!" that stands a little apart from its line
                    if inside or tail or neck >= 0.88 * min(wide(p0), wide(p1)) and neck > 0:
                        blocks[a][0] = np.concatenate([blocks[a][0], blocks[b][0]])
                        blocks[a][1] = np.concatenate([blocks[a][1], blocks[b][1]])
                        ids.remove(b)
                        blocks[b][2] = 0
                        again = True
    moved = 0
    for k, (ys, xs, r) in enumerate(blocks):
        if r == 0:
            continue
        rx, ry, rw, rh, ra = (int(v) for v in sr[r])
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        if hits and not any(q[1] >= 0.3 and rx - 10 <= q[2] + q[4] / 2 <= rx + rw + 10 and ry - 10 <= q[3] + q[5] / 2 <= ry + rh + 10 for q in hits):
            continue  # the text finder sees no lettering here on the Japanese page: an eye, a mark of the drawing
        if r == 0 or rx <= 1 or ry <= 1 or rx + rw >= W - 1 or ry + rh >= H - 1 or ra > 0.10 * H * W or ra > 14.0 * bw * bh + 6000:
            continue  # not a closed bubble or box
        q0 = (slice(max(0, y0 - 26), y1 + 26), slice(max(0, x0 - 26), x1 + 26))
        mine = np.zeros((q0[0].stop - q0[0].start, q0[1].stop - q0[1].start), np.uint8)
        mine = mine[:out[q0].shape[0], :out[q0].shape[1]]
        mine[ys - q0[0].start, xs - q0[1].start] = 1
        near = [int(v) for v in np.unique(lab[q0]) if v and not let[v]]
        bad = False
        for v in near:
            vx, vy, vw, vh, va = (int(t) for t in st[v])
            if va >= 6 and vx >= x0 - 14 and vx + vw <= x1 + 14 and vy >= y0 - 14 and vy + vh <= y1 + 14 and vw < 90 and vh < 90 and col[v] < 0.15 and lr[vy + vh // 2, vx + vw // 2] in (0, r):
                qy, qx = nonzero_(lab[vy:vy + vh, vx:vx + vw] == v)
                if min(lo[qy + vy, qx + vx]) < 110:
                    ys, xs = np.concatenate([ys, qy + vy]), np.concatenate([xs, qx + vx])
                    mine[qy + vy - q0[0].start, qx + vx - q0[1].start] = 1
        left = (lo[q0] < 120) & (min3(C_in[q0]) > 190) & (dilate_(mine, np.ones((5, 5), np.uint8)) == 0) & ~L[q0]
        nl, _, sl, _ = components_(left.astype(np.uint8), connectivity=8)
        if any(int(t[4]) >= 25 and min(int(t[2]), int(t[3])) >= 4 for t in sl[1:]):
            if tracing():
                say("SETTLE-", "", x0, y0, bw, bh, "a letter would stay behind")
            continue
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        if x0 < rx or y0 < ry or x1 > rx + rw or y1 > ry + rh:
            continue
        if any(x0 - 40 <= q[0] <= x1 + 40 and y0 - 40 <= q[1] <= y1 + 40 for q in keep or ()):
            continue
        reg = lr[ry:ry + rh, rx:rx + rw] == r
        if int(sum_((reg & (min3(C_in[ry:ry + rh, rx:rx + rw]) < 120) & (lo[ry:ry + rh, rx:rx + rw] > 200)))) + int(sum_((L[ry:ry + rh, rx:rx + rw] & reg & (min3(C_in[ry:ry + rh, rx:rx + rw]) < 120)))) < 60:
            continue  # no Japanese was taken out here: a stroke of the drawing, not lettering
        many = len(owner[r]) > 1
        cts, _ = cv2.findContours(reg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cc = max(cts, key=cv2.contourArea)
        plain = cv2.contourArea(cc) >= 0.93 * max(1.0, cv2.contourArea(cv2.convexHull(cc)))  # a box or an oval; anything else may be a panel with a figure in it
        if many:  # other lettering on the same white shape is a wall
            for o in owner[r]:
                if o != k:
                    oy, ox = blocks[o][:2]
                    px = 0                                        # beside it: most of the room between the two stays (it is where their bubbles meet)
                    if min(oy.max(), y1) - max(oy.min(), y0) > 0:
                        px = max(0, int(min(60, 0.7 * max(ox.min() - x1, x0 - ox.max()))))
                    reg[oy.min() - ry:oy.max() + 1 - ry, max(0, ox.min() - rx - px):ox.max() + 1 - rx + px] = False
        X0, X1, Y0, Y1 = x0 - rx, x1 - rx, y0 - ry, y1 - ry
        cx, cy = (X0 + X1) // 2, (Y0 + Y1) // 2
        lft = np.zeros((rh, rw), np.int32); rgt = np.zeros((rh, rw), np.int32)
        gx, gy = np.arange(rw)[None, :], np.arange(rh)[:, None]
        lft = np.maximum.accumulate(np.where(reg, -1, gx), axis=1) + 1
        rgt = np.minimum.accumulate(np.where(reg, rw, gx)[:, ::-1], axis=1)[:, ::-1]
        top = np.maximum.accumulate(np.where(reg, -1, gy), axis=0) + 1
        bot = np.minimum.accumulate(np.where(reg, rh, gy)[::-1], axis=0)[::-1]
        dt = cv2.distanceTransform(np.pad(reg, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
        sel = np.linspace(0, len(ys) - 1, min(4000, len(ys))).astype(int)
        py, px = ys[sel] - ry, xs[sel] - rx
        ex = np.concatenate([[np.argmin(xs), np.argmax(xs), np.argmin(ys), np.argmax(ys)]])  # the outermost points always count
        py, px = np.concatenate([py, ys[ex] - ry]), np.concatenate([px, xs[ex] - rx])

        def gaps(sx, sy):
            a, b = max(0, Y0 + sy), min(rh, Y1 + sy)
            c, d = max(0, X0 + sx), min(rw, X1 + sx)
            mx, my = cx + sx, cy + sy
            if b - a < 4 or d - c < 4 or not (0 <= mx < rw and 0 <= my < rh):
                return None
            rows = reg[a:b, mx]
            cols = reg[my, c:d]
            if sum_(rows) < 4 or sum_(cols) < 4:
                return None
            l, rr = lft[a:b, mx][rows], rgt[a:b, mx][rows]
            t, bb = top[my, c:d][cols], bot[my, c:d][cols]
            ml = 0.5 * float(np.median(l)) + 0.5 * float(np.percentile(l, 90)); mr = 0.5 * float(np.median(rr)) + 0.5 * float(np.percentile(rr, 10))
            mt = 0.5 * float(np.median(t)) + 0.5 * float(np.percentile(t, 90)); mb = 0.5 * float(np.median(bb)) + 0.5 * float(np.percentile(bb, 10))
            return (ml + mr) / 2.0 - (X0 + X1) / 2.0, (mt + mb) / 2.0 - (Y0 + Y1) / 2.0, mr - ml, mb - mt  # the shift that would put it in the middle here, the room

        def cost(sx, sy):
            q = gaps(sx, sy)
            if q is None:
                return 1e9
            Yq, Xq = py + sy, px + sx
            ok = (Yq >= 0) & (Yq < rh) & (Xq >= 0) & (Xq < rw)
            if not ok.all():
                return 1e9
            c = float(np.percentile(dt[Yq, Xq], 0.5))
            if (sx or sy) and c < min(c00 - 0.5, 5.0):
                return 1e9
            return abs(q[0] - sx) + (0.0 if many else 0.9 * abs(q[1] - sy)) + 3.0 * max(0.0, 11.0 - c)

        c00 = float(np.percentile(dt[py, px], 0.5))
        g0 = gaps(0, 0)
        if g0 is None or g0[2] > 3.2 * bw + 80 or g0[3] > 7.0 * bh + 80:
            continue
        new_ = any(q[0] - 10 <= rx + rw / 2 <= q[0] + q[2] + 10 and q[1] - 10 <= ry + rh / 2 <= q[1] + q[3] + 10 for q in fresh)  # laid down a moment ago, never centred yet
        if not plain and not new_ and (abs(g0[1]) > 56 and not many or abs(g0[0]) > 44):
            continue
        base = cost(0, 0)
        best, bs = base, (0, 0)
        ty = 0 if many else int(round(g0[1]))
        lim = 130
        ty = max(-lim, min(lim, ty))
        if abs(g0[1]) > (rh - bh) / 2.0 + 12:
            ty = 0  # further than the bubble has room: the lettering fills two rooms of it, one above the other
        for sy in sorted({0, ty} | {int(round(ty * f / 12.0)) for f in range(0, 15)}):
            if abs(sy) > lim:
                continue
            q = gaps(0, sy)
            if q is None:
                continue
            tx = max(-60, min(60, int(round(q[0]))))
            for sx in sorted({0, tx, tx - 4, tx + 4, tx - 8, tx + 8, tx // 2}):
                c = cost(sx, sy)
                if c < best - 0.01:
                    best, bs = c, (sx, sy)
        if tracing():
            say("SETTLE", (rx, ry, rw, rh), x0, y0, bw, bh, "of", len(owner[r]), "off %.0f %.0f" % (g0[0], g0[1]), "clear %.0f" % c00, "cost %.0f -> %.0f" % (base, best), "move", bs)
        if base - best < 4.0 or max(abs(bs[0]), abs(bs[1])) < 3:
            continue
        zx0, zx1, zy0, zy1 = max(0, x0 - 4), min(W, x1 + 4), max(0, y0 - 4), min(H, y1 + 4)
        mk = np.zeros((zy1 - zy0, zx1 - zx0), np.uint8)
        mk[ys - zy0, xs - zx0] = 1
        mk = (dilate_(mk, np.ones((5, 5), np.uint8)) > 0) & ((lr[zy0:zy1, zx0:zx1] == r) | (mk > 0))
        yy, xx = nonzero_(mk)
        yy, xx = yy + zy0, xx + zx0
        y2, x2 = yy + bs[1], xx + bs[0]
        if not ((y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)).all():
            continue
        vals = out[yy, xx].copy()
        out[yy, xx] = 255
        out[y2, x2] = np.minimum(out[y2, x2], vals)
        moved += 1
    return moved


def undo_partial(out: np.ndarray, C_in: np.ndarray, hits, text_layer: np.ndarray, sure=None, boxes=(), ge=None, made=()) -> list:
    """The old words of a place are mostly still standing, but a part of them was wiped or some English was put among them: that place goes back to how it was. Whole or not at all."""
    H, W = out.shape[:2]
    back = []
    c = C_in.astype(np.int16)
    df = max3(cv2.absdiff(C_in, out))
    gcc = cv2.cvtColor(C_in, cv2.COLOR_BGR2GRAY)
    for X0, Y0, X1, Y1, p_ in _merge_boxes(hits, "text", 0.4):
        X0, Y0, X1, Y1 = max(0, int(X0)), max(0, int(Y0)), min(W, int(X1)), min(H, int(Y1))
        if X1 - X0 < 12 or Y1 - Y0 < 12:
            continue
        b = (slice(Y0, Y1), slice(X0, X1))
        paper = float(np.median(gcc[b]))
        ink = np.abs(gcc[b].astype(np.float32) - paper) > 90
        if sum_(ink) < 150:
            continue
        f = float(mean_((df[b] > 60)[ink]))
        if tracing():
            say('UNDO?', "", (X0, Y0, X1 - X0, Y1 - Y0), round(f, 2), 'paper', paper, 'ink', int(sum_(ink)), 'sure', round(float(mean_(sure[b])), 2) if sure is not None else None)
        whole_ = any(max(0, min(X1, q[0] + q[2]) - max(X0, q[0])) * max(0, min(Y1, q[1] + q[3]) - max(Y0, q[1])) >= 0.7 * (X1 - X0) * (Y1 - Y0) for q in made)  # its words were checked: every letter is there
        if f >= 0.5 and paper > 150 and not whole_:  # wiped, and next to nothing put in its place (only the dots of a sentence, say)
            pd_ = int(max(60, 0.6 * max(X1 - X0, Y1 - Y0)))
            e_ = (slice(max(0, Y0 - pd_), Y1 + pd_), slice(max(0, X0 - 60), X1 + 60))
            nm_ = (df[e_] > 60) & (max3(out[e_]) < 130)
            for q in hits:  # the words of the bubbles round it do not count
                if q[0] in ("text", "bubble") and q[1] >= 0.35 and max(0, min(X1, q[2] + q[4]) - max(X0, q[2])) * max(0, min(Y1, q[3] + q[5]) - max(Y0, q[3])) < 0.2 * min(q[4] * q[5], (X1 - X0) * (Y1 - Y0)):
                    nm_[max(0, q[3] - e_[0].start):max(0, q[3] + q[5] - e_[0].start), max(0, q[2] - e_[1].start):max(0, q[2] + q[4] - e_[1].start)] = False
            nb_ = int(sum_(nm_))
            for q in [q_[2:6] for q_ in hits if q_[0] == "bubble" and q_[1] >= 0.25] + [q_[:4] for q_ in boxes]:  # the English may stand elsewhere in the same (tall) bubble
                bx_, by_, bw_, bh_ = (int(v) for v in q[:4])
                if max(0, min(X1, bx_ + bw_) - max(X0, bx_)) * max(0, min(Y1, by_ + bh_) - max(Y0, by_)) >= 0.7 * (X1 - X0) * (Y1 - Y0):
                    qb_ = (slice(max(0, by_), by_ + bh_), slice(max(0, bx_), bx_ + bw_))
                    m9_ = (df[qb_] > 60) & (max3(out[qb_]) < 130)
                    for t in hits:
                        if t[0] == "text" and t[1] >= 0.35 and max(0, min(X1, t[2] + t[4]) - max(X0, t[2])) * max(0, min(Y1, t[3] + t[5]) - max(Y0, t[3])) < 0.2 * min(t[4] * t[5], (X1 - X0) * (Y1 - Y0)):
                            m9_[max(0, t[3] - 12 - qb_[0].start):max(0, t[3] + t[5] + 12 - qb_[0].start), max(0, t[2] - 40 - qb_[1].start):max(0, t[2] + t[4] + 40 - qb_[1].start)] = False
                    n9_ = int(sum_(m9_))
                    if ge is not None and n9_ >= 60 and n9_ >= 0.6 * int(sum_((ge[qb_][8:-8, 8:-8] < 130))):
                        n9_ = 10 ** 9  # as much as the English page has there ("...", "--")
                    nb_ = max(nb_, n9_)
            if tracing():
                say('NB', nb_, int(sum_(nm_)), int(sum_(ink)))
            if nb_ < 0.18 * int(sum_(ink)):
                if tracing():
                    say("EMPTIED", "", (X0, Y0, X1 - X0, Y1 - Y0))
                q_ = (slice(max(0, Y0 - 12), Y1 + 12), slice(max(0, X0 - 12), X1 + 12))
                out[q_] = C_in[q_]
                text_layer[q_] = 0
                d_ = np.zeros((H, W), bool)  # the few marks that had been put near it
                d_[e_] = df[e_] > 0
                for q in hits:
                    if q[0] == "text" and q[1] >= 0.3 and not (q[2] < X1 and q[2] + q[4] > X0 and q[3] < Y1 and q[3] + q[5] > Y0):
                        d_[max(0, q[3] - 10):q[3] + q[5] + 10, max(0, q[2] - 10):q[2] + q[4] + 10] = False
                out[d_] = C_in[d_]
                text_layer[d_] = 0
                back.append((X0, Y0, X1 - X0, Y1 - Y0, "the English words do not fit here, left as it was"))
                continue
        if f >= 0.5 and paper > 200:  # a row of old dots beside the words, just outside the finder's box
            e_ = (slice(max(0, Y0 - 12), min(H, Y1 + 12)), slice(max(0, X0 - 48), min(W, X1 + 48)))
            od_ = ((gcc[e_] < 170) & (df[e_] <= 60)).astype(np.uint8)
            no_, lo_, so_, _ = components_(od_, connectivity=8)
            ds_ = [k_ for k_ in range(1, no_) if 5 <= so_[k_, 2] <= 18 and 5 <= so_[k_, 3] <= 18 and so_[k_, 4] >= 0.6 * so_[k_, 2] * so_[k_, 3]]
            for k_ in ds_:
                col_ = [j_ for j_ in ds_ if abs(so_[j_, 0] - so_[k_, 0]) <= 3 and abs(so_[j_, 2] - so_[k_, 2]) <= 3]
                if len(col_) < 3:
                    continue
                me_ = lo_ == k_
                rg_ = (dilate_(me_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (dilate_(me_.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
                if rg_.any() and float(mean_((min3(out[e_]) >= 225)[rg_])) > 0.9 and (ge is None or float(mean_((dilate_((ge[e_] < 150).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[me_])) < 0.5):
                    out[e_][(dilate_(me_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (text_layer[e_] <= 0.02)] = 255
        if not 0.02 < f < 0.5 or sure is not None and float(mean_(sure[b])) > 0.1:
            continue
        new = int(sum_(((df[b] > 60) & ~ink)))  # new black where there was paper
        inbox = _in_box((X0, Y0, X1 - X0, Y1 - Y0), hits, 0.6, 0.4)
        if tracing():
            say("PARTIAL?", "", (X0, Y0, X1 - X0, Y1 - Y0), round(f, 2), "new", new, "box", inbox)
        if inbox and new > 0.05 * int(sum_(ink)) and paper > 200 and ge is not None:  # the English is in, some of the old letters still stand free on white: they go
            h9_ = (slice(max(0, Y0 - 10), min(H, Y1 + 10)), slice(max(0, X0 - 50), min(W, X1 + 50)))
            tg_ = (ge[h9_] < 130) & (gcc[h9_] >= 200)  # English ink on what is paper here: how much of it is there?
            for t in hits:
                if t[0] == "text" and t[1] >= 0.35 and max(0, min(X1, t[2] + t[4]) - max(X0, t[2])) * max(0, min(Y1, t[3] + t[5]) - max(Y0, t[3])) < 0.2 * min(t[4] * t[5], (X1 - X0) * (Y1 - Y0)):
                    tg_[max(0, t[3] - h9_[0].start):max(0, t[3] + t[5] - h9_[0].start), max(0, t[2] - h9_[1].start):max(0, t[2] + t[4] - h9_[1].start)] = False
            f2_ = int(sum_(((df[h9_] > 60) & (max3(out[h9_]) < 140)))) / max(1, int(sum_(tg_)))
            if f2_ < 0.6 and sum_(tg_) > 300 and not whole_:  # most of the old words are still there under some English letters: all of it goes back
                bb_ = max([q for q in hits if q[0] == "bubble" and q[1] >= 0.3 and max(0, min(X1, q[2] + q[4]) - max(X0, q[2])) * max(0, min(Y1, q[3] + q[5]) - max(Y0, q[3])) >= 0.6 * (X1 - X0) * (Y1 - Y0)], key=lambda q: q[4] * q[5], default=None)
                if bb_ is not None:
                    u_ = [min(X0, bb_[2]) - 4, min(Y0, bb_[3]) - 4, max(X1, bb_[2] + bb_[4]) + 4, max(Y1, bb_[3] + bb_[5]) + 4]
                    q_ = (slice(max(0, u_[1]), u_[3]), slice(max(0, u_[0]), u_[2]))
                    m_ = np.ones(out[q_].shape[:2], bool)
                    for t in hits:  # the words of other places in the same box stay
                        if t[0] == "text" and t[1] >= 0.35 and max(0, min(X1, t[2] + t[4]) - max(X0, t[2])) * max(0, min(Y1, t[3] + t[5]) - max(Y0, t[3])) < 0.2 * min(t[4] * t[5], (X1 - X0) * (Y1 - Y0)):
                            m_[max(0, t[3] - 10 - q_[0].start):max(0, t[3] + t[5] + 10 - q_[0].start), max(0, t[2] - 30 - q_[1].start):max(0, t[2] + t[4] + 30 - q_[1].start)] = False
                    out[q_][m_] = C_in[q_][m_]
                    text_layer[q_][m_] = 0
                    if tracing():
                        say("HALFBACK", "", (X0, Y0, X1 - X0, Y1 - Y0), round(f2_, 2))
                    back.append((X0, Y0, X1 - X0, Y1 - Y0, "only part of the English fits here, left as it was"))
                    continue
            e_ = (slice(max(0, Y0 - 10), min(H, Y1 + 10)), slice(max(0, X0 - 10), min(W, X1 + 10)))
            od_ = ((gcc[e_] < 170) & (df[e_] <= 60)).astype(np.uint8)
            no_, lo_, so_, _ = components_(od_, connectivity=8)
            nd_ = (df[e_] > 60) & (max3(out[e_]) < 140)
            en_ = dilate_((ge[e_] < 150).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            for k_ in range(1, no_):
                x_, y_, w9, h9, a9 = (int(v) for v in so_[k_])
                if a9 < 12 or x_ == 0 or y_ == 0 or x_ + w9 == od_.shape[1] or y_ + h9 == od_.shape[0]:
                    continue
                me_ = lo_ == k_
                rg_ = (dilate_(me_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (dilate_(me_.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0) & (od_ == 0)
                if not rg_.any() or float(mean_((min3(out[e_]) >= 215)[rg_])) < 0.7 or float(mean_(en_[me_])) > 0.7:
                    continue
                z_ = (dilate_(me_.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~nd_ & ((lo_ == k_) | (od_ == 0)) & (text_layer[e_] <= 0.02)
                out[e_][z_] = 255
            continue
        if inbox and (f > 0.3 or new > 0.15 * int(sum_(ink))):
            continue  # a bubble with English in it has its own check
        P = 160
        w_ = (slice(max(0, Y0 - P), min(H, Y1 + P)), slice(max(0, X0 - P), min(W, X1 + P)))
        ch = df[w_] > 0
        me = np.zeros(ch.shape, bool)
        me[Y0 - w_[0].start:Y1 - w_[0].start, X0 - w_[1].start:X1 - w_[1].start] = True
        if inbox:
            m = ch & (dilate_(me.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0)
        else:
            for q in hits:
                if q[1] >= 0.4 and (q[0] == "bubble" or q[0] == "text" and not (q[2] < X1 and q[2] + q[4] > X0 and q[3] < Y1 and q[3] + q[5] > Y0)):  # other words are not touched
                    ch[max(0, q[3] - w_[0].start):max(0, q[3] + q[5] - w_[0].start), max(0, q[2] - w_[1].start):max(0, q[2] + q[4] - w_[1].start)] = False
            ch |= (dilate_(me.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & (df[w_] > 0)
            _, l_ = labels_(dilate_(ch.astype(np.uint8), np.ones((25, 25), np.uint8)))
            i_ = np.unique(l_[me & ch])
            m = ch & np.isin(l_, i_[i_ > 0])
        out[w_][m] = C_in[w_][m]
        text_layer[w_][m] = 0
        back.append((X0, Y0, X1 - X0, Y1 - Y0, "only part of the English fits here, left as it was"))
    df = max3(cv2.absdiff(C_in, out))
    for X0, Y0, X1, Y1, p_ in _merge_boxes(hits, "sfx", 0.4) if ge is not None else []:  # a bubble whose sound effect was wiped without the English one coming in its place
        X0, Y0, X1, Y1 = max(0, int(X0)), max(0, int(Y0)), min(W, int(X1)), min(H, int(Y1))
        b_ = [q for q in hits if q[0] == "bubble" and q[1] >= 0.3 and max(0, min(X1, q[2] + q[4]) - max(X0, q[2])) * max(0, min(Y1, q[3] + q[5]) - max(Y0, q[3])) >= 0.75 * (X1 - X0) * (Y1 - Y0) and q[4] * q[5] <= 5 * (X1 - X0) * (Y1 - Y0)]
        if not b_:
            continue
        b = (slice(Y0, Y1), slice(X0, X1))
        ink = min3(c[b]) < 170
        if sum_(ink) < 150 or float(mean_((df[b] > 60)[ink])) < 0.5:
            continue
        q = max(b_, key=lambda t: t[1])
        z = (slice(max(0, int(q[3]) - 6), int(q[3] + q[5]) + 6), slice(max(0, int(q[2]) - 6), int(q[2] + q[4]) + 6))
        fr = min3(C_in[z]) < 170  # outline and drawing round it: not where the old letters were
        me = np.zeros(fr.shape, bool)
        me[Y0 - z[0].start:Y1 - z[0].start, X0 - z[1].start:X1 - z[1].start] = True
        eng = int(sum_(((ge[z] < 120) & me)))
        new = int(sum_(((df[z] > 60) & (max3(out[z]) < 140))))
        if eng > 200 and new < 0.3 * eng and new < 0.25 * int(sum_(ink)):
            if tracing():
                say("SFXEMPTY", "", (X0, Y0, X1 - X0, Y1 - Y0), new, eng)
            m = df[z] > 0
            for t in hits:
                if t[0] == "text" and t[1] >= 0.35 and not (t[2] < X1 and t[2] + t[4] > X0 and t[3] < Y1 and t[3] + t[5] > Y0):
                    m[max(0, t[3] - z[0].start):max(0, t[3] + t[5] - z[0].start), max(0, t[2] - z[1].start):max(0, t[2] + t[4] - z[1].start)] = False
            out[z][m] = C_in[z][m]
            text_layer[z][m] = 0
            back.append((X0, Y0, X1 - X0, Y1 - Y0, "the English words do not fit here, left as it was"))
    df = max3(cv2.absdiff(C_in, out))
    for X0, Y0, X1, Y1, p_ in _merge_boxes(hits, "sfx", 0.3):  # a sound effect on the drawing of which a part was wiped or lettered: it is left alone, all of it
        X0, Y0, X1, Y1 = max(0, int(X0)), max(0, int(Y0)), min(W, int(X1)), min(H, int(Y1))
        if _in_box((X0, Y0, X1 - X0, Y1 - Y0), hits, 0.4, 0.3) or any(q[0] == "text" and q[1] >= 0.4 and max(0, min(X1, q[2] + q[4]) - max(X0, q[2])) * max(0, min(Y1, q[3] + q[5]) - max(Y0, q[3])) > 0.2 * (X1 - X0) * (Y1 - Y0) for q in hits):
            continue
        b = (slice(Y0, Y1), slice(X0, X1))
        if int(sum_((df[b] > 60))) < (40 if p_ >= 0.5 else 12) or sure is not None and float(mean_(sure[b])) > 0.02:
            continue
        if p_ < 0.5:  # (a weak find counts only where the old letters are still there on the whole)
            i9 = min3(c[b]) < 170
            if not i9.any() or float(mean_((df[b] > 60)[i9])) > 0.5:
                continue
        P = 160
        w_ = (slice(max(0, Y0 - P), min(H, Y1 + P)), slice(max(0, X0 - P), min(W, X1 + P)))
        ch = df[w_] > 0
        if sure is not None:
            ch &= ~sure[w_]
        for q in hits:
            if q[1] >= 0.3 and q[0] in ("bubble", "text"):
                ch[max(0, q[3] - w_[0].start):max(0, q[3] + q[5] - w_[0].start), max(0, q[2] - w_[1].start):max(0, q[2] + q[4] - w_[1].start)] = False
        me = np.zeros(ch.shape, bool)
        me[Y0 - w_[0].start:Y1 - w_[0].start, X0 - w_[1].start:X1 - w_[1].start] = True
        _, l_ = labels_(dilate_(ch.astype(np.uint8), np.ones((25, 25), np.uint8)))
        i_ = np.unique(l_[me & ch])
        m = ch & np.isin(l_, i_[i_ > 0])
        if m.any():
            if tracing():
                say("SFXBACK", "", (X0, Y0, X1 - X0, Y1 - Y0), int(sum_(m)))
            out[w_][m] = C_in[w_][m]
            text_layer[w_][m] = 0
    return back


def second_look(out: np.ndarray, C_in: np.ndarray, hits: list, alpha: np.ndarray, ge: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, text_layer: np.ndarray, used: set) -> tuple:
    """Second look at a finished page: `hits` are the places where the look-only text finder sees lettering on the colour page. Where the Japanese is still standing AND it lies wholly
    on one white patch, or on one flat colour, it is wiped with that colour and the English words from the same place are laid down whole. Everything else (sound effects on the
    drawing, words over artwork or a mixed background) is not touched. Returns (number done, list of boxes of ordinary text left for the user)."""
    H, W = out.shape[:2]
    log = tracing()
    boxes = []
    for n, p, x, y, w, h in sorted(hits, key=lambda t: -t[1]):
        if n == "sfx" and not _in_box((x, y, w, h), hits, low=0.5):
            continue  # a sound effect on the drawing is never touched, only one inside a text box
        if n not in ("text", "sfx") or p < (0.25 if n == "text" else 0.3) or w < 10 or h < 10 or w * h > 0.06 * H * W:
            continue
        for b in boxes:
            ix = max(0, min(x + w, b[2]) - max(x, b[0])) * max(0, min(y + h, b[3]) - max(y, b[1]))
            if ix > 0.4 * min(w * h, (b[2] - b[0]) * (b[3] - b[1])):
                b[0], b[1], b[2], b[3] = min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)
                b[4] = b[4] or n == "text"
                break
        else:
            boxes.append([x, y, x + w, y + h, n == "text"])
    done, left = 0, []
    for x0, y0, x1, y1, istext in boxes:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        P = int(max(60, 0.8 * max(x1 - x0, y1 - y0)))
        sl = (slice(max(0, y0 - P), min(H, y1 + P)), slice(max(0, x0 - P), min(W, x1 + P)))
        oy, ox = sl[0].start, sl[1].start
        bx = np.zeros((sl[0].stop - oy, sl[1].stop - ox), bool)
        bx[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = True
        c = C_in[sl].astype(np.int16)
        o = out[sl].astype(np.int16)
        mn, mx = min3(c), max3(c)
        white = mn >= 232
        nonw = bx & ~white
        if int(sum_(nonw)) < 30 or float(mean_((max3(np.abs(o - c)) <= 30)[nonw])) < 0.9:
            continue  # nothing there, or already dealt with
        nk_, lk_, sk_, _ = components_((mx < 130).astype(np.uint8), connectivity=8)
        bk_ = np.bincount(lk_[bx], minlength=nk_)
        ink_c = (np.isin(lk_, [i for i in range(1, nk_) if bk_[i] >= 0.95 * sk_[i, 4]]) & bx).astype(np.float32)  # whole marks inside the box, never the black round a bubble
        if sum_(ink_c) < 0.5 * float(sum_((bx & (mn < 200) & (np.isin(lk_, [i for i in range(1, nk_) if bk_[i] < 0.95 * sk_[i, 4]]) == 0)))):
            ink_c[:] = 0  # coloured lettering: Japanese
        ink_e = (ge[max(0, oy - 16):sl[0].stop + 16, max(0, ox - 16):sl[1].stop + 16] < 130).astype(np.uint8)
        if sum_(ink_c) >= 20 and min(y1 - y0, x1 - x0) >= 8:
            tp_ = ink_c[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
            py_, px_ = min(oy, 16), min(ox, 16)
            sr_ = ink_e[max(0, y0 - oy + py_ - 14):y1 - oy + py_ + 14, max(0, x0 - ox + px_ - 14):x1 - ox + px_ + 14]
            if sr_.shape[0] >= tp_.shape[0] and sr_.shape[1] >= tp_.shape[1]:
                r1 = cv2.matchTemplate(dilate_(sr_, np.ones((3, 3), np.uint8)).astype(np.float32), tp_, cv2.TM_CCORR).max() / sum_(tp_)
                sm_ = cv2.matchTemplate(sr_.astype(np.float32), dilate_(tp_.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), cv2.TM_CCORR).max() / max(1.0, float(sum_(ink_e[y0 - oy + py_:y1 - oy + py_, x0 - ox + px_:x1 - ox + px_])))
                if log:
                    say("SAME?", "", (x0, y0, x1 - x0, y1 - y0), round(float(r1), 2), round(float(sm_), 2))
                if r1 >= 0.8 and sm_ >= 0.7:
                    continue
        bub = any(q[0] == "bubble" and q[1] >= 0.3 and max(0, min(x1, q[2] + q[4]) - max(x0, q[2])) * max(0, min(y1, q[3] + q[5]) - max(y0, q[3])) >= 0.75 * (x1 - x0) * (y1 - y0) and q[4] * q[5] <= 12 * (x1 - x0) * (y1 - y0) for q in hits)
        n, lab = labels_(morph_(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
        cnt = np.bincount(lab[bx], minlength=n); cnt[0] = 0
        S = None
        if n > 1 and cnt.max() >= 0.12 * sum_(bx):
            W1 = (lab == int(cnt.argmax())).astype(np.uint8)
            for i in nonzero_(cnt >= 40)[0]:  # the counters of the letters
                W1 |= (lab == i).astype(np.uint8)
            W1 = morph_(np.pad(W1, 12), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))[12:-12, 12:-12]
            cn, _ = cv2.findContours(W1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            S = np.zeros(W1.shape, np.uint8)
            cv2.drawContours(S, [max(cn, key=lambda q: rect_(q)[2] * rect_(q)[3])], -1, 1, -1)
        mode = None
        if S is not None:
            Sb = S > 0
            gl = Sb & ~white
            gl_in = gl & (erode_(np.pad(S, 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0)
            ng, lg, sg, _ = components_(gl_in.astype(np.uint8), connectivity=8)
            G = np.isin(lg, [i for i in range(1, ng) if sg[i, 4] >= 12 and mean_(bx[lg == i]) > 0.3])
            rimw = Sb & ~(erode_(np.pad(S, 1), np.ones((7, 7), np.uint8))[1:-1, 1:-1] > 0)
            nbx = dilate_(bx.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
            G2 = G | np.isin(lg, [i for i in range(1, ng) if 4 <= sg[i, 4] <= 2000 and nbx[lg == i].all() and not rimw[lg == i].any()])  # small characters standing beside the ones that were found
            touches = Sb[0].any() or Sb[-1].any() or Sb[:, 0].any() or Sb[:, -1].any()
            rim = Sb & ~(erode_(np.pad(S, 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0)
            dG = cv2.distanceTransform((~G).astype(np.uint8), cv2.DIST_L2, 5) if G.any() else np.full(S.shape, 99.0)
            near = float(mean_((dG[rim] <= 9))) if rim.any() else 1.0  # how closely the white follows the letters: a halo does all the way round, a bubble does not
            inb = float(mean_(Sb[bx]))
            r90, r50 = (float(np.percentile(dG[rim], 90)), float(np.percentile(dG[rim], 50))) if rim.any() else (0.0, 0.0)  # a halo keeps the same small distance everywhere
            if log:
                say("LOOK", "", (x0, y0, x1 - x0, y1 - y0), "text" if istext else "sfx", "S", int(sum_(Sb)), "touch", bool(touches), "bub", bub, "near", round(near, 2), "r50", round(r50, 1), "r90", round(r90, 1), "inbox", round(inb, 2), "G", int(sum_(G)))
            if not touches and sum_(G) >= 30 and sum_(Sb) <= 60000 and inb >= 0.8 and ((bub and near <= 0.6 and r90 >= 13) or (istext and near <= 0.3 and r50 >= 12)):
                mode, room, col = "white", erode_(np.pad(S, 1), np.ones((5, 5), np.uint8))[1:-1, 1:-1], None
                wipe = (dilate_(G2.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & Sb
                zone = S
        if mode is None and istext:  # one flat colour all round the letters (with or without a white edge of their own)?
            mg_ = (dilate_(bx.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)
            q8 = (c[mg_] >> 3).astype(np.int32)
            ky, kn = np.unique(q8[:, 0] * 1024 + q8[:, 1] * 32 + q8[:, 2], return_counts=True)
            km = ky[int(np.argmax(np.where(np.isin(ky, [31 * 1024 + 31 * 32 + 31, 0]), 0, kn)))]
            col = np.median(c[mg_][(q8[:, 0] * 1024 + q8[:, 1] * 32 + q8[:, 2]) == km], axis=0)
            flat = max3(np.abs(c - col[None, None])) <= 18
            nn, ln_, sn, _ = components_((~flat).astype(np.uint8), connectivity=8)
            ids_ = np.unique(ln_[bx]); ids_ = [int(i) for i in ids_ if i > 0]
            core = (dilate_(bx.astype(np.uint8), np.ones((29, 29), np.uint8)) > 0)
            inside_ = [i for i in ids_ if core[ln_ == i].all()]
            out_ = [i for i in ids_ if i not in inside_]
            S = morph_(np.isin(ln_, inside_).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) if inside_ else np.zeros(bx.shape, np.uint8)
            sbx = np.zeros(bx.shape, bool)
            if S.any():
                sy_, sx_ = nonzero_(S)
                sbx[sy_.min():sy_.max() + 1, sx_.min():sx_.max() + 1] = True
            nh_, lh_, sh_, _ = components_((mn >= 190).astype(np.uint8), connectivity=8)
            bh_ = np.bincount(lh_[bx], minlength=nh_)
            hw = morph_(np.isin(lh_, [i for i in range(1, nh_) if bh_[i] >= 0.6 * sh_[i, 4]]).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # letters with a white edge of their own: the edge shows how far the lettering goes, even where it touches a line of the drawing
            cn_, _ = cv2.findContours(hw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            Sh = np.zeros(bx.shape, np.uint8)
            for q_ in cn_:
                t_ = np.zeros(bx.shape, np.uint8); cv2.drawContours(t_, [q_], -1, 1, -1)
                if sum_(t_) >= 60 and sum_((t_ > 0)[bx]) >= 0.6 * sum_(t_):
                    Sh |= t_
            haloed = int(sum_(Sh)) >= 0.35 * sum_(bx) and int(sum_(Sh)) > 1.1 * int(sum_(S))
            if haloed:
                S = Sh; out_ = []
            stray = sum(int(sum_((sbx & (ln_ == i)))) for i in out_)
            ring = (dilate_(S, np.ones((9, 9), np.uint8)) > 0) & ~(dilate_(S, np.ones((5, 5), np.uint8)) > 0)
            fr = float(mean_(flat[ring])) if ring.any() else 0.0
            if haloed and fr >= 0.75:
                fr = float(mean_((flat | (mx < 110))[ring]))  # (the black line it touches counts as clean ground)
            if log:
                say("FLAT", "", (x0, y0, x1 - x0, y1 - y0), col.tolist(), "ring", round(fr, 3), "in", len(inside_), "out", len(out_), "stray", stray, "S", int(sum_(S)))
            if col.max() < 130:  # a dark panel: dark_words does those
                continue
            if int(sum_(S)) >= max(60, 0.25 * sum_(bx)) and fr >= 0.96 and stray <= 0.03 * sum_(bx) and col.min() < 232:
                mode = "flat"
                Sd = (dilate_(S, np.ones((5, 5), np.uint8)) > 0) & ((S > 0) | (mx >= 110))
                room = erode_((flat | Sd).astype(np.uint8), np.ones((3, 3), np.uint8))
                wipe = Sd
                zone = S
        if mode is None:
            if istext:
                left.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), "not on one flat colour"))
            continue
        zy, zx = nonzero_(zone)
        zx0, zx1, zy0, zy1 = ox + zx.min(), ox + zx.max() + 1, oy + zy.min(), oy + zy.max() + 1
        mg = 14
        ids = np.unique(lab_ink[max(0, zy0 - mg):zy1 + mg, max(0, zx0 - mg):zx1 + mg]); ids = ids[ids > 0]
        let = []
        for i in ids:
            lx, ly, lw, lh, la = (int(v) for v in st_ink[i][:5])
            if int(i) in used or not (7 <= lh <= 130 and 3 <= lw <= 130 and la >= 25) or la < 0.12 * lw * lh:
                continue
            if not (zx0 - mg <= lx + lw / 2 <= zx1 + mg and zy0 - mg <= ly + lh / 2 <= zy1 + mg):
                continue
            if istext and any(t[0] == "sfx" and t[1] >= 0.4 and t[2] <= lx + lw / 2 <= t[2] + t[4] and t[3] <= ly + lh / 2 <= t[3] + t[5] and not _in_box(t[2:6], hits, 0.8)
                              and max(0, min(x1, t[2] + t[4]) - max(x0, t[2])) * max(0, min(y1, t[3] + t[5]) - max(y0, t[3])) < 0.3 * (x1 - x0) * (y1 - y0) for t in hits):
                continue
            if istext and not (x0 <= lx + lw / 2 <= x1 and y0 <= ly + lh / 2 <= y1) and any(t[0] == "sfx" and t[1] >= 0.3 and t[2] - 14 <= lx + lw / 2 <= t[2] + t[4] + 14 and t[3] - 14 <= ly + lh / 2 <= t[3] + t[5] + 14 and not _in_box(t[2:6], hits, 0.8)
                              and max(0, min(x1, t[2] + t[4]) - max(x0, t[2])) * max(0, min(y1, t[3] + t[5]) - max(y0, t[3])) < 0.3 * (x1 - x0) * (y1 - y0) for t in hits):
                continue  # a sound effect that reaches in here
            q = (slice(max(0, ly - 6), ly + lh + 6), slice(max(0, lx - 6), lx + lw + 6))
            cm = (lab_ink[q] == i).astype(np.uint8)
            rg = (dilate_(cm, np.ones((7, 7), np.uint8)) > 0) & (dilate_(cm, np.ones((3, 3), np.uint8)) == 0) & (lab_ink[q] == 0)
            if rg.any() and float(mean_((ge[q][rg] >= 190))) >= 0.75 and float(cv2.distanceTransform(np.pad(cm, 1), cv2.DIST_L2, 3).max()) >= 1.3:
                let.append(int(i))
        big = [i for i in let if st_ink[i, 3] >= 11 and st_ink[i, 4] >= 45]
        if len(big) >= 2:
            mh = float(np.median([st_ink[i, 3] for i in big]))
            let = [i for i in let if st_ink[i, 3] <= 2.2 * mh and st_ink[i, 2] <= 2.6 * mh]
            big = [i for i in let if st_ink[i, 3] >= 0.45 * mh and st_ink[i, 4] >= 45]
        if len(big) >= 2:  # the thin last strokes (an exclamation mark, a full stop) right beside the letters
            mdt = float(np.median([cv2.distanceTransform(np.pad((lab_ink[st_ink[j, 1]:st_ink[j, 1] + st_ink[j, 3], st_ink[j, 0]:st_ink[j, 0] + st_ink[j, 2]] == j).astype(np.uint8), 1), cv2.DIST_L2, 3).max() for j in big]))
            thk = lambda j: float(cv2.distanceTransform(np.pad((lab_ink[st_ink[j, 1]:st_ink[j, 1] + st_ink[j, 3], st_ink[j, 0]:st_ink[j, 0] + st_ink[j, 2]] == j).astype(np.uint8), 1), cv2.DIST_L2, 3).max())
            if log:
                say("   big", mh, round(mdt, 1), [(st_ink[j][:5].tolist(), round(thk(j), 1)) for j in big])
            big = [j for j in big if thk(j) >= 0.6 * mdt]
            gap = lambda a_, b_: float(np.hypot(max(0, st_ink[a_, 0] - st_ink[b_, 0] - st_ink[b_, 2], st_ink[b_, 0] - st_ink[a_, 0] - st_ink[a_, 2]), max(0, st_ink[a_, 1] - st_ink[b_, 1] - st_ink[b_, 3], st_ink[b_, 1] - st_ink[a_, 1] - st_ink[a_, 3])))
            if len(big) >= 4:  # a tuft of hatching that stands well apart from the evenly set letters
                big = [j for j in big if min(gap(j, k_) for k_ in big if k_ != j) <= 0.9 * mh]
            let = list(big)
            for i in ids:
                lx, ly, lw, lh, la = (int(v) for v in st_ink[i][:5])
                if int(i) in let or int(i) in used or not (6 <= la <= 700) or lh > 1.3 * mh or lw > 1.2 * mh:
                    continue
                if not any(max(lx - st_ink[j, 0] - st_ink[j, 2], st_ink[j, 0] - lx - lw) <= 0.7 * mh and max(ly - st_ink[j, 1] - st_ink[j, 3], st_ink[j, 1] - ly - lh) <= 0.7 * mh for j in big):
                    continue
                q = (slice(max(0, ly - 5), ly + lh + 5), slice(max(0, lx - 5), lx + lw + 5))
                cm = (lab_ink[q] == i).astype(np.uint8)
                rg = (dilate_(cm, np.ones((7, 7), np.uint8)) > 0) & (dilate_(cm, np.ones((3, 3), np.uint8)) == 0)
                if log:
                    say("   extra?", (lx, ly, lw, lh, la), round(float(mean_((ge[q][rg] >= 190))), 2) if rg.any() else None)
                if rg.any() and la >= max(12, 0.04 * mh * mh) and float(mean_((ge[q][rg] >= 190))) >= 0.7 and float(cv2.distanceTransform(np.pad(cm, 1), cv2.DIST_L2, 3).max()) >= 0.75 * mdt:
                    let.append(int(i))
            for i in ids:  # the point under an exclamation mark
                lx, ly, lw, lh, la = (int(v) for v in st_ink[i][:5])
                if int(i) not in let and int(i) not in used and 5 <= la <= 0.12 * mh * mh and max(lw, lh) <= 1.7 * min(lw, lh) and any(0 <= ly - st_ink[j, 1] - st_ink[j, 3] + 1 <= 0.4 * mh and abs(lx + lw / 2 - st_ink[j, 0] - st_ink[j, 2] / 2) <= 0.5 * mh and st_ink[j, 3] >= 1.3 * st_ink[j, 2] and j not in big for j in let):
                    let.append(int(i))
        if len(big) < 2:
            if log:
                say("  no English words here", len(let), [st_ink[i][:5].tolist() for i in ids if st_ink[i, 4] > 100][:14])
            left.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), "no clear English words at this place"))
            continue
        more = []
        for i in np.unique(lab_ink[max(0, min(st_ink[j, 1] for j in let)):max(st_ink[j, 1] + st_ink[j, 3] for j in let), max(0, min(st_ink[j, 0] for j in let) - int(1.2 * mh)):max(st_ink[j, 0] + st_ink[j, 2] for j in let) + int(1.2 * mh)]):
            if i == 0 or int(i) in let or not (0.6 * mh <= st_ink[i, 3] <= 1.5 * mh and st_ink[i, 2] <= 2.2 * mh and st_ink[i, 4] >= 0.1 * mh * mh and st_ink[i, 4] >= 0.2 * st_ink[i, 2] * st_ink[i, 3]):
                continue
            if any(abs(int(st_ink[i, 1]) - int(st_ink[j, 1])) <= 0.35 * mh and max(st_ink[i, 0] - st_ink[j, 0] - st_ink[j, 2], st_ink[j, 0] - st_ink[i, 0] - st_ink[i, 2]) <= 0.9 * mh for j in big):
                q = (slice(max(0, st_ink[i, 1] - 5), st_ink[i, 1] + st_ink[i, 3] + 5), slice(max(0, st_ink[i, 0] - 5), st_ink[i, 0] + st_ink[i, 2] + 5))
                cm = (lab_ink[q] == i).astype(np.uint8)
                rg = (dilate_(cm, np.ones((7, 7), np.uint8)) > 0) & (dilate_(cm, np.ones((3, 3), np.uint8)) == 0) & (lab_ink[q] == 0)
                if rg.any() and float(mean_((ge[q][rg] >= 190))) >= 0.7:
                    more.append(int(i))
        for i in big:  # a letter that runs into the English bubble's own outline comes away in pieces: not whole, so not used
            q = (slice(max(0, st_ink[i, 1] - 4), st_ink[i, 1] + st_ink[i, 3] + 4), slice(max(0, st_ink[i, 0] - 4), st_ink[i, 0] + st_ink[i, 2] + 4))
            cm = (lab_ink[q] == i).astype(np.uint8)
            rg = (dilate_(cm, np.ones((5, 5), np.uint8)) > 0) & (cm == 0)
            oth = rg & (lab_ink[q] > 0) & ~np.isin(lab_ink[q], let)
            if log and oth.any():
                say("   beside", st_ink[i][:5].tolist(), round(float(sum_(oth)) / max(1, int(sum_(rg))), 3))
            if float(sum_(oth)) > 0.025 * float(sum_(rg)):
                more.append(int(i))
        if more or (mode == "flat" and mh < 14):
            if log:
                say("  line runs on", len(more), "mh", mh)
            left.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), "the English line is longer than this place"))
            continue
        es = (slice(max(0, min(st_ink[i, 1] for i in let) - 9), min(H, max(st_ink[i, 1] + st_ink[i, 3] for i in let) + 9)),
              slice(max(0, min(st_ink[i, 0] for i in let) - 9), min(W, max(st_ink[i, 0] + st_ink[i, 2] for i in let) + 9)))
        lm = np.isin(lab_ink[es], let).astype(np.uint8)
        al = (alpha[es] * dilate_(lm, np.ones((3, 3), np.uint8))).astype(np.float32)
        if mode == "white":
            _, al = _words_box(let, alpha, ge, st_ink, lab_ink)
            fit = _fit_words(al, room, (float(mean_(zx)), float(mean_(zy))))
        else:
            hal = cv2.GaussianBlur(dilate_(lm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32), (3, 3), 0)
            fit = _fit_words(np.maximum(al, hal), room, ((zx.min() + zx.max() + 1) / 2.0, (zy.min() + zy.max() + 1) / 2.0))
        if fit is None:
            if log:
                say("  English does not fit")
            left.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), "the English words do not fit"))
            continue
        a2, py, px, sc = fit
        lay = np.zeros(S.shape, np.float32)
        if mode == "white":
            lay[py:py + a2.shape[0], px:px + a2.shape[1]] = a2
            m = wipe | (lay > 0.004)
            out[sl][m] = (255.0 * (1.0 - lay[m][:, None])).astype(np.uint8)
        else:
            r_ = lambda q: q if sc == 1.0 else cv2.resize(q, (a2.shape[1], a2.shape[0]), interpolation=cv2.INTER_AREA)
            hl = np.zeros(S.shape, np.float32)
            hl[py:py + a2.shape[0], px:px + a2.shape[1]] = r_(hal)
            lay[py:py + a2.shape[0], px:px + a2.shape[1]] = r_(al)
            out[sl][wipe] = col.astype(np.uint8)
            m = hl > 0.004
            q_ = out[sl][m].astype(np.float32)
            q_ = q_ * (1 - hl[m][:, None]) + 255.0 * hl[m][:, None]
            out[sl][m] = (q_ * (1.0 - lay[m][:, None])).astype(np.uint8)
        text_layer[sl][wipe | (lay > 0.004)] = lay[wipe | (lay > 0.004)]
        used.update(let)
        done += 1
        if log:
            say("SECOND", "", mode, (x0, y0, x1 - x0, y1 - y0), "letters", len(let), "scale", sc)
    return done, left


def no_drawing(let: list, st_ink: np.ndarray, lab_ink: np.ndarray, gc: np.ndarray, hits, R: int = 26) -> list:
    """`let` without the pieces of the drawing among them (fruit, a cheek line, a stretch of the bubble's outline): those lines are on the colour page too, at most a few pixels away."""
    if not let or not hits:
        return let
    H, W = gc.shape
    th = {i: float(cv2.distanceTransform(np.pad((lab_ink[st_ink[i, 1]:st_ink[i, 1] + st_ink[i, 3], st_ink[i, 0]:st_ink[i, 0] + st_ink[i, 2]] == i).astype(np.uint8), 1), cv2.DIST_L2, 3).max()) for i in let if st_ink[i, 4] >= 40}
    if len(th) >= 4:  # long and thin among fat letters: a stretch of an outline
        mt = float(np.median(list(th.values())))
        if tracing():
            say('TH', "", round(mt, 1), [(st_ink[i, :5].tolist(), round(v, 1)) for i, v in th.items() if max(st_ink[i, 2], st_ink[i, 3]) >= 38][:9])
        let = [i for i in let if not (i in th and th[i] <= 0.62 * mt and max(st_ink[i, 2], st_ink[i, 3]) >= 38 and st_ink[i, 4] < 0.22 * st_ink[i, 2] * st_ink[i, 3])]
    said = [q for q in hits if q[0] in ("text", "sfx") and q[1] >= 0.3 and _in_box(q[2:6], hits, 0.6, 0.3)]
    bad, small = set(), set()  # a small piece matches hatching by chance: it only counts next to a real drawing
    for i in let:
        x, y, w, h, a = (int(v) for v in st_ink[i, :5])
        if max(w, h) < 14 or a < 20:
            continue
        m = (lab_ink[y:y + h, x:x + w] == i).astype(np.uint8)
        p = 6
        m = np.pad(m, p)
        y0, x0, y1, x1 = max(0, y - p - R), max(0, x - p - R), min(H, y + h + p + R), min(W, x + w + p + R)
        d = (gc[y0:y1, x0:x1] < 150).astype(np.uint8)
        for q in said:  # the old words are no drawing
            if True:
                d[max(0, q[3] - 4 - y0):max(0, q[3] + q[5] + 4 - y0), max(0, q[2] - 4 - x0):max(0, q[2] + q[4] + 4 - x0)] = 0
        if sum_(d) < 0.8 * a or d.shape[0] < m.shape[0] or d.shape[1] < m.shape[1]:
            continue
        ring = dilate_(m, np.ones((9, 9), np.uint8)) - dilate_(m, np.ones((5, 5), np.uint8))
        hit = cv2.matchTemplate(dilate_(d, np.ones((3, 3), np.uint8)).astype(np.float32), m.astype(np.float32), cv2.TM_CCORR) / float(sum_(m))
        off = cv2.matchTemplate(d.astype(np.float32), ring.astype(np.float32), cv2.TM_CCORR) / max(1.0, float(sum_(ring)))
        v = float((hit - 0.6 * off).max())
        if v >= 0.72:
            (bad if max(w, h) >= 38 else small).add(i)
    if tracing() and bad:
        say("DRAWN", "", len(bad), "of", len(let), [st_ink[i, :4].tolist() for i in list(bad)[:8]])
    for i in list(bad):  # one half of "!!" that looks like a line of the drawing: its twin says that it is not
        if any(j not in bad and j != i and st_ink[j, 3] >= 14 and abs(int(st_ink[j, 1]) - int(st_ink[i, 1])) <= 4 and abs(int(st_ink[j, 3]) - int(st_ink[i, 3])) <= 0.12 * st_ink[i, 3] + 1
               and abs(int(st_ink[j, 2]) - int(st_ink[i, 2])) <= 0.2 * st_ink[i, 2] + 1 and abs(int(st_ink[j, 0]) - int(st_ink[i, 0])) <= 4 * st_ink[i, 2] + 6 for j in let):
            bad.discard(i)
    if not bad:
        return let
    good = [i for i in let if i not in bad]
    if sum(int(st_ink[i, 4]) for i in bad) > 0.25 * sum(int(st_ink[i, 4]) for i in let):  # a real drawing: its specks and short strokes go with it
        bx = [min(int(st_ink[i, 0]) for i in bad) - 6, min(int(st_ink[i, 1]) for i in bad) - 6, max(int(st_ink[i, 0] + st_ink[i, 2]) for i in bad) + 6, max(int(st_ink[i, 1] + st_ink[i, 3]) for i in bad) + 6]
        good = [i for i in good if not (bx[0] <= st_ink[i, 0] and bx[1] <= st_ink[i, 1] and st_ink[i, 0] + st_ink[i, 2] <= bx[2] and st_ink[i, 1] + st_ink[i, 3] <= bx[3])]
    return good


def drawn_twice(out: np.ndarray, C_in: np.ndarray, hits, text_layer: np.ndarray) -> int:
    """A picture in a box of its own (the size of a beast beside a man) can pass for words in a bubble, and is then laid down a second time. Where the finder sees neither a bubble nor text, and
    a big solid piece of what was laid down has its twin close by on the colour page, everything laid down there is taken back. Returns how many places."""
    H, W = out.shape[:2]
    m = (text_layer > 0.35).astype(np.uint8)
    n, lb, st, _ = components_(m, connectivity=8)
    ink = (min3(C_in) < 150).astype(np.float32)
    done = 0
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if h < 0.03 * H or w < 14 or a < 0.3 * w * h or a < 900 or w * h > 0.05 * H * W:
            continue
        if any(q[0] in ("text", "bubble") and q[1] >= 0.2 and q[2] - 6 <= x + w / 2 <= q[2] + q[4] + 6 and q[3] - 6 <= y + h / 2 <= q[3] + q[5] + 6 and q[4] * q[5] < 0.1 * H * W for q in hits):
            continue
        R = 40
        t = np.pad((lb[y:y + h, x:x + w] == i).astype(np.uint8), 7)
        z = ink[max(0, y - R):y + h + R, max(0, x - R):x + w + R]
        z = np.pad(z, 7)
        if z.shape[0] < t.shape[0] or z.shape[1] < t.shape[1]:
            continue
        ring = (dilate_(t, np.ones((13, 13), np.uint8)) - dilate_(t, np.ones((7, 7), np.uint8))).astype(np.float32)
        v = cv2.matchTemplate(z, t.astype(np.float32), cv2.TM_CCORR) / float(sum_(t)) - cv2.matchTemplate(z, ring, cv2.TM_CCORR) / max(1.0, float(sum_(ring)))
        if float(v.max()) < 0.8:
            continue
        P = 60
        w_ = (slice(max(0, y - P), y + h + P), slice(max(0, x - P), x + w + P))
        ch = any3((out[w_] != C_in[w_]))
        _, l_ = labels_(dilate_(ch.astype(np.uint8), np.ones((9, 9), np.uint8)))
        k_ = np.unique(l_[y - w_[0].start:y - w_[0].start + h, x - w_[1].start:x - w_[1].start + w])
        g = ch & np.isin(l_, k_[k_ > 0])
        for q in hits:
            if q[0] in ("text", "bubble") and q[1] >= 0.4 and q[4] * q[5] < 0.1 * H * W:
                g[max(0, q[3] - w_[0].start):max(0, q[3] + q[5] - w_[0].start), max(0, q[2] - w_[1].start):max(0, q[2] + q[4] - w_[1].start)] = False
        out[w_][g] = C_in[w_][g]
        text_layer[w_][g] = 0
        done += 1
        if tracing():
            say("TWICE", "", (x, y, w, h), round(float(v.max()), 2))
    return done


def cut_loose(ge: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, C_in: np.ndarray, hits) -> tuple:
    """English letters that touch their bubble's outline hang together with it and pass for drawing (the P of a GULP squeezed into a small bubble). The colour page has the same outline
    without that letter: what is left of the English ink when the outline is taken off is the letter, and it gets a number of its own. Returns (labels, their measures)."""
    H, W = ge.shape
    log = tracing()
    lab, rows = None, []
    gc = cv2.cvtColor(C_in, cv2.COLOR_BGR2GRAY)
    k9 = lambda n: np.ones((n, n), np.uint8)
    for q in hits or []:
        if q[0] != "bubble" or q[1] < 0.4 or q[4] < 24 or q[5] < 24 or q[4] * q[5] > 0.12 * H * W:
            continue
        x0, y0, x1, y1 = max(0, q[2] - 12), max(0, q[3] - 12), min(W, q[2] + q[4] + 12), min(H, q[3] + q[5] + 12)
        sl = (slice(y0, y1), slice(x0, x1))
        L_ = (lab_ink if lab is None else lab)[sl]
        ids = [int(i) for i in np.unique(L_) if i and i < len(st_ink)]
        ins = lambda r: r[0] >= x0 + 4 and r[1] >= y0 + 4 and r[0] + r[2] <= x1 - 4 and r[1] + r[3] <= y1 - 4
        free = [st_ink[i] for i in ids if ins(st_ink[i]) and st_ink[i, 3] >= 9 and st_ink[i, 4] >= 25 and st_ink[i, 2] <= 2.5 * st_ink[i, 3] and st_ink[i, 3] <= 0.6 * q[5]
                and float(mean_((ge[max(0, st_ink[i, 1] - 3):st_ink[i, 1] + st_ink[i, 3] + 3, max(0, st_ink[i, 0] - 3):st_ink[i, 0] + st_ink[i, 2] + 3] >= 190))) > 0.25]
        if log:
            say("FREE", "", [int(v) for v in q[2:6]], round(q[1], 2), [r.tolist() for r in free][:12])
        if not free:
            continue
        mh = float(np.median([r[3] for r in free]))
        free = [r for r in free if 0.6 * mh <= r[3] <= 1.6 * mh]
        if not free:
            continue
        tk = lambda m: float(cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 3).max())
        mt = float(np.median([tk((lab_ink[r[1]:r[1] + r[3], r[0]:r[0] + r[2]] > 0)) for r in free]))
        mw = float(np.median([r[2] for r in free]))
        ma9 = float(np.median([r[4] for r in free]))
        tz = np.zeros(gc[sl].shape, np.uint8)
        for t in hits:
            if t[0] in ("text", "sfx") and t[1] >= 0.3 and _in_box(t[2:6], [("bubble", 1.0, x0, y0, x1 - x0, y1 - y0)], 0.8):
                tz[max(0, t[3] - y0):max(0, t[3] + t[5] - y0), max(0, t[2] - x0):max(0, t[2] + t[4] - x0)] = 1
        c9 = C_in[sl].astype(np.int16)
        old9 = (tz > 0) & ((max3(c9) - min3(c9)) > 60)  # coloured lettering that touches the outline itself
        nc, lc, sc, _ = components_(((gc[sl] < 150) & ~old9).astype(np.uint8), connectivity=8)
        inz = np.bincount(lc.ravel(), weights=tz.ravel(), minlength=nc) / np.maximum(1, sc[:, 4])
        line = np.isin(lc, [i for i in range(1, nc) if inz[i] < 0.7])
        rim = dilate_(line.astype(np.uint8), k9(7)) > 0
        for i in ids:
            r = st_ink[i]
            if r[2] <= 1.3 * mw and r[3] <= 1.3 * mh and ins(r):
                continue  # stands free as it is
            m = L_ == i
            if float(mean_(rim[m])) < 0.1 or not (m & rim).any():
                continue  # not the outline
            rest = m & ~rim
            n9, l9, s9, _ = components_(rest.astype(np.uint8), connectivity=8)
            for j in range(1, n9):
                a, b, w, h, ar = (int(v) for v in s9[j])
                if ar < 20 or h < 0.45 * mh or h < 0.7 * mh and ar < 0.5 * ma9 or h > 1.4 * mh or w > 2.2 * max(mw, 0.7 * mh) or tk(l9[b:b + h, a:a + w] == j) < 0.6 * mt or a <= 2 or b <= 2 or a + w >= m.shape[1] - 2 or b + h >= m.shape[0] - 2:
                    continue
                if any(t[0] == "sfx" and t[1] >= 0.3 and t[2] - 14 <= x0 + a + w / 2 <= t[2] + t[4] + 14 and t[3] - 14 <= y0 + b + h / 2 <= t[3] + t[5] + 14 and not _in_box(t[2:6], hits, 0.8) for t in hits):
                    continue  # cut from a sound effect that lies over the outline
                p = l9 == j
                near = any((min(b + y0 + h, f[1] + f[3]) - max(b + y0, f[1]) >= 0.45 * min(h, f[3]) and max(a + x0 - f[0] - f[2], f[0] - a - x0 - w) <= 0.9 * mh)
                           or (min(a + x0 + w, f[0] + f[2]) - max(a + x0, f[0]) >= 0.45 * min(w, f[2]) and max(b + y0 - f[1] - f[3], f[1] - b - y0 - h) <= 0.9 * mh) for f in free)
                g = p  # the strip taken off with the outline belongs to the letter again, but not the outline itself
                for _ in range(3):
                    g = (dilate_(g.astype(np.uint8), k9(3)) > 0) & m & ~line
                rg = (dilate_(g.astype(np.uint8), k9(9)) > 0) & ~(dilate_(g.astype(np.uint8), k9(5)) > 0) & ~rim
                wh = float(mean_((ge[sl][rg] >= 170))) if rg.any() else 0.0
                yy, xx = nonzero_(g)
                if log:
                    say("LOOSE?", "", (a + x0, b + y0, w, h, ar), "near", near, "white", round(wh, 2), "mh", mh)
                if not near or wh < 0.5 or float(mean_(((min3(c9) >= 225) | (tz > 0))[p])) < 0.85:  # (the bubble's white is there on this page, or its lettering)
                    continue
                if lab is None:
                    lab = lab_ink.copy()
                    L_ = lab[sl]
                L_[g] = len(st_ink) + len(rows)
                rows.append([int(xx.min()) + x0, int(yy.min()) + y0, int(xx.max() - xx.min()) + 1, int(yy.max() - yy.min()) + 1, int(sum_(g))])
                free.append(np.array(rows[-1]))
    if not rows:
        return lab_ink, st_ink
    return lab, np.vstack([st_ink, np.array(rows, st_ink.dtype)])


def rescue_bubbles(out: np.ndarray, C_in: np.ndarray, C_det: np.ndarray, Ew: np.ndarray, ge: np.ndarray, alpha: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, text_layer: np.ndarray, hits=None, white_thr=244) -> tuple:
    """Last look at every closed bubble. One that still shows its Japanese, or was wiped and got no words, is lettered here when the English page has a bubble with words at the same
    place. When it has none that fits, a wiped bubble gets its own lettering back: a bubble is never left empty. Returns (bubbles lettered, boxes of the ones given back)."""
    H, W = out.shape[:2]
    log = tracing()
    gc = cv2.cvtColor(C_in, cv2.COLOR_BGR2GRAY)
    wh_e = morph_((ge >= 200).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, lab_e, st_e, _ = components_(wh_e, connectivity=4)
    done, back, made = 0, [], []
    seen = np.zeros((H, W), bool)
    cands = _bubble_candidates(C_det, white_thr, packed=True)._it + (_bubble_candidates(C_in, white_thr, packed=True)._it if C_det is not C_in else [])
    boxes = []
    for q in cands:
        x, y, w, h = rect_(q[2])
        boxes.append((x + q[0], y + q[1], w, h, q[3] / max(1, q[4]), q[2][y:y + h, x:x + w] > 0))
    del cands
    nc9_ = len(boxes)
    for q in hits or []:  # bubbles the finder sees whose white is cut to pieces by their own lettering: the shape of the English page's bubble is taken
        if q[0] != "bubble" or q[1] < 0.4 or q[4] < 24 or q[5] < 24:
            continue
        cu_ = max([(lambda i_: i_ / max(1.0, float(b[2]) * b[3] + q[4] * q[5] - i_))(max(0, min(b[0] + b[2], q[2] + q[4]) - max(b[0], q[2])) * max(0, min(b[1] + b[3], q[3] + q[5]) - max(b[1], q[3]))) for b in boxes[:nc9_] if b[4] >= 0.75], default=0.0)
        best = (max(0.55, cu_ - 0.05) if cu_ >= 0.8 else 0.55, 0)  # (this page has the bubble whole itself: its own shape counts)
        for i in np.unique(lab_e[max(0, q[3]):q[3] + q[5], max(0, q[2]):q[2] + q[4]]):
            if i == 0:
                continue
            ex, ey, ew_, eh = (int(v) for v in st_e[i, :4])
            it = max(0, min(ex + ew_, q[2] + q[4]) - max(ex, q[2])) * max(0, min(ey + eh, q[3] + q[5]) - max(ey, q[3]))
            best = max(best, (it / max(1, ew_ * eh + q[4] * q[5] - it), int(i)))
        if best[1]:
            ex, ey, ew_, eh = (int(v) for v in st_e[best[1], :4])
            em = np.pad((lab_e[ey:ey + eh, ex:ex + ew_] == best[1]).astype(np.uint8), 12)
            cn, _ = cv2.findContours(em, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            ef = cv2.drawContours(np.zeros_like(em), cn, -1, 1, -1)
            ef = morph_(ef, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))[12:-12, 12:-12]
            boxes.append((ex, ey, ew_, eh, 1.5, ef > 0))
    boxes.sort(key=lambda b: b[2] * b[3])  # inner frame before the outer one
    for x, y, w, h, fillr, m0 in list(boxes):
        area = int(sum_(m0))
        if area < 1200 or area > 0.12 * H * W or w < 28 or h < 28 or fillr < 0.45:
            continue
        P = 64
        x0, y0, x1, y1 = max(0, x - P), max(0, y - P), min(W, x + w + P), min(H, y + h + P)
        sl = (slice(y0, y1), slice(x0, x1))
        f = np.zeros((y1 - y0, x1 - x0), np.uint8)
        f[y - y0:y - y0 + h, x - x0:x - x0 + w] = m0
        full = f > 0
        if float(mean_(seen[sl][full])) > 0.3:
            continue
        er = lambda k: erode_(np.pad(f, 1), np.ones((k, k), np.uint8))[1:-1, 1:-1] > 0
        inner = er(7)
        if int(sum_(inner)) < 600:
            continue
        ring = (dilate_(f, np.ones((9, 9), np.uint8)) > 0) & ~full
        dark = float(mean_((gc[sl][ring] < 120))) if ring.any() else 0.0
        c, o = C_in[sl].astype(np.int16), out[sl].astype(np.int16)
        cw, ow = min3(c) >= 225, min3(o) >= 225
        had = inner & ~cw
        if log:
            say("CAND", (x, y, w, h), area, round(dark, 2), int(sum_(had)))
        if int(sum_(had)) < 60 or dark < 0.4:
            continue  # nothing was written in it, or it is not a bubble
        if float(mean_(((max3(c) - min3(c)) > 60)[inner])) > 0.35:
            continue  # filled with a colour: an eye, a sign - lettering in a bubble never covers that much
        same = max3(np.abs(c - o)) <= 30
        still = float(mean_(same[had]))  # how much of the Japanese is still there
        now = int(sum_((inner & ~ow)))
        wiped = still < 0.2 and now < max(25, 0.3 * int(sum_(had)))
        words = int(sum_((text_layer[sl][inner] > 0.3)))
        lettered = words > 40
        if not (lettered or wiped or still > 0.85):
            continue
        ov = np.bincount(lab_e[sl][full], minlength=len(st_e)); ov[0] = 0
        j = int(ov.argmax())
        best = 0.0
        for i in np.argsort(-ov)[:6]:  # the one shaped most like it (not the white sky behind)
            if ov[i] < 0.12 * area:
                break
            if st_e[i, 4] > 6 * area:
                continue
            bx_ = [int(v) for v in st_e[i, :4]]
            v_ = max(0, min(x + w, bx_[0] + bx_[2]) - max(x, bx_[0])) * max(0, min(y + h, bx_[1] + bx_[3]) - max(y, bx_[1]))
            v_ = v_ / max(1, w * h + bx_[2] * bx_[3] - v_) * min(1.0, 1.4 * float(st_e[i, 4]) / max(1, bx_[2] * bx_[3]))
            if v_ > best:
                best, j = v_, int(i)
        iou, let, it = 0.0, [], 0
        if ov[j] > 0 and st_e[j, 4] < 6 * area:
            ex, ey, ew_, eh = (int(v) for v in st_e[j, :4])
            em = (lab_e[ey:ey + eh, ex:ex + ew_] == j).astype(np.uint8)
            cn, _ = cv2.findContours(em, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            ef = np.zeros_like(em)
            cv2.drawContours(ef, cn, -1, 1, -1)
            ef = morph_(np.pad(ef, 12), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))[12:-12, 12:-12]
            iy = full[max(0, ey - y0):max(0, ey + eh - y0), max(0, ex - x0):max(0, ex + ew_ - x0)]
            cy, cx = max(ey, y0), max(ex, x0)
            it = int(sum_((ef[cy - ey:cy - ey + iy.shape[0], cx - ex:cx - ex + iy.shape[1]] > 0)[iy])) if iy.size else 0
            iou = it / max(1, area + int(sum_(ef)) - it)
            for i in np.unique(lab_ink[ey:ey + eh, ex:ex + ew_][ef > 0]):
                if i == 0:
                    continue
                lx, ly, lw, lh, la = (int(v) for v in st_ink[i, :5])
                if la < 5 or lw > 0.95 * ew_ or lh > 0.6 * eh or lx < ex or ly < ey or lx + lw > ex + ew_ or ly + lh > ey + eh:
                    continue
                if float(mean_((ef[ly - ey:ly - ey + lh, lx - ex:lx - ex + lw] > 0)[lab_ink[ly:ly + lh, lx:lx + lw] == i])) >= 0.97:
                    let.append(int(i))
            if iou >= 0.6 and 1 <= len(let) <= 12:  # a letter squeezed in close to the outline: the white of the English bubble does not run round it, but it lies inside this page's bubble
                hl_ = [int(st_ink[i, 3]) for i in let if st_ink[i, 3] >= 9 and st_ink[i, 4] >= 25]
                if hl_:
                    ml_ = float(np.median(hl_))
                    fs_ = dilate_(morph_(f, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))), np.ones((3, 3), np.uint8)) > 0  # (old lettering that touches the outline bites a piece out of the shape)
                    for i in np.tile(np.unique(lab_ink[max(y, 0):y + h, max(x, 0):x + w][m0]), 4):  # (several rounds: a letter can be next to one that was only just taken in)
                        lx, ly, lw, lh, la = (int(v) for v in st_ink[i, :5])
                        if i and any(t[0] == "sfx" and t[1] >= 0.3 and t[2] <= lx + lw / 2 <= t[2] + t[4] and t[3] <= ly + lh / 2 <= t[3] + t[5] and not _in_box(t[2:6], hits, 0.8) for t in hits or []):
                            continue  # a sound effect that reaches into the bubble
                        if i == 0 or int(i) in let or lw < 0.15 * lh or not (0.6 * ml_ <= lh <= 1.6 * ml_) or lw > 2.2 * ml_ or lx < x0 or ly < y0 or lx + lw > x1 or ly + lh > y1 or la < 25:
                            continue
                        q_ = lab_ink[ly:ly + lh, lx:lx + lw] == i
                        own_ = dilate_(((gc[sl] < 140) & ~inner).astype(np.uint8), np.ones((7, 7), np.uint8))[ly - y0:ly - y0 + lh, lx - x0:lx - x0 + lw] > 0
                        if not any(min(ly + lh, st_ink[j, 1] + st_ink[j, 3]) - max(ly, st_ink[j, 1]) >= 0.45 * lh and max(lx - st_ink[j, 0] - st_ink[j, 2], st_ink[j, 0] - lx - lw) <= 0.9 * ml_
                                   or min(lx + lw, st_ink[j, 0] + st_ink[j, 2]) - max(lx, st_ink[j, 0]) >= 0.45 * min(lw, st_ink[j, 2]) and max(ly - st_ink[j, 1] - st_ink[j, 3], st_ink[j, 1] - ly - lh) <= 0.9 * ml_ for j in let if st_ink[j, 3] >= 0.6 * ml_):
                            continue  # not next to a letter of the word
                        if la < 0.6 * float(np.median([st_ink[j, 4] for j in let if st_ink[j, 3] >= 9 and st_ink[j, 4] >= 25])) and float(mean_(own_[q_])) > 0.6:  # a bit of the outline: this page has it at the same place
                            continue
                        if float(mean_(fs_[ly - y0:ly - y0 + lh, lx - x0:lx - x0 + lw][q_])) >= 0.97 and float(mean_(((min3(c) >= 225) | (max3(c) - min3(c) > 60) | had)[ly - y0:ly - y0 + lh, lx - x0:lx - x0 + lw][q_])) >= 0.7:
                            let.append(int(i))
            if iou < 0.4 and len(let) > 40:  # the English white runs on into other places: only what stands at this bubble
                fn9_ = dilate_(f, np.ones((13, 13), np.uint8)) > 0
                def nb9_(i):
                    a_, b_ = int(st_ink[i, 0] + st_ink[i, 2] // 2) - x0, int(st_ink[i, 1] + st_ink[i, 3] // 2) - y0
                    return 0 <= b_ < fn9_.shape[0] and 0 <= a_ < fn9_.shape[1] and bool(fn9_[b_, a_])
                let = [i for i in let if nb9_(i)]
            let = no_drawing(let, st_ink, lab_ink, gc, hits)
            tall_ = [i for i in let if st_ink[i, 3] >= 9 and st_ink[i, 4] >= 25]
            if len(tall_) >= 4:  # whole words: a letter close beside one of these, on white, belongs to the word even where the bubble's shape was cut short
                mh_ = float(np.median([st_ink[i, 3] for i in tall_]))
                have_ = set(let)
                col_ = [st_ink[i] for i in tall_ if st_ink[i, 4] >= 0.25 * np.median([st_ink[j, 4] for j in tall_])]  # one letter under the other: the word runs on downwards (or upwards)
                down_ = len(col_) >= 4 and sum(1 for a_ in col_ for b_ in col_ if a_[1] < b_[1] and min(a_[1] + a_[3], b_[1] + b_[3]) - b_[1] > 0.5 * mh_) == 0
                mw_ = float(np.median([q_[2] for q_ in col_])) if col_ else 0.0
                ar_ = (slice(max(0, ey - (int(2 * mh_) if down_ else 0)), ey + eh + (int(2 * mh_) if down_ else 0)), slice(max(0, ex - int(3 * mh_)), ex + ew_ + int(3 * mh_)))
                cd_ = [int(i) for i in np.unique(lab_ink[ar_]) if i and int(i) not in have_ and 0.6 * mh_ <= st_ink[i, 3] <= (1.5 if st_ink[i, 2] > 0.3 * st_ink[i, 3] else 1.12) * mh_ and st_ink[i, 2] <= 3 * mh_ and st_ink[i, 4] >= max(25, 0.2 * st_ink[i, 2] * st_ink[i, 3])]
                add_ = True
                while add_ and cd_:
                    add_ = False
                    for i in list(cd_):
                        q_ = st_ink[i]
                        if not any(min(q_[1] + q_[3], st_ink[j, 1] + st_ink[j, 3]) - max(q_[1], st_ink[j, 1]) >= 0.7 * min(q_[3], st_ink[j, 3]) and max(q_[0] - st_ink[j, 0] - st_ink[j, 2], st_ink[j, 0] - q_[0] - q_[2]) <= 0.35 * mh_ for j in tall_) \
                                and not (down_ and 0.6 * mw_ <= q_[2] <= 1.6 * mw_ and any(min(q_[0] + q_[2], b_[0] + b_[2]) - max(q_[0], b_[0]) >= 0.6 * min(q_[2], b_[2]) and max(q_[1] - b_[1] - b_[3], b_[1] - q_[1] - q_[3]) <= 0.45 * mh_ for b_ in col_)):
                            continue
                        w_z = (slice(max(0, int(q_[1]) - 4), int(q_[1] + q_[3]) + 4), slice(max(0, int(q_[0]) - 4), int(q_[0] + q_[2]) + 4))
                        cm_ = (lab_ink[w_z] == i).astype(np.uint8)
                        rg_ = (dilate_(cm_, np.ones((7, 7), np.uint8)) > 0) & (dilate_(cm_, np.ones((5, 5), np.uint8)) == 0)
                        rg_ &= ~(dilate_(np.isin(lab_ink[w_z], let + cd_).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                        if log:
                            say('WORD+', "", q_[:4].tolist(), int(sum_(rg_)), round(float(mean_((ge[w_z][rg_] >= 200))), 2) if rg_.any() else None)
                        if rg_.any() and float(mean_((ge[w_z][rg_] >= 200))) >= 0.7:
                            let.append(i); tall_.append(i); cd_.remove(i); add_ = True
        bub = any(q[0] == "bubble" and q[1] >= 0.3 and max(0, min(x + w, q[2] + q[4]) - max(x, q[2])) * max(0, min(y + h, q[3] + q[5]) - max(y, q[3])) >= 0.6 * max(w * h, q[4] * q[5]) for q in hits or [])
        big = [i for i in let if st_ink[i, 3] >= 9 and st_ink[i, 4] >= 25]
        if len(big) >= 4:  # flecks of the drawing beside the words are not part of them
            mh_ = float(np.median([st_ink[i, 3] for i in big]))
            bg_ = [st_ink[i] for i in big if st_ink[i, 3] >= 0.55 * mh_]
            nr_ = lambda q: any(max(q[0] - b[0] - b[2], b[0] - q[0] - q[2]) <= 1.1 * mh_ and max(q[1] - b[1] - b[3], b[1] - q[1] - q[3]) <= 1.6 * mh_ for b in bg_)
            for _ in range(4):  # "--" or "...": a mark next to a mark that belongs to the words belongs to them too
                nw_ = [st_ink[i] for i in let if st_ink[i, 3] < 0.55 * mh_ and st_ink[i, 4] >= 12 and not any(st_ink[i] is b or (st_ink[i] == b).all() for b in bg_) and nr_(st_ink[i])]
                if not nw_:
                    break
                bg_ += nw_
            dt_ = [i for i in let if 5 <= st_ink[i, 2] <= 0.5 * mh_ and 5 <= st_ink[i, 3] <= 0.5 * mh_ and max(st_ink[i, 2], st_ink[i, 3]) <= 1.6 * min(st_ink[i, 2], st_ink[i, 3])]
            dots_ = {i for i in dt_ if sum(1 for j in dt_ if abs(st_ink[j, 1] - st_ink[i, 1]) <= 3 and abs(st_ink[j, 2] - st_ink[i, 2]) <= 3 and abs(st_ink[j, 0] - st_ink[i, 0]) <= 1.6 * mh_) >= 3}  # "..." on a line of its own, well above the words
            let = [i for i in let if st_ink[i, 3] >= 0.55 * mh_ or i in dots_ or nr_(st_ink[i])]
            gm_ = np.zeros((int(max(st_ink[i, 1] + st_ink[i, 3] for i in let)) - ey + 1, int(max(st_ink[i, 0] + st_ink[i, 2] for i in let)) - ex + 1), np.uint8)
            for i in let:
                gm_[st_ink[i, 1] - ey:st_ink[i, 1] - ey + st_ink[i, 3], st_ink[i, 0] - ex:st_ink[i, 0] - ex + st_ink[i, 2]] = 1
            kg_ = int(1.7 * mh_) | 1
            ng_, lg_ = labels_(dilate_(gm_, np.ones((kg_, kg_), np.uint8)))
            if ng_ > 2:
                of_ = {i: int(lg_[st_ink[i, 1] - ey + st_ink[i, 3] // 2, st_ink[i, 0] - ex + st_ink[i, 2] // 2]) for i in let}
                def in_(i):
                    cy_, cx_ = int(st_ink[i, 1] + st_ink[i, 3] // 2) - y0, int(st_ink[i, 0] + st_ink[i, 2] // 2) - x0
                    return 0 <= cy_ < full.shape[0] and 0 <= cx_ < full.shape[1] and bool(full[cy_, cx_])
                sh_ = {g_: float(np.mean([in_(i) for i in let if of_[i] == g_])) for g_ in set(of_.values())}
                if max(sh_.values()) > 0.5:
                    let = [i for i in let if sh_[of_[i]] > 0.2]
            big = [i for i in let if st_ink[i, 3] >= 9 and st_ink[i, 4] >= 25]
        mixed = False
        if lettered and bub:  # pieces of the old lettering that are still standing beside the new words
            tl_ = text_layer[sl] > 0.004
            no_, lo_, so_, _ = components_((full & (min3(o) < 225)).astype(np.uint8), connectivity=8)
            eink = dilate_((ge[sl] < 170).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            rim_ = full & ~er(5)
            z_ = np.zeros(full.shape, bool)
            for i in range(1, no_):
                q = lo_ == i
                if so_[i, 4] >= 60 and float(mean_(rim_[q])) < 0.3 and 0.05 < float(mean_(tl_[q])) < 0.9 and float(mean_(same[q])) > 0.9 and float(mean_(eink[q])) < 0.8:
                    mixed = True  # words and old lettering run into each other: set anew
                if so_[i, 4] >= 5 and float(mean_(rim_[q])) < 0.2 and float(mean_(tl_[q])) < 0.25 and float(mean_(same[q])) > 0.6 and float(mean_(eink[q])) < 0.85 \
                        and any(t[0] == "bubble" and t[1] >= 0.3 and t[2] - 6 <= x0 + so_[i, 0] + so_[i, 2] / 2 <= t[2] + t[4] + 6 and t[3] - 6 <= y0 + so_[i, 1] + so_[i, 3] / 2 <= t[3] + t[5] + 6 for t in hits):
                    z_ |= q
            if log and no_ > 1:
                say("OLD", "", (x, y, w, h), [(so_[i].tolist(), round(float(mean_(rim_[lo_ == i])), 2), round(float(mean_(tl_[lo_ == i])), 2), round(float(mean_(same[lo_ == i])), 2), round(float(mean_(eink[lo_ == i])), 2)) for i in range(1, no_) if so_[i, 4] >= 12 and mean_(tl_[lo_ == i]) < 0.9])
            if z_.any():
                z_ = (dilate_(z_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & full & (text_layer[sl] <= 0.004)
                out[sl][z_] = np.median(C_in[sl][inner & cw], axis=0).astype(np.uint8) if (inner & cw).any() else 255
        mine = False
        if bub and let and it >= 0.2 * area:
            bi = lambda a_: (lambda i_: i_ / max(1, a_[2] * a_[3] + ew_ * eh - i_))(max(0, min(a_[0] + a_[2], ex + ew_) - max(a_[0], ex)) * max(0, min(a_[1] + a_[3], ey + eh) - max(a_[1], ey)))
            me = bi((x, y, w, h))
            mine = me >= 0.12 and all(bi(q[2:6]) <= me * 1.25 for q in hits if q[0] == "bubble" and q[1] >= 0.4
                                     and max(0, min(x + w, q[2] + q[4]) - max(x, q[2])) * max(0, min(y + h, q[3] + q[5]) - max(y, q[3])) < 0.8 * q[4] * q[5])  # (a box cut off by the edge of the finder's view is this same bubble)
        open9_ = False
        if bub and not mine and len(big) >= 4 and iou < 0.4 and it >= 0.9 * area:  # the English bubble is open to the margin (the scan ends there), but every word of it lies in this bubble and in no other
            fd_ = dilate_(f, np.ones((9, 9), np.uint8)) > 0
            def own_(i):
                a_, b_ = int(st_ink[i, 0]) - x0, int(st_ink[i, 1]) - y0
                q = fd_[max(0, b_):max(0, b_ + int(st_ink[i, 3])), max(0, a_):max(0, a_ + int(st_ink[i, 2]))]
                return a_ >= 0 and b_ >= 0 and q.size == int(st_ink[i, 3]) * int(st_ink[i, 2]) and bool(q.all())
            mine = all(own_(i) for i in big) and not any(q[0] == "bubble" and q[1] >= 0.4 and max(0, min(x + w, q[2] + q[4]) - max(x, q[2])) * max(0, min(y + h, q[3] + q[5]) - max(y, q[3])) < 0.8 * q[4] * q[5]
                                                         and any(q[2] <= st_ink[i, 0] + st_ink[i, 2] / 2 <= q[2] + q[4] and q[3] <= st_ink[i, 1] + st_ink[i, 3] / 2 <= q[3] + q[5] for i in big) for q in hits)
            open9_ = mine
        if log:
            say("SHAPE", "", (x, y, w, h), "lettered" if lettered else "wiped" if wiped else "still", "fill", round(fillr, 2), "bub", bub, "iou", round(iou, 2), "share", round(it / max(1, area), 2), "mine", mine, "letters", len(let))
        if lettered:
            if not ((iou >= 0.8 and area <= 0.02 * H * W and not hits) or (bub and iou >= 0.3) or mine) or not big:
                continue
            ck = ((gc[sl] < 140) & full).astype(np.uint8)
            ckd = dilate_(ck, np.ones((5, 5), np.uint8)) > 0
            _, ckl = labels_(ck, connectivity=8)
            keep_ = []
            tz_ = np.zeros(full.shape, bool)  # where the old words stand: a dot of theirs under an English dot makes neither of them drawing
            for q_ in hits or []:
                if q_[0] in ("text", "sfx") and q_[1] >= 0.3:
                    tz_[max(0, q_[3] - 6 - y0):max(0, q_[3] + q_[5] + 6 - y0), max(0, q_[2] - 6 - x0):max(0, q_[2] + q_[4] + 6 - x0)] = True
            for i in let:  # sweat, motion lines ... that both pages have are drawing, not letters
                lx, ly, lw, lh = (int(v) for v in st_ink[i, :4])
                q = np.zeros(full.shape, np.uint8)
                yy, xx = nonzero_(lab_ink[ly:ly + lh, lx:lx + lw] == i)
                yy, xx = yy + ly - y0, xx + lx - x0
                k_ = (yy >= 0) & (yy < q.shape[0]) & (xx >= 0) & (xx < q.shape[1])
                yy, xx = yy[k_], xx[k_]
                inword_ = lh >= 9 and any(j != i and 0.6 * lh <= st_ink[j, 3] <= 1.7 * lh and min(ly + lh, st_ink[j, 1] + st_ink[j, 3]) - max(ly, st_ink[j, 1]) >= 0.7 * lh and max(lx - st_ink[j, 0] - st_ink[j, 2], st_ink[j, 0] - lx - lw) <= 0.35 * lh for j in let)  # it stands in a word
                inword_ = inword_ or lh >= 9 and any(j != i and abs(st_ink[j, 1] - ly) <= 4 and abs(st_ink[j, 3] - lh) <= 0.12 * lh + 1 and abs(st_ink[j, 2] - lw) <= 0.2 * lw + 1 and abs(st_ink[j, 0] - lx) <= 4 * lw + 6 for j in let)  # "!!": two of a kind
                if len(yy) and not inword_ and float(mean_(ckd[yy, xx])) > 0.9 and float(mean_(tz_[yy, xx])) < 0.6:
                    q[yy, xx] = 1
                    ids_ = np.unique(ckl[max(0, yy.min() - 2):yy.max() + 3, max(0, xx.min() - 2):xx.max() + 3])
                    m_ = np.isin(ckl, ids_[ids_ > 0])
                    if float(mean_((dilate_(q, np.ones((5, 5), np.uint8)) > 0)[m_])) > 0.9:
                        continue
                keep_.append(i)
            let = keep_
            big = [i for i in let if st_ink[i, 3] >= 9 and st_ink[i, 4] >= 25]
            if not big:
                continue
            lt = text_layer[sl] * full
            lw9_ = (slice(max(0, y0 - 60), min(H, y1 + 60)), slice(max(0, x0 - 60), min(W, x1 + 60)))  # letters that stick out of a shape that was cut short are there all the same
            _, lx_ = labels_((text_layer[lw9_] > 0.004).astype(np.uint8), connectivity=8)
            fx_ = np.zeros(lx_.shape, bool)
            fx_[y0 - lw9_[0].start:y0 - lw9_[0].start + full.shape[0], x0 - lw9_[1].start:x0 - lw9_[1].start + full.shape[1]] = full
            ix_ = np.unique(lx_[fx_])
            lt_ = text_layer[lw9_] * np.isin(lx_, ix_[ix_ > 0])
            n_got = labels_((lt_ > 0.35).astype(np.uint8), connectivity=8)[0] - 1
            ink_got = float(sum_(lt_))
            qx0, qy0 = max(0, min(st_ink[i, 0] for i in let) - 2), max(0, min(st_ink[i, 1] for i in let) - 2)
            qs = (slice(qy0, max(st_ink[i, 1] + st_ink[i, 3] for i in let) + 2), slice(qx0, max(st_ink[i, 0] + st_ink[i, 2] for i in let) + 2))
            _, qa = _words_box(let, alpha, ge, st_ink, lab_ink)
            n_exp, ink_exp = labels_((qa > 0.35).astype(np.uint8), connectivity=8)[0] - 1, float(sum_(qa))
            less = n_got < n_exp and ink_got < 0.996 * ink_exp
            if less:  # (a letter a little apart from the ones that touch the shape)
                _, lx_ = labels_(dilate_((text_layer[lw9_] > 0.004).astype(np.uint8), np.ones((25, 25), np.uint8)))
                ix_ = np.unique(lx_[fx_ & (text_layer[lw9_] > 0.004)])
                l2_ = text_layer[lw9_] * np.isin(lx_, ix_[ix_ > 0])
                if labels_((l2_ > 0.35).astype(np.uint8), connectivity=8)[0] - 1 == n_exp and 0.97 * ink_exp <= float(sum_(l2_)) <= 1.05 * ink_exp:
                    lt_, n_got, ink_got, less = l2_, n_exp, float(sum_(l2_)), False
            if not less and ink_got < 0.97 * ink_exp:  # smaller lettering, or a letter gone? Compare with the English words at the size they were laid down
                best = (-1.0, 1.0, 0.0)
                lp = np.pad(lt_, 6).astype(np.float32)
                ll_ = float(sum_((lp * lp)))
                for sc_ in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6):
                    a_ = qa.astype(np.float32) if sc_ == 1.0 else cv2.resize(qa, None, fx=sc_, fy=sc_, interpolation=cv2.INTER_AREA).astype(np.float32)
                    if a_.shape[0] <= lp.shape[0] and a_.shape[1] <= lp.shape[1]:
                        aa_, mx_ = max(1e-3, float(sum_((a_ * a_)))), float(cv2.matchTemplate(lp, a_, cv2.TM_CCORR).max())
                        best = max(best, (mx_ / max(1e-3, (aa_ * ll_) ** 0.5), sc_, mx_ / aa_))  # the size at which the two are most alike
                less = best[2] < 0.97 and ink_got < 0.97 * best[1] ** 2 * ink_exp or best[2] < 0.91 or best[1] <= 0.75 and iou >= 0.75  # (much smaller than it need be in a bubble of the same shape)
                if log:
                    say("SIZE", "", (x, y, w, h), [round(v_, 3) for v_ in best], less)
            if not less and n_exp >= 4 and iou >= 0.6:  # a mark that is not there (an apostrophe, a dot): the words laid over the placed ones where they fit best
                lp_ = np.pad(lt_, 6).astype(np.float32)
                if qa.shape[0] <= lp_.shape[0] and qa.shape[1] <= lp_.shape[1]:
                    mt_ = cv2.matchTemplate(lp_, qa.astype(np.float32), cv2.TM_CCORR)
                    _, v_, _, pt_ = cv2.minMaxLoc(mt_)
                    if v_ > 0.93 * float(sum_((qa * qa))):
                        w9_ = dilate_(lp_[pt_[1]:pt_[1] + qa.shape[0], pt_[0]:pt_[0] + qa.shape[1]], np.ones((3, 3), np.uint8))
                        nm_, lm_, sm_, _ = components_((qa > 0.35).astype(np.uint8), connectivity=8)
                        less = any(sm_[k_, 4] >= 8 and float(mean_((w9_[lm_ == k_] < 0.15))) > 0.6 for k_ in range(1, nm_))
            vis = lt > 0.6  # do the words really show on the page?
            if mixed or (vis.any() and float(mean_((min3(o) < 150)[vis])) < 0.85):
                less = True
            more_ = n_got > n_exp + 3 and ink_got > 1.12 * ink_exp and iou >= 0.7
            more_ = more_ or n_got > n_exp and iou >= 0.85 and n_exp >= 4 and 1.03 * ink_exp < ink_got < 1.6 * ink_exp  # a mark of something else among the words
            if more_ and not less:  # letters that were cut loose from the outline may lack a piece: what stands there already is the better word
                for i in big:
                    a_, b_, w_, h_ = (int(v) for v in st_ink[i, :4])
                    z_ = lab_ink[max(0, b_ - 1):b_ + h_ + 1, max(0, a_ - 1):a_ + w_ + 1]
                    t_ = dilate_((z_ == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    if (t_ & (z_ > 0) & (z_ != i)).any():
                        more_ = False
            if more_ and not less and n_got > n_exp:  # what is there and was not found on the English page: letters of the same size? Then it is the count that is wrong, not the bubble
                hx_ = [int(st_ink[i, 3]) for i in big]
                nx_, _, sx_, _ = components_((lt_ > 0.35).astype(np.uint8), connectivity=8)
                if hx_ and ink_got - ink_exp > 0.6 * float(np.median([st_ink[i, 4] for i in big])) and sum(max(1, round(sx_[k_, 3] / float(np.median(hx_)))) for k_ in range(1, nx_) if 0.6 * np.median(hx_) <= sx_[k_, 3] <= 3.2 * np.median(hx_) and sx_[k_, 2] <= 2 * np.median(hx_) and sx_[k_, 4] >= 0.5 * np.median([st_ink[i, 4] for i in big]) and sx_[k_, 2] >= 0.3 * np.median(hx_)) > sum(1 for v_ in hx_ if 0.6 * np.median(hx_) <= v_ <= 1.6 * np.median(hx_)):
                    more_ = False
            if log:
                say('LET', [st_ink[i, :4].tolist() for i in let])
                say("LESS", less, more_, mixed, n_got, n_exp, ink_got, ink_exp)
                say("WHOLE?", "", (x, y, w, h), "iou", round(iou, 2), "bub", bub, "letters", n_got, "of", n_exp, "ink", round(ink_got / max(1.0, ink_exp), 3))
            if iou < 0.6 and (n_got > n_exp and ink_got > 1.05 * ink_exp or iou < 0.4 and n_got >= n_exp and ink_got > 0.93 * ink_exp):  # more words stand there already than were found on the English page: those stay
                less = more_ = False
            if not (less or more_):
                made.append((x, y, w, h))  # checked: every letter is there
                seen[sl][full] = True
                continue
        sure = bub or wiped if hits else (wiped or (len(big) >= 3 and iou >= 0.75 and dark >= 0.5))  # white with a drawing in it is not a text box
        okb = lettered or sure and len(big) >= 1 and (iou >= 0.6 or (iou >= 0.4 and (bub or wiped)) or (wiped and iou >= 0.15) or mine)
        if log:
            say("RESCUE?", "", (x, y, w, h), "wiped" if wiped else "still", "dark", round(dark, 2), "iou", round(iou, 2), "bub", bub, "letters", len(let), len(big))
        if lettered and it > 0 and iou >= 0.4:  # letters joined to the outline or to each other: those found are not the words, and what stands there stays
            in_ = (erode_(np.pad(ef, 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0) & (ge[ey:ey + eh, ex:ex + ew_] < 110)
            if in_.any() and float(mean_(np.isin(lab_ink[ey:ey + eh, ex:ex + ew_][in_], let))) < 0.5:
                continue
        if okb and not lettered:  # coloured old lettering that runs out over the bubble's outline into the drawing cannot be taken off cleanly
            sc_ = (max3(c) - min3(c)) > 70
            if int(sum_((sc_ & inner))) > 400:
                mc_ = np.median(c[sc_ & inner], axis=0)
                P9 = 40
                w9_ = (slice(max(0, y0 - P9), min(H, y1 + P9)), slice(max(0, x0 - P9), min(W, x1 + P9)))
                nc_ = (max3(np.abs(C_in[w9_].astype(np.int16) - mc_)) <= 60).astype(np.uint8)
                f9_ = np.zeros(nc_.shape, bool)
                f9_[y0 - w9_[0].start:y0 - w9_[0].start + full.shape[0], x0 - w9_[1].start:x0 - w9_[1].start + full.shape[1]] = dilate_(f, np.ones((13, 13), np.uint8)) > 0
                _, l9_ = labels_(nc_, connectivity=8)
                i9_ = np.unique(l9_[f9_ & (nc_ > 0)])
                on_ = np.isin(l9_, i9_[i9_ > 0])
                t9_ = np.zeros(nc_.shape, bool)  # (only where the finder sees the words: drawing in the same colour does not count)
                for q in hits or []:
                    if q[0] in ("text", "sfx") and q[1] >= 0.4 and _in_box(q[2:6], [("bubble", 1.0, x - 30, y - 10, w + 60, h + 20)], 0.9):
                        t9_[max(0, q[3] - w9_[0].start):max(0, q[3] + q[5] - w9_[0].start), max(0, q[2] - w9_[1].start):max(0, q[2] + q[4] - w9_[1].start)] = True
                on_ &= t9_
                if float(sum_((on_ & ~f9_))) > 0.05 * float(sum_(on_)) and float(mean_((max3(np.abs(c - mc_)) <= 60)[sc_ & inner])) > 0.5:
                    if log:
                        say("RUNOUT", "", (x, y, w, h), int(sum_((on_ & ~f9_))), int(sum_(on_)))
                    okb = False
        if okb and not lettered and sum(int(st_ink[i, 4]) for i in let) < 0.1 * int(sum_((had & (gc[sl] < 170)))) and int(sum_(had)) > 1500:  # a few thin lines in the place of big lettering: those are no words
            okb = False
        if okb and not lettered and it > 0:  # do the letters found make up the lettering of the English bubble? (hollow letters joined to the outline do not come out whole)
            in_ = (erode_(np.pad(ef, 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0) & (ge[ey:ey + eh, ex:ex + ew_] < 110)
            if open9_:
                fi_ = np.zeros(in_.shape, bool)
                er9_ = er(15)
                fi_[cy - ey:cy - ey + iy.shape[0], cx - ex:cx - ex + iy.shape[1]] = er9_[max(0, ey - y0):max(0, ey + eh - y0), max(0, ex - x0):max(0, ex + ew_ - x0)]
                in_ &= fi_
            cv_ = float(mean_(np.isin(lab_ink[ey:ey + eh, ex:ex + ew_][in_], let)) if in_.any() else 1.0)
            if log:
                say("NEARL", "", [st_ink[i].tolist() for i in np.unique(lab_ink[max(0, ey - 60):ey + eh + 60, max(0, ex - 60):ex + ew_ + 60]) if i and i not in let and st_ink[i, 4] > 300][:12], "LET", [st_ink[i, :4].tolist() for i in let][:12])
                say("COVER", "", (x, y, w, h), round(cv_, 2), len(let))
            if cv_ < 0.6:
                okb = False
            bl_ = [st_ink[i] for i in big]
            if okb and 2 <= len(bl_) <= 9:  # a short word with one letter that is joined to the outline, or cut off by the edge of the page: better the old word than one with a letter missing
                mh_, ma_ = float(np.median([q[3] for q in bl_])), float(np.median([q[4] for q in bl_]))
                tk_ = lambda m_: float(cv2.distanceTransform(np.pad(m_.astype(np.uint8), 1), cv2.DIST_L2, 3).max())
                mt_ = float(np.median([tk_(lab_ink[q[1]:q[1] + q[3], q[0]:q[0] + q[2]] == i) for i, q in zip(big, bl_)]))
                z9_ = (slice(max(0, min(int(q[1]) for q in bl_) - int(mh_)), max(int(q[1] + q[3]) for q in bl_) + int(mh_)), slice(max(0, min(int(q[0]) for q in bl_) - int(mh_)), max(int(q[0] + q[2]) for q in bl_) + int(mh_)))
                for i in np.unique(lab_ink[z9_]):
                    q = st_ink[i]
                    if i and i not in let and 0.6 * mh_ <= q[3] <= 1.6 * mh_ and q[2] <= 1.6 * mh_ and q[4] >= 0.4 * ma_ and (q[0] <= 2 or q[0] + q[2] >= W - 2) and any(max(q[0] - b[0] - b[2], b[0] - q[0] - q[2]) <= 0.5 * mh_ and min(q[1] + q[3], b[1] + b[3]) - max(q[1], b[1]) >= 0.5 * mh_ for b in bl_):
                        okb = False
                        if log:
                            say("CUTL edge", "", (x, y, w, h), q[:5].tolist())
                nb_, lb9_, sb_, _ = components_((in_ & ~np.isin(lab_ink[ey:ey + eh, ex:ex + ew_], let)).astype(np.uint8), connectivity=8)
                for i in range(1, nb_):
                    q = sb_[i]
                    if q[4] >= 0.3 * ma_ and q[3] <= 1.6 * mh_ and q[2] <= 1.8 * mh_ and 0.7 * mt_ <= tk_(lb9_[q[1]:q[1] + q[3], q[0]:q[0] + q[2]] == i) <= 1.5 * mt_ \
                            and any(max(q[0] + ex - b[0] - b[2], b[0] - q[0] - ex - q[2]) <= 0.6 * mh_ and max(q[1] + ey - b[1] - b[3], b[1] - q[1] - ey - q[3]) <= 0.6 * mh_ for b in bl_):
                        okb = False
                        if log:
                            say("CUTL outline", "", (x, y, w, h), (int(q[0]) + ex, int(q[1]) + ey, int(q[2]), int(q[3]), int(q[4])))
        ink_c = had & (gc[sl] < 130)
        fit = None
        line = np.zeros(full.shape, bool)
        if okb:
            lx0, ly0 = min(st_ink[i, 0] for i in let), min(st_ink[i, 1] for i in let)
            lx1, ly1 = max(st_ink[i, 0] + st_ink[i, 2] for i in let), max(st_ink[i, 1] + st_ink[i, 3] for i in let)
            es, al = _words_box(let, alpha, ge, st_ink, lab_ink)
            lm = np.isin(lab_ink[es], let).astype(np.uint8)
            ec = np.zeros(full.shape, bool)
            yy, xx = nonzero_(lm)
            yy, xx = yy + es[0].start - y0, xx + es[1].start - x0
            k_ = (yy >= 0) & (yy < ec.shape[0]) & (xx >= 0) & (xx < ec.shape[1])
            ec[yy[k_], xx[k_]] = True
            k3_ = np.ones((5, 5), np.uint8)
            drawn = min(float(mean_((dilate_(ec.astype(np.uint8), k3_) > 0)[ink_c])) if ink_c.any() else 0.0, float(mean_((dilate_(ink_c.astype(np.uint8), k3_) > 0)[ec])) if ec.any() else 0.0)
            if drawn > 0.75 and not lettered:  # a drawing, the same on both pages: it is not lettering
                if wiped:
                    out[sl][full] = C_in[sl][full]
                    text_layer[sl][full] = 0
                seen[sl][full] = True
                continue
            agree = float(sum_((ec & ink_c))) / max(1, int(sum_((ec | ink_c))))
            if not wiped and not lettered and agree > 0.35:
                continue
            if iou < 0.6 and not lettered:  # an old letter down in a tip that the measured shape leaves out
                nz_, lz9_, sz9_, _ = components_((~cw).astype(np.uint8), connectivity=8)
                for t in hits or []:
                    if t[0] not in ("text", "sfx") or t[1] < 0.4 or not _in_box(t[2:6], [("bubble", 1.0, x - 6, y - 6, w + 12, h + 12)], 0.95):
                        continue
                    tz = (slice(max(0, t[3] - y0), max(0, t[3] + t[5] - y0)), slice(max(0, t[2] - x0), max(0, t[2] + t[4] - x0)))
                    for i in np.unique(lz9_[tz]):
                        if i == 0 or sz9_[i, 4] < 12 or sz9_[i, 0] < tz[1].start - 6 or sz9_[i, 1] < tz[0].start - 6 or sz9_[i, 0] + sz9_[i, 2] > tz[1].stop + 6 or sz9_[i, 1] + sz9_[i, 3] > tz[0].stop + 6:
                            continue
                        q = lz9_ == i
                        if float(mean_(full[q])) > 0.95:
                            continue
                        full |= dilate_(q.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # (it touches nothing else, so all round it is paper)
                f = full.astype(np.uint8)
                inner = er(7)
            room = er(9).astype(np.uint8)
            if iou >= 0.6:  # lettering that touches the outline cuts pieces off the white: the English page's bubble shows its real shape
                ee = erode_(np.pad(ef, 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0
                f2 = full.copy()
                f2[cy - y0:cy - y0 + iy.shape[0], cx - x0:cx - x0 + iy.shape[1]] |= ee[cy - ey:cy - ey + iy.shape[0], cx - ex:cx - ex + iy.shape[1]]
                hu_ = np.zeros(full.shape, np.uint8)  # where the English bubble is bigger than this one, the drawing beside it stays: only white, or the old lettering itself, is added
                cv2.fillPoly(hu_, [cv2.convexHull(np.argwhere(full)[:, ::-1].astype(np.int32))], 1)
                hz_ = np.zeros(full.shape, bool)
                for q in hits or []:
                    if q[0] in ("text", "sfx") and q[1] >= 0.3:
                        hz_[max(0, q[3] - 4 - y0):max(0, q[3] + q[5] + 4 - y0), max(0, q[2] - 4 - x0):max(0, q[2] + q[4] + 4 - x0)] = True
                f2 &= (dilate_(hu_, np.ones((7, 7), np.uint8)) > 0) | cw | hz_
                lo9_ = [i for i in big if st_ink[i, 1] + st_ink[i, 3] > ey + eh or st_ink[i, 1] < ey]
                if lo9_:  # the word runs on past a shape that was cut short: the shape goes on with it
                    e9_ = np.zeros(full.shape, bool)
                    e9_[max(0, min(int(st_ink[i, 1]) for i in lo9_) - 14 - y0):max(0, max(int(st_ink[i, 1] + st_ink[i, 3]) for i in lo9_) + 10 - y0), max(0, min(int(st_ink[i, 0]) for i in lo9_) - 12 - x0):max(0, max(int(st_ink[i, 0] + st_ink[i, 2]) for i in lo9_) + 12 - x0)] = True
                    for q in hits or []:  # with the old words of that place
                        if q[0] in ("text", "sfx") and q[1] >= 0.3 and e9_[max(0, q[3] - y0):max(0, q[3] + q[5] - y0), max(0, q[2] - x0):max(0, q[2] + q[4] - x0)].any() and _in_box(q[2:6], [("bubble", 1.0, x - 20, y - 20, w + 40, h + 90)], 0.9):
                            e9_[max(0, q[3] + q[5] - 60 - y0):max(0, q[3] + q[5] + 4 - y0), max(0, q[2] - 4 - x0):max(0, q[2] + q[4] + 4 - x0)] = True
                    f2 |= e9_
                csat = (max3(c) - min3(c)) > 40
                nd_, ld_, sd_, _ = components_((~cw & ~csat & (gc[sl] < 170)).astype(np.uint8), connectivity=8)
                rimx = dilate_(f, np.ones((9, 9), np.uint8)) > 0
                rimx &= ~(erode_(np.pad(f2.astype(np.uint8), 1), np.ones((5, 5), np.uint8))[1:-1, 1:-1] > 0)
                m0_ = np.zeros(full.shape, bool)
                m0_[y - y0:y - y0 + h, x - x0:x - x0 + w] = m0
                m0_ |= erode_(morph_(np.pad(m0_.astype(np.uint8), 30), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)), np.ones((5, 5), np.uint8))[30:-30, 30:-30] > 0
                line = np.isin(ld_, [i for i in np.unique(ld_[rimx]) if i > 0 and (float(mean_(f2[ld_ == i])) < 0.5 or float(mean_(m0_[ld_ == i])) < 0.3)])  # the outline and drawing running in from outside
                if line.any():  # old lettering that touches the outline is not outline: the English page has no line there
                    lz_ = np.zeros(full.shape, bool)
                    for q in hits or []:
                        if q[0] in ("text", "sfx") and q[1] >= 0.3:
                            lz_[max(0, q[3] - 4 - y0):max(0, q[3] + q[5] + 4 - y0), max(0, q[2] - 4 - x0):max(0, q[2] + q[4] + 4 - x0)] = True
                    line &= ~lz_ | (dilate_(((ge[sl] < 170) & (dilate_(np.isin(lab_ink[sl], let).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0)
                _, lf_ = labels_((f2 & ~line).astype(np.uint8), connectivity=4)
                full = np.isin(lf_, np.unique(lf_[full & ~line])) & f2 & ~line  # never across the outline
                f = morph_(full.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                full = f > 0
                inner = er(7)
                room = er(5).astype(np.uint8)
            if os.environ.get("LT_ROOM"):
                cv2.imwrite(os.environ["LT_ROOM"] + "_%d_%d.png" % (x, y), np.hstack([room * 255, line.astype(np.uint8) * 255, full.astype(np.uint8) * 255, gc[sl], (al * 255).astype(np.uint8)[:0] if 0 else gc[sl]]))
            zy, zx = nonzero_(room)
            if len(zy):
                want = (float(zx.min() + zx.max() + 1) / 2, float(zy.min() + zy.max() + 1) / 2)
                if iou >= 0.6:  # same bubble on both pages: the words keep their place in it
                    want = (0.5 * want[0] + 0.5 * ((es[1].start + es[1].stop) / 2.0 - x0), 0.5 * want[1] + 0.5 * ((es[0].start + es[0].stop) / 2.0 - y0))
                fit = _fit_words(al, room, want, scales=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65) + ((0.6, 0.55) if lettered or wiped or mine else ()))
            if (fit is None or fit[3] < 0.7) and len(zy):  # a box of another shape: the words are set in other lines
                f2_ = _rewrap(al, room, (float(zx.min() + zx.max() + 1) / 2, float(zy.min() + zy.max() + 1) / 2), fit[3] + 0.1 if fit else 0.0)
                fit = f2_ if f2_ is not None else fit
            if fit is not None and fit[3] < 0.68 and not lettered and not wiped and not mine and iou < 0.6 and hits:
                fit = None  # the shape was measured too small: the pass that goes by the finder's box sets it at its proper size
        if fit is None:
            if lettered and ink_got < 0.8 * ink_exp and iou < 0.6 and less and len(big) >= 0.6 * len(let) and max(int(st_ink[i, 0] + st_ink[i, 2]) for i in let) - min(int(st_ink[i, 0]) for i in let) > 0.95 * w:  # a word cut off by a narrower bubble: whole or not at all
                m = full & any3((o != C_in[sl]))
                out[sl][m] = C_in[sl][m]
                text_layer[sl][m] = 0
                back.append((x, y, w, h, "the English words do not fit this bubble"))
                seen[sl][full] = True
            elif lettered:
                back.append((x, y, w, h, "check the words here: they do not fit this bubble"))
            elif wiped:  # never leave a bubble empty
                m = full
                out[sl][m] = C_in[sl][m]
                text_layer[sl][m] = 0
                back.append((x, y, w, h, "the English words do not fit this bubble" if okb else "no English words found for this bubble"))
                seen[sl][full] = True
            continue
        a2, py, px, _sc = fit
        paper = np.median(C_in[sl][inner & cw], axis=0) if (inner & cw).any() else np.array([255, 255, 255])
        nn, ln, sn, _ = components_((full & ~cw).astype(np.uint8), connectivity=8)
        rim = full & ~er(5)
        sat = (max3(c) - min3(c)) > 60
        wipe = full & ((max3(c) - min3(c)) > 18) if iou >= 0.6 else np.zeros(full.shape, bool)
        for i in range(1, nn):
            q = ln == i
            if float(mean_(rim[q])) < 0.3 or float(mean_(sat[q])) > 0.4:
                wipe |= q
            elif not (dilate_(q.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~full).any() and any(t[0] in ("text", "sfx") and t[1] >= 0.4 and t[2] - 6 <= sn[i, 0] + x0 and t[3] - 6 <= sn[i, 1] + y0
                                                                                                                      and sn[i, 0] + sn[i, 2] + x0 <= t[2] + t[4] + 6 and sn[i, 1] + sn[i, 3] + y0 <= t[3] + t[5] + 6 for t in hits or []):
                wipe |= q  # an old letter down in a narrow tip: it stands free of the outline
        if iou >= 0.6:
            wipe |= full & ~cw & ~line & erode_(np.pad(f, 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1].astype(bool)
        wipe = (dilate_(wipe.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & full & ((gc[sl] > 130) | inner | sat)
        lay = np.zeros(full.shape, np.float32)
        lay[py:py + a2.shape[0], px:px + a2.shape[1]] = a2
        boxes.append((x0, y0, x1 - x0, y1 - y0, 1.0, full))
        if lettered:  # the incomplete words go first
            wipe |= (dilate_((inner & ~ow & (max3(np.abs(c - o)) > 12)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & full
            wipe |= (dilate_((text_layer[sl] > 0.004).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & full
        if lettered or (iou < 0.6 and mine and not open9_):  # words of this bubble that had been laid down beside it, where the English page draws it wider, go away again
            ch = any3((out != C_in))
            ch[sl] &= ~(f > 0)
            for q in hits:  # the other bubbles keep theirs
                own = max(0, min(x + w, q[2] + q[4]) - max(x, q[2])) * max(0, min(y + h, q[3] + q[5]) - max(y, q[3])) >= 0.5 * q[4] * q[5]
                if q[0] == "bubble" and q[1] >= 0.4 and not own:
                    ch[max(0, q[3]):q[3] + q[5], max(0, q[2]):q[2] + q[4]] = False
            wz = (slice(max(0, ey - 60), ey + eh + 60), slice(max(0, ex - 60), ex + ew_ + 60))
            _, lz_ = labels_(dilate_(ch[wz].astype(np.uint8), np.ones((15, 15), np.uint8)))
            iz_ = np.unique(lz_[ey - wz[0].start:ey - wz[0].start + eh, ex - wz[1].start:ex - wz[1].start + ew_])
            ez = ch[wz] & np.isin(lz_, iz_[iz_ > 0])
            out[wz][ez] = C_in[wz][ez]
            text_layer[wz][ez] = 0
        out[sl][wipe] = paper.astype(np.uint8)
        m = lay > 0.004
        out[sl][m] = (paper[None, :] * (1.0 - lay[m][:, None])).astype(np.uint8)
        text_layer[sl][wipe | m] = lay[wipe | m]
        ln_ = (dilate_(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~full & ~m  # the outline as it was
        out[sl][ln_] = C_in[sl][ln_]
        text_layer[sl][ln_] = 0
        seen[sl][full] = True
        done += 1
        made.append((x, y, w, h))
        if log:
            say("RESCUED", "", (x, y, w, h), "scale", _sc)
    for x, y, w, h, fillr, m0 in boxes:
        if fillr < 0.45 or sum_(m0) > 0.02 * H * W:
            continue
        x0, y0, x1, y1 = max(0, x - 6), max(0, y - 6), min(W, x + w + 6), min(H, y + h + 6)
        z = np.zeros((y1 - y0, x1 - x0), np.uint8)
        z[y - y0:y - y0 + h, x - x0:x - x0 + w] = m0
        if int(sum_((text_layer[y0:y1, x0:x1][z > 0] > 0.3))) < 40:
            continue
        cq, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hz = cv2.fillPoly(np.zeros_like(z), [cv2.convexHull(np.concatenate(cq))], 1)
        if sum_(hz) <= 1.35 * sum_(z):  # the letters bit pieces out of the edge of the white
            cz = C_in[y0:y1, x0:x1].astype(np.int16)
            wall = (max3(cz) < 130) & (max3(cz) - min3(cz) <= 40)  # never across the black outline
            _, lw_ = labels_(((hz > 0) & ~wall).astype(np.uint8), connectivity=4)
            iw_ = np.unique(lw_[(z > 0) & ~wall])
            z = ((hz > 0) & np.isin(lw_, iw_[iw_ > 0])).astype(np.uint8)
        z = dilate_(z, np.ones((5, 5), np.uint8)) > 0
        c, o = C_in[y0:y1, x0:x1].astype(np.int16), out[y0:y1, x0:x1]
        sp = max3(c) - min3(c)
        sat = z & (sp > 35)
        left = sat & (max3(np.abs(c - o.astype(np.int16))) <= 30)
        gone = sat & ~left
        if int(sum_(gone)) < 40 or not left.any():
            continue
        hue = np.median(c[gone], axis=0)
        v_ = c - c.mean(axis=2, keepdims=True); hv = hue - mean_(hue)
        near = (v_ @ hv) >= 0.9 * np.linalg.norm(v_, axis=2) * np.linalg.norm(hv)  # the same colour, however light or dark
        left &= near
        nl, ll, sl_, _ = components_(left.astype(np.uint8), connectivity=8)
        for i in range(1, nl):
            if sl_[i, 4] > 0.5 * int(sum_(gone)):  # a piece of the drawing in the same colour
                left[ll == i] = False
        left = (dilate_(left.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & z & (sp > 14)
        t = text_layer[y0:y1, x0:x1]
        o[left] = (255.0 * (1.0 - t[left][:, None])).astype(np.uint8)
    return done, back, made


def _merge_boxes(hits, kind: str, low: float) -> list:
    """The finder looks at a page in overlapping pieces, so one bubble can come back several times or cut in two: put together again. [[x0, y0, x1, y1, score]]"""
    bs = [[q[2], q[3], q[2] + q[4], q[3] + q[5], q[1]] for q in sorted(hits or [], key=lambda t: -t[1]) if q[0] == kind and q[1] >= low and q[4] >= 24 and q[5] >= 24]
    again = True
    while again:
        again, res = False, []
        for b in bs:
            for c in res:
                ix, iy = min(b[2], c[2]) - max(b[0], c[0]), min(b[3], c[3]) - max(b[1], c[1])
                if ix > 0 and iy > 0 and ix * iy > 0.6 * min((b[2] - b[0]) * (b[3] - b[1]), (c[2] - c[0]) * (c[3] - c[1])):
                    c[0], c[1], c[2], c[3], c[4] = min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3]), max(b[4], c[4])
                    again = True
                    break
            else:
                res.append(list(b))
        bs = res
    return bs


def _words_alpha(es: tuple, let: list, alpha: np.ndarray, ge: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray) -> np.ndarray:
    """The letters `let` as an ink layer, with the faint marks that belong to them: on a small scan a thin I, an apostrophe or a dot is only grey and is not counted as ink."""
    hard = np.isin(lab_ink[es], let)
    m = dilate_(hard.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    hs = [int(st_ink[i, 3]) for i in let if st_ink[i, 4] >= 25]
    if len(hs) >= 3:
        mh = float(np.percentile(hs, 60))
        n, lb, st, _ = components_((ge[es] < 185).astype(np.uint8), connectivity=8)
        got = np.bincount(lb[m], minlength=n)
        whole_ = [int(st[i, 3]) for i in range(1, n) if got[i] > 0.1 * st[i, 4] and st[i, 4] >= 25 and st[i, 3] <= 3 * max(mh, 8) and st[i, 3] >= 0.6 * mh]
        if len(whole_) >= 3:  # (in small lettering only parts of a letter are solid ink: the height is that of the whole letters)
            mh = max(mh, float(np.percentile(whole_, 60)))
        other = np.bincount(lb[(lab_ink[es] > 0) & ~hard], minlength=n)
        bs = [st_ink[i] for i in let if st_ink[i, 3] >= 0.55 * mh]
        sl_ = {int(i) for i in let}
        ey, ex = es[0].start, es[1].start
        for i in range(1, n):
            x, y, w, h, a = (int(v) for v in st[i])
            if got[i] > 0.1 * a:  # a thin letter whose finer strokes are only grey: the whole of it
                if got[i] < 0.95 * a and h <= 1.4 * mh and w <= 14.0 * mh and other[i] < 0.25 * a:
                    m |= dilate_((lb == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                continue
            if (other[i] and w > 0.5 * mh) or a < 5 or h > 1.3 * mh or w > 0.8 * mh or a < 0.25 * w * h:
                continue
            q = (slice(max(0, y - 4), y + h + 4), slice(max(0, x - 4), x + w + 4))
            cm = (lb[q] == i).astype(np.uint8)
            rg = (dilate_(cm, np.ones((7, 7), np.uint8)) > 0) & (dilate_(cm, np.ones((3, 3), np.uint8)) == 0) & (lb[q] == 0)
            if int(ge[es][q][cm > 0].min()) > 165 or not rg.any():
                continue
            X, Y = x + ex, y + ey
            tight_ = any(min(Y + h, b[1] + b[3]) - max(Y, b[1]) > 0.6 * h and max(X - b[0] - b[2], b[0] - X - w) <= 0.35 * mh for b in bs)
            if float(mean_((ge[es][q][rg] >= 215))) < (0.45 if tight_ else 0.8):
                continue
            rr = int(0.5 * mh)  # a scratch of the drawing beside the words is no letter: nothing of the drawing may be near
            wd = (slice(max(0, Y - rr), Y + h + rr), slice(max(0, X - rr), X + w + rr))
            oth = np.unique(lab_ink[wd])
            if any(int(i_) not in sl_ and max(int(st_ink[i_, 2]), int(st_ink[i_, 3])) > 1.6 * mh for i_ in oth if i_):
                continue
            if any(min(Y + h, b[1] + b[3] + 0.2 * mh) - max(Y, b[1] - 0.2 * mh) > 0.6 * h and max(X - b[0] - b[2], b[0] - X - w) <= 0.8 * mh for b in bs):
                m |= dilate_((lb == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                bs.append((X, int(min(Y, max(b[1] for b in bs if abs(b[1] - Y) < 1.5 * mh) if any(abs(b[1] - Y) < 1.5 * mh for b in bs) else Y)), w, int(mh), a)) if h < 0.5 * mh else bs.append((X, Y, w, h, a))
    return (alpha[es] * m).astype(np.float32)


def give_back_art(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray, text_layer: np.ndarray, also=None, covered=None, placed=None) -> int:
    """Drawing that was changed along with a white panel (a bottle, a shell, leaves: their colour was gone): the English page has the very same lines there, so it is no lettering. It is
    put back exactly as it was."""
    H, W = out.shape[:2]
    c = C_in.astype(np.int16)
    ch = max3(np.abs(c - out)) > 24
    nonw = (min3(c) < 228)
    t = np.zeros((H, W), bool)
    for q in hits or []:
        if q[0] in ("text", "sfx") and q[1] >= 0.3:
            t[max(0, q[3] - 4):q[3] + q[5] + 4, max(0, q[2] - 4):q[2] + q[4] + 4] = True
    if placed is not None:  # words another step laid down on purpose
        t |= placed
    m0 = (ch & nonw & ~t).astype(np.uint8)
    if not m0.any():
        return 0
    n, lb, st, _ = components_(dilate_(m0, np.ones((9, 9), np.uint8)), connectivity=8)
    gc = cv2.cvtColor(C_in, cv2.COLOR_BGR2GRAY)
    k = np.ones((7, 7), np.uint8)
    done = 0
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 150:
            continue
        sl = (slice(max(0, y - 6), y + h + 6), slice(max(0, x - 6), x + w + 6))
        g = lb[sl] == i
        if float(mean_(t[sl][g])) > 0.15:
            continue
        d, e = g & nonw[sl] & (gc[sl] < 150), g & (ge[sl] < 150)
        if sum_(d) < 12 or sum_(e) < 12:
            continue
        a1 = float(mean_((dilate_(e.astype(np.uint8), k) > 0)[d]))
        a2 = float(mean_((dilate_((nonw[sl] & (gc[sl] < 190)).astype(np.uint8), k) > 0)[e]))
        lim = 0.75 if hits else 0.88
        if tracing() and a > 800:
            say("ART", "", (x, y, w, h), "agree", round(a1, 2), round(a2, 2))
        if a1 < lim or a2 < lim:
            continue
        f_ = c[sl][g & nonw[sl]]
        if len(f_) > 400 and float(mean_((np.abs(f_ - np.median(f_, axis=0)).max(axis=1) <= 26))) > 0.93:
            continue  # one flat colour: the ground the words stand on, no drawing
        z = g & ch[sl] | (g & (text_layer[sl] > 0.004))
        if covered is not None:  # before the words are centred: the English page's lines of this drawing go too, and no word may be moved onto it
            z |= dilate_((g & (nonw[sl] | (ge[sl] < 200))).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            z &= ~t[sl]
            covered[sl][dilate_(z.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = False
        if covered is None and (text_layer[sl][z] > 0.3).any():  # words lie on it: a letter stays on top, only the English page's own lines of the drawing go
            nt_, lt_, _, _ = components_((text_layer[sl] > 0.1).astype(np.uint8), connectivity=8)
            dk_ = dilate_((gc[sl] < 130).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            tot_ = np.maximum(1, np.bincount(lt_.ravel(), minlength=nt_))
            keep_ = np.bincount(lt_[dk_], minlength=nt_) / tot_ < 0.6
            keep_[0] = False
            kp_ = dilate_((keep_[lt_]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            la_ = np.where(kp_, text_layer[sl], 0.0)
            out[sl][z] = (C_in[sl][z] * (1.0 - la_[z][:, None])).astype(np.uint8)
            text_layer[sl][z] = la_[z]
            done += 1
            continue
        out[sl][z] = C_in[sl][z]
        if also is not None:
            also[sl][z] = C_in[sl][z]
        text_layer[sl][z] = 0
        done += 1
    return done


def _words_box(let: list, alpha: np.ndarray, ge: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray) -> tuple:
    """(place on the page, ink layer) of the letters `let` with the faint marks beside them, cut to size."""
    H, W = ge.shape
    hs = [int(st_ink[i, 3]) for i in let if st_ink[i, 4] >= 25] or [12]
    px = int(1.6 * float(np.percentile(hs, 60))) + 4
    y0, y1 = max(0, min(int(st_ink[i, 1]) for i in let) - 6), min(H, max(int(st_ink[i, 1] + st_ink[i, 3]) for i in let) + 6)
    x0, x1 = max(0, min(int(st_ink[i, 0]) for i in let) - px), min(W, max(int(st_ink[i, 0] + st_ink[i, 2]) for i in let) + px)
    a = _words_alpha((slice(y0, y1), slice(x0, x1)), let, alpha, ge, st_ink, lab_ink)
    ys, xs = nonzero_(a > 0.02)
    if not len(ys):
        return (slice(y0, y1), slice(x0, x1)), a
    p = (slice(max(0, ys.min() - 1), ys.max() + 2), slice(max(0, xs.min() - 1), xs.max() + 2))
    a = a[p].copy()
    return (slice(y0 + p[0].start, y0 + p[0].start + a.shape[0]), slice(x0 + p[1].start, x0 + p[1].start + a.shape[1])), a


def clear_remnants(out: np.ndarray, C_in: np.ndarray, hits, text_layer: np.ndarray, words=None) -> int:
    """Pieces of old black letters that a wipe left standing at the rim of a bubble: they stood on white, so they become white."""
    H, W = out.shape[:2]
    z = np.zeros((H, W), np.uint8)
    for q in hits or []:
        if q[0] in ("text", "sfx") and q[1] >= 0.3 and _in_box(q[2:6], hits, 0.7, 0.4):
            z[max(0, q[3] - 8):q[3] + q[5] + 8, max(0, q[2] - 8):q[2] + q[4] + 8] = 1
    if not z.any():
        return 0
    n_ = 0
    c_ = C_in.astype(np.int16)
    _, lw, sw, _ = components_(((max3(c_) < 130) & (max3(c_) - min3(c_) < 50)).astype(np.uint8), connectivity=8)
    inz = np.bincount(lw[z > 0], minlength=len(sw))  # how much of each dark piece lies inside the lettering's box: an outline runs on beyond it
    dn_ = ((max3(out) < 140) & ~((max3(c_) - min3(c_) > 50) & (max3(cv2.absdiff(C_in, out)) <= 30))).astype(np.uint8)  # (dark green or blue that has not changed is old ink)  new letters, wherever they stand now: what crosses an old letter belongs to the new one
    _, ln_, sn_, _ = components_(dn_, connectivity=8)
    ch_ = max3(cv2.absdiff(C_in, out)) > 60
    nw_ = np.bincount(ln_[ch_ & (dn_ > 0)], minlength=len(sn_)) / np.maximum(1, sn_[:, 4]) > 0.12  # (a letter may lie on old ink for the most part; a leftover has nothing new)
    nw_[0] = False
    nw_ = dilate_(nw_[ln_].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    words = nw_ if words is None else words | nw_
    stand9, C_out0 = {}, out.copy()
    for q in _merge_boxes(hits, "bubble", 0.4):
        sl = (slice(max(0, q[1]), q[3]), slice(max(0, q[0]), q[2]))
        c = C_in[sl].astype(np.int16)
        mx, mn = max3(c), min3(c)
        dark = (mx < 130) & (mx - mn < 50) & (z[sl] > 0)
        ch = max3(np.abs(c - out[sl].astype(np.int16))) > 30
        if not dark.any() or float(mean_(ch[dark])) < 0.7:
            continue  # its old words are still there on the whole
        n, lb, st, _ = components_(dark.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = (int(v) for v in st[i])
            if a < 8 or a > 8000 or w > 160 or h > 160:
                continue
            p = (slice(max(0, y - 6), y + h + 6), slice(max(0, x - 6), x + w + 6))
            cm = lb[p] == i
            w_ = int(np.bincount(lw[sl][p][cm]).argmax())
            if inz[w_] < 0.8 * sw[w_, 4] or max(int(sw[w_, 2]), int(sw[w_, 3])) > 170:
                continue  # the bubble's own outline, or drawing
            rest = cm & ~ch[p]
            if sum_(rest) < 5:
                continue
            own9 = [t for t in hits if t[0] in ("text", "sfx") and t[1] >= 0.3 and t[2] - 6 <= x + sl[1].start and t[3] - 6 <= y + sl[0].start and x + w + sl[1].start <= t[2] + t[4] + 6 and y + h + sl[0].start <= t[3] + t[5] + 6]
            if own9:  # the words that this piece belongs to are still standing on the whole
                t = min(own9, key=lambda q9: q9[4] * q9[5])
                k9 = tuple(int(v) for v in t[2:6])
                if k9 not in stand9:
                    z9 = (slice(max(0, k9[1]), k9[1] + k9[3]), slice(max(0, k9[0]), k9[0] + k9[2]))
                    i9 = min3(C_in[z9]) < 170
                    stand9[k9] = bool(i9.any()) and float(mean_((max3(cv2.absdiff(C_in[z9], C_out0[z9])) > 30)[i9])) < 0.5
                if stand9[k9]:
                    continue
            f = float(sum_(rest)) / a
            if f > 0.85 and a > 3000:
                continue
            rg = (dilate_(rest.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~cm
            if not rg.any() or float(mean_((mn[p] >= 200)[rg])) < 0.45:
                continue
            m = (dilate_(rest.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (text_layer[sl][p] <= 0.004) & ((mx - mn)[p] < 60) & ((lb[p] == i) | (lb[p] == 0))
            if m.any() and int(sum_((out[sl][p][m].min(axis=1) < 225))) > 4:
                n_ += 1
            if words is not None:
                m &= ~words[sl][p]  # a new letter lies on the old one there
            pp_ = out[sl][p][(mn[p] >= 200) & ~m]
            out[sl][p][m] = np.median(pp_, axis=0).astype(np.uint8) if len(pp_) > 20 else 255
    for q in hits:
        if q[0] not in ("text", "sfx") or q[1] < 0.3 or not _in_box(q[2:6], hits, 0.7, 0.4):
            continue
        sl = (slice(max(0, q[3] - 8), q[3] + q[5] + 8), slice(max(0, q[2] - 8), q[2] + q[4] + 8))
        c = c_[sl]
        ch = max3(np.abs(c - out[sl].astype(np.int16))) > 30
        col = (max3(c) - min3(c)) > 70
        if int(sum_(col)) < 150 or float(mean_(ch[col])) < 0.4:
            continue
        md = np.median(c[col & ch], axis=0)
        near = max3(np.abs(c - md)) <= 60
        if float(mean_(near[col & ch])) < 0.6:
            continue
        n, lb, st, _ = components_((near & ~ch).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = (int(v) for v in st[i])
            if a < 8 or x == 0 or y == 0 or x + w == c.shape[1] or y + h == c.shape[0] or a > 0.6 * int(sum_(col)):
                continue
            me9 = (lb == i).astype(np.uint8)
            rg9 = (dilate_(me9, np.ones((15, 15), np.uint8)) > 0) & (dilate_(me9, np.ones((9, 9), np.uint8)) == 0) & ~near
            v9 = float(mean_(((min3(c) >= 215) | ch)[rg9])) if rg9.any() else 0.0
            if tracing() and a > 60:
                say('COLREST', "", (x + sl[1].start, y + sl[0].start, w, h, a), round(v9, 2), int(sum_(col)))
            if v9 < (0.9 if a < 400 else 0.8):
                continue  # it touches the drawing: it is drawing
            m = (dilate_((lb == i).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (text_layer[sl] <= 0.004) & (near | (min3(c) > 150) | (max3(np.abs(c - (md + 255) / 2)) < 60))
            pp_ = out[sl][(min3(c) >= 225) & ~m]
            if words is not None:
                m &= ~words[sl]
            if len(pp_) < 50:
                continue
            out[sl][m] = np.median(pp_, axis=0).astype(np.uint8)
            n_ += 1
    if tracing() and n_:
        say("REMNANTS", "", n_)
    return n_


def add_bits(out: np.ndarray, hits, ge: np.ndarray, alpha: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, text_layer: np.ndarray) -> int:
    """Words that stand on the page exactly where the English page has them, but without a dot, an apostrophe or a thin I: those are added. Only on clean pale ground."""
    H, W = out.shape[:2]
    put = text_layer > 0.3
    if not put.any():
        return 0
    n, grp, sg, _ = components_(dilate_(put.astype(np.uint8), np.ones((35, 35), np.uint8)), connectivity=8)
    cnt = np.bincount(lab_ink[put], minlength=len(st_ink))
    done = 0
    for g in range(1, n):
        x, y, w, h = (int(v) for v in sg[g, :4])
        sl = (slice(y, y + h), slice(x, x + w))
        p_ = put[sl] & (grp[sl] == g)
        if sum_(p_) < 60 or float(mean_((ge[sl][p_] < 170))) < 0.93:
            continue
        let = [int(i) for i in np.unique(lab_ink[sl][p_]) if i and st_ink[i, 3] <= 130 and st_ink[i, 2] <= 160 and cnt[i] > 0.7 * st_ink[i, 4]]
        if len(let) < 3:
            continue
        hs = [int(st_ink[i, 3]) for i in let if st_ink[i, 4] >= 25]
        mh = float(np.percentile(hs, 60)) if hs else 20.0
        near = lambda q: any(min(q[1] + q[3], st_ink[j, 1] + st_ink[j, 3] + 0.2 * mh) - max(q[1], st_ink[j, 1] - 0.2 * mh) > 0.6 * q[3] and max(q[0] - st_ink[j, 0] - st_ink[j, 2], st_ink[j, 0] - q[0] - q[2]) <= 0.8 * mh for j in let)
        for i in np.unique(lab_ink[sl]):  # small ink that is not there
            if i and int(i) not in let and 5 <= st_ink[i, 4] and st_ink[i, 3] <= 1.3 * mh and st_ink[i, 2] <= 0.6 * mh and cnt[i] < 0.1 * st_ink[i, 4] and near(st_ink[i]):
                rr = int(0.5 * mh)
                X, Y, w_, h_ = (int(v) for v in st_ink[i, :4])
                oth = np.unique(lab_ink[max(0, Y - rr):Y + h_ + rr, max(0, X - rr):X + w_ + rr])
                if any(int(j) not in let and max(int(st_ink[j, 2]), int(st_ink[j, 3])) > 1.6 * mh for j in oth if j):
                    continue  # part of the drawing beside the words
                let.append(int(i))
        a = _words_alpha(sl, let, alpha, ge, st_ink, lab_ink)
        new = (a > 0.02) & ~(dilate_((text_layer[sl] > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        nn, ln, sn, _ = components_(new.astype(np.uint8), connectivity=8)
        for i in range(1, nn):
            q = ln == i
            rg = dilate_(q.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if sn[i, 4] < 5 or float(a[q].max()) < 0.3 or float(mean_((out[sl][rg].min(axis=1) >= 215))) < 0.97:
                continue
            base = np.median(out[sl][rg], axis=0)
            out[sl][q] = (base[None, :] * (1.0 - a[q][:, None])).astype(np.uint8)
            text_layer[sl][q] = a[q]
            done += 1
    if tracing() and done:
        say("BITS", "", done)
    return done


def _letters_near(z: tuple, ge: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, tol: int = 0, strict: bool = False) -> list:
    """The English letters standing on white in the box z = (x0, y0, x1, y1), whole lines only. [] when a line runs on far outside it."""
    H, W = ge.shape
    X0, Y0, X1, Y1 = z
    P = 90
    sl = (slice(max(0, Y0 - P), min(H, Y1 + P)), slice(max(0, X0 - P), min(W, X1 + P)))
    cap = max(130, int((0.75 if X1 - X0 > 1.5 * (Y1 - Y0) else 0.6) * (Y1 - Y0)))  # (one row of letters fills the bubble's height)
    ids = np.unique(lab_ink[sl])
    ok = {}
    for i in ids[ids > 0]:
        lx, ly, lw, lh, la = (int(v) for v in st_ink[i, :5])
        if not (4 <= lh <= cap and 3 <= lw <= 1.2 * cap and la >= 8) or la < 0.12 * lw * lh:
            continue
        q = (slice(max(0, ly - 6), ly + lh + 6), slice(max(0, lx - 6), lx + lw + 6))
        cm = (lab_ink[q] == i).astype(np.uint8)
        rg = (dilate_(cm, np.ones((7, 7), np.uint8)) > 0) & (dilate_(cm, np.ones((3, 3), np.uint8)) == 0) & (lab_ink[q] == 0)
        if rg.any() and float(mean_((ge[q][rg] >= 190))) >= 0.75 and float(cv2.distanceTransform(np.pad(cm, 1), cv2.DIST_L2, 3).max()) >= 1.3:
            ok[int(i)] = (lx, ly, lw, lh, la, float(cv2.distanceTransform(np.pad(cm, 1), cv2.DIST_L2, 3).max()))
    inside = lambda b: X0 - tol <= b[0] + b[2] / 2 <= X1 + tol and Y0 - tol <= b[1] + b[3] / 2 <= Y1 + tol
    big = [i for i, b in ok.items() if b[3] >= 14 and b[4] >= 45 and inside(b)]
    if len(big) < 2:
        return []
    mh = float(np.median([ok[i][3] for i in big]))
    big = [i for i in big if 0.5 * mh <= ok[i][3] <= 1.9 * mh or len(big) >= 3 and 1.9 * mh < ok[i][3] <= 2.6 * mh and sum(1 for j in big if j != i and ok[j][3] <= 1.9 * mh and min(ok[i][0] + ok[i][2], ok[j][0] + ok[j][2]) - max(ok[i][0], ok[j][0]) >= 0.6 * ok[j][2]) >= 0.8 * (len(big) - 1) and ok[i][2] <= 2.6 * mh and ok[i][4] >= 0.35 * ok[i][2] * ok[i][3]]  # (a shout can start with a letter twice as big)
    if not big:
        return []
    md_ = float(np.median([ok[i][5] for i in big]))
    big = [i for i in big if ok[i][5] >= 0.5 * md_]  # a thin line (an outline, a motion line) is not a letter
    ok = {i: b for i, b in ok.items() if b[5] >= 0.5 * md_ or b[3] < 0.5 * mh}
    near = lambda a, b, dx, dy: max(a[0] - b[0] - b[2], b[0] - a[0] - a[2]) <= dx * mh and max(a[1] - b[1] - b[3], b[1] - a[1] - a[3]) <= dy * mh
    let, todo = set(big), list(big)
    while todo:  # neighbours in the same line, and the dots and short strokes that belong to it
        j = todo.pop()
        for i, b in ok.items():
            if i in let:
                continue
            row = min(b[1] + b[3], ok[j][1] + ok[j][3]) - max(b[1], ok[j][1]) > 0.5 * min(b[3], ok[j][3])
            if 0.6 * mh <= b[3] <= 1.6 * mh and row and near(b, ok[j], 1.05, 0):
                let.add(i); todo.append(i)
            elif b[3] < 0.6 * mh and near(b, ok[j], 0.6, 0.45):
                let.add(i)
                if row or b[1] + b[3] <= ok[j][1] + ok[j][3] + 0.2 * mh:
                    todo.append(i)
    dots = [i for i, b in ok.items() if i not in let and max(b[2], b[3]) <= 0.4 * mh and max(b[2], b[3]) <= 1.7 * min(b[2], b[3])]
    for i in dots:  # "..." on a line of its own
        b = ok[i]
        row_ = [j for j in dots if abs(ok[j][1] - b[1]) <= 0.2 * mh and abs(ok[j][0] - b[0]) <= 1.6 * mh]
        if len(row_) >= 2 and any(near(b, ok[j], 1.0, 1.5) for j in big):
            let.add(i)
    again, broken = True, False
    while again:  # an I is thin on a small scan: anything as high as a letter standing in the line belongs to it
        again = False
        for i in ids[ids > 0]:
            i = int(i)
            b = tuple(int(v) for v in st_ink[i, :5])
            if strict and i not in let and 0.55 * mh <= b[3] <= 2.6 * mh and 2.2 * mh < b[2] <= 20 * mh and any(min(b[1] + b[3], ok[j][1] + ok[j][3]) - max(b[1], ok[j][1]) > 0.5 * ok[j][3] and near(b, ok[j], 0.75, 0) for j in let if ok[j][3] >= 0.55 * mh):
                broken = True  # letters joined to each other
                if tracing():
                    say("JOINED", b, mh)
            if i in let or not 0.55 * mh <= b[3] <= 1.6 * mh or b[2] > 2.2 * mh or b[4] < 6:
                continue
            if not any(min(b[1] + b[3], ok[j][1] + ok[j][3]) - max(b[1], ok[j][1]) > 0.5 * min(b[3], ok[j][3]) and near(b, ok[j], 0.75, 0) for j in let if ok[j][3] >= 0.55 * mh):
                continue
            q = (slice(max(0, b[1] - 4), b[1] + b[3] + 4), slice(max(0, b[0] - 4), b[0] + b[2] + 4))
            cm = (lab_ink[q] == i).astype(np.uint8)
            rg = (dilate_(cm, np.ones((7, 7), np.uint8)) > 0) & (dilate_(cm, np.ones((3, 3), np.uint8)) == 0) & (lab_ink[q] == 0)
            if b[2] <= 0.4 * b[3] and b[4] >= 0.45 * b[2] * b[3] and rg.any() and float(mean_((ge[q][rg] >= 180))) >= 0.75:
                ok[i] = (*b, 1.0)
                let.add(i)
                again = True
            else:
                broken = True
    if strict and broken:  # some letters of these words can't be taken out whole
        return []
    wid = [i for i in let if ok[i][3] >= 0.5 * mh]
    out_ = sum(1 for i in wid if not (X0 - 0.35 * (X1 - X0) - 20 <= ok[i][0] + ok[i][2] / 2 <= X1 + 0.35 * (X1 - X0) + 20 and Y0 - 40 <= ok[i][1] + ok[i][3] / 2 <= Y1 + 40))
    return [] if out_ else sorted(let)


def dark_words(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray, text_layer: np.ndarray) -> tuple:
    """Words with a white edge on a flat dark panel. The Japanese (edge and all) is covered with the panel's own colour, the English label of that place is laid down whole, edge and dots included.
    Only where neither touches the drawing. Returns (number done, places left)."""
    H, W = out.shape[:2]
    log = tracing()
    done, left, taken = 0, [], np.zeros((H, W), bool)
    mine = np.zeros((H, W), bool)
    todo_ = [tuple(q) + (False,) for q in _merge_boxes(hits, "text", 0.3)]
    for X0, Y0, X1, Y1, _p, wider_ in todo_:  # (the list grows: see "more rows")
        X0, Y0, X1, Y1 = max(0, X0), max(0, Y0), min(W, X1), min(H, Y1)
        if (X1 - X0) * (Y1 - Y0) > 0.08 * H * W:
            continue
        if any(q[0] == "sfx" and q[1] > min(_p, 0.5) - 0.1 and max(0, min(X1, q[2] + q[4]) - max(X0, q[2])) * max(0, min(Y1, q[3] + q[5]) - max(Y0, q[3])) >= 0.5 * (X1 - X0) * (Y1 - Y0) for q in hits) and not _in_box((X0, Y0, X1 - X0, Y1 - Y0), hits, 0.6, 0.4):
            continue  # a sound effect on the drawing
        P = 220
        w_ = (slice(max(0, Y0 - P), min(H, Y1 + P)), slice(max(0, X0 - P), min(W, X1 + P)))
        oy, ox = w_[0].start, w_[1].start
        c = C_in[w_].astype(np.int16)
        bx = np.zeros(c.shape[:2], np.uint8)
        bx[Y0 - oy:Y1 - oy, X0 - ox:X1 - ox] = 1
        rg = (dilate_(bx, np.ones((41, 41), np.uint8)) > 0)
        rg &= bx == 0
        px = c[rg & ((max3(c) < 130) | (c[..., 0] * 0.114 + c[..., 1] * 0.587 + c[..., 2] * 0.299 < 75))]  # (a deep red or blue counts as dark too)
        if log and len(px) > 0.05 * int(sum_(rg)):
            say("DARKW?", "", (X0, Y0, X1 - X0, Y1 - Y0), round(len(px) / int(sum_(rg)), 2), np.median(px, axis=0), round(float(mean_((np.abs(px - np.median(px, axis=0)).max(axis=1) <= 26))), 2))
        if len(px) < 0.25 * int(sum_(rg)):
            continue
        col = np.median(px, axis=0)
        pan = max3(np.abs(c - col)) <= 26
        if float(mean_((np.abs(px - col).max(axis=1) <= 26))) < 0.8:
            continue
        old = bx > 0
        if float(mean_((max3(np.abs(c - out[w_].astype(np.int16))) > 30)[old & ~pan]) if (old & ~pan).any() else 1.0) > 0.97:
            continue  # done already
        big = lambda m, lo: (lambda q: np.isin(q[1], [i for i in range(1, q[0]) if q[2][i, 4] >= lo or q[2][i, 0] == 0 or q[2][i, 1] == 0 or q[2][i, 0] + q[2][i, 2] == m.shape[1] or q[2][i, 1] + q[2][i, 3] == m.shape[0]]))(components_(m.astype(np.uint8), connectivity=4))
        pc = big(pan, 1500)
        n, lb, st, _ = components_((~pc).astype(np.uint8), connectivity=8)
        ids = np.unique(lb[old]); ids = ids[ids > 0]
        near_ = dilate_(bx, np.ones((25, 25), np.uint8)) > 0
        J = np.zeros(old.shape, bool)
        art = False
        for i in ids:
            q = lb == i
            if float(mean_(near_[q])) > 0.97:
                J |= q
            elif float(mean_(q[old])) > 0.02:
                art = True  # it runs into the drawing
        if art or sum_(J) < 200:
            if log:
                say("DARKW art", "", (X0, Y0, X1 - X0, Y1 - Y0), art, int(sum_(J)))
            left.append((X0, Y0, X1 - X0, Y1 - Y0, "words on the drawing"))
            ch = max3(np.abs(c - out[w_].astype(np.int16))) > 0
            if J.any() and (ch & (dilate_(bx, np.ones((61, 61), np.uint8)) > 0)).any() and float(mean_(ch[old & ~pan])) < 0.97:  # English over Japanese that is still partly there: as it was
                for q in hits:
                    if q[0] == "bubble" and q[1] >= 0.4:
                        ch[max(0, q[3] - oy):max(0, q[3] + q[5] - oy), max(0, q[2] - ox):max(0, q[2] + q[4] - ox)] = False
                _, l_ = labels_(dilate_(ch.astype(np.uint8), np.ones((15, 15), np.uint8)))
                i_ = np.unique(l_[dilate_(bx, np.ones((31, 31), np.uint8)) > 0])
                m_ = ch & np.isin(l_, i_[i_ > 0])
                out[w_][m_] = C_in[w_][m_]
                text_layer[w_][m_] = 0
            continue
        g = ge[w_]
        if float(mean_((g[rg] < 100))) < 0.4:  # black words on a grey tone (a sound effect in the water): no label on a dark panel
            left.append((X0, Y0, X1 - X0, Y1 - Y0, "no clear English words at this place"))
            continue
        ec = big(g < 90, 1500)
        n, lb, st, _ = components_((~ec).astype(np.uint8), connectivity=8)
        good = [i for i in range(1, n) if st[i, 4] >= 6 and st[i, 0] > 0 and st[i, 1] > 0 and st[i, 0] + st[i, 2] < ec.shape[1] and st[i, 1] + st[i, 3] < ec.shape[0]]
        ink = g < 110
        ex = max(40, int(0.5 * (Y1 - Y0)) if Y1 - Y0 > 1.5 * (X1 - X0) else 40)
        ok = lambda i: X0 - ox - ex <= st[i, 0] + st[i, 2] / 2 <= X1 - ox + ex and Y0 - oy - 40 <= st[i, 1] + st[i, 3] / 2 <= Y1 - oy + 40
        pick = {i for i in good if ok(i) and not taken[w_][lb == i].any()}
        todo = list(pick)
        while todo:
            j = todo.pop()
            for i in good:
                if i not in pick and max(st[i, 0] - st[j, 0] - st[j, 2], st[j, 0] - st[i, 0] - st[i, 2]) <= 14 and max(st[i, 1] - st[j, 1] - st[j, 3], st[j, 1] - st[i, 1] - st[i, 3]) <= 8:
                    pick.add(i); todo.append(i)
        pick = {i for i in pick if not (max(st[i, 2], st[i, 3]) > 90 and st[i, 4] < 0.22 * st[i, 2] * st[i, 3])}
        hs7 = [int(st[i, 3]) for i in pick if 30 <= st[i, 3] <= 150 and st[i, 4] >= 0.25 * st[i, 2] * st[i, 3]]
        hs7 = float(np.percentile(hs7, 60)) if len(hs7) >= 3 else 0.0  # (big white letters among others of about their size stay)
        pick = {i for i in pick if max(st[i, 2], st[i, 3]) <= 150 or max(st[i, 2], st[i, 3]) <= 2.4 * hs7 and st[i, 4] >= 0.35 * st[i, 2] * st[i, 3] or float(sum_((ink & (lb == i)))) >= 0.2 * float(sum_((ink & (lb == i))) + sum_(((g > 190) & (lb == i))))}  # (a big white outline without lettering in it is the bubble's)
        if pick:
            m_ = np.isin(lb, list(pick)).astype(np.uint8)
            _, l_ = labels_(dilate_(m_, np.ones((23, 23), np.uint8)))
            sz = np.bincount(l_[m_ > 0])
            big9 = dilate_((l_ == int(sz[1:].argmax()) + 1).astype(np.uint8) & m_, np.ones((101, 101), np.uint8)) > 0
            kb_ = int(sz[1:].argmax()) + 1
            xs_ = nonzero_((l_ == kb_) & (m_ > 0))[1]
            okc = set()
            for q_ in range(1, len(sz)):  # the other lines stand above or below the main one; what stands beside it is drawing
                xq_ = nonzero_((l_ == q_) & (m_ > 0))[1]
                if len(xq_) and (q_ == kb_ or sz[q_] >= 0.2 * sz[kb_] and min(xq_.max(), xs_.max()) - max(xq_.min(), xs_.min()) >= 0.5 * min(np.ptp(xq_), np.ptp(xs_))):
                    okc.add(q_)
            hs8 = [int(st[i, 3]) for i in pick if l_[lb == i][0] == kb_ and st[i, 3] >= 14]
            hs8 = float(np.percentile(hs8, 60)) if hs8 else 0.0
            for _ in range(3):  # the first letters of a word set in steps stand beside the rest: white all over and of the same size, close to it
                for i in list(pick):
                    q_ = int(l_[lb == i][0])
                    if q_ in okc or not hs8 or not 0.6 * hs8 <= st[i, 3] <= 1.8 * hs8 or st[i, 2] > 1.6 * hs8 or float(mean_((g[lb == i] > 180))) < 0.6 or st[i, 4] < 0.25 * st[i, 2] * st[i, 3]:
                        continue
                    if any(int(l_[lb == j][0]) in okc and st[j, 3] >= 0.6 * hs8 and max(st[i, 0] - st[j, 0] - st[j, 2], st[j, 0] - st[i, 0] - st[i, 2]) <= 0.6 * hs8
                           and max(st[i, 1] - st[j, 1] - st[j, 3], st[j, 1] - st[i, 1] - st[i, 3]) <= 0.35 * hs8 for j in pick if j != i):
                        okc.add(q_)
            pick = {i for i in pick if l_[lb == i][0] in okc or max(st[i, 2], st[i, 3]) <= 16 and big9[lb == i].any()}  # (the dots of a sentence stand apart)
        def back_(i):  # a lone stroke that leans backwards is a bit of an outline: no letter looks like that
            if st[i, 3] < 14 or st[i, 2] < 5 or st[i, 4] > 0.55 * st[i, 2] * st[i, 3]:
                return False
            yy9, xx9 = nonzero_(lb[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i)
            return len(yy9) > 20 and float(np.corrcoef(yy9, xx9)[0, 1]) > 0.88
        pick = {i for i in pick if not back_(i)}
        hm9 = [int(st[i, 3]) for i in pick if st[i, 3] >= 14]
        if len(hm9) >= 4:  # a big piece among the letters that this page has close by too (a drop of sweat, the points of a collar) is drawing
            hm9 = float(np.percentile(hm9, 75))
            lt9 = (~pc & ~(dilate_(bx, np.ones((9, 9), np.uint8)) > 0) & (max3(c) >= 170)).astype(np.uint8)
            raw9 = lt9.astype(np.float32)
            lt9 = dilate_(lt9, np.ones((5, 5), np.uint8)).astype(np.float32)
            gone9 = []
            for i in sorted(pick, key=lambda i: -max(st[i, 2], st[i, 3])):
                x9, y9, w9_, h9_ = (int(v) for v in st[i, :4])
                if max(w9_, h9_) <= 1.3 * hm9 and not any(max(x9 - st[k, 0] - st[k, 2], st[k, 0] - x9 - w9_) <= 1.2 * hm9 and min(y9 + h9_, st[k, 1] + st[k, 3]) - max(y9, st[k, 1]) >= 0.7 * h9_ for k in gone9):
                    continue  # (small points in a row with a big one go with it)
                R9 = 50
                z9 = lt9[max(0, y9 - R9):y9 + h9_ + R9, max(0, x9 - R9):x9 + w9_ + R9]
                t9 = ((lb[y9:y9 + h9_, x9:x9 + w9_] == i) & (g[y9:y9 + h9_, x9:x9 + w9_] > 170)).astype(np.float32)
                if sum_(t9) < 40 or z9.shape[0] < h9_ or z9.shape[1] < w9_:
                    continue
                t8 = np.pad(t9.astype(np.uint8), 8)  # the same shape standing free there, not just some bright ground
                r8 = (dilate_(t8, np.ones((15, 15), np.uint8)) - dilate_(t8, np.ones((9, 9), np.uint8))).astype(np.float32)
                z8, y8 = np.pad(z9, 8), np.pad(raw9[max(0, y9 - R9):y9 + h9_ + R9, max(0, x9 - R9):x9 + w9_ + R9], 8)
                v8 = cv2.matchTemplate(z8, t8.astype(np.float32), cv2.TM_CCORR) / float(sum_(t9)) - 0.8 * cv2.matchTemplate(y8, r8, cv2.TM_CCORR) / max(1.0, float(sum_(r8)))
                if float(v8.max()) >= 0.75:
                    pick.discard(i); gone9.append(i)
        m = np.isin(lb, list(pick)) if pick else np.zeros(ec.shape, bool)
        if m.any():
            cn, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            wi, ii = int(sum_((m & (g > 190)))), int(sum_((m & ink)))
            nl = sum(1 for i in range(1, labels_((m & ink).astype(np.uint8))[0]))
        plain = False
        if log and m.any():
            say("DARKW ink", ii, wi, nl, [(int(st[i, 2]), int(st[i, 3]), int(st[i, 4]), round(float(mean_((g[lb == i] > 180))), 2)) for i in list(pick)[:20]])
        if m.any() and not 0.2 < ii / max(1, ii + wi) < 0.8:  # plain white letters (no edge round them)
            lk = [i for i in pick if 14 <= st[i, 3] <= max(150, 2.4 * hs7) and st[i, 2] <= 150 and st[i, 4] >= 60 and float(mean_((g[lb == i] > 180))) > 0.25 and float(sum_((g[lb == i] > 180))) > 0.45 * float(sum_((g[lb == i] >= 90)))]  # (the dark inside of an O does not count)
            if len(lk) >= 3:
                mh_ = float(np.percentile([st[i, 3] for i in lk], 75))  # (dots must not outvote the letters)
                lk = [i for i in lk if 0.5 * mh_ <= st[i, 3] <= 2 * mh_]
                own9 = set(lk)
                grew = True
                while grew:  # the dots of a sentence, one after the other
                    more = {i for i in pick - own9 if st[i, 3] < 0.6 * mh_ and st[i, 2] < 0.6 * mh_ and float(mean_((g[lb == i] > 160))) > 0.3
                            and any(max(st[i, 0] - st[j, 0] - st[j, 2], st[j, 0] - st[i, 0] - st[i, 2]) <= 0.6 * mh_ and max(st[i, 1] - st[j, 1] - st[j, 3], st[j, 1] - st[i, 1] - st[i, 3]) <= (0.6 * mh_ if j in lk else 0.15 * mh_) for j in own9)}
                    own9 |= more
                    grew = bool(more)
                pick = own9
                m = np.isin(lb, list(pick))
                plain = len(lk) >= 3
        if not m.any() or (not plain and (ii < 150 or nl < 3 or not 0.2 < ii / max(1, ii + wi) < 0.8)):
            if log:
                say("DARKW none", "", (X0, Y0, X1 - X0, Y1 - Y0), len(pick))
            left.append((X0, Y0, X1 - X0, Y1 - Y0, "no clear English words at this place"))
            continue
        yy, xx = nonzero_(m)
        cr = (slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
        room = erode_((pc | (dilate_(J.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)).astype(np.uint8), np.ones((7, 7), np.uint8))
        want = ((cr[1].start + cr[1].stop) / 2.0, (cr[0].start + cr[0].stop) / 2.0)
        fit = _fit_words(m[cr].astype(np.float32), room, want, scales=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7))
        if log:
            jy_, jx_ = nonzero_(J)
            say("DARKW", "", (X0, Y0, X1 - X0, Y1 - Y0), "pieces", len(pick), "scale", fit and fit[3], "J", (int(jx_.min()) + ox, int(jy_.min()) + oy, int(jx_.max()) + ox, int(jy_.max()) + oy), "want", (round(want[0]) + ox, round(want[1]) + oy), "size", m[cr].shape[::-1], "got", fit and (fit[2] + fit[0].shape[1] // 2 + ox, fit[1] + fit[0].shape[0] // 2 + oy))
        if m[cr].shape[0] > 1.3 * np.ptp(nonzero_(J)[0]) and (fit is None or abs(fit[1] + fit[0].shape[0] / 2.0 - want[1]) > 40):  # more rows than were found here (a list, a table): the whole list, or nothing
            if not wider_:
                todo_.append((min(X0, cr[1].start + ox), min(Y0, cr[0].start + oy), max(X1, cr[1].stop + ox), max(Y1, cr[0].stop + oy), _p, True))
                continue
            fit = None
        if fit is None:
            left.append((X0, Y0, X1 - X0, Y1 - Y0, "the English words do not fit"))
            continue
        a2, py, px_, sc = fit
        ink2 = np.where(m[cr], g[cr], 255).astype(np.uint8)
        if sc != 1.0:
            ink2 = cv2.resize(ink2, (a2.shape[1], a2.shape[0]), interpolation=cv2.INTER_AREA)
        o = out[w_]
        zz = (max3(np.abs(c - o.astype(np.int16))) > 0) & ~mine[w_]  # what an earlier pass had put here
        for q in hits:
            if q[0] == "bubble" and q[1] >= 0.4 and not _in_box((X0, Y0, X1 - X0, Y1 - Y0), [q], 0.6):
                zz[max(0, q[3] - oy):max(0, q[3] + q[5] - oy), max(0, q[2] - ox):max(0, q[2] + q[4] - ox)] = False
        _, l_ = labels_(dilate_(zz.astype(np.uint8), np.ones((25, 25), np.uint8)))
        i_ = np.unique(l_[dilate_((J | m).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0])
        zz &= np.isin(l_, i_[i_ > 0])
        o[zz] = C_in[w_][zz]
        text_layer[w_][zz] = 0
        o[dilate_(J.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = col.astype(np.uint8)
        d = (slice(py, py + a2.shape[0]), slice(px_, px_ + a2.shape[1]))
        al = np.clip(cv2.GaussianBlur(np.pad(a2, 2), (3, 3), 0)[2:-2, 2:-2], 0, 1)[..., None]
        src9 = np.repeat(ink2[..., None].astype(np.float32), 3, axis=2)
        if plain:  # plain white letters: the hole of an O shows the panel, not black
            k9 = np.clip((src9 - 40.0) / 170.0, 0, 1)
            src9 = np.maximum(src9, col[None, None, :].astype(np.float32) * (1 - k9) + 255.0 * k9)
        o[d] = (o[d].astype(np.float32) * (1 - al) + src9 * al).astype(np.uint8)
        text_layer[w_][J] = 0
        t = text_layer[w_][d]
        t[a2 > 0.5] = (1.0 - ink2.astype(np.float32) / 255.0)[a2 > 0.5]
        taken[w_] |= m
        mine[w_] |= max3(np.abs(c - o.astype(np.int16))) > 0
        done += 1
    return done, left


def paper_blocks(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray, alpha: np.ndarray, text_layer: np.ndarray) -> list:
    """Printed text on plain paper, not in a bubble (an explanation in the gutter, a fact sheet): the Japanese block and the English block of the same place are taken as a whole, with
    their underlines. The English is printed in the ink colour of this page. Marks that both pages have at the same spot are drawing and stay. All of a block, or nothing."""
    H, W = out.shape[:2]
    log = tracing()
    c = C_in.astype(np.int16)
    boxes, close9 = [], []
    for q in sorted(hits or [], key=lambda t: -t[1]):
        if q[0] != "text" or q[1] < 0.25 or q[4] < 20 or q[5] < 14 or _in_box(q[2:6], hits, 0.6):
            continue
        if any(t[0] == "sfx" and t[1] > q[1] - 0.1 and max(0, min(q[2] + q[4], t[2] + t[4]) - max(q[2], t[2])) * max(0, min(q[3] + q[5], t[3] + t[5]) - max(q[3], t[3])) > 0.5 * min(q[4] * q[5], t[4] * t[5]) for t in hits):
            continue  # a sound effect stays as it is
        x0, y0, x1, y1 = max(0, q[2]), max(0, q[3]), min(W, q[2] + q[4]), min(H, q[3] + q[5])
        z = (slice(max(0, y0 - 12), y1 + 12), slice(max(0, x0 - 12), x1 + 12))
        m = np.ones((z[0].stop - z[0].start, z[1].stop - z[1].start), bool)
        m = m[:c[z].shape[0], :c[z].shape[1]]
        m[y0 - z[0].start:y1 - z[0].start, x0 - z[1].start:x1 - z[1].start] = False
        if float(mean_((min3(c[z]) >= 225))) < 0.45 or not m.any() or float(mean_((min3(c[z]) >= 225)[m])) < 0.7 and not (float(mean_((min3(c[z]) >= 225)[m])) >= 0.5 and any(q[2] - 12 <= b[2] and q[2] + q[4] + 12 >= b[0] and -10 <= y0 - b[3] <= 40 for b in boxes)) \
                and not (y1 - y0 <= 0.03 * H and x1 - x0 > 5 * (y1 - y0) and min(float(mean_((min3(c[max(0, v_ - 3):v_ + 1, x0:x1]) >= 225))) for v_ in (max(0, y0 - 1), min(H - 1, y1 + 3))) >= 0.7):  # (a line in the gutter between two pictures)      # (the underline of the line above is no drawing)
            close9.append((x0, y0, x1, y1))
            continue
        boxes.append([x0, y0, x1, y1, min(x1 - x0, y1 - y0), [(x0, y0, x1, y1, min(x1 - x0, y1 - y0))], False])
    close9 += [(max(0, q[2]), max(0, q[3]), min(W, q[2] + q[4]), min(H, q[3] + q[5])) for q in hits or [] if q[0] == "text" and 0.14 <= q[1] < 0.25 and q[4] >= 20 and q[5] >= 14 and not _in_box(q[2:6], hits, 0.6)]
    more9 = True
    while more9:  # lines set so tight that there is little white round them: they belong to the lines of the same column above or below
        more9 = False
        for q in list(close9):
            hq = q[3] - q[1]
            if hq <= 0.035 * H and q[2] - q[0] > 3 * hq and float(mean_((min3(c[q[1]:q[3], q[0]:q[2]]) >= 225))) >= 0.3 \
                    and any(min(b[2], q[2]) - max(b[0], q[0]) > 0.6 * min(b[2] - b[0], q[2] - q[0]) and 0.6 * hq <= b[4] <= 1.6 * hq and -4 <= max(q[1] - b[3], b[1] - q[3]) <= 1.3 * hq for b in boxes):
                close9.remove(q)
                boxes.append([*q, hq, [(*q, hq)], False])
                more9 = True
    if not boxes:
        return []
    inkc, inke = min3(C_in) < 200, ge < 190
    nc, lc, sc, _ = components_(inkc.astype(np.uint8), connectivity=8)
    ne, le, se, _ = components_(inke.astype(np.uint8), connectivity=8)
    dc, de = dilate_(inkc.astype(np.uint8), np.ones((7, 7), np.uint8)), dilate_(inke.astype(np.uint8), np.ones((7, 7), np.uint8))
    samec = np.bincount(lc.ravel(), weights=de.ravel(), minlength=nc) / np.maximum(1, sc[:, 4])  # how much of a mark the other page has at the same spot
    samee = np.bincount(le.ravel(), weights=dc.ravel(), minlength=ne) / np.maximum(1, se[:, 4])
    hit = np.zeros((H, W), np.uint8)
    for b in boxes:
        hit[max(0, b[1] - 10):b[3] + 10, max(0, b[0] - 10):b[2] + 10] = 1
    inhit = np.bincount(lc.ravel(), weights=hit.ravel(), minlength=nc) / np.maximum(1, sc[:, 4])
    inhite = np.bincount(le.ravel(), weights=hit.ravel(), minlength=ne) / np.maximum(1, se[:, 4])
    far_ = lambda st, i: max(st[i, 2], st[i, 3]) > 0.1 * H and (inhit if st is sc else inhite)[i] < 0.05  # the panel frames and what hangs on them: only a corner of it comes near
    word = lambda st, i: st[i, 3] <= 0.045 * H and st[i, 2] <= 0.07 * H or st[i, 3] <= 9 and st[i, 2] <= 0.6 * W and st[i, 3] < 0.2 * st[i, 2]  # a letter, or an underline (with what touches it)
    lined = lambda st, i: st[i, 3] <= 0.045 * H and st[i, 2] <= 0.7 * W
    def twin(i, st):  # an ornament: the other page has a mark of the same size close by (a page can lie a little askew on the scanner)
        ot = se if st is sc else sc
        q = st[i]
        big9 = max(q[2], q[3]) > 0.1 * H  # (a big one leans further when the page is askew)
        d = (np.abs(ot[:, 0] + ot[:, 2] / 2.0 - q[0] - q[2] / 2.0) <= 0.02 * H) & (np.abs(ot[:, 1] + ot[:, 3] / 2.0 - q[1] - q[3] / 2.0) <= 0.02 * H) \
            & (np.abs(ot[:, 2] - q[2]) <= (0.3 if big9 else 0.12) * q[2] + 3) & (np.abs(ot[:, 3] - q[3]) <= 0.12 * q[3] + 3) & (np.abs(ot[:, 4] - q[4]) <= 0.4 * q[4])
        d[0] = False
        if d.any() or not big9:
            return bool(d.any())
        cx_, cy_ = ot[:, 0] + ot[:, 2] / 2.0, ot[:, 1] + ot[:, 3] / 2.0  # in one piece here, in two or three there
        e9 = 0.02 * H
        p9 = (ot[:, 4] > 0.15 * q[4]) & (ot[:, 3] > 0.3 * q[3]) & (ot[:, 0] >= q[0] - e9) & (ot[:, 1] >= q[1] - e9) & (ot[:, 0] + ot[:, 2] <= q[0] + q[2] + e9) & (ot[:, 1] + ot[:, 3] <= q[1] + q[3] + e9)
        p9[0] = False
        if 2 <= int(sum_(p9)) <= 4:
            u9 = (ot[p9, 0].min(), ot[p9, 1].min(), (ot[p9, 0] + ot[p9, 2]).max(), (ot[p9, 1] + ot[p9, 3]).max())
            if abs(u9[2] - u9[0] - q[2]) <= 0.3 * q[2] + 3 and abs(u9[3] - u9[1] - q[3]) <= 0.15 * q[3] + 3 and abs(int(sum_(ot[p9, 4])) - q[4]) <= 0.4 * q[4]:
                return True
        P9 = (st[:, 0] >= 0) & (np.abs(st[:, 1] + st[:, 3] / 2.0 - q[1] - q[3] / 2.0) <= 0.12 * H) & (np.abs(st[:, 0] + st[:, 2] / 2.0 - q[0] - q[2] / 2.0) <= 0.05 * H) & (st[:, 4] > 0.3 * q[4]) & (st[:, 3] > 0.3 * q[3])  # (and the other way round)
        P9[0] = False
        if 2 <= int(sum_(P9)) <= 4:
            u9 = (st[P9, 0].min(), st[P9, 1].min(), (st[P9, 0] + st[P9, 2]).max(), (st[P9, 1] + st[P9, 3]).max())
            t9 = (np.abs(ot[:, 0] - u9[0]) <= e9) & (np.abs(ot[:, 1] - u9[1]) <= e9) & (np.abs(ot[:, 0] + ot[:, 2] - u9[2]) <= e9) & (np.abs(ot[:, 1] + ot[:, 3] - u9[3]) <= e9) & (np.abs(ot[:, 4] - sum_(st[P9, 4])) <= 0.4 * sum_(st[P9, 4]))
            t9[0] = False
            return bool(t9.any())
        return False
    orn = {}
    def ornament(i, st):
        k = (int(i), st is sc)
        if k not in orn:
            orn[k] = max(st[i, 2], st[i, 3]) > 0.038 * H and twin(i, st)
        return orn[k]
    acc = set()
    said = [q for q in hits if q[0] == "text" and q[1] >= 0.6]
    pics = [tuple(int(v) for v in st_[i, :4]) for st_ in (sc, se) for i in range(1, len(st_)) if st_[i, 2] > 0.1 * H and st_[i, 3] > 0.1 * H]  # pictures with a frame of their own
    def grow(b):
        walls = [q for q in pics if not (q[0] <= (b[0] + b[2]) / 2 <= q[0] + q[2] and q[1] <= (b[1] + b[3]) / 2 <= q[1] + q[3])]  # what is drawn in a picture next to the text is not text
        for _ in range(16):
            n = list(b)
            for lab, st, sm in ((lc, sc, samec), (le, se, samee)):
                hs_ = [int(st[i, 3]) for i in np.unique(lab[b[1]:b[3], b[0]:b[2]]) if i and 14 <= st[i, 3] <= 0.08 * H and st[i, 2] < 4 * st[i, 3]]
                pd_ = min(45, int((0.45 if st is sc else 0.6) * np.percentile(hs_, 75))) if hs_ else 6  # the next letter of the line
                inn_ = set(np.unique(lab[b[1]:b[3], b[0]:b[2]]).tolist())
                for i in np.unique(lab[b[1]:b[3], max(0, b[0] - pd_):b[2] + pd_]):
                    if i == 0 or st[i, 4] < 3:
                        continue
                    if i not in inn_ and (not word(st, i) and not (st[i, 3] <= 0.08 * H and st[i, 2] <= 0.12 * W) or sm[i] >= 0.75 or st[i, 1] < b[1] - 0.3 * st[i, 3] or st[i, 1] + st[i, 3] > b[3] + 0.3 * st[i, 3]):
                        continue
                    if i not in inn_ and any(q[0] <= st[i, 0] + st[i, 2] / 2 <= q[0] + q[2] and q[1] <= st[i, 1] + st[i, 3] / 2 <= q[1] + q[3] for q in walls):
                        continue
                    if i not in inn_:
                        acc.add((int(i), st is sc))
                    if ornament(i, st) and not (st is sc and inhit[i] > 0.35) or far_(st, i):
                        continue
                    if not ((int(i), st is sc) in acc or word(st, i) or lined(st, i) or st[i, 3] <= 0.08 * H and st[i, 2] <= 0.3 * W and sm[i] < 0.75 and (st is se or inhit[i] >= 0.35)):  # (big letters of a heading)
                        if st[i, 4] > 0 and sm[i] >= 0.75:
                            continue  # drawing that both pages have
                        return None, (int(i), st[i].tolist())
                    if sm[i] >= 0.9 and max(st[i, 2], st[i, 3]) > 0.045 * H:
                        continue
                    n = [min(n[0], int(st[i, 0]) - 2), min(n[1], int(st[i, 1]) - 2), max(n[2], int(st[i, 0] + st[i, 2]) + 2), max(n[3], int(st[i, 1] + st[i, 3]) + 2)]
                if hs_ and np.percentile(hs_, 92) <= 0.022 * H and (b[2] - b[0] > 4 * (b[3] - b[1]) / 3 and b[2] - b[0] > 0.35 * W
                                                                    or st is se and b[2] - b[0] > 0.2 * W and b[3] - b[1] > 6 * np.percentile(hs_, 60)):  # the next line of a block of long lines
                    h7_ = float(np.percentile(hs_, 60))
                    other_ = [q[2:6] for q in said if max(0, min(b[2], q[2] + q[4]) - max(b[0], q[2])) * max(0, min(b[3], q[3] + q[5]) - max(b[1], q[3])) < 0.2 * q[4] * q[5]]  # words the finder is sure of that belong to some other place
                    for i in np.unique(lab[max(0, b[1] - int(0.9 * h7_)):min(H, b[3] + int((1.9 if st is sc else 1.5 if b[2] - b[0] > 0.5 * W else 0.9) * h7_)), b[0]:b[2]]):
                        if i and any(q[0] <= st[i, 0] + st[i, 2] / 2 <= q[0] + q[2] and q[1] <= st[i, 1] + st[i, 3] / 2 <= q[1] + q[3] and _in_box(q, hits, 0.6) for q in other_):
                            continue
                        if i and i not in inn_ and st[i, 4] >= 12 and (st[i, 1] + st[i, 3] / 2 > b[1] or (inhit if st is sc else inhite)[i] >= 0.5) and (word(st, i) or lined(st, i)) and st[i, 3] <= 1.6 * h7_ and sm[i] < 0.75 and st[i, 0] >= b[0] - 12 and st[i, 0] + st[i, 2] <= b[2] + 12 and not ornament(i, st):
                            n = [min(n[0], int(st[i, 0]) - 2), min(n[1], int(st[i, 1]) - 2), max(n[2], int(st[i, 0] + st[i, 2]) + 2), max(n[3], int(st[i, 1] + st[i, 3]) + 2)]
                            acc.add((int(i), st is sc))
                if st is se and hs_:  # dots on a line of their own under the last word
                    h7_ = float(np.percentile(hs_, 60))
                    for i in np.unique(lab[b[3]:min(H, b[3] + int(1.1 * h7_)), b[0]:b[2]]):
                        if i and i not in inn_ and st[i, 4] >= 4 and h7_ <= 0.022 * H and max(st[i, 2], st[i, 3]) <= 0.3 * h7_ and max(st[i, 2], st[i, 3]) <= 1.6 * min(st[i, 2], st[i, 3]) + 1 and st[i, 0] >= b[0] and st[i, 0] + st[i, 2] <= b[2] and sm[i] < 0.75:
                            n[3] = max(n[3], int(st[i, 1] + st[i, 3]) + 2)
                            acc.add((int(i), False))
                if st is sc and hs_:  # the small readings above the characters
                    h7_ = float(np.percentile(hs_, 75))
                    for i in np.unique(lab[max(0, b[1] - int(0.4 * h7_)):b[1], b[0]:b[2]]):
                        if i and st[i, 4] >= 3 and st[i, 3] <= 0.4 * h7_ and st[i, 2] <= 0.6 * h7_ and st[i, 1] >= b[1] - 0.45 * h7_ and sm[i] < 0.75:
                            n[1] = min(n[1], int(st[i, 1]) - 2)
                            acc.add((int(i), True))
            n = [max(0, n[0]), max(0, n[1]), min(W, n[2]), min(H, n[3])]
            for k_, z_ in ((1, (max(0, n[1] - 2), b[1])), (3, (b[3], min(H, n[3] + 2)))):  # a frame is a wall: the text does not go on behind it
                if z_[1] > z_[0] and any(sc[i, 2] > 0.85 * (b[2] - b[0]) and (max(b[1] - sc[i, 1], sc[i, 1] + sc[i, 3] - b[3]) > 60 or sc[i, 0] < b[0] - 14 and sc[i, 0] + sc[i, 2] > b[2] + 14) for i in np.unique(lc[z_[0]:z_[1], b[0]:b[2]]) if i) and float((inkc[z_[0]:z_[1], b[0]:b[2]].mean(axis=1) > 0.85).any()) and float((inke[max(0, z_[0] - 12):z_[1] + 12, b[0]:b[2]].mean(axis=1) > 0.6).any()):
                    n[k_] = b[k_]
            if n == b:
                return b, None
            b = n
        return b, None
    done, todo = [], boxes
    again = True
    while again:  # lines of one block belong together, and blocks that run into each other too
        again, res = False, []
        for b in todo:
            for q in ([] if b[6] else [q for q in res if not q[6]]):  # (lines of about the same size of type, one missing line between them at most)
                if min(b[2], q[2]) - max(b[0], q[0]) > -14 and min(b[3], q[3]) - max(b[1], q[1]) > (-min(110, 2.4 * min(b[4], q[4])) if max(b[4], q[4]) <= 1.7 * min(b[4], q[4]) and min(b[2], q[2]) - max(b[0], q[0]) > 0.5 * min(b[2] - b[0], q[2] - q[0]) else 0):
                    q[:] = [min(b[0], q[0]), min(b[1], q[1]), max(b[2], q[2]), max(b[3], q[3]), min(b[4], q[4]), q[5] + b[5], q[6] or b[6]]
                    again = True
                    break
            else:
                res.append(list(b))
        if not again:
            nxt = []
            for b in res:
                g, why = grow(list(b[:4]))
                if g is None:
                    if log:
                        say("PAPER art", "", b[:5], len(b[5]), why)
                    if len(b[5]) > 1:  # too much taken together: every line by itself
                        for q in b[5]:
                            g, _ = grow(list(q[:4]))
                            if g is not None and not any(min(g[2], t[2]) > max(g[0], t[0]) and min(g[3], t[3]) > max(g[1], t[1]) for t in nxt if t[6]):
                                nxt.append(g + [q[4], [q], True])
                            elif g is not None:
                                for t in nxt:
                                    if t[6] and min(g[2], t[2]) > max(g[0], t[0]) and min(g[3], t[3]) > max(g[1], t[1]):
                                        t[:4] = [min(g[0], t[0]), min(g[1], t[1]), max(g[2], t[2]), max(g[3], t[3])]
                                        break
                    continue
                again |= g != b[:4] and not b[6]
                nxt.append(g + b[4:])
            res = nxt
        todo = res
    def inks(lab, st, z):
        """Marks standing in a box."""
        return [int(i) for i in np.unique(lab[max(0, z[1]):max(0, z[3]), max(0, z[0]):max(0, z[2])]) if i and st[i, 4] >= 4]
    k9 = 0
    while k9 < len(todo):  # two parts of one list with lines between them that the finder passed over
        b = todo[k9]
        for q in todo[k9 + 1:]:
            t_, u_ = (b, q) if b[1] <= q[1] else (q, b)
            if abs(b[0] - q[0]) > 25 or not 0 <= u_[1] - t_[3] <= 0.1 * H or max(b[4], q[4]) > 1.7 * min(b[4], q[4]):
                continue
            z_ = (min(b[0], q[0]), t_[3] + 1, max(b[2], q[2]), u_[1] - 1)
            i_, e_ = inks(lc, sc, z_), inks(le, se, z_)
            if log:
                say("PAPER two", "", z_, len(i_), [sc[i].tolist() + [round(float(samec[i]), 2)] for i in i_ if not (word(sc, i) and samec[i] < 0.95)][:6], len(e_))
            if len(i_) >= 3 and all(word(sc, i) for i in i_) and sum(int(sc[i, 4]) for i in i_ if samec[i] < 0.95) > 0.7 * sum(int(sc[i, 4]) for i in i_) and sum(1 for i in e_ if se[i, 3] >= 12 and word(se, i)) >= 3:
                b[:4] = [min([b[0], q[0]] + [int(sc[i, 0]) - 2 for i in i_]), t_[1], max([b[2], q[2]] + [int(sc[i, 0] + sc[i, 2]) + 2 for i in i_]), u_[3]]
                todo.remove(q)
                k9 -= 1
                break
        k9 += 1
    for b in todo:  # a line of this page's text right above or below that the finder was not sure of
        for _ in range(6):
            q = next((t for t in hits if t[0] == "text" and t[1] >= 0.12 and abs(t[2] - b[0]) <= 0.02 * W and t[2] + t[4] <= b[2] + 0.25 * (b[2] - b[0]) and 0.6 * b[4] <= t[5] <= 1.6 * b[4]
                      and (-6 <= b[1] - t[3] - t[5] <= 0.7 * b[4] or -6 <= t[3] - b[3] <= 0.7 * b[4])), None)
            if q is None or _in_box(q[2:6], hits, 0.6):
                break
            g = [min(b[0], int(q[2]) - 2), min(b[1], int(q[3]) - 2), max(b[2], int(q[2] + q[4]) + 2), max(b[3], int(q[3] + q[5]) + 2)]
            in_ = set(inks(lc, sc, b))
            n_ = [i for i in inks(lc, sc, g) if i not in in_ and not far_(sc, i)]
            if len(n_) < 3 or not all((word(sc, i) or lined(sc, i)) and samec[i] < 0.95 or sc[i, 4] < 60 for i in n_) or any(o is not b and min(g[2], o[2]) > max(g[0], o[0]) and min(g[3], o[3]) > max(g[1], o[1]) for o in todo):
                break
            g = [min([g[0]] + [int(sc[i, 0]) - 2 for i in n_]), min([g[1]] + [int(sc[i, 1]) - 2 for i in n_]), max([g[2]] + [int(sc[i, 0] + sc[i, 2]) + 2 for i in n_]), max([g[3]] + [int(sc[i, 1] + sc[i, 3]) + 2 for i in n_])]
            for i in n_:
                acc.add((int(i), True))
            if log:
                say("PAPER old line+", "", b[:4], "->", g)
            b[:4] = g
    for b in todo:  # the underline of the last old line
        for i in inks(lc, sc, (b[0], b[3], b[2], b[3] + int(0.6 * b[4]))):
            x_, y_, w_, h_ = (int(v) for v in sc[i, :4])
            if h_ <= 9 and w_ > 8 * h_ and b[0] - 12 <= x_ and x_ + w_ <= b[2] + 60 and y_ >= b[3] - 2 and np.any(np.isin(lc[max(0, y_ - int(1.2 * b[4])):y_, x_:x_ + w_], [j for j in inks(lc, sc, (x_, y_ - int(1.2 * b[4]), x_ + w_, y_ - 1)) if word(sc, j) and sc[j, 3] > 12])):
                acc.add((int(i), True))
                b[2], b[3] = max(b[2], x_ + w_ + 2), y_ + h_ + 2
    for b in todo:  # the English has a line more above or below, where this page has nothing but paper
        for _ in range(12):
            ids = [i for i in inks(le, se, b) if 10 <= se[i, 3] <= 0.045 * H and not ornament(i, se)]
            if len(ids) < 3:
                break
            he_ = float(np.median([se[i, 3] for i in ids]))
            moved = False
            for up in (True, False):
                z_ = (b[0] - 10, b[1] - int(1.3 * he_), b[2] + 10, b[1]) if up else (b[0] - 10, b[3], b[2] + 10, b[3] + int(1.3 * he_))
                n_ = [i for i in inks(le, se, z_) if 0.6 * he_ <= se[i, 3] <= 1.5 * he_ and se[i, 2] <= 2.2 * he_ and se[i, 4] >= 0.12 * he_ * he_ and samee[i] < 0.6 and not ornament(i, se) and not _in_box(tuple(int(v) for v in se[i, :4]), hits, 0.7, 0.4)]
                if len(n_) < 3:
                    continue
                go = True
                while go:  # the line to its end, on both sides
                    go = False
                    z2 = (min(int(se[i, 0]) for i in n_) - int(0.7 * he_), min(int(se[i, 1]) for i in n_), max(int(se[i, 0] + se[i, 2]) for i in n_) + int(0.7 * he_), max(int(se[i, 1] + se[i, 3]) for i in n_))
                    for i in inks(le, se, z2):
                        if i not in n_ and se[i, 3] <= 1.5 * he_ and se[i, 2] <= 2.2 * he_ and samee[i] < 0.75 and se[i, 1] >= z2[1] - 0.3 * he_ and se[i, 1] + se[i, 3] <= z2[3] + 0.4 * he_ and not ornament(i, se):
                            n_.append(i); go = True
                g = [min([b[0]] + [int(se[i, 0]) - 2 for i in n_]), min([b[1]] + [int(se[i, 1]) - 2 for i in n_]), max([b[2]] + [int(se[i, 0] + se[i, 2]) + 2 for i in n_]), max([b[3]] + [int(se[i, 1] + se[i, 3]) + 7 for i in n_])]
                if g[2] - g[0] > 1.4 * (b[2] - b[0]) + 2 * he_ or g[1] < 0 or g[3] > H or any(q is not b and min(g[2], q[2]) > max(g[0], q[0]) and min(g[3], q[3]) > max(g[1], q[1]) for q in todo):
                    continue
                in_ = set(inks(lc, sc, b))
                ul9 = [i for i in inks(lc, sc, g) if i not in in_ and not up and sc[i, 3] <= 9 and sc[i, 2] > 5 * sc[i, 3] and sc[i, 1] <= b[3] + 0.6 * he_]  # the underline of the last old line
                if any(i not in in_ and i not in ul9 and not ornament(i, sc) and not far_(sc, i) for i in inks(lc, sc, g)):
                    continue
                for i in ul9:
                    acc.add((int(i), True))
                if log:
                    say("PAPER line+", "", b[:4], "->", g)
                b[:4] = g
                moved = True
            if not moved:
                break
    for x0, y0, x1, y1, _lh, _mb, _al in todo:
        sl = (slice(y0, y1), slice(x0, x1))
        J = [int(i) for i in np.unique(lc[sl]) if i and sc[i, 4] >= 3]
        E = [int(i) for i in np.unique(le[sl]) if i and se[i, 4] >= 3]
        bw_ = [i for i in J if inhit[i] >= 0.5 and (word(sc, i) or lined(sc, i))]
        lo_, hi_ = (min(int(sc[i, 0]) for i in bw_), max(int(sc[i, 0] + sc[i, 2]) for i in bw_)) if bw_ else (0, 0)
        def both_(i):  # is what the English page has there the same mark, or letters that happen to lie on it?
            q = le[sl][lc[sl] == i]
            q = q[q > 0]
            return not len(q) or float(np.mean(samee[q])) >= 0.75
        inb_ = lambda i: (int(i), True) in acc or (word(sc, i) or lined(sc, i)) and lo_ - 20 <= sc[i, 0] and sc[i, 0] + sc[i, 2] <= hi_ + 20 or (samec[i] < 0.6 or not both_(i)) and sc[i, 3] <= 0.08 * H and sc[i, 2] <= 0.12 * W
        Jd = [i for i in J if samec[i] >= 0.9 and both_(i) and not inb_(i) and (inhit[i] < 0.5 or not (word(sc, i) or lined(sc, i))) or inhit[i] <= 0.35 and (int(i), True) not in acc and ornament(i, sc) or far_(sc, i)]  # drawing
        jt9 = np.isin(lc[sl], [i for i in J if i not in set(Jd) and word(sc, i)])
        def under9(i):  # the line under a line of the old text belongs to it, also where the finder's box ends above it
            a_, b_, w_, h_ = (int(v) for v in sc[i, :4])
            if not (word(sc, i) and w_ > 5 * h_):
                return False
            z_ = jt9[max(0, b_ - y0 - 40):max(0, b_ - y0), max(0, a_ - x0):max(0, a_ + w_ - x0)]
            return bool(z_.size) and float(mean_(z_.any(axis=0))) > 0.5
        Jd = [i for i in Jd if not under9(i)]
        wl9 = [q for q in pics if not any(q[0] <= (m_[0] + m_[2]) / 2 <= q[0] + q[2] and q[1] <= (m_[1] + m_[3]) / 2 <= q[1] + q[3] for m_ in _mb)]  # a picture beside the text: what is in it is drawing
        inp9 = lambda st, i: any(q[0] <= st[i, 0] + st[i, 2] / 2 <= q[0] + q[2] and q[1] <= st[i, 1] + st[i, 3] / 2 <= q[1] + q[3] for q in wl9)
        Jd += [i for i in J if i not in set(Jd) and inp9(sc, i) and inhit[i] < 0.5]
        E = [i for i in E if not inp9(se, i) or inhite[i] >= 0.5]
        J = [i for i in J if i not in set(Jd)]
        dm = dilate_(np.isin(lc[sl], Jd).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        wj9 = dilate_(np.isin(lc[sl], J).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        E = [i for i in E if not (ornament(i, se) and float(mean_(wj9[le[sl] == i])) < 0.6) and not far_(se, i) and not (samee[i] >= 0.9 and float(mean_(dm[le[sl] == i])) > 0.7)]
        nl = sum(1 for i in E if se[i, 3] >= 12 and se[i, 4] >= 30)
        stray = sum(int(sc[i, 4]) for i in J if inhit[i] < 0.5 and not inb_(i))  # (a line of the block that the finder passed over is text all the same)
        ja = sum(int(sc[i, 4]) for i in J)
        jm, em = np.isin(lc[sl], J), np.isin(le[sl], E)
        if log:
            say("PAPER", "", (x0, y0, x1 - x0, y1 - y0), "old", len(J), ja, "stray", stray, "english", nl, "drawing", len(Jd))
        if nl < 3 or ja < 150 or stray > 0.06 * ja + 20 or (y1 - y0) * (x1 - x0) > 0.35 * H * W:
            continue
        if float(mean_((max3(np.abs(c[sl] - out[sl].astype(np.int16))) > 30)[jm])) > 0.6 and float(sum_(text_layer[sl])) >= 0.93 * float(sum_((alpha[sl] * em))):
            continue  # done already
        if float(mean_((dilate_(em.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[jm])) > 0.85 and float(mean_((dilate_(jm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[em])) > 0.85:
            continue  # the same marks on both pages
        px = c[sl][jm & (min3(c[sl]) < 140)]
        if len(px) < 60:
            continue
        cutj = False  # a column or line of the Japanese that runs on beyond the block: half of it is no good
        for t in hits:
            if t[0] in ("text", "sfx") and t[1] >= 0.25 and t[4] >= 14 and t[5] >= 14:
                if any(q[0] <= t[2] + t[4] / 2 <= q[0] + q[2] and q[1] <= t[3] + t[5] / 2 <= q[1] + q[3] for q in wl9):
                    continue  # words in the picture beside it
                ov = max(0, min(x1, t[2] + t[4]) - max(x0, t[2])) * max(0, min(y1, t[3] + t[5]) - max(y0, t[3])) / float(t[4] * t[5])
                if 0.12 < ov < 0.94 and not any(q[0] in ("text", "sfx") and q[1] > t[1] and q[2] >= x0 - 8 and q[3] >= y0 - 8 and q[2] + q[4] <= x1 + 8 and q[3] + q[5] <= y1 + 8 and max(0, min(q[2] + q[4], t[2] + t[4]) - max(q[2], t[2])) * max(0, min(q[3] + q[5], t[3] + t[5]) - max(q[3], t[3])) > 0.6 * t[4] * t[5] for q in hits):
                    z9 = (slice(max(0, t[3]), t[3] + t[5]), slice(max(0, t[2]), t[2] + t[4]))
                    o9 = [int(i) for i in np.unique(lc[z9]) if i and i not in J and i not in Jd and word(sc, i) and sc[i, 4] >= 20 and samec[i] < 0.75]
                    cutj |= bool(o9)
        for t in close9:  # a line of the same text right below or above that was not taken along
            if any((q[0] != x0 or q[1] != y0) and q[0] - 6 <= (t[0] + t[2]) / 2 <= q[2] + 6 and q[1] - 6 <= (t[1] + t[3]) / 2 <= q[3] + 6 for q in todo):
                continue  # it is part of another block
            if t[3] - t[1] <= 0.035 * H and min(x1, t[2]) - max(x0, t[0]) > 0.6 * (t[2] - t[0]) and 0 <= max((t[1] + t[3]) / 2 - y1, y0 - (t[1] + t[3]) / 2) <= 1.3 * (t[3] - t[1]):
                r9 = [i for i in np.unique(lc[t[1]:t[3], t[0]:t[2]]) if i and i not in J and i not in Jd and word(sc, i) and sc[i, 4] >= 20]
                d9 = [i for i in r9 if samec[i] < 0.95]
                cutj |= len(d9) >= 6 and sum(int(sc[i, 4]) for i in d9) > 0.4 * sum(int(sc[i, 4]) for i in r9)
        he_ = float(np.median([se[i, 3] for i in E if se[i, 3] >= 10])) if any(se[i, 3] >= 10 for i in E) else 20.0
        e9 = (slice(max(0, y0 - int(1.1 * he_)), y1 + int(1.1 * he_)), slice(x0, x1))
        o9 = [int(i) for i in np.unique(le[e9]) if i and i not in E and not inp9(se, i) and 0.6 * he_ <= se[i, 3] <= 1.5 * he_ and se[i, 2] <= 2.2 * he_ and se[i, 4] >= 0.12 * he_ * he_ and samee[i] < 0.6 and not ornament(i, se)
              and not any(q[0] - 10 <= se[i, 0] + se[i, 2] / 2 <= q[2] + 10 and q[1] - 10 <= se[i, 1] + se[i, 3] / 2 <= q[3] + 10 for q in todo if q[0] != x0 or q[1] != y0)
              and not _in_box((int(se[i, 0]), int(se[i, 1]), int(se[i, 2]), int(se[i, 3])), hits, 0.7, 0.4)]
        if cutj or len(o9) >= 3:  # ... nor of the English
            if log:
                say("PAPER cut", "", (x0, y0, x1 - x0, y1 - y0), cutj, len(o9))
            continue
        ink = np.median(px[px.sum(axis=1) <= np.percentile(px.sum(axis=1), 35)], axis=0)  # (thin strokes are paler than their ink)
        if ink.max() - ink.min() < 18 and ink.max() < 110:
            ink = np.zeros(3)
        if log:
            say("PAPER ink", ink.tolist())
        pap9 = np.median(c[sl][min3(c[sl]) >= 225], axis=0)
        lets9 = dilate_((jm | em).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        lets9 |= dilate_(np.isin(lc[sl], [i for i in Jd if ornament(i, sc) or word(sc, i) and sc[i, 2] > 5 * sc[i, 3]]).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0  # (an ornament beside the text is no ground)
        gr9 = []
        for q9 in (jm, em):  # plain paper all round the old letters and the new ones, or it is text on a drawing
            rg9 = (dilate_(q9.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & ~lets9
            gr9.append(float(mean_(((max3(np.abs(c[sl] - pap9)) <= 22) if q9 is jm else (min3(c[sl]) >= 175))[rg9])) if rg9.any() else 1.0)  # (the new letters may stand on a soft tint)
        if log:
            say("PAPER ground", "", (x0, y0, x1 - x0, y1 - y0), [round(v9, 3) for v9 in gr9])
        if gr9[0] < (0.97 if y1 - y0 <= 0.025 * H else 0.98) or gr9[1] < 0.95:
            continue
        bad9 = em & (min3(c[sl]) < 200) & ~(dilate_(jm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        if float(sum_(bad9)) > 0.05 * float(sum_(em)) or float(sum_((em & np.isin(lc[sl], Jd)))) > 0.02 * float(sum_(em)):  # the English runs into the drawing here
            if log:
                say("PAPER over art", "", (x0, y0, x1 - x0, y1 - y0))
            continue
        o = out[sl]
        ch = max3(np.abs(c[sl] - o.astype(np.int16))) > 0
        for q in wl9:  # (what was done in the picture beside it stays)
            if (q[2] * q[3]) < 0.2 * H * W:
                ch[max(0, q[1] - y0):max(0, q[1] + q[3] - y0), max(0, q[0] - x0):max(0, q[0] + q[2] - x0)] &= jm[max(0, q[1] - y0):max(0, q[1] + q[3] - y0), max(0, q[0] - x0):max(0, q[0] + q[2] - x0)]
        o[ch] = C_in[sl][ch]
        paper = np.median(c[sl][min3(c[sl]) >= 225], axis=0)
        w_ = (dilate_(jm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~(dilate_(np.isin(lc[sl], Jd).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        o[w_] = paper.astype(np.uint8)
        a = alpha[sl] * (dilate_(em.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        a[np.isin(lc[sl], Jd)] = 0
        m = a > 0.004
        o[m] = (o[m].astype(np.float32) * (1 - a[m][:, None]) + ink.astype(np.float32) * a[m][:, None]).astype(np.uint8)
        text_layer[sl][ch | w_] = 0
        text_layer[sl][m] = a[m]
        done.append((x0, y0, x1, y1))
    return done


def pale_panels(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray, alpha: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, text_layer: np.ndarray) -> list:
    """A whole panel of one flat pale colour with nothing but words in it (an information page, a caption box): Japanese columns and English lines stand in other places there, so
    the panel is dealt with as one: all old words are covered with the panel's colour, all English words of the same panel are laid down where the English page has them."""
    H, W = out.shape[:2]
    log = tracing()
    done, seen_ = [], {}
    for q in sorted(hits or [], key=lambda t: -t[1]):
        if q[0] != "text" or q[1] < 0.35 or q[4] * q[5] < 0.008 * H * W:
            continue
        x, y, w, h = (int(v) for v in q[2:6])
        if any(d[0] <= x + w / 2 <= d[2] and d[1] <= y + h / 2 <= d[3] for d in done):
            continue
        z = C_in[max(0, y):y + h, max(0, x):x + w].reshape(-1, 3).astype(np.int16)
        k = (z >> 3).astype(np.int32)
        ky, kn = np.unique(k[:, 0] * 1024 + k[:, 1] * 32 + k[:, 2], return_counts=True)
        col = np.median(z[(k[:, 0] * 1024 + k[:, 1] * 32 + k[:, 2]) == ky[int(kn.argmax())]], axis=0)
        if col.min() < 150 or kn.max() < 0.3 * len(z):
            continue
        kc_ = tuple(float(v) for v in col)  # (several boxes of words often stand on the same paper colour)
        if kc_ not in seen_:
            flat = near_colour(C_in, col, 14)
            if len(seen_) > 3:
                seen_.clear()
            seen_[kc_] = (flat, *components_(flat.astype(np.uint8), connectivity=4)[1:3])
        flat, lf, sf = seen_[kc_]
        c_ = np.bincount(lf[max(0, y):y + h, max(0, x):x + w].ravel(), minlength=len(sf)); c_[0] = 0
        i = int(c_.argmax())
        px, py, pw, ph = (int(v) for v in sf[i, :4])
        if pw * ph > 0.45 * H * W or pw < 0.2 * W or ph < 0.05 * H:
            continue
        m = np.pad((lf[py:py + ph, px:px + pw] == i).astype(np.uint8), 1)
        cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        F = cv2.drawContours(np.zeros_like(m), cn, -1, 1, -1)[1:-1, 1:-1]
        if float(mean_(F)) < 0.9:  # not a plain box
            continue
        I = erode_(np.pad(F, 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0
        sl = (slice(py, py + ph), slice(px, px + pw))
        old = I & ~flat[sl]
        tb = np.zeros((ph, pw), np.uint8)
        for t in hits:
            if t[0] == "text" and t[1] >= 0.2:
                tb[max(0, t[3] - 16 - py):max(0, t[3] + t[5] + 16 - py), max(0, t[2] - 16 - px):max(0, t[2] + t[4] + 16 - px)] = 1
        if int(sum_(old)) < 300 or float(mean_(tb[old])) < 0.97:  # something else is drawn in it
            if log:
                say("PANEL art", "", (px, py, pw, ph), int(sum_(old)), round(float(mean_(tb[old])), 3) if old.any() else None)
            continue
        if float(mean_((max3(cv2.absdiff(C_in[sl], out[sl])) > 30)[old])) > 0.6:
            done.append((px, py, px + pw, py + ph))  # done already
            continue
        g = ge[sl]
        ew = float(mean_((g[I] >= 225)))
        let, bad = [], 0
        for j in np.unique(lab_ink[sl][I]):
            if j == 0 or st_ink[j, 4] < 5:
                continue
            a, b, c, d = (int(v) for v in st_ink[j, :4])
            if a < px or b < py or a + c > px + pw or b + d > py + ph or c > 0.4 * pw or d > 0.4 * ph:
                if max(c, d) < 0.05 * H:  # a letter that runs out of the box: the boxes do not match
                    bad += 1
                continue
            let.append(int(j))
        tl = [j for j in let if st_ink[j, 3] >= 9]
        if log:
            say("PANEL", "", (px, py, pw, ph), col.tolist(), "english white", round(ew, 2), "letters", len(tl), "bad", bad)
        if ew < 0.6 or len(tl) < 8 or bad:
            continue
        ink = sum(int(st_ink[j, 4]) for j in let)
        if float(sum_(((g < 110) & I & ~np.isin(lab_ink[sl], let)))) > 0.12 * ink:
            continue
        es, al = _words_box(let, alpha, ge, st_ink, lab_ink)
        if es[0].start < py + 2 or es[1].start < px + 2 or es[0].stop > py + ph - 2 or es[1].stop > px + pw - 2:
            al = al.copy()
            al[:max(0, py + 2 - es[0].start)] = 0; al[:, :max(0, px + 2 - es[1].start)] = 0
            if es[0].stop > py + ph - 2:
                al[py + ph - 2 - es[0].stop:] = 0
            if es[1].stop > px + pw - 2:
                al[:, px + pw - 2 - es[1].stop:] = 0
        o = out[sl]
        o[I] = C_in[sl][I]; text_layer[sl][I] = 0
        o[(dilate_(old.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & I] = col.astype(np.uint8)
        t = al > 0.004
        out[es][t] = (col[None, :] * (1.0 - al[t][:, None])).astype(np.uint8)
        text_layer[es][t] = al[t]
        done.append((px, py, px + pw, py + ph))
    return done


def pale_words(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray, alpha: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, text_layer: np.ndarray) -> tuple:
    """Words on one flat pale colour (a caption or information box that is cream instead of white, a label): the Japanese is covered with that colour and the whole English lines of the
    same place are laid down. Only where nothing of the drawing is touched. Returns (number done, places left)."""
    H, W = out.shape[:2]
    log = tracing()
    done, left = 0, []
    for X0, Y0, X1, Y1, _p in _merge_boxes(hits, "text", 0.35):
        X0, Y0, X1, Y1 = max(0, X0), max(0, Y0), min(W, X1), min(H, Y1)
        if (X1 - X0) * (Y1 - Y0) > 0.1 * H * W or _in_box((X0, Y0, X1 - X0, Y1 - Y0), hits, 0.6):
            continue
        P = 160
        w_ = (slice(max(0, Y0 - P), min(H, Y1 + P)), slice(max(0, X0 - P), min(W, X1 + P)))
        oy, ox = w_[0].start, w_[1].start
        c, o = C_in[w_].astype(np.int16), out[w_]
        bx = np.zeros(c.shape[:2], np.uint8)
        bx[Y0 - oy:Y1 - oy, X0 - ox:X1 - ox] = 1
        old = bx > 0
        rg = (dilate_(bx, np.ones((29, 29), np.uint8)) > 0) & ~old
        px = c[rg]
        q8 = (px >> 3).astype(np.int32)
        ky, kn = np.unique(q8[:, 0] * 1024 + q8[:, 1] * 32 + q8[:, 2], return_counts=True)
        km = ky[int(kn.argmax())]
        col = np.median(px[(q8[:, 0] * 1024 + q8[:, 1] * 32 + q8[:, 2]) == km], axis=0)
        flat = max3(np.abs(c - col)) <= 14
        fr = float(mean_(flat[rg]))
        if col.min() < 170 or fr < 0.9:
            continue
        nz = old & ~flat & (min3(c) < 150)
        if int(sum_(nz)) < 60 or float(mean_((max3(np.abs(c - o.astype(np.int16))) > 30)[nz])) > 0.1:
            continue  # nothing there, or done already
        n, lb, st, _ = components_((~flat).astype(np.uint8), connectivity=8)
        near_ = dilate_(bx, np.ones((29, 29), np.uint8)) > 0
        J = np.zeros(old.shape, bool)
        art = 0
        for i in np.unique(lb[old]):
            if i == 0:
                continue
            q = lb == i
            if float(mean_(near_[q])) > 0.97:
                J |= q
            else:
                art += int(sum_(q[old]))
        if sum_(J) < 60 or art > 0.02 * int(sum_(J)) + 20:
            if log:
                say("PALE art", "", (X0, Y0, X1 - X0, Y1 - Y0), int(sum_(J)), art)
            continue
        nz_ = (slice(max(0, Y0 - 60), Y1 + 60), slice(max(0, X0 - 330), X1 + 330))  # English set beside the Japanese that still stands: that comes off first
        pz_ = (text_layer[nz_] > 0.004) | (dilate_(((max3(np.abs(C_in[nz_].astype(np.int16) - out[nz_])) > 60) & (max3(out[nz_]) < 140)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        if pz_.any():
            for t in hits:
                if t[0] in ("text", "sfx", "bubble") and t[1] >= 0.3 and max(0, min(X1, t[2] + t[4]) - max(X0, t[2])) * max(0, min(Y1, t[3] + t[5]) - max(Y0, t[3])) < 0.3 * t[4] * t[5]:
                    pz_[max(0, t[3] - 6 - nz_[0].start):max(0, t[3] + t[5] + 6 - nz_[0].start), max(0, t[2] - 6 - nz_[1].start):max(0, t[2] + t[4] + 6 - nz_[1].start)] = False
            _, lp_ = labels_(dilate_(pz_.astype(np.uint8), np.ones((15, 41), np.uint8)))  # whole lines, but only those that begin close by
            cl_ = np.zeros(pz_.shape, bool)
            cl_[:, max(0, X0 - 110 - nz_[1].start):X1 + 110 - nz_[1].start] = True
            iz_ = np.unique(lp_[pz_ & cl_])
            pz_ &= np.isin(lp_, iz_[iz_ > 0])
            if int(sum_(pz_)) >= 60:
                pz_ = (dilate_(pz_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (max3(np.abs(C_in[nz_].astype(np.int16) - out[nz_])) > 0)
                out[nz_][pz_] = C_in[nz_][pz_]
                text_layer[nz_][pz_] = 0
        let = _letters_near((X0, Y0, X1, Y1), ge, st_ink, lab_ink, 24, strict=True)
        if not let:  # the English page has them a little further to the side
            let = _letters_near((max(0, X0 - 90), Y0, min(W, X1 + 90), Y1), ge, st_ink, lab_ink, 24, strict=True)
            if any(t[0] in ("text", "sfx", "bubble") and t[1] >= 0.3 and t[2] <= st_ink[i, 0] + st_ink[i, 2] / 2 <= t[2] + t[4] and t[3] <= st_ink[i, 1] + st_ink[i, 3] / 2 <= t[3] + t[5]
                   and max(0, min(X1, t[2] + t[4]) - max(X0, t[2])) * max(0, min(Y1, t[3] + t[5]) - max(Y0, t[3])) < 0.3 * t[4] * t[5] for i in let for t in hits):
                let = []
        let = [i for i in let if not (text_layer[st_ink[i, 1]:st_ink[i, 1] + st_ink[i, 3], st_ink[i, 0]:st_ink[i, 0] + st_ink[i, 2]] > 0.3).any()]
        fit = None
        if let:  # is that all the English there? (handwriting comes out in bits)
            zz_ = (slice(max(0, Y0 - 20), Y1 + 20), slice(max(0, X0 - 20), X1 + 20))
            al_, rest_ = set(let), 0
            for i in np.unique(lab_ink[zz_]):
                if i and int(i) not in al_ and st_ink[i, 2] <= 160 and st_ink[i, 3] <= 160 and st_ink[i, 4] >= 12:
                    rest_ += int(st_ink[i, 4])
            if rest_ > 0.25 * sum(int(st_ink[i, 4]) for i in let):
                let = []
        if let:
            ly0, lx0 = min(st_ink[i, 1] for i in let), min(st_ink[i, 0] for i in let)
            ly1, lx1 = max(st_ink[i, 1] + st_ink[i, 3] for i in let), max(st_ink[i, 0] + st_ink[i, 2] for i in let)
            es, al = _words_box(let, alpha, ge, st_ink, lab_ink)
            free = (flat | (dilate_(J.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)) & (max3(np.abs(c - o.astype(np.int16))) <= 4)
            room = erode_(np.pad(free.astype(np.uint8), 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1]
            for t in hits:  # never into another block of words
                if t[0] in ("text", "sfx", "bubble") and t[1] >= 0.35 and max(0, min(X1, t[2] + t[4]) - max(X0, t[2])) * max(0, min(Y1, t[3] + t[5]) - max(Y0, t[3])) < 0.3 * t[4] * t[5]:
                    room[max(0, t[3] - oy):max(0, t[3] + t[5] - oy), max(0, t[2] - ox):max(0, t[2] + t[4] - ox)] = 0
            fit = _fit_words(al, room, ((es[1].start + es[1].stop) / 2.0 - ox, (es[0].start + es[0].stop) / 2.0 - oy), scales=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7))
            if fit is not None:  # it must land where the Japanese was
                cx, cy = fit[2] + fit[0].shape[1] / 2.0 + ox, fit[1] + fit[0].shape[0] / 2.0 + oy
                if not (X0 - 40 <= cx <= X1 + 40 and Y0 - 40 <= cy <= Y1 + 40):
                    fit = None
        if log:
            say("PALE", "", (X0, Y0, X1 - X0, Y1 - Y0), col.tolist(), round(fr, 2), "letters", len(let), "scale", fit and fit[3])
        if fit is None:
            left.append((X0, Y0, X1 - X0, Y1 - Y0, "no whole English words that fit here"))
            continue
        a2, py, px_, _sc = fit
        o[dilate_(J.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = col.astype(np.uint8)
        nl = np.zeros(old.shape, np.float32)
        nl[py:py + a2.shape[0], px_:px_ + a2.shape[1]] = a2
        m = nl > 0.004
        o[m] = (col[None, :] * (1.0 - nl[m][:, None])).astype(np.uint8)
        text_layer[w_][m] = nl[m]
        done += 1
    return done, left


def finder_bubbles(out: np.ndarray, C_in: np.ndarray, hits, ge: np.ndarray, alpha: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, text_layer: np.ndarray, made=()) -> tuple:
    """Every bubble the finder sees that is still Japanese (glowing ones without an outline too), or whose words came out cut through: the whole words of that place, on the bubble's own white.
    Returns (bubbles lettered, places left)."""
    H, W = out.shape[:2]
    log = tracing()
    done, left = 0, []
    bubs = _merge_boxes(hits, "bubble", 0.5)

    def undo(X0, Y0, X1, Y1):
        """The page as it was at this place: the words in the box and whatever was wiped along with them, but nothing of the other bubbles."""
        P = 150
        w_ = (slice(max(0, Y0 - P), min(H, Y1 + P)), slice(max(0, X0 - P), min(W, X1 + P)))
        ch = any3((out[w_] != C_in[w_]))
        for q in bubs:
            if max(0, min(q[2], X1) - max(q[0], X0)) * max(0, min(q[3], Y1) - max(q[1], Y0)) < 0.5 * min((q[2] - q[0]) * (q[3] - q[1]), (X1 - X0) * (Y1 - Y0)):
                ch[max(0, q[1] - w_[0].start):max(0, q[3] - w_[0].start), max(0, q[0] - w_[1].start):max(0, q[2] - w_[1].start)] = False
        for q in made:  # words that were checked and are whole stay
            if max(0, min(q[0] + q[2], X1) - max(q[0], X0)) * max(0, min(q[1] + q[3], Y1) - max(q[1], Y0)) < 0.5 * (X1 - X0) * (Y1 - Y0):
                ch[max(0, q[1] - w_[0].start):max(0, q[1] + q[3] - w_[0].start), max(0, q[0] - w_[1].start):max(0, q[0] + q[2] - w_[1].start)] = False
        _, l_ = labels_(dilate_(ch.astype(np.uint8), np.ones((21, 21), np.uint8)))
        i_ = np.unique(l_[Y0 - w_[0].start:Y1 - w_[0].start, X0 - w_[1].start:X1 - w_[1].start])
        m = ch & np.isin(l_, i_[i_ > 0])
        out[w_][m] = C_in[w_][m]
        text_layer[w_][m] = 0
    texts = _merge_boxes(hits, "text", 0.4) + [t for t in _merge_boxes(hits, "sfx", 0.4) if _in_box((t[0], t[1], t[2] - t[0], t[3] - t[1]), hits, 0.8)]  # (a sound effect in a text box is text)
    for b in bubs:
        X0, Y0, X1, Y1 = max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
        bw, bh = X1 - X0, Y1 - Y0
        if bw * bh > 0.12 * H * W or bw < 40 or bh < 40:
            continue
        if any((lambda v_: v_ > 0.5 * bw * bh or v_ > 0.8 * q[2] * q[3])(max(0, min(X1, q[0] + q[2]) - max(X0, q[0])) * max(0, min(Y1, q[1] + q[3]) - max(Y0, q[1]))) for q in made):
            continue  # its words were just set whole
        sl = (slice(Y0, Y1), slice(X0, X1))
        c, o = C_in[sl].astype(np.int16), out[sl]
        lay = text_layer[sl]
        chg = max3(np.abs(c - o)) > 30
        put = lay > 0.3
        cutn, minor, cover = 0, False, 0.0
        if int(sum_(put)) > 40:
            z_ = np.zeros(put.shape, bool)
            for q in hits:
                if q[0] in ("text", "sfx") and q[1] >= 0.4 and _in_box(q[2:6], [("bubble", 1.0, X0, Y0, bw, bh)], 0.8):
                    z_[max(0, q[3] - 6 - Y0):max(0, q[3] + q[5] + 6 - Y0), max(0, q[2] - 6 - X0):max(0, q[2] + q[4] + 6 - X0)] = True
            nw_ = (min3(o) < 225)
            no_, lo_, so_, _ = components_(nw_.astype(np.uint8), connectivity=8)
            ed_ = dilate_((ge[sl] < 170).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            for i in range(1, no_):
                x_, y_, w_, h_, a_ = (int(v) for v in so_[i])
                if a_ < 6 or x_ == 0 or y_ == 0 or x_ + w_ == bw or y_ + h_ == bh or w_ > 0.97 * bw or h_ > 0.6 * bh:
                    continue
                q_ = (slice(max(0, y_ - 6), y_ + h_ + 6), slice(max(0, x_ - 6), x_ + w_ + 6))
                cm_ = lo_[q_] == i
                if float(mean_(z_[q_][cm_])) < 0.95 or float(mean_(chg[q_][cm_])) > 0.4 or float(mean_((lay[q_] > 0.004)[cm_])) > 0.1 or (float(mean_(ed_[q_][cm_])) > 0.7 and float(mean_(((max3(c[q_]) - min3(c[q_])) > 50)[cm_])) < 0.5):
                    continue
                rg_ = (dilate_(cm_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (dilate_(cm_.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
                if rg_.any() and float(mean_((min3(c[q_]) >= 225)[rg_])) >= 0.6:
                    m = (dilate_(cm_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (lay[q_] <= 0.004) & ((lo_[q_] == i) | ~nw_[q_])
                    o[q_][m] = 255
            M = 60
            es = (slice(max(0, Y0 - M), min(H, Y1 + M)), slice(max(0, X0 - M), min(W, X1 + M)))
            tp = (lay * put).astype(np.float32)
            ty, tx = nonzero_(put)
            tp = tp[ty.min():ty.max() + 1, tx.min():tx.max() + 1]
            big_ = alpha[es].astype(np.float32)
            if tp.shape[0] >= big_.shape[0] or tp.shape[1] >= big_.shape[1]:
                continue
            m_ = cv2.matchTemplate(big_, tp, cv2.TM_CCORR)
            _, v, _, pt = cv2.minMaxLoc(m_)
            if v < 0.93 * float(sum_((tp * tp))):
                continue  # made smaller, or set anew: those are whole
            w0 = (es[0].start + pt[1], es[1].start + pt[0])
            lb = lab_ink[w0[0]:w0[0] + tp.shape[0], w0[1]:w0[1] + tp.shape[1]]
            ids, n_ = np.unique(lb[tp > 0.3], return_counts=True)
            for i, k in zip(ids, n_):
                if i and 12 <= st_ink[i, 3] <= max(130, 0.6 * bh) and 40 <= st_ink[i, 4] <= 60000 and 0.08 < k / st_ink[i, 4] < 0.85:
                    cutn += 1
            have = {int(i): int(k) for i, k in zip(ids, n_)}
            want_ = _letters_near((X0, Y0, X1, Y1), ge, st_ink, lab_ink)
            aw_ = sum(int(st_ink[i, 4]) for i in want_)
            cover = sum(min(have.get(int(i), 0), int(st_ink[i, 4])) for i in want_) / aw_ if aw_ and len(want_) >= 3 else 0.0
            cutn += 0 if len(ids) < 4 else sum(1 for i in want_ if st_ink[i, 4] >= 60 and have.get(i, 0) < 0.08 * st_ink[i, 4])  # letters that are not there at all
            small = 0
            if len(ids) >= 3:  # an I, an apostrophe, a dot that is not there
                small = sum(1 for i in want_ if st_ink[i, 4] >= 12 and have.get(i, 0) < 0.15 * st_ink[i, 4])
            minor = cutn < max(2, 0.12 * len(ids)) and small > 0
            if minor:
                cutn = 99
            if log and cutn:
                say("CUT?", "", (X0, Y0, bw, bh), "letters", len(ids), "cut", cutn)
            if cutn < max(2, 0.12 * len(ids)):
                continue
        else:
            tx_ = [t for t in texts if max(0, min(t[2], X1) - max(t[0], X0)) * max(0, min(t[3], Y1) - max(t[1], Y0)) > 0.6 * (t[2] - t[0]) * (t[3] - t[1])]
            if not tx_:
                continue
            nonw = min3(c) < 225
            jz = np.zeros(nonw.shape, bool)
            for t in tx_:
                jz[max(0, t[1] - Y0):t[3] - Y0, max(0, t[0] - X0):t[2] - X0] = True
            if not (nonw & jz).any() or float(mean_(chg[nonw & jz])) > 0.1:
                continue
        g = cv2.cvtColor(C_in[sl], cv2.COLOR_BGR2GRAY)
        wh = (min3(c) >= 232).astype(np.uint8)
        nonw = wh == 0
        n, lb, st, _ = components_(nonw.astype(np.uint8), connectivity=8)
        jp = np.zeros(nonw.shape, bool)
        tz = np.zeros(nonw.shape, bool)
        for t in texts:
            if max(0, min(t[2], X1) - max(t[0], X0)) * max(0, min(t[3], Y1) - max(t[1], Y0)) > 0.6 * (t[2] - t[0]) * (t[3] - t[1]):
                tz[max(0, t[1] - 8 - Y0):t[3] + 8 - Y0, max(0, t[0] - 8 - X0):t[2] + 8 - X0] = True
        for i in range(1, n):
            q = lb == i
            if st[i, 4] >= 4 and float(mean_(tz[q])) > 0.95 and not (st[i, 0] == 0 or st[i, 1] == 0 or st[i, 0] + st[i, 2] == bw or st[i, 1] + st[i, 3] == bh):
                jp |= q
        lb0, st0, n0 = lb, st, n
        az = np.zeros(nonw.shape, bool)
        for q in hits:
            if q[0] in ("text", "sfx") and q[1] >= 0.2:
                az[max(0, q[3] - 8 - Y0):max(0, q[3] + q[5] + 8 - Y0), max(0, q[2] - 8 - X0):max(0, q[2] + q[4] + 8 - X0)] = True
        ed_ = dilate_((ge[sl] < 170).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        col_ = (max3(c) - min3(c)) > 50
        for i in range(1, n):
            x_, y_, w_, h_, a_ = (int(v) for v in st[i])
            if a_ < 30 or x_ == 0 or y_ == 0 or x_ + w_ == bw or y_ + h_ == bh or w_ > 0.8 * bw or h_ > 0.95 * bh:
                continue
            q_ = (slice(max(0, y_ - 6), y_ + h_ + 6), slice(max(0, x_ - 6), x_ + w_ + 6))
            cm_ = lb[q_] == i
            if jp[q_][cm_].any() or float(mean_(az[q_][cm_])) < 0.8 or not (float(mean_(col_[q_][cm_])) > 0.4 or float(mean_(ed_[q_][cm_])) < 0.4):
                continue
            rg_ = (dilate_(cm_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~cm_
            if float(mean_((wh[q_] > 0)[rg_])) >= 0.6:
                jp[q_] |= cm_
        reg = morph_(((wh > 0) | (dilate_(jp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lb, st, _ = components_(reg, connectivity=4)
        if n < 2 or not jp.any():
            if log:
                say("FBUB no white", "", (X0, Y0, bw, bh))
            if cutn and not minor:
                undo(X0, Y0, X1, Y1)
                left.append((X0, Y0, bw, bh, "words partly on the drawing, left as they were"))
            continue
        k = int(np.argmax(np.bincount(lb[jp], minlength=n)[1:])) + 1
        reg = (lb == k)
        hard = edged = 0  # letters that do not stand free on white: they lie on the drawing, with an edge of their own
        for i in range(1, n0):
            x_, y_, w_, h_ = (int(v) for v in st0[i, :4])
            if st0[i, 4] < 30:
                continue
            q_ = (slice(max(0, y_ - 14), y_ + h_ + 14), slice(max(0, x_ - 14), x_ + w_ + 14))
            cm_ = (lb0[q_] == i) & jp[q_]
            if cm_.any():
                rg_ = (dilate_(cm_.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~jp[q_]
                fw_ = float(mean_((wh[q_] > 0)[rg_]))
                if fw_ < 0.7:
                    hard += int(sum_(cm_))
                    r5_ = (dilate_(cm_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~(dilate_(jp[q_].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                    edged += int(sum_(cm_)) if r5_.any() and float(mean_((min3(c[q_])[r5_] >= 205))) >= 0.8 else 0
                if log and os.environ.get("LT_DBGB"):
                    say("  hard?", (x_ + X0, y_ + Y0, w_, h_), int(st0[i, 4]), round(fw_, 2))
        if log:
            say("EDGED", "", (X0, Y0, bw, bh), hard, edged)
        glow_ = 0 < hard <= 0.3 * int(sum_(jp)) and edged >= 0.9 * hard and sum_(reg) >= 0.5 * bw * bh and not cutn
        if glow_:  # the edge of a glowing bubble: those letters have a white edge all round, filled white nothing of them shows
            hard = 0
        stand = nonw & tz & ~jp  # old lettering that runs into the drawing round it: it can't be taken off cleanly
        if int(sum_((col_ & jp))) > 200:  # more lettering in the same colour, where the finder saw none
            hue_ = np.median(c[col_ & jp], axis=0)
            az |= max3(np.abs(c - hue_)) <= 45
        rest = int(sum_((col_ & az & ~jp & (dilate_(jp.astype(np.uint8), np.ones((161, 161), np.uint8)) > 0) & (dilate_(reg.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0))))  # coloured lettering that would stay behind
        if rest > max(150, 0.15 * int(sum_(jp))) or float(mean_(reg[jp])) < 0.93 or sum_(reg) < 0.3 * bw * bh or hard > 0.12 * int(sum_(jp)) or int(sum_((stand & (dilate_(jp.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (g < 120)))) > 0.35 * int(sum_(jp)):
            if log:
                say("FBUB art", "", (X0, Y0, bw, bh), round(float(mean_(reg[jp])), 2), round(sum_(reg) / bw / bh, 2), 'hard', hard, 'rest', rest, int(sum_(stand)), int(sum_(jp)))
            if cutn and not minor and cover < 0.88:  # whole words or nothing
                undo(X0, Y0, X1, Y1)
            if log:
                say("COVER", round(cover, 2))
            left.append((X0, Y0, bw, bh, "words partly on the drawing, left as they were" if not minor else "a dot or thin letter may be missing here"))
            continue
        let = _letters_near((X0, Y0, X1, Y1), ge, st_ink, lab_ink)
        if len(let) >= 6:  # bits of the outline and of the drawing next to it: they stand clear of the words, or are far longer than a letter
            hm_ = float(np.median([st_ink[i, 3] for i in let if st_ink[i, 4] >= 25] or [20]))
            if log:
                say("LETS", "", [st_ink[i, :5].tolist() for i in let])
            bd_ = [i for i in let if 0.6 * hm_ <= st_ink[i, 3] <= 1.5 * hm_]
            def odd_(i):
                x_, y_, w_, h_ = (int(v) for v in st_ink[i, :4])
                gap = min((max(0, x_ - st_ink[j, 0] - st_ink[j, 2], st_ink[j, 0] - x_ - w_) + max(0, y_ - st_ink[j, 1] - st_ink[j, 3], st_ink[j, 1] - y_ - h_) for j in bd_ if j != i), default=0)
                return gap > 1.3 * hm_ or (w_ > 2.2 * hm_ and not (0.8 * hm_ <= h_ <= 1.3 * hm_) and h_ > 0.35 * hm_)
            own_ = dilate_((nonw & ~jp & (g < 140)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            def tip_(i):  # a loose tip of the outline: the colour page has it too, at the same place
                x_, y_, w_, h_ = (int(v) for v in st_ink[i, :4])
                q_ = (slice(max(Y0, y_), min(Y1, y_ + h_)), slice(max(X0, x_), min(X1, x_ + w_)))
                if q_[0].stop <= q_[0].start or q_[1].stop <= q_[1].start:
                    return False
                p_ = own_[q_[0].start - Y0:q_[0].stop - Y0, q_[1].start - X0:q_[1].stop - X0][lab_ink[q_] == i]
                return p_.size > 0 and float(mean_(p_)) > 0.4
            let = [i for i in let if not odd_(i) and not tip_(i)]
        def inside_():
            """Everything that stands free inside the same bubble of the English page (hollow or drawn letters)."""
            core_ = erode_(np.pad(reg.astype(np.uint8), 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0
            if not core_.any() or float(mean_((ge[sl][core_] >= 190))) < 0.4:
                return []
            ins, area_ = [], 0
            for i in np.unique(lab_ink[sl][core_]):
                if not i:
                    continue
                x_, y_, w_, h_, a_ = (int(v) for v in st_ink[i, :5])
                if a_ < 8 or x_ < X0 or y_ < Y0 or x_ + w_ > X1 or y_ + h_ > Y1 or w_ > 0.95 * bw or h_ > 0.9 * bh:
                    continue
                if float(mean_(core_[lab_ink[sl] == i])) > 0.9:
                    ins.append(int(i)); area_ += a_
            out_ = int(sum_(((lab_ink[sl] > 0) & (erode_(core_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~np.isin(lab_ink[sl], ins))))
            if log:
                say("INSIDE", "", (X0, Y0, bw, bh), len(ins), area_, "other", out_)
            return ins if ins and area_ >= 200 and out_ < 0.15 * area_ else []
        fit = None
        if let:
            ly0, lx0 = min(st_ink[i, 1] for i in let), min(st_ink[i, 0] for i in let)
            ly1, lx1 = max(st_ink[i, 1] + st_ink[i, 3] for i in let), max(st_ink[i, 0] + st_ink[i, 2] for i in let)
            es, al = _words_box(let, alpha, ge, st_ink, lab_ink)
            room = erode_(np.pad(reg.astype(np.uint8), 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1]
            if X0 <= 2 or X1 >= W - 2 or Y0 <= 2 or Y1 >= H - 2:
                room = room & reg.astype(np.uint8)
            zy, zx = nonzero_(room)
            if len(zy):
                want = (0.5 * float(mean_(zx)) + 0.5 * ((es[1].start + es[1].stop) / 2.0 - X0), 0.5 * float(mean_(zy)) + 0.5 * ((es[0].start + es[0].stop) / 2.0 - Y0))
                fit = _fit_words(al, room, want, scales=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55))
                if fit is None or fit[3] < 0.7:
                    f2_ = _rewrap(al, room, (float(mean_(zx)), float(mean_(zy))), fit[3] + 0.1 if fit else 0.0)
                    fit = f2_ if f2_ is not None else fit
        if fit is None and not cutn:
            let2 = inside_()
            if let2:
                lx0, ly0 = int(st_ink[let2, 0].min()) - 2, int(st_ink[let2, 1].min()) - 2
                lx1, ly1 = int((st_ink[let2, 0] + st_ink[let2, 2]).max()) + 2, int((st_ink[let2, 1] + st_ink[let2, 3]).max()) + 2
                es = (slice(max(0, ly0), min(H, ly1)), slice(max(0, lx0), min(W, lx1)))
                al = alpha[es] * (dilate_(np.isin(lab_ink[es], let2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                cn_, _ = cv2.findContours(reg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                full_ = cv2.drawContours(np.zeros(reg.shape, np.uint8), cn_, -1, 1, -1)  # the whole bubble, the places of the old letters too
                room = erode_(np.pad(full_, 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1]
                fit = _fit_words(al, room, ((es[1].start + es[1].stop) / 2.0 - X0, (es[0].start + es[0].stop) / 2.0 - Y0), scales=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7))
                let = let2
                if fit is not None:
                    jp = jp | ((erode_(np.pad(full_, 1), np.ones((5, 5), np.uint8))[1:-1, 1:-1] > 0) & nonw)
        if glow_ and (fit is None or fit[3] < 0.85):
            left.append((X0, Y0, bw, bh, "words partly on the drawing, left as they were"))
            continue
        if minor and (fit is None or fit[3] < 0.85):
            left.append((X0, Y0, bw, bh, "a dot or thin letter may be missing here"))
            continue
        if log:
            say("FBUB", "", (X0, Y0, bw, bh), "cut" if cutn else "still", "letters", len(let), "scale", fit and fit[3])
        if fit is None:
            if cutn and not minor:  # whole words or nothing
                undo(X0, Y0, X1, Y1)
            left.append((X0, Y0, bw, bh, "the English words do not fit this bubble" if let else "no whole English words found for this bubble"))
            continue
        if cutn and int(sum_(put)) > 40 and let and sum(int(st_ink[i, 4]) for i in let) < 0.93 * sum(k for i, k in have.items() if i and st_ink[i, 3] <= 0.6 * bh and st_ink[i, 2] <= 0.95 * bw and k > 0.5 * st_ink[i, 4]):
            left.append((X0, Y0, bw, bh, "a letter may be missing here"))  # fewer letters than stand there already: no repair
            continue
        a2, py, px, _sc = fit
        ok_w = (wh > 0) & reg
        paper = np.median(C_in[sl][ok_w], axis=0)
        if cutn:
            undo(X0, Y0, X1, Y1)
        wipe = (dilate_(jp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (reg | jp | (g > 130))
        o[wipe] = paper.astype(np.uint8)
        nl = np.zeros(lay.shape, np.float32)
        nl[py:py + a2.shape[0], px:px + a2.shape[1]] = a2
        m = nl > 0.004
        o[m] = (paper[None, :] * (1.0 - nl[m][:, None])).astype(np.uint8)
        lay[m] = nl[m]
        done += 1
    return done, left


def empty_panel_text(out: np.ndarray, C_in: np.ndarray, Ew: np.ndarray) -> int:
    """White lettering on a flat dark panel that the colour page has emptied (a caption box, a title bar): nothing of the colour page's is in it
    any more, so whatever bright strokes the English page has inside the panel are the English lettering. The panel's inside is lifted to the
    English page's brightness (never darkened), so the colour panel, its edge and everything outside it stay exactly as they are."""
    H, W = out.shape[:2]
    mx = max3(C_in)
    mn = min3(C_in)
    k = np.ones((7, 7), np.uint8)
    flat = ((mx < 60) & ((dilate_(mx, k).astype(np.int16) - erode_(mx, k).astype(np.int16)) <= 14)).astype(np.uint8)
    flat = morph_(flat, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab, st, _ = components_(flat, connectivity=8)
    ge = cv2.cvtColor(Ew, cv2.COLOR_BGR2GRAY)
    done = 0
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 15000 or min(w, h) < 60 or a < 0.88 * w * h:  # a caption box / title bar is a solid rectangle; a black shape of the artwork (a leg, a mouth, a night sky) is not
            continue
        if int(np.percentile(mx[lab == i], 99)) > 40:
            continue
        pm = (lab == i).astype(np.uint8)
        inner = erode_(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
        if int(sum_(inner)) < 10000:
            continue
        br = (ge >= 110) & inner
        fr = float(sum_(br)) / float(sum_(inner))
        if fr < 0.003 or fr > 0.5:  # nothing to lay, or the English page has artwork (not lettering) here
            continue
        near = dilate_(br.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        m = near & inner
        out[inner] = C_in[inner]  # whatever an earlier pass left inside the empty panel (white patches, half letters) goes first
        up = np.maximum(out[m], Ew[m])
        out[m] = up
        done += int(sum_(m))
    return done

def far_from_words(out: np.ndarray, before: np.ndarray, hits) -> None:
    """Takes back what a pass has just changed far from all words the finder sees (the whites of eyes in a black face look like lettering to it)."""
    if not hits:
        return
    H, W = out.shape[:2]
    if same_(out, before):
        return
    nt = np.ones((H, W), np.uint8)
    for q in hits:
        if (q[0] in ("text", "bubble") or _in_box(q[2:6], hits, 0.6)) and q[1] >= 0.25:
            nt[max(0, q[3]):q[3] + q[5], max(0, q[2]):q[2] + q[4]] = 0
    far = cv2.distanceTransform(nt, cv2.DIST_L2, 3) > 90
    nl, lb = labels_(dilate_(any3((out != before)).astype(np.uint8), np.ones((9, 9), np.uint8)))
    at = np.zeros(nl, bool)
    at[lb[~far]] = True
    m = (lb > 0) & ~at[lb]
    out[m] = before[m]
    chg = any3((out != before))
    if not chg.any():
        return
    n, lb, st, _ = components_(dilate_(chg.astype(np.uint8), np.ones((5, 21), np.uint8)), connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if h > 120 or a < 200:
            continue
        e = int(0.8 * h)
        for sl in ((slice(y, y + h), slice(max(0, x - e), x + 12)), (slice(y, y + h), slice(x + w - 12, min(W, x + w + e)))):
            b = before[sl].astype(np.int16)
            if b.size == 0 or np.median(max3(b)) > 110:
                continue
            old = (max3(b) > 170) & ~chg[sl]
            if tracing():
                say('BESIDE', (x, y, w, h), round(float(mean_(old)), 2))
            if float(mean_(old)) > 0.08:
                z = lb == i
                out[z] = before[z]
                break


def halo_labels(out: np.ndarray, C_in: np.ndarray, Ew: np.ndarray, protect: np.ndarray, hits=None) -> int:
    """Labels on a flat dark panel (a diagram on navy, say): the colour page has Japanese lettering with a white halo, the English page the same label in
    English with a white halo. Cover the whole Japanese label with the flat panel colour measured around it, then lay the English label (halo and all) on top.
    Only flat dark panels qualify: text that sits partly on artwork, and every real bubble / box, is left to the other passes."""
    H, W = out.shape[:2]
    gcc = cv2.cvtColor(C_in, cv2.COLOR_BGR2GRAY)
    ge_ = cv2.cvtColor(Ew, cv2.COLOR_BGR2GRAY)
    white = (min3(C_in) >= 232).astype(np.uint8)
    wclose = morph_(white, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    hsv_ = cv2.cvtColor(C_in, cv2.COLOR_BGR2HSV)
    _grn = (hsv_[..., 0] >= 35) & (hsv_[..., 0] <= 90) & (hsv_[..., 1] > 50)  # green pointer lines and their dots are artwork, not lettering
    strokes = (((gcc < 150) | (hsv_[..., 1] > 110)) & (wclose == 0) & ~_grn).astype(np.uint8)  # Japanese glyph strokes: dark or coloured, not part of the white halo itself
    n, lab, st, _ = components_(strokes, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 6 or a > 3000 or max(w, h) > 110:
            continue
        sl = (slice(max(0, y - 10), y + h + 10), slice(max(0, x - 10), x + w + 10))
        mm = (lab[sl] == i).astype(np.uint8)
        ring = (dilate_(mm, np.ones((13, 13), np.uint8)) > 0) & (mm == 0)
        if sum_(ring) and float(mean_(white[sl][ring])) >= 0.45:
            keep[i] = True
    S = keep[lab]
    lab = strokes = wclose = None
    if not S.any():
        S[0, 0] = True  # nothing Japanese here: only English-only labels (below) can apply; the group-size test drops this dummy
    Sd = dilate_(S.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71))) > 0
    zone = ((white > 0) & Sd) | (dilate_(S.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    zone = morph_(zone.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    Sd = None
    _wz = (white > 0).astype(np.uint8)
    _thick = cv2.distanceTransform((gcc >= 170).astype(np.uint8), cv2.DIST_L2, 5) > 15  # a big white area is artwork (fin, legs), never halo
    _artm = dilate_(_thick.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    _wz[_artm] = 0
    for _ in range(3):
        zone = (dilate_(zone, np.ones((21, 21), np.uint8)) & _wz) | zone
    zone = dilate_(zone, np.ones((5, 5), np.uint8))
    grp = dilate_(zone, np.ones((25, 25), np.uint8))
    ng, lg, sg, _ = components_(grp, connectivity=8)
    blobs = []
    left = []; _force = False
    zm_full = lambda sl, zm: (sl, zm)
    for i in range(1, ng):
        x, y, w, h, a = (int(v) for v in sg[i])
        if a < 1200:
            continue
        sl = (slice(max(0, y - 24), min(H, y + h + 24)), slice(max(0, x - 24), min(W, x + w + 24)))
        zm = ((lg[sl] == i) & (zone[sl] > 0)).astype(np.uint8)
        if int(sum_(zm)) < 600:
            continue
        if float(mean_(protect[sl][zm > 0])) > 0.05:
            continue
        if hits:  # a white path through black rock looks like a halo too: only where the finder sees words
            tz_ = np.zeros(zm.shape, bool)
            for q in hits:
                if q[0] in ("text", "sfx") and q[1] >= 0.25:
                    tz_[max(0, q[3] - 14 - sl[0].start):max(0, q[3] + q[5] + 14 - sl[0].start), max(0, q[2] - 14 - sl[1].start):max(0, q[2] + q[4] + 14 - sl[1].start)] = True
            if float(mean_(tz_[zm > 0])) < 0.4:
                continue
            if int(sum_((~tz_ & (zm > 0)))) > 80:  # its white edge runs on into a white shape of the drawing
                left.append(zm_full(sl, zm))
                continue
        ring = (dilate_(zm, np.ones((21, 21), np.uint8)) > 0) & (dilate_(zm, np.ones((5, 5), np.uint8)) == 0)
        if sum_(ring) < 200:
            continue
        _hq = hsv_[sl]
        _blue = (_hq[..., 0] >= 100) & (_hq[..., 0] <= 135) & (_hq[..., 1] > 120) & (_hq[..., 2] > 80)
        _sz = (S[sl] & (zm > 0))
        if int(sum_(_sz)) and float(mean_(_blue[_sz])) >= 0.35:  # a blue title lettering is not a halo label
            continue
        if int(sum_(_thick[sl][dilate_(zm, np.ones((81, 81), np.uint8)) > 0])) > 50:  # sits against big white artwork (a different colour behind it): not transplanted, left exactly as the colour page has it
            left.append(zm_full(sl, zm))
            continue
        if (_artm[sl] & (dilate_(zm, np.ones((9, 9), np.uint8)) > 0)).any():  # part of it could not be cleaned: whole or not at all
            left.append(zm_full(sl, zm))
            continue
        _wf = float(mean_((white[sl][ring] > 0)))
        _nw = ring & (white[sl] == 0)
        if tracing():
            say("HALOL", "", x, y, w, h, "white", round(_wf, 2), "dark", round(float(mean_((gcc[sl][_nw] < 100))), 3) if _nw.any() else None)
        if _wf > 0.3 or sum_(_nw) < 150 or float(mean_((gcc[sl][_nw] < 100))) < 0.96:  # not a flat dark panel all round (partly on the monster / artwork: left for you)
            if _wf <= 0.3 and sum_(_nw) >= 150 and float(mean_((gcc[sl][_nw] < 100))) >= 0.9 and int(sum_(zm)) >= 15000:  # nearly: its last lines run over a figure. Left whole in Japanese, with nothing English laid over it
                left.append(zm_full(sl, zm)); _force = True
            continue
        pix = C_in[sl][_nw & (gcc[sl] < 100)].astype(np.int16)
        _md = np.median(pix, axis=0)
        if float(mean_((np.abs(pix - _md).max(axis=1) <= 22))) < 0.8:  # one flat colour all round (a thin pointer line or antialiasing may differ)
            continue
        pix = pix[np.abs(pix - _md).max(axis=1) <= 22]
        _pc0 = np.median(pix, axis=0)
        _pw = (slice(max(0, y - 700), min(H, y + h + 700)), slice(max(0, x - 700), min(W, x + w + 700)))
        _pf = (max3(np.abs(C_in[_pw].astype(np.int16) - _pc0)) <= 22).astype(np.uint8)
        _pn, _pl, _ps, _ = components_(_pf, connectivity=4)
        _ids = np.unique(_pl[sl[0].start - _pw[0].start:sl[0].stop - _pw[0].start, sl[1].start - _pw[1].start:sl[1].stop - _pw[1].start][ring & _nw])
        _ids = _ids[_ids > 0]
        _pa = int(_ps[_ids, cv2.CC_STAT_AREA].max()) if len(_ids) else 0
        if tracing():
            say("PANEL", "", x, y, w, h, "area", _pa, _pc0.tolist())
        if _pa < 90000 and (_pa < 45000 or int(_pc0.max() - _pc0.min()) >= 60):
            continue
        blobs.append((i, sl, _pc0, zm))
    lg = hsv_ = zone = grp = _wz = _thick = None
    _zall = np.zeros((H, W), np.uint8)
    for i, sl, col, zm in blobs:
        _zall[sl] |= zm
    _orph = S & ~(dilate_(_zall, np.ones((15, 15), np.uint8)) > 0)
    _bigorph = False
    for b in blobs:
        i, sl, col, zm = b
        _zf = np.zeros((H, W), np.uint8)
        _zf[sl] = zm
        _band = dilate_(_zf, cv2.getStructuringElement(cv2.MORPH_RECT, (701, 31))) > 0
        if int(sum_((_orph & _band))) >= 1000:
            _bigorph = True
    if _bigorph:  # the whole menu / table is left to you rather than half-done
        for i, sl, col, zm in blobs:
            left.append(zm_full(sl, zm))
        blobs = []
    leftm = np.zeros((H, W), np.uint8)
    for sl, zm in left:
        leftm[sl] |= zm
    leftd = dilate_(leftm, np.ones((101, 101), np.uint8)) > 0
    allb = np.zeros((H, W), np.uint8)
    for i, sl, col, zm in blobs:
        allb[sl] |= zm
    allb_d = dilate_(allb, np.ones((9, 9), np.uint8)) > 0
    ew = (ge_ >= 200).astype(np.uint8)
    ewc = morph_(ew, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    es = ((ge_ < 110) & (ewc == 0)).astype(np.uint8)
    ne, le, se_, _ = components_(es, connectivity=8)
    kp = np.zeros(ne, bool)
    for i in range(1, ne):
        x, y, w, h, a = (int(v) for v in se_[i])
        if a < 4 or a > 3000 or max(w, h) > 110:
            continue
        sl = (slice(max(0, y - 10), y + h + 10), slice(max(0, x - 10), x + w + 10))
        mm = (le[sl] == i).astype(np.uint8)
        ring = (dilate_(mm, np.ones((13, 13), np.uint8)) > 0) & (mm == 0)
        if sum_(ring) and float(mean_(ew[sl][ring])) >= 0.45:
            kp[i] = True
    Se = kp[le]
    le = es = _zall = _orph = S = None
    Sed = dilate_(Se.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 43))) > 0
    ez = ((ewc > 0) & Sed) | (dilate_(Se.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    ez = morph_(ez.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _ewz = ewc.copy()
    _ewz[dilate_((cv2.distanceTransform(ewc, cv2.DIST_L2, 5) > 30).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0] = 0  # big white areas (boxes) are not label halo
    for _ in range(3):
        ez = ((dilate_(ez, np.ones((21, 21), np.uint8)) & _ewz) | ez).astype(np.uint8)
    Se = Sed = _ewz = ewc = None
    near = dilate_(allb, np.ones((61, 61), np.uint8)) > 0
    n2, lab2, st2, _ = components_(ez, connectivity=8)
    hit = np.unique(lab2[near & (ez > 0)])
    hit = hit[hit > 0]
    res = out.copy()
    _rw = (dilate_(allb, np.ones((81, 81), np.uint8)) > 0) & ~protect
    res[_rw] = C_in[_rw]  # drop whatever earlier passes put here: this label is redone from scratch
    for sl, zm in left:
        _lz = (dilate_(zm, np.ones((61, 61), np.uint8)) > 0) & ~protect[sl]
        res[sl][_lz] = C_in[sl][_lz]
    for j in range(1, n2):  # and the English label that belongs to it: nothing of it is laid down
        x, y, w, h, a = (int(v) for v in st2[j])
        _bb = (slice(max(0, y - 10), min(H, y + h + 10)), slice(max(0, x - 10), min(W, x + w + 10)))
        if a >= 250 and float(mean_(leftd[_bb])) > 0.2 and w * h < 400000:
            _rr = ~protect[_bb]
            res[_bb][_rr] = C_in[_bb][_rr]
    for i, sl, col, zm in blobs:
        m = dilate_(zm, np.ones((7, 7), np.uint8)) > 0
        m &= ~_artm[sl]  # next to a leg / fin the halo is left alone, never painted over the art
        res[sl][m] = col.astype(np.uint8)
    _g0 = (_grn & (gcc < 170)).astype(np.uint8)
    _gd = dilate_(_g0, np.ones((7, 7), np.uint8))
    _ng2, _lg2, _sg2, _ = components_(_gd, connectivity=8)
    _gk2 = np.zeros(_ng2, bool)
    _gk2[1:] = np.maximum(_sg2[1:, cv2.CC_STAT_WIDTH], _sg2[1:, cv2.CC_STAT_HEIGHT]) >= 40  # long things only: a pointer line, not a fleck of colour
    _longl = _gk2[_lg2]
    _lg2 = _gd = _g0 = ez = near = None
    for i, sl, col, zm in blobs:
        _zf = np.zeros((H, W), np.uint8)
        _zf[sl] = zm
        _ys, _xs = nonzero_(_zf)
        _bx = (slice(max(0, _ys.min() - 90), min(H, _ys.max() + 90)), slice(max(0, _xs.min() - 90), min(W, _xs.max() + 90)))
        _zc = _zf[_bx]
        _R = (dilate_(_zc, np.ones((141, 141), np.uint8)) > 0) & ~protect[_bx]
        _pc = max3(np.abs(res[_bx].astype(np.int16) - col.astype(np.int16))) <= 40
        _ex = dilate_(_longl[_bx].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0  # the pointer line with its white edge
        _np = (_R & ~_pc & ~_ex).astype(np.uint8)  # pointer lines are artwork, never 'leftovers'
        _nn, _ln, _sn, _ = components_(_np, connectivity=8)
        for _k in range(1, _nn):
            _x, _y, _w, _h, _a = (int(v) for v in _sn[_k])
            if _a > 8000 or max(_w, _h) > 130:
                continue
            _s2 = (slice(max(0, _y - 16), _y + _h + 16), slice(max(0, _x - 16), _x + _w + 16))
            _mk = (_ln[_s2] == _k).astype(np.uint8)
            _rg = (dilate_(_mk, np.ones((21, 21), np.uint8)) > 0) & (dilate_(_mk, np.ones((9, 9), np.uint8)) == 0)
            if sum_(_rg) and float(mean_(_pc[_s2][_rg])) >= 0.5:
                _md2 = (dilate_(_mk, np.ones((7, 7), np.uint8)) > 0) & ~_ex[_s2]
                res[_bx][_s2][_md2] = col.astype(np.uint8)
    _lm = _longl & (dilate_(allb, np.ones((81, 81), np.uint8)) > 0) & ~protect
    res[_lm] = C_in[_lm]
    painted = 0
    _pmask = np.zeros((H, W), np.uint8)
    for j in hit:
        x, y, w, h, a = (int(v) for v in st2[j])
        if a < 250 or a > 90000:
            continue
        sl = (slice(y, y + h), slice(x, x + w))
        if float(mean_(leftd[sl])) > 0.2:
            continue
        cm = (lab2[sl] == j).astype(np.uint8)
        cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fm = np.zeros_like(cm)
        cv2.drawContours(fm, cs, -1, 1, -1)
        if float(mean_(protect[sl][fm > 0])) > 0.3:
            continue  # lies on lettering that is left alone on purpose
        under = (gcc[sl] < 100) | allb_d[sl] | (white[sl] > 0)
        if float(mean_(under[fm > 0])) < 0.88:
            continue
        al = cv2.GaussianBlur(fm.astype(np.float32), (3, 3), 0)[..., None]
        eng = Ew[sl].astype(np.float32)
        res[sl] = (res[sl].astype(np.float32) * (1 - al) + eng * al).astype(np.uint8)
        _pmask[sl] |= fm
        painted += 1
    hitset = set(int(j) for j in hit)
    _eo = []; _late = []
    for j in range(1, n2):
        if j in hitset:
            continue
        x, y, w, h, a = (int(v) for v in st2[j])
        if a < 250 or a > 90000:
            continue
        sl = (slice(y, y + h), slice(x, x + w))
        if float(mean_(leftd[sl])) > 0.2:
            continue
        cm = (lab2[sl] == j).astype(np.uint8)
        cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fm = np.zeros_like(cm)
        cv2.drawContours(fm, cs, -1, 1, -1)
        fd = dilate_(fm, np.ones((9, 9), np.uint8)) > 0
        if float(mean_(protect[sl][fd])) > 0.02:
            continue
        pad = (slice(max(0, y - 6), min(H, y + h + 6)), slice(max(0, x - 6), min(W, x + w + 6)))
        if float(mean_((gcc[pad] < 100))) < 0.9 or float(mean_((white[pad] > 0))) > 0.01:
            _late.append((sl, fd, fm))
            continue
        _pd = C_in[pad].reshape(-1, 3).astype(np.int16)
        pix = _pd[(gcc[pad].reshape(-1) < 100)]
        if float(pix.std(axis=0).max()) > 14:
            continue
        _eo.append((sl, fd, fm))
    if _eo:  # plain white letters without an enclosed hole (H, I, !) are not caught by the label test above
        _nw3, _lw3, _sw3, _ = components_(ew, connectivity=8)
        for j in range(1, _nw3):
            x, y, w, h, a = (int(v) for v in _sw3[j])
            if not (60 <= a <= 9000) or max(w, h) > 130 or max(w, h) < 14 or a < 0.12 * w * h:
                continue
            sl = (slice(y, y + h), slice(x, x + w))
            cm = (_lw3[sl] == j).astype(np.uint8)
            if any(ty.start <= y + h // 2 < ty.stop and tx.start <= x + w // 2 < tx.stop for (ty, tx), _a1, _a2 in _eo):
                continue
            pad = (slice(max(0, y - 5), min(H, y + h + 5)), slice(max(0, x - 5), min(W, x + w + 5)))
            cp = (_lw3[pad] == j).astype(np.uint8)
            rg = (dilate_(cp, np.ones((9, 9), np.uint8)) > 0) & (dilate_(cp, np.ones((5, 5), np.uint8)) == 0)
            if not rg.any() or float(mean_((ge_[pad][rg] < 90))) < 0.93 or float(mean_((np.abs(out[sl][cm > 0].astype(np.int16) - C_in[sl][cm > 0]).max(axis=1) > 12))) > 0.02:
                continue
            fm = dilate_(cm, np.ones((3, 3), np.uint8))
            _late.append((sl, dilate_(cm, np.ones((9, 9), np.uint8)) > 0, fm))
    def _flat_at(it, col_, dx_=0, dy_=0):
        (sy, sx), fm = it[0], it[2]
        y0_, x0_ = sy.start + dy_, sx.start + dx_
        if y0_ < 0 or x0_ < 0 or y0_ + fm.shape[0] > H or x0_ + fm.shape[1] > W:
            return 0.0
        q_ = C_in[y0_:y0_ + fm.shape[0], x0_:x0_ + fm.shape[1]][dilate_(fm, np.ones((5, 5), np.uint8)) > 0].astype(np.int16)
        return float(mean_((np.abs(q_ - col_).max(axis=1) <= 22))) if len(q_) else 0.0
    _blocked = []; _eo0 = len(_eo)
    for _rnd in range(6 if _eo else 0):  # letters that stand in line with letters already taken, on the same flat panel, belong to the same word
        _new = []
        for it in _late:
            (sy, sx) = it[0]
            hh_, ww_ = sy.stop - sy.start, sx.stop - sx.start
            for (ty, tx), _fd, _fm in _eo + _blocked:
                th_, tw_ = ty.stop - ty.start, tx.stop - tx.start
                gy_ = max(ty.start - sy.stop, sy.start - ty.stop); gx_ = max(tx.start - sx.stop, sx.start - tx.stop)
                _dot = th_ >= 30 and max(hh_, ww_) <= 0.7 * th_ and 0 <= sy.start - ty.stop + 3 <= 0.5 * th_ and gx_ < 0 and tw_ <= 1.2 * th_  # the point of an exclamation mark
                if not _dot and not (0.6 * th_ <= hh_ <= 1.5 * th_ and 0.2 * tw_ <= ww_ <= 1.8 * tw_):
                    continue
                if not (_dot or (gy_ <= 0.8 * th_ and abs((ty.start + ty.stop) - (sy.start + sy.stop)) >= th_ and gx_ < -0.4 * min(ww_, tw_)) or (gx_ <= 0.6 * th_ and gy_ < -0.6 * min(hh_, th_))):
                    continue
                pt_ = np.median(C_in[_eo[0][0]].reshape(-1, 3), axis=0)
                _fl = _flat_at(it, pt_)
                if _fl < 0.4:
                    continue
                _new.append(it)
                (_eo if _fl >= 0.95 else _blocked).append(it)
                if tracing():
                    say('PLAINL', "", sx.start, sy.start, ww_, hh_, round(_fl, 2))
                break
        if not _new:
            break
        _late = [t for t in _late if not any(t is u for u in _new)]
    if _blocked and len(_blocked) <= 2 and len(_eo) >= 3:  # one letter runs into the artwork beside the panel: the whole word moves over a little so that every letter stands on the panel
        _cx = [(t[0][1].start + t[0][1].stop) / 2 for t in _eo + _blocked]; _cy = [(t[0][0].start + t[0][0].stop) / 2 for t in _eo + _blocked]
        _mw = max(t[0][1].stop - t[0][1].start for t in _eo); _mh = max(t[0][0].stop - t[0][0].start for t in _eo)
        if max(_cx) - min(_cx) <= 1.2 * _mw or max(_cy) - min(_cy) <= 1.2 * _mh:  # they really are one word
            pt_ = np.median(C_in[_eo[0][0]].reshape(-1, 3), axis=0)
            for _dd, _dx9, _dy9 in sorted((abs(dx_) + abs(dy_), dx_, dy_) for dx_ in range(-24, 25, 4) for dy_ in range(-64, 65, 4)):
                if all(_flat_at(t, pt_, _dx9, _dy9) >= 0.98 for t in _eo + _blocked):
                    Ew = cv2.warpAffine(Ew, np.float32([[1, 0, _dx9], [0, 1, _dy9]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
                    _eo = [((slice(t[0][0].start + _dy9, t[0][0].stop + _dy9), slice(t[0][1].start + _dx9, t[0][1].stop + _dx9)), t[1], t[2]) for t in _eo + _blocked]
                    break
    for sl, fd, fm in _eo:  # reset every label's footprint first, so one label's reset never wipes another's English
        res[sl][fd] = C_in[sl][fd]
    if _eo:
        for sl, fd, fm in _eo:
            _pmask[sl] |= fm
        _ua = np.zeros((H, W), np.float32)  # one union alpha: two touching labels never leave a half-blended seam between them
        for sl, fd, fm in _eo:
            _ua[sl] = np.maximum(_ua[sl], fm.astype(np.float32))
            painted += 1
        _ya, _xa = nonzero_(_ua)
        _bb = (slice(max(0, _ya.min() - 3), _ya.max() + 4), slice(max(0, _xa.min() - 3), _xa.max() + 4))
        _al = cv2.GaussianBlur(_ua[_bb], (3, 3), 0)[..., None]
        res[_bb] = (res[_bb].astype(np.float32) * (1 - _al) + Ew[_bb].astype(np.float32) * _al).astype(np.uint8)
    if _eo:  # English halo / counter pixels the zone missed next to a pasted label: take them from the English page too
        _um = np.zeros((H, W), np.uint8)
        for sl, fd, fm in _eo:
            _um[sl] |= fm
        _ud = dilate_(_um, np.ones((31, 31), np.uint8)) > 0
        _gap = _ud & (min3(Ew) >= 200) & (max3(res) < 90) & ~protect & (dilate_(_um, np.ones((3, 3), np.uint8)) > 0) if False else (_ud & (min3(Ew) >= 200) & (max3(res) < 90) & ~protect)
        _gap = morph_(_gap.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        res[_gap] = Ew[_gap]
        _cl = morph_(_um, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0  # slivers enclosed between pasted pieces of one label
        _cl &= (_um == 0) & ~protect
        res[_cl] = Ew[_cl]
    res[_lm] = C_in[_lm]  # the colour page's own pointer lines win over anything the English label brought with it
    if painted or _force:
        out[:] = res
    return painted

_BM = {"tried": False, "sess": None, "size": 1024, "nc": 0, "bubble": None, "src": ""}


def _bm_embedded() -> bytes | None:
    try:
        import base64
        import zlib
        raw = Path(__file__).read_bytes()
        i = raw.rfind(b"# LT_MODEL" b"_BLOB_BEGIN\n")
        if i < 0:
            return None
        body = b"".join(ln[2:] for ln in raw[i:].split(b"\n")[1:] if ln.startswith(b"# "))
        return zlib.decompress(base64.b64decode(body))
    except Exception:  # noqa: BLE001
        fault()
        return None


def _models_dir() -> Path:
    """Where bubble models live: %APPDATA%\\LetteringTransplant\\models. Put a model there once (see: install-model) and every version of the program finds it."""
    d = _appdata_file("models").parent / "models"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return d


def cmd_install_model(a) -> None:
    """Copies bubble-outline model file(s) into the models folder once. With no names it looks in Downloads and next to the program."""
    import shutil
    here = Path(__file__).resolve().parent
    srcs = [Path(p) for p in (a.files or [])]
    if not srcs:
        for d in (Path.home() / "Downloads", here):
            for nm in ("model.onnx", "yolo11s-seg.onnx", _TF_FILE):
                if (d / nm).is_file() and (d / nm) not in srcs:
                    srcs.append(d / nm)
    if not srcs:
        raise SystemExit("No model file found. Give the path:  install-model C:\\path\\to\\yolo11s-seg.onnx")
    dst = _models_dir()
    for p in srcs:
        if not p.is_file() or p.suffix.lower() != ".onnx":
            print(f"skipped (not an .onnx file): {p}")
            continue
        shutil.copyfile(p, dst / p.name)
        print(f"copied {p.name} ({p.stat().st_size / 1e6:.0f} MB) -> {dst}")
    print("Done. Turn the model on with --model (needs: pip install onnxruntime). You can delete the originals; the program never needs to download them again.")


def _bm_load() -> bool:
    if _BM["tried"]:
        return _BM["sess"] is not None
    _BM["tried"] = True
    if not os.environ.get("LT_USE_MODEL") or os.environ.get("LT_NO_MODEL"):
        return False
    try:
        import ast
        import onnxruntime as ort
    except Exception:  # noqa: BLE001
        fault()
        print("[note] bubble-shape model not used: install onnxruntime (pip install onnxruntime) to turn it on", file=sys.stderr)
        return False
    here = Path(__file__).resolve().parent
    cands = []
    if os.environ.get("LT_BUBBLE_MODEL"):
        cands.append(Path(os.environ["LT_BUBBLE_MODEL"]))
    mdir = _models_dir()
    cands += sorted(mdir.glob("*.onnx"), key=lambda p: (p.name != "model.onnx", p.name))  # the one-time-download folder first
    for d in (here, Path.home() / "Downloads"):
        for nm in ("model.onnx", "yolo11s-seg.onnx"):
            cands.append(d / nm)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    for src in [*cands, "embedded"]:
        try:
            if src == "embedded":
                blob = _bm_embedded()
                if not blob:
                    continue
                sess = ort.InferenceSession(blob, so, providers=["CPUExecutionProvider"])
            else:
                if not Path(src).is_file():
                    continue
                sess = ort.InferenceSession(str(src), so, providers=["CPUExecutionProvider"])
            meta = sess.get_modelmeta().custom_metadata_map
            names = ast.literal_eval(meta.get("names", "{}"))
            bub = [int(k) for k, v in names.items() if "bubble" in str(v).lower()]
            if not bub or meta.get("task") != "segment":
                continue
            _BM.update(sess=sess, size=int(ast.literal_eval(meta.get("imgsz", "[1024, 1024]"))[0]), nc=len(names), bubble=bub[0], src=str(src))
            return True
        except Exception:  # noqa: BLE001
            fault()
            continue
    return False


_TF = {"tried": False, "sess": None, "size": 768, "src": "", "why": ""}
_TF_FILE = "rfdetr-seg-2xlarge.onnx"


def _tf_find() -> Path | None:
    here = Path(__file__).resolve().parent
    c = [Path(os.environ["LT_TEXT_MODEL"])] if os.environ.get("LT_TEXT_MODEL") else []
    c += [d / _TF_FILE for d in (_models_dir(), here, Path.home() / "Downloads")]
    return next((p for p in c if p.is_file()), None)


def cpu_only() -> bool:
    """True when 'CPU only' was chosen (Settings, or --device cpu)."""
    return os.environ.get("LT_DEVICE", "gpu") == "cpu"


def _tf_load() -> bool:
    if _TF["tried"]:
        return _TF["sess"] is not None
    _TF["tried"] = True
    p = _tf_find()
    if p is None:
        _TF["why"] = f"{_TF_FILE} not found (put it in Downloads, or run: install-model)"
        return False
    try:
        import onnxruntime as ort
    except Exception:  # noqa: BLE001
        fault()
        _TF["why"] = "onnxruntime is not installed (pip install onnxruntime)"
        return False
    so = ort.SessionOptions()
    so.log_severity_level = 3
    av = [] if cpu_only() else ort.get_available_providers()
    tries = [[q, "CPUExecutionProvider"] for q in ("CUDAExecutionProvider", "DmlExecutionProvider") if q in av] + [["CPUExecutionProvider"]]
    for prov in tries:
        try:
            ss = ort.InferenceSession(str(p), so, providers=prov)
            i0 = ss.get_inputs()[0]
            if {"dets", "labels"} - {q.name for q in ss.get_outputs()} or len(i0.shape) != 4:
                _TF["why"] = f"{p.name} is not the expected text-finder model"
                return False
            sz = i0.shape[2] if isinstance(i0.shape[2], int) else 768
            ss.run(None, {i0.name: np.zeros((1, 3, sz, sz), np.float32)})
            _on = ss.get_providers()[0]
            _TF.update(sess=ss, size=sz, src=f"{p.name} on " + {"CPUExecutionProvider": "the CPU", "CUDAExecutionProvider": "the GPU (CUDA)", "DmlExecutionProvider": "the GPU (DirectML)"}.get(_on, _on))
            if _on == "CPUExecutionProvider" and not cpu_only():
                print("[note] GPU was chosen, but onnxruntime could not use one on this PC - using the CPU instead"
                      + ("" if any(q in av for q in ("CUDAExecutionProvider", "DmlExecutionProvider")) else " (this onnxruntime has no GPU support: pip uninstall onnxruntime, then pip install onnxruntime-gpu)"), flush=True)
            return True
        except Exception as e:  # noqa: BLE001
            fault()
            _TF["why"] = f"the text-finder model could not be started ({type(e).__name__})"
    return False


def _tf_cache(img: np.ndarray) -> Path:
    import hashlib
    ws = work_scale(img.shape[1], img.shape[0])
    d = _appdata_file("text_cache").parent / "text_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha1(np.ascontiguousarray(img).tobytes() + b"rfdetr-768-t1100-v1" + (b"" if ws == 1 else b"-ws%.3f" % ws)).hexdigest() + ".json")


def text_hits_cached(img: np.ndarray) -> list | None:
    """What the text finder said about this page earlier, or None. Never runs the model."""
    try:
        f = _tf_cache(img)
        return [tuple(h) for h in json.loads(f.read_text(encoding="utf-8"))] if f.is_file() else None
    except Exception:  # noqa: BLE001
        fault()
        return None


def text_hits(img: np.ndarray) -> list:
    """[(kind, score, x, y, w, h)] of the lettering on a page (kind: text / sfx / bubble). The page is looked at in overlapping pieces, because shrunk whole its small signs are lost."""
    got = text_hits_cached(img)
    if got is not None:
        return got
    if not _tf_load():
        return []
    ss, S = _TF["sess"], _TF["size"]
    page, ws = img, work_scale(img.shape[1], img.shape[0])
    if ws != 1:  # small pages are enlarged first: small lettering is lost otherwise
        img = cv2.resize(img, None, fx=ws, fy=ws, interpolation=cv2.INTER_CUBIC if ws > 1 else cv2.INTER_AREA)
    nm, H, W, T = ("text", "sfx", "bubble", "panel"), img.shape[0], img.shape[1], 1100
    low = {0: 0.15, 1: 0.15, 2: 0.3}

    def cuts(L):
        k = int(np.ceil((L - T) / 800)) + 1 if L > T else 1
        return [0] if k == 1 else [round(i * (L - T) / (k - 1)) for i in range(k)]
    res = []
    for y in cuts(H):
        for x in cuts(W):
            t = img[y:y + T, x:x + T]
            r = cv2.resize(t, (S, S), interpolation=cv2.INTER_LINEAR)[..., ::-1].astype(np.float32) / 255.0
            r = ((r - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)).transpose(2, 0, 1)[None].astype(np.float32)
            d, l = ss.run(["dets", "labels"], {ss.get_inputs()[0].name: r})
            l = 1.0 / (1.0 + np.exp(-l[0]))
            for b, p in zip(d[0], l):
                c = int(p[:4].argmax())
                if c in low and p[c] >= low[c]:
                    res.append((nm[c], round(float(p[c]), 3), int((b[0] - b[2] / 2) * t.shape[1]) + x, int((b[1] - b[3] / 2) * t.shape[0]) + y, int(b[2] * t.shape[1]), int(b[3] * t.shape[0])))
    if ws != 1:
        res = [(k, p, *[int(round(v / ws)) for v in b]) for k, p, *b in res]
    try:
        _tf_cache(page).write_text(json.dumps(res), encoding="utf-8")
    except OSError:
        pass
    return res


def _several(f, items: list) -> list:
    """[f(x) for x in items], some at a time (reading and decoding pictures leaves Python free, so threads do)."""
    from concurrent.futures import ThreadPoolExecutor
    n = min(8, max(1, (os.cpu_count() or 2) - 1), len(items))
    if n <= 1:
        return [f(x) for x in items]
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(f, items))


def _not_searched(p) -> bool:
    """True for a page the text finder has not looked at yet."""
    im = imread(Path(p))
    return im is not None and text_hits_cached(im) is None


class _Alongside:
    """The text finder at work on the graphics card while the pages it has finished are already being made."""

    def __init__(self, todo: list, ready):
        import threading
        self.todo, self.ready, self.t0 = todo, ready, time.time()
        self.th = threading.Thread(target=self._go, daemon=True)
        self.th.start()

    def busy(self) -> bool:
        return self.th.is_alive()

    def _go(self) -> None:
        try:
            for i, p in enumerate(self.todo, 1):
                try:
                    text_hits(imread(Path(p)))
                except Exception as e:  # noqa: BLE001
                    fault()
                    print(f"  ({Path(p).name}: not looked at, {type(e).__name__})", flush=True)
                self.ready(p)
                if i % 10 == 0 or i == len(self.todo):
                    print(f"  text finder {i}/{len(self.todo)}  ({time.time() - self.t0:.0f}s)", flush=True)
        finally:
            _TF.update(sess=None, tried=False)


def run_text_finder(paths: list, ready=None):
    """Looks at every page once before the pages are made (in this process, so the workers do not each need the model in memory). With `ready` and a graphics card it runs alongside
    instead: the pages still to be looked at are returned with the running finder, and ready(page) is called for each one that is done."""
    if len(paths) > 50:
        print(f"checking which of {len(paths)} pages were already searched for Japanese ...", flush=True)
    todo = [p for p, q in zip(paths, _several(_not_searched, paths)) if q]
    if not todo:
        if paths:
            print("text finder: every page was looked at before - using the saved answers", flush=True)
        return
    if not _tf_load():
        print(f"[note] second look for missed Japanese is off: {_TF['why']}", flush=True)
        return
    print(f"text finder ({_TF['src']}): looking for Japanese on {len(todo)} page(s) - it only looks, it never changes a pixel", flush=True)
    if ready is not None and len(todo) > 2 and ("on the GPU" in _TF["src"] or os.environ.get("LT_ALONGSIDE")):
        return _Alongside(todo, ready)
    t0 = time.time()
    for i, p in enumerate(todo, 1):
        try:
            text_hits(imread(Path(p)))
        except Exception as e:  # noqa: BLE001
            fault()
            print(f"  ({Path(p).name}: not looked at, {type(e).__name__})", flush=True)
        if i % 10 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
    _TF.update(sess=None, tried=False)  # free its memory before the workers start
    import gc
    gc.collect()


def bubble_shapes(img: np.ndarray, conf: float = 0.3) -> list:
    """Masks (full-size bool arrays, best first) of the speech bubbles the model finds, or [] when no model is available."""
    if not _bm_load():
        return []
    try:
        sess, sz, nc, bi = _BM["sess"], _BM["size"], _BM["nc"], _BM["bubble"]
        h, w = img.shape[:2]
        r = sz / max(h, w)
        nh, nw = int(round(h * r)), int(round(w * r))
        h32, w32 = (nh + 31) // 32 * 32, (nw + 31) // 32 * 32
        can = np.full((h32, w32, 3), 114, np.uint8)
        can[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x = cv2.cvtColor(can, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        o0, o1 = sess.run(None, {"images": x})
        p = o0[0].T
        sc = p[:, 4:4 + nc][:, bi]
        k = sc >= conf
        if not k.any():
            return []
        p, sc = p[k], sc[k]
        xy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 2], p[:, 3]], 1)
        keep = np.array(cv2.dnn.NMSBoxes(xy.tolist(), sc.tolist(), conf, 0.5)).reshape(-1)
        proto = o1[0]
        ph, pw = proto.shape[1:]
        out = []
        for i in keep[np.argsort(-sc[keep])]:
            m = 1.0 / (1.0 + np.exp(-(p[i, 4 + nc:] @ proto.reshape(32, -1)))).reshape(ph, pw)
            m = cv2.resize(m, (w32, h32))[:nh, :nw]
            m = cv2.resize(m, (w, h)) > 0.5
            x0, y0, bw, bh = xy[i] / r
            box = np.zeros((h, w), bool)
            box[max(0, int(y0)):int(y0 + bh), max(0, int(x0)):int(x0 + bw)] = True
            m &= box
            if sum_(m) > 400:
                out.append(m)
        return out
    except Exception:  # noqa: BLE001
        fault()
        return []


def _split_by_shapes(comp: np.ndarray, shapes: list) -> tuple:
    """Where one white area holds two or more bubbles the model outlines separately, give each bubble its own label.
    Returns (labels, set of the new labels made by splitting)."""
    comp = comp.copy()
    nxt = int(comp.max()) + 1
    confirmed = set()  # labels made by splitting one white area into the bubbles the outlines show
    for cid in range(1, int(comp.max()) + 1):
        cm = comp == cid
        area = int(sum_(cm))
        if area < 1500:
            continue
        rel = [m for m in shapes if int(sum_((m & cm))) >= 0.18 * area and int(sum_((m & cm))) >= 0.3 * min(area, int(sum_(m)))]
        if len(rel) >= 2:
            seeds = np.zeros(comp.shape, np.int32)
            for j, m in enumerate(rel):
                seeds[m & cm & (seeds == 0)] = j + 1
            seeded = seeds > 0
            if sum_(seeded) < 0.5 * area:
                continue
            dists = np.stack([cv2.distanceTransform((seeds != j).astype(np.uint8), cv2.DIST_L2, 3) for j in range(1, len(rel) + 1)])
            inst = dists.argmin(0) + 1
            for j in range(1, len(rel) + 1):
                part = cm & (inst == j)
                if sum_(part) > 0:
                    comp[part] = nxt
                    confirmed.add(nxt)
                    nxt += 1
    return comp, confirmed


_GB_PROMPT = ("Give the segmentation masks for every speech bubble, thought bubble and narration caption box on this manga page. "
              "A bubble is the white (or tinted) area inside its outline, including the part that touches another bubble or is cut off by the page edge; "
              "when two bubbles touch or overlap, return each one as its own item. Do not include sound effects, panel borders or artwork. "
              "Output a JSON list; each item has \"box_2d\" as [y0, x0, y1, x1] normalised to 0-1000, \"mask\" and \"label\".")
_GB: dict = {"be": None, "models": [], "warned": False}


def _gb_parse(text: str, H: int, W: int) -> list:
    """Gemini's answer -> list of full-page boolean masks. Anything malformed is skipped, never guessed."""
    import base64
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    try:
        items = json.loads(t)
    except Exception:  # noqa: BLE001
        fault()
        return []
    if isinstance(items, dict):
        items = items.get("items") or items.get("masks") or []
    out = []
    for it in items if isinstance(items, list) else []:
        try:
            y0, x0, y1, x1 = [float(v) for v in it["box_2d"]]
            y0, y1 = int(round(min(y0, y1) / 1000 * H)), int(round(max(y0, y1) / 1000 * H))
            x0, x1 = int(round(min(x0, x1) / 1000 * W)), int(round(max(x0, x1) / 1000 * W))
            y0, x0, y1, x1 = max(0, y0), max(0, x0), min(H, y1), min(W, x1)
            if y1 - y0 < 20 or x1 - x0 < 20:
                continue
            m = None
            png = it.get("mask")
            if isinstance(png, str):
                try:
                    png = png.split(",", 1)[1] if png.startswith("data:") else png
                    import io
                    from PIL import Image
                    m = np.array(Image.open(io.BytesIO(base64.b64decode(png))).convert("L"))  # PIL, so a damaged picture is skipped quietly (no library warning in the log)
                except Exception:  # noqa: BLE001
                    fault()
                    m = None
            if m is not None:
                m = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > 127
            else:
                m = np.ones((y1 - y0, x1 - x0), bool)  # some Gemini models give only the box: the box then stands in for the outline
            full = np.zeros((H, W), bool)
            full[y0:y1, x0:x1] = m
            if int(sum_(full)) > 400:
                out.append(full)
        except Exception:  # noqa: BLE001
            fault()
            continue
    return out


def _gb_rest(pf: Path, secs: float, n: int = 0) -> None:
    """Leaves a Gemini model alone for a while (all workers see it)."""
    try:
        pf.parent.mkdir(parents=True, exist_ok=True)
        tmp = pf.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"until": time.time() + secs, "n": n}), encoding="utf-8")
        os.replace(tmp, pf)
    except OSError:
        pass


def _gb_paused(pf: Path) -> dict:
    try:
        return json.loads(pf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def gemini_bubble_shapes(img: np.ndarray) -> list:
    """Asks Gemini to outline the bubbles of one page (the page is sent once, the answer is cached on disk so it is never asked twice).
    The answer is only ever used to decide which bubble a block of lettering belongs to; it never touches a pixel."""
    import hashlib
    H, W = img.shape[:2]
    sc = min(1.0, 1600.0 / max(H, W))
    small = cv2.resize(img, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else img
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return []
    mname = os.environ.get("LT_GEMINI_MODEL", "auto")
    key = hashlib.sha1(jpg.tobytes() + _GB_PROMPT.encode() + mname.encode()).hexdigest()
    cdir = _appdata_file("bubble_cache").parent / "bubble_cache"
    cfile = cdir / (key + ".json")
    try:
        if cfile.exists():
            return _gb_parse(json.loads(cfile.read_text(encoding="utf-8")).get("text", ""), H, W)
    except Exception:  # noqa: BLE001
        fault()
        pass
    try:
        from google.genai import types
        if _GB["be"] is None:
            import logging
            import warnings
            logging.getLogger("google_genai").setLevel(logging.ERROR)  # its long "automatic function calling" notice on every page only hides the real messages
            logging.getLogger("google_genai.models").setLevel(logging.ERROR)
            warnings.filterwarnings("ignore", message=".*automatic function calling.*")
            k = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            _GB["be"] = GeminiBackend(k, mname, rps=0.2)
            _GB["models"] = _gb_rank(_GB["be"], mname)
        be = _GB["be"]
        text, used = None, None
        now = time.time()
        for model in _GB["models"]:
            pf = cdir / ("_pause_" + re.sub(r"[^A-Za-z0-9._-]", "_", model) + ".json")  # shared by all workers: a model whose quota is used up is skipped for a while
            if now < float(_gb_paused(pf).get("until", 0)):
                continue
            if time.time() - now > 30:  # the page goes on without it
                return []
            for attempt in range(2):
                try:
                    cfg_kw = {"response_mime_type": "application/json", "http_options": types.HttpOptions(timeout=25000)}
                    part = types.Part.from_bytes(data=jpg.tobytes(), mime_type="image/jpeg")
                    try:
                        cfg = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_budget=0), **cfg_kw)
                        r = be.client.models.generate_content(model=model, contents=[part, _GB_PROMPT], config=cfg)
                    except Exception as e1:  # noqa: BLE001
                        if "thinking" not in str(e1).lower() and "INVALID_ARGUMENT" not in str(e1):  # (newer models refuse a budget of 0 without saying so)
                            raise
                        r = be.client.models.generate_content(model=model, contents=[part, _GB_PROMPT], config=types.GenerateContentConfig(**cfg_kw))
                    text, used = r.text or "", model
                    try:
                        pf.unlink(missing_ok=True)  # it answers again
                    except OSError:
                        pass
                    break
                except Exception as e:  # noqa: BLE001
                    fault()
                    msg = str(e)
                    low = msg.lower()
                    if "resource_exhausted" in low or "429" in msg:
                        daily = "per day" in low or "perday" in low
                        old = _gb_paused(pf)  # leave this model alone for a while, longer each time; the page does not wait for it
                        if time.time() > float(old.get("until", 0)):  # not when another worker has just written it
                            n_ = int(old.get("n", 0)) + 1
                            _gb_rest(pf, 3 * 3600 if daily else min(3600, 60 * 2 ** (n_ - 1)), n_)
                        if not _GB.get("moved_" + model):
                            _GB["moved_" + model] = True
                            print(f"Gemini model {model}: quota used up - moving to the next model.", flush=True)
                        break  # next model
                    if any(c in msg for c in ("500", "503", "504", "UNAVAILABLE", "timed out")):
                        if attempt < 1 and time.time() - now < 12:
                            time.sleep(2)
                            continue
                        _gb_rest(pf, 120)  # busy: every worker leaves it alone for two minutes
                        break
                    if any(c in msg for c in ("404", "NOT_FOUND", "400", "INVALID_ARGUMENT")):
                        _gb_rest(pf, 86400)  # this model cannot do it: not asked again today
                        break
                    raise
            if text is not None:
                break
        if text is None:
            if not _GB["warned"]:
                _GB["warned"] = True
                print("AI bubble outlines paused: every Gemini model's quota is used up for now - pages use the program's own detection until it resets.", flush=True)
            return []
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            cfile.write_text(json.dumps({"model": used, "text": text}), encoding="utf-8")  # the answer only; never the key
        except OSError:
            pass
        return _gb_parse(text, H, W)
    except SystemExit as e:
        if not _GB["warned"]:
            _GB["warned"] = True
            print(f"AI bubble outlines unavailable: {e}", flush=True)
        return []
    except Exception as e:  # noqa: BLE001
        fault()
        if not _GB["warned"]:
            _GB["warned"] = True
            print(f"AI bubble outlines failed ({type(e).__name__}: {str(e)[:160]}) - this page uses the program's own detection.", flush=True)
        return []


def _gb_rank(be, want: str) -> list:
    """Gemini models to try, best first: the one asked for (if any), then every flash-family model your key can use - stable before preview, newest first, full flash before lite."""
    ranked = []
    try:
        for m in be.client.models.list():
            name = (m.name or "").replace("models/", "")
            low = name.lower()
            if "generateContent" not in (m.supported_actions or []) or not low.startswith("gemini") or "flash" not in low:
                continue
            if any(x in low for x in ("image", "tts", "live", "embed", "audio", "robotics", "computer-use", "imagen", "veo", "thinking")):
                continue
            mv = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
            ranked.append(((not any(x in low for x in ("preview", "exp")), float(mv.group(1)) if mv else 0.0, "lite" not in low), name))
    except Exception:  # noqa: BLE001
        fault()
        pass
    out = [n for _, n in sorted(ranked, reverse=True)]
    if want and want != "auto":
        out = [want] + [n for n in out if n != want]
    if not out:
        raise SystemExit("Could not find a Gemini model for your key. Pass --gemini-model NAME.")
    return out


_WS: dict = {}  # while a page is worked on at another size: the page as it came in, and the enlarged size


def get_shapes(img: np.ndarray) -> list:
    """Bubble outlines for a page (asked for with the page as it came in, so saved answers stay valid)."""
    if _WS and img.shape[:2] == _WS["big"]:
        H, W = img.shape[:2]
        return [cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in _get_shapes(_WS["page"])]
    return _get_shapes(img)


def _get_shapes(img: np.ndarray) -> list:
    """Bubble outlines from Gemini when --ai-bubbles is on, otherwise (or when that gives nothing) from the local model if one is set up."""
    sh = []
    try:
        if os.environ.get("LT_GEMINI_BUBBLES"):
            sh = gemini_bubble_shapes(img)
        return sh or bubble_shapes(img)
    except Exception:  # noqa: BLE001
        fault()
        return sh  # outlines are only a help; whatever goes wrong here, the page is made without them


def cmd_bubbles_test(a) -> None:
    """Runs the outline step alone on the pages you name and saves a picture per page (coloured bubbles over the page) so you can see what it found."""
    os.environ["LT_GEMINI_BUBBLES"] = "1"
    key = _gemini_key(a)
    if not key:
        raise SystemExit("No Gemini API key found. Set GEMINI_API_KEY or use --gemini-key-file path\\to\\key.txt")
    os.environ["GEMINI_API_KEY"] = key
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(3)
    for p in a.images:
        img = imread(Path(p))
        sh = get_shapes(img)
        ov = img.copy()
        for m in sh:
            col = tuple(int(v) for v in rng.randint(40, 255, 3))
            ov[m] = (0.55 * ov[m] + 0.45 * np.array(col)).astype(np.uint8)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, cnts, -1, col, 3)
        dst = out / (Path(p).stem + " - bubbles.jpg")
        cv2.imwrite(str(dst), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{Path(p).name}: {len(sh)} bubble(s) found -> {dst}", flush=True)


def auto_centre_nudges(layer: np.ndarray, covered: np.ndarray, hand: list, max_shift: int = 45, stats: dict | None = None, respect_hand: bool = True, skip: np.ndarray | None = None, shapes: list | None = None, page: np.ndarray | None = None, fixed: np.ndarray | None = None) -> list:
    """Moves that put each block of lettering in the middle of the bubble it sits in. The middle is the centre of the
    roomiest part of the visible bubble (so a speech tail does not pull the text towards it, and a bubble cut off by
    the page edge is centred on the part you can see). A bubble holding several blocks, or a block you already moved
    by hand, is left alone. The move is applied through apply_nudges, so it can never leave the painted interior."""
    lab_b, blocks, txt = text_blocks(layer)
    if not blocks:
        return []
    ncomp, comp = labels_(covered.astype(np.uint8), connectivity=4)
    _lines = None
    if page is not None:
        _nl, _ll, _sl, _ = components_(((page.max(2) < 120) & (layer <= 0.005)).astype(np.uint8), connectivity=8)
        _lines = (np.maximum(_sl[:, 2], _sl[:, 3]) >= 45)
        _lines[0] = False
        _lines = dilate_(_lines[_ll].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0  # the same margin the painted interior keeps from its outline
    _mcids: set = set()
    _solid_cache: dict = {}
    if shapes:
        comp, _mcids = _split_by_shapes(comp, shapes)
    per = {}
    for b in blocks:
        ys, xs = nonzero_((lab_b == b["id"]) & txt)
        ids, cnt = np.unique(comp[ys, xs], return_counts=True)
        cid = int(ids[np.argmax(cnt)])
        b["_ys"], b["_xs"], b["_cid"] = ys, xs, cid
        per.setdefault(cid, []).append(b)
    def _split_block(b, cid):
        xs_, ys_ = b["_xs"], b["_ys"]
        if len(xs_) < 200:
            return None
        xa, xb = int(xs_.min()), int(xs_.max())
        colink = np.bincount(xs_ - xa, minlength=xb - xa + 1) > 0
        i = 0
        while i < len(colink):
            if colink[i]:
                i += 1
                continue
            j = i
            while j < len(colink) and not colink[j]:
                j += 1
            if i > 0 and j < len(colink) and j - i >= 6:
                ga, gb = i + xa, j - 1 + xa
                ya, yb = int(ys_.min()), int(ys_.max())
                if mean_((~covered[ya:yb + 1, ga:gb + 1])) >= 0.15 and sum_((xs_ < ga)) >= 80 and sum_((xs_ > gb)) >= 80:
                    subs = []
                    for mk, xr in ((xs_ < ga, (xa, ga - 1)), (xs_ > gb, (gb + 1, xb))):
                        sx_, sy_ = xs_[mk], ys_[mk]
                        subs.append({"id": b["id"], "cx": int((sx_.min() + sx_.max()) // 2), "cy": int((sy_.min() + sy_.max()) // 2),
                                     "w": int(sx_.max() - sx_.min() + 1), "h": int(sy_.max() - sy_.min() + 1),
                                     "_ys": sy_, "_xs": sx_, "_cid": cid, "_split": True, "_xr": xr, "_gmid": (ga + gb) / 2.0, "_side": 0 if xr[0] == xa else 1})
                    return subs
            i = j
        return None
    for cid, bl in list(per.items()):
        if cid == 0:
            continue
        nb = []
        for b in bl:
            subs = _split_block(b, cid)
            nb.extend(subs if subs else [b])
        per[cid] = nb
    def _own_mid(b, cid, tx, ty, sdx=0, sdy=0):
        """Middle of the white space round one block, read along its own lines and its own columns (the block shifted by sdx, sdy):
        (cx, cy, left, top, right, bottom), or None. What the eye judges, whatever the rest of the white shape looks like."""
        H_, W_ = comp.shape
        cx_, cy_ = int(round(tx)) + sdx, int(round(ty)) + sdy
        if not (0 <= cx_ < W_ and 0 <= cy_ < H_):
            return None
        ls_, rs_, ts_, bs_ = [], [], [], []
        for y_ in range(int(b["_ys"].min()) + sdy, int(b["_ys"].max()) + sdy + 1, 2):
            if not 0 <= y_ < H_ or comp[y_, cx_] != cid:
                continue
            z_ = nonzero_(comp[y_, :cx_] != cid)[0]
            ls_.append(int(z_[-1]) + 1 if len(z_) else 0)
            z_ = nonzero_(comp[y_, cx_:] != cid)[0]
            rs_.append(cx_ + int(z_[0]) - 1 if len(z_) else W_ - 1)
        for x_ in range(int(b["_xs"].min()) + sdx, int(b["_xs"].max()) + sdx + 1, 2):
            if not 0 <= x_ < W_ or comp[cy_, x_] != cid:
                continue
            z_ = nonzero_(comp[:cy_, x_] != cid)[0]
            ts_.append(int(z_[-1]) + 1 if len(z_) else 0)
            z_ = nonzero_(comp[cy_:, x_] != cid)[0]
            bs_.append(cy_ + int(z_[0]) - 1 if len(z_) else H_ - 1)
        if len(ls_) < 5 or len(ts_) < 5:
            return None
        l_, r_, t_, b_ = (float(np.median(v)) for v in (ls_, rs_, ts_, bs_))
        return (l_ + r_) / 2.0, (t_ + b_) / 2.0, l_, t_, r_, b_

    out = []
    for cid, bl in per.items():
        if cid == 0:
            continue
        for b in bl:
            if fixed is not None and fixed[min(max(b["cy"], 0), fixed.shape[0] - 1), min(max(b["cx"], 0), fixed.shape[1] - 1)]:
                continue
            if b["cy"] > 0.92 * comp.shape[0] and b["h"] < 64 and b["w"] < 115 and ((comp[-1, max(0, b["cx"] - 20):b["cx"] + 20] == cid).any() or page is not None and bool((page[b["cy"] + b["h"]:, max(0, b["cx"] - 10):b["cx"] + 10] > 230).all())):
                continue
            _alone = None
            if tracing():
                say("CBLK", "", b["cx"], b["cy"], b["w"], b["h"], "cid", cid, "of", len(bl), "split", bool(b.get("_split")), "own", [round(v) for v in (_own_mid(b, cid, b["cx"], b["cy"]) or ())])
            if len(bl) > 1 and not b.get("_split"):
                _om = _own_mid(b, cid, (b["_xs"].min() + b["_xs"].max()) / 2.0, (b["_ys"].min() + b["_ys"].max()) / 2.0)
                if _om is not None and _om[4] - _om[2] >= 50 and _om[5] - _om[3] >= 50 \
                        and _om[4] - _om[2] <= 3.0 * (b["_xs"].max() - b["_xs"].min()) + 40 and _om[5] - _om[3] <= 6.0 * (b["_ys"].max() - b["_ys"].min()) + 40 \
                        and not any(o is not b and o["_xs"].max() > _om[2] and o["_xs"].min() < _om[4] and o["_ys"].max() > _om[3] and o["_ys"].min() < _om[5] for o in bl):
                    _alone = _om
            _fitted = skip is not None and bool(skip[min(max(b["cy"], 0), skip.shape[0] - 1), min(max(b["cx"], 0), skip.shape[1] - 1)])
            _tall_only = bool(_fitted and not b.get("_split")) and not os.environ.get("LT_UNGATE")
            _clean = False
            _jag = False
            _big = False
            if _tall_only and cid not in _mcids:
                if len(per.get(cid, [])) != 1 and _alone is None:
                    continue
                if _alone is not None:
                    _solid_cache[cid] = 0.0
                if cid not in _solid_cache:
                    try:
                        _cm = (comp == cid).astype(np.uint8)
                        _cts, _ = cv2.findContours(_cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        _cc = max(_cts, key=cv2.contourArea)
                        _ha = cv2.contourArea(cv2.convexHull(_cc))
                        _solid_cache[cid] = (cv2.contourArea(_cc) / _ha) if _ha > 0 else 0.0
                    except Exception:  # noqa: BLE001
                        fault()
                        _solid_cache[cid] = 0.0
                if _solid_cache[cid] < 0.955:
                    if not os.environ.get("LT_NOBIG"):
                        _big = True  # an irregular bubble: only a clear miss (a long way off the middle) is corrected, never a small nudge
                    else:
                        continue
                else:
                    _clean = True
                _jag = False
            _cap = max_shift
            if respect_hand and any(abs(b["cx"] - h["x"]) <= 60 and abs(b["cy"] - h["y"]) <= 60 for h in hand or []):
                if stats is not None:
                    stats["hand"] = stats.get("hand", 0) + 1
                continue
            _m = np.zeros((int(b["_ys"].max()) - int(b["_ys"].min()) + 1, int(b["_xs"].max()) - int(b["_xs"].min()) + 1), np.uint8)
            _m[b["_ys"] - int(b["_ys"].min()), b["_xs"] - int(b["_xs"].min())] = 1
            _n, _l, _st, _ = components_(dilate_(_m, np.ones((3, 3), np.uint8)), connectivity=8)
            _keep = [i for i in range(1, _n) if _st[i][4] >= 40]
            _lk6 = _l
            if _keep:
                _x0 = min(_st[i][0] for i in _keep); _x1 = max(_st[i][0] + _st[i][2] - 1 for i in _keep)
                _y0 = min(_st[i][1] for i in _keep); _y1 = max(_st[i][1] + _st[i][3] - 1 for i in _keep)
                tcx = (_x0 + _x1) / 2.0 + int(b["_xs"].min())
                tcy = (_y0 + _y1) / 2.0 + int(b["_ys"].min())
            else:
                tcx = (b["_xs"].min() + b["_xs"].max()) / 2.0
                tcy = (b["_ys"].min() + b["_ys"].max()) / 2.0
            ys, xs = nonzero_(comp == cid)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            m = (comp[y0:y1, x0:x1] == cid).astype(np.uint8)
            if _alone is not None:
                ccx, ccy = _alone[0], _alone[1]
            elif len(bl) == 1 or b.get("_split"):
                m = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)  # the page edge counts as a wall too
                dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)[1:-1, 1:-1]
                if dt.max() < 26:  # thin strips (table cells, label pills) are not speech bubbles
                    continue
                ty, tx = nonzero_(dt >= 0.6 * dt.max())
                ccx, ccy = mean_(tx) + x0, mean_(ty) + y0
                try:
                    _m0 = m[1:-1, 1:-1] > 0
                    _hh, _ww = _m0.shape
                    _cxl, _cyl = int(round(tcx)) - x0, int(round(tcy)) - y0
                    _mids = []
                    for _yy in np.unique(b["_ys"])[::2]:
                        _r = int(_yy) - y0
                        if not (0 <= _r < _hh and 0 <= _cxl < _ww and _m0[_r, _cxl]):
                            continue
                        _z0, _z1 = np.flatnonzero(~_m0[_r, :_cxl]), np.flatnonzero(~_m0[_r, _cxl:])
                        _l = int(_z0[-1]) + 1 if len(_z0) else 0
                        _rr = _cxl + int(_z1[0]) - 1 if len(_z1) else _ww - 1
                        if _rr - _l >= 40:
                            _mids.append((_l + _rr) / 2.0)
                    _midv = []
                    for _xx in np.unique(b["_xs"])[::2]:
                        _c = int(_xx) - x0
                        if not (0 <= _c < _ww and 0 <= _cyl < _hh and _m0[_cyl, _c]):
                            continue
                        _z0, _z1 = np.flatnonzero(~_m0[:_cyl, _c]), np.flatnonzero(~_m0[_cyl:, _c])
                        _t = int(_z0[-1]) + 1 if len(_z0) else 0
                        _bb = _cyl + int(_z1[0]) - 1 if len(_z1) else _hh - 1
                        if _bb - _t >= 40:
                            _midv.append((_t + _bb) / 2.0)
                    if len(_mids) >= 5:
                        _hx = float(np.median(_mids)) + x0
                        if abs(_hx - ccx) <= 60:
                            ccx = _hx
                    if len(_midv) >= 5:
                        _hy = float(np.median(_midv)) + y0
                        if abs(_hy - ccy) <= 60:
                            ccy = _hy
                except Exception:  # noqa: BLE001
                    fault()
                    pass
            else:
                lefts, rights = [], []
                cx_i = int(round(tcx))
                _basin = None
                try:
                    _mp = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                    _dt = cv2.distanceTransform(_mp, cv2.DIST_L2, 3)
                    _dts = cv2.GaussianBlur(_dt, (0, 0), 3)
                    _pk = ((_dts >= dilate_(_dts, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) - 1e-3) & (_dts >= 28)).astype(np.uint8)
                    _mk = dilate_(_pk, np.ones((5, 5), np.uint8))
                    _nm, _lm = labels_(_mk, connectivity=8)
                    if _nm > 2:
                        _img3 = cv2.cvtColor((255 - _dt / max(1e-6, _dt.max()) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                        _mk32 = np.zeros(_mp.shape, np.int32)
                        _mk32[_mp == 0] = 1  # outside the white shape is a wall (label 1); the lobes' cores are the seeds (2, 3, ...)
                        _mk32[_lm > 0] = _lm[_lm > 0] + 1
                        cv2.watershed(_img3, _mk32)
                        _wsl = _mk32[1:-1, 1:-1]
                        _inb = (b["_ys"] - y0 >= 0) & (b["_ys"] - y0 < _wsl.shape[0]) & (b["_xs"] - x0 >= 0) & (b["_xs"] - x0 < _wsl.shape[1])
                        _vals = _wsl[(b["_ys"] - y0)[_inb], (b["_xs"] - x0)[_inb]]
                        _vals = _vals[_vals > 1]
                        if len(_vals):
                            _basin = (_wsl == int(np.bincount(_vals).argmax()))
                except Exception:  # noqa: BLE001
                    fault()
                    _basin = None
                _res = {}
                for _use_b in ((False, True) if _basin is not None else (False,)):
                    lefts, rights = [], []
                    for y in range(int(b["_ys"].min()), int(b["_ys"].max()) + 1):
                        row = comp[y, :] == cid
                        if _use_b:
                            _rb = np.zeros(row.size, bool)
                            if 0 <= y - y0 < _basin.shape[0]:
                                _rb[x0:x0 + _basin.shape[1]] = _basin[y - y0]
                            row = row & _rb
                        if not row[cx_i]:
                            continue
                        l = cx_i
                        while l > 0 and row[l - 1]:
                            l -= 1
                        r = cx_i
                        while r < row.size - 1 and row[r + 1]:
                            r += 1
                        lefts.append(l)
                        rights.append(r)
                    if len(lefts) < 5 or np.median(np.array(rights) - np.array(lefts)) < 60:
                        continue
                    _L, _R = float(np.median(lefts)), float(np.median(rights))
                    _by0, _by1, _bx0, _bx1 = int(b["_ys"].min()), int(b["_ys"].max()), int(b["_xs"].min()), int(b["_xs"].max())
                    for o in bl:
                        if o is b:
                            continue
                        _oy0, _oy1, _ox0, _ox1 = int(o["_ys"].min()), int(o["_ys"].max()), int(o["_xs"].min()), int(o["_xs"].max())
                        if min(_by1, _oy1) - max(_by0, _oy0) < 0.3 * min(_by1 - _by0, _oy1 - _oy0):
                            continue
                        if _ox0 >= _bx1:
                            _R = min(_R, (_bx1 + _ox0) / 2.0)
                        elif _ox1 <= _bx0:
                            _L = max(_L, (_ox1 + _bx0) / 2.0)
                    _res[_use_b] = (_L + _R) / 2.0
                if False not in _res:
                    continue
                ccx, ccy = _res[False], tcy
                if True in _res and abs(_res[True] - _res[False]) >= 25 and abs(_res[True] - tcx) + 20 <= abs(_res[False] - tcx):
                    ccx = _res[True]
            if b.get("_split"):
                _gm = float(b["_gmid"])
                _ls, _rs = [], []
                for _yy in np.unique(b["_ys"])[::2]:
                    _row = comp[int(_yy), :] == cid
                    if not _row[int(round(tcx))]:
                        continue
                    _l = int(round(tcx))
                    while _l > 0 and _row[_l - 1]:
                        _l -= 1
                    _r = int(round(tcx))
                    while _r < _row.size - 1 and _row[_r + 1]:
                        _r += 1
                    if b["_side"] == 0:
                        _r = min(_r, _gm)
                    else:
                        _l = max(_l, _gm)
                    _ls.append(_l)
                    _rs.append(_r)
                if len(_ls) >= 3:
                    ccx = (float(np.percentile(_ls, 90)) + float(np.percentile(_rs, 10))) / 2.0
                else:
                    ccx = tcx
                _tops, _bots = [], []
                _yc = int(round(tcy))
                for _xx in np.unique(b["_xs"])[::6]:
                    _colm = comp[:, int(_xx)] == cid
                    if not _colm[_yc]:
                        continue
                    _t = _yc
                    while _t > 0 and _colm[_t - 1]:
                        _t -= 1
                    _bt = _yc
                    while _bt < _colm.size - 1 and _colm[_bt + 1]:
                        _bt += 1
                    _tops.append(_t)
                    _bots.append(_bt)
                if len(_tops) >= 3:
                    ccy = (float(np.median(_tops)) + float(np.median(_bots))) / 2.0
                    ccy = tcy + max(-70.0, min(70.0, ccy - tcy))
                else:
                    ccy = tcy
            dx, dy = int(round(ccx - tcx)), int(round(ccy - tcy))
            if dx or dy:
                _dts, _lts, _all7, _solid7 = 0, 0, 0, 0
                _m7 = np.zeros_like(_m)  # the solid part of the letters: their soft edges can run together
                _sd7 = layer[b["_ys"], b["_xs"]] > 0.55
                _m7[b["_ys"][_sd7] - int(b["_ys"].min()), b["_xs"][_sd7] - int(b["_xs"].min())] = 1
                _n7, _l7, _s7, _ = components_(_m7, connectivity=8)

                def _slim7(q):  # length to width along its own direction: a hatching stroke is a slim slanted bar
                    _r7 = cv2.minAreaRect(np.argwhere(q)[:, ::-1].astype(np.float32))[1]
                    return (max(_r7) + 1.0) / (min(_r7) + 1.0)
                for _i7 in range(1, _n7):
                    _x7, _y7, _w7, _h7, _a7 = (int(v) for v in _s7[_i7])
                    if _a7 < 25:
                        continue
                    _all7 += 1
                    _d7 = float(cv2.distanceTransform(np.pad((_l7[_y7:_y7 + _h7, _x7:_x7 + _w7] == _i7).astype(np.uint8), 1), cv2.DIST_L2, 3).max())
                    if max(_w7, _h7) <= 1.5 * min(_w7, _h7) and _a7 >= 0.6 * _w7 * _h7 and _d7 >= 2.2:
                        _dts += 1
                    elif _h7 >= 11 and _w7 >= 4 and _a7 >= 50 and _d7 >= 1.9 and max(_w7, _h7) <= 4.5 * min(_w7, _h7) and _slim7((_l7[_y7:_y7 + _h7, _x7:_x7 + _w7] == _i7)) < 3.6:
                        _lts += 1
                        _solid7 += _d7 >= 2.8 and max(_w7, _h7) <= 3.0 * min(_w7, _h7) and _h7 >= 16
                if _lts + _dts < 2 or (_lts + _dts) < 0.4 * _all7:
                    if tracing():
                        say("NOTLET", "", b["cx"], b["cy"], _lts, _dts, _all7, dx, dy)
                    continue
                _open = False
                if page is not None:
                    _cm8 = (comp[y0:y1, x0:x1] == cid).astype(np.uint8)
                    _dk8 = dilate_((page[y0:y1, x0:x1].max(2) < 130).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
                    _rim8 = (_cm8 > 0) & (erode_(cv2.copyMakeBorder(_cm8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), np.ones((3, 3), np.uint8))[1:-1, 1:-1] == 0)
                    _open = bool(_rim8.any()) and float(mean_(_dk8[_rim8])) < 0.6  # no drawn outline round it
                if page is not None and (_open or b.get("_split") or sum_((comp == cid)) > 5.0 * b["w"] * b["h"] or _solid7 < max(4, 0.5 * _all7)):
                    _pg = page[max(0, b["cy"] - b["h"] // 2):b["cy"] + b["h"] // 2, max(0, b["cx"] - b["w"] // 2):b["cx"] + b["w"] // 2]
                    if _pg.size and np.percentile(_pg.min(2), 70) < 252:
                        if tracing():
                            say("TINT", "", b["cx"], b["cy"], "area %.1f" % (sum_((comp == cid)) / (b["w"] * b["h"])), _solid7, _all7)
                        continue
            if _tall_only:
                _th = (30 if _jag else 12) if _clean else 8
                if _big:
                    _th = int(os.environ.get("LT_BIGTH", "14"))
            if _big or (_alone is not None and not _clean):
                    if len(_keep) < 2:  # lettering is several separate letters; a lone stroke or a smear is not
                        continue
                    _nlt = 0; _ndt = 0
                    for _i6 in _keep:  # real letters have height and body; motion marks, scratches and dust drawn beside a figure do not
                        _w6, _h6, _a6 = int(_st[_i6][2]), int(_st[_i6][3]), int(_st[_i6][4])
                        _d6 = float(cv2.distanceTransform(np.pad((_lk6[_st[_i6][1]:_st[_i6][1] + _h6, _st[_i6][0]:_st[_i6][0] + _w6] == _i6).astype(np.uint8), 1), cv2.DIST_L2, 3).max())
                        if _h6 >= 16 and _w6 >= 7 and _a6 >= 110 and _d6 >= 2.9:
                            _nlt += 1
                        elif max(_w6, _h6) <= 1.5 * min(_w6, _h6) and _a6 >= 0.65 * _w6 * _h6 and _d6 >= 3.5:
                            _ndt += 1
                    if tracing():
                        say("BIGMV", "", b["cx"], b["cy"], "letters", _nlt, "dots", _ndt, "of", len(_keep), dx, dy)
                    if _nlt < 2 and _ndt < 3:
                        continue
            if _tall_only:
                dx = dx if abs(dx) >= _th else 0
                dy = dy if abs(dy) >= _th else 0
                if _big and abs(dx) > 70:
                    dx = 0
                if _big and abs(dy) > 110:
                    dy = 0
                if not dx and not dy:
                    continue
                _cap = 110
            elif len(bl) == 1 or _alone is not None:
                _cap = 90
            dx, dy = max(-_cap, min(_cap, dx)), max(-_cap, min(_cap, dy))
            if (dx or dy) and not b.get("_split"):
                try:
                    _mw = comp[y0:y1, x0:x1] == cid
                    if _lines is not None:
                        _mw &= ~_lines[y0:y1, x0:x1]
                    _mp2 = cv2.copyMakeBorder(_mw.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                    _dtc = cv2.distanceTransform(_mp2, cv2.DIST_L2, 3)[1:-1, 1:-1]
                    _sel = np.linspace(0, len(b["_ys"]) - 1, min(12000, len(b["_ys"]))).astype(int)
                    _touch: dict = {}
                    _yy, _xx = b["_ys"][_sel] - y0, b["_xs"][_sel] - x0

                    def _clr(ddx, ddy):
                        _Y, _X = _yy + ddy, _xx + ddx
                        _ok = (_Y >= 0) & (_Y < _dtc.shape[0]) & (_X >= 0) & (_X < _dtc.shape[1])
                        _v = np.where(_ok, _dtc[_Y.clip(0, _dtc.shape[0] - 1), _X.clip(0, _dtc.shape[1] - 1)], 0.0)
                        _touch[(ddx, ddy)] = float(np.percentile(_v, 0.15))
                        return float(np.percentile(_v, 1))
                    _c0 = _clr(0, 0)
                    _room = float(os.environ.get("LT_ROOM", "10"))
                    _need = min(_c0 - (5.0 if _jag else 1.0), _room)
                    _tdx, _tdy, _bestq = 0, 0, float(abs(dx) + abs(dy))
                    for _sy in sorted({int(round(dy * _f / 16.0)) for _f in range(16, -1, -1)}, key=lambda v: abs(v - dy)):
                        if abs(dy - _sy) >= _bestq:
                            break
                        _o2 = _own_mid(b, cid, tcx, tcy, 0, _sy)
                        _hx2 = int(round(_o2[0] - tcx)) if _o2 is not None and abs(_o2[0] - tcx) <= 60 else dx
                        for _sx in dict.fromkeys((dx, int(round(dx * 0.75)), int(round(dx * 0.5)), int(round(dx * 0.25)), 0, _hx2, int(round(_hx2 * 0.66)), int(round(_hx2 * 0.33)))):
                            _q = abs(dy - _sy) + 0.6 * min(abs(_sx - dx), abs(_sx - _hx2))
                            if _q < _bestq - 0.5 and _clr(_sx, _sy) >= _need and _touch[(_sx, _sy)] >= min(_touch[(0, 0)] - 0.5, 3.0):
                                _tdx, _tdy, _bestq = _sx, _sy, _q
                    if tracing():
                        say("CLRMV", "", b["cx"], b["cy"], "want", dx, dy, "got", _tdx, _tdy, "c0 %.0f full %.0f" % (_c0, _clr(dx, dy)))
                    dx, dy = _tdx, _tdy
                except Exception:  # noqa: BLE001
                    fault()
                    dx, dy = 0, 0
            if abs(dx) < 3 and abs(dy) < 3:
                continue
            _nd = {"x": b["cx"], "y": b["cy"], "dx": dx, "dy": dy}
            if _big:
                _nd["big"] = 1
            if b.get("_xr"):
                _nd["xr"] = b["_xr"]
            out.append(_nd)
    return out


def psd_placed(layer: np.ndarray, covered: np.ndarray, nudges, applied) -> np.ndarray:
    """The lettering layer with every move that was really made already carried out."""
    done = {(m["x"], m["y"], tuple(m["asked"])) for m in applied or []}
    nds = [n for n in nudges or [] if (n["x"], n["y"], (n["dx"], n["dy"])) in done]
    if not nds:
        return np.clip(layer, 0, 1).astype(np.float32)
    paper = np.repeat((255.0 * (1.0 - np.clip(layer, 0, 1)) + 0.5).astype(np.uint8)[..., None], 3, axis=2)
    apply_nudges(paper, layer, covered, nds)
    return 1.0 - paper[..., 0].astype(np.float32) / 255.0


def psd_match(base: np.ndarray, layer: np.ndarray, final: np.ndarray):
    """Makes the PSD show exactly the finished page. Whatever the later steps changed (menu tables, dark bubbles, Japanese wiped on the second look, signs) is brought in:
    black lettering on white goes to the text layer, everything else goes to the page layer. Returns (page layer, text layer)."""
    lay = np.clip(layer, 0, 1).astype(np.float32)
    lay[lay < 0.005] = 0
    flat = base.astype(np.float32) * (1.0 - lay[..., None])
    diff = max3(np.abs(flat - final.astype(np.float32)))
    del flat
    seed = (diff > 24).astype(np.uint8)
    if not seed.any():
        return base, lay
    zone = (dilate_(seed, np.ones((5, 5), np.uint8)) > 0) & (diff > 3)
    f = final.astype(np.int16)
    grey = (max3(f) - min3(f)) <= 12
    white = min3(base) >= 250
    ink = zone & grey & white  # new black lettering on white paper
    rest = zone & ~ink
    base = base.copy()
    base[rest] = final[rest]
    lay[rest] = 0
    base[ink] = 255
    lay[ink] = 1.0 - f[ink].mean(axis=1) / 255.0
    return base, lay


def write_psd(path, base_bgr: np.ndarray, layer: np.ndarray, moves=None, original_bgr=None, compression="RLE") -> None:
    """Layered PSD, bottom to top: white background, [original colour page, hidden], colour page (bubbles cleaned, no English text), English text (all of it on one layer).
    Any moves are already part of `layer`."""
    try:
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        from psd_tools.constants import Compression
    except ImportError:
        raise SystemExit("PSD output needs the psd-tools package:   pip install psd-tools")
    from PIL import Image
    H, W = base_bgr.shape[:2]
    comp = getattr(Compression, compression)
    rgb = lambda im: Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    psd = PSDImage.new("RGB", (W, H), color=(255, 255, 255))
    psd.append(PixelLayer.frompil(Image.new("RGB", (W, H), (255, 255, 255)), psd, "White background", 0, 0, compression=comp))
    if original_bgr is not None:
        lay = PixelLayer.frompil(rgb(original_bgr), psd, "Original colour page (hidden)", 0, 0, compression=comp)
        lay.visible = False
        psd.append(lay)
    psd.append(PixelLayer.frompil(rgb(base_bgr), psd, "Colour page (bubbles cleaned, no English text)", 0, 0, compression=comp))
    rgba = np.zeros((H, W, 4), np.uint8)  # all the English lettering on ONE layer (black, see-through everywhere else)
    rgba[..., 3] = (np.clip(layer, 0, 1) * 255 + 0.5).astype(np.uint8)
    psd.append(PixelLayer.frompil(Image.fromarray(rgba, "RGBA"), psd, "English text", 0, 0, compression=comp))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not moves:
        flat = (base_bgr.astype(np.float32) * (1.0 - np.clip(layer, 0, 1)[..., None]) + 0.5).astype(np.uint8)
        try:
            idata, head = psd._record.image_data, psd._record.header
            idata.compression = comp
            idata.set_data([flat[..., c].tobytes() for c in (2, 1, 0)], head)
            psd._updated = False
        except Exception:  # noqa: BLE001
            fault()
            pass
    psd.save(str(path))


def _flatten_layers(psd) -> "np.ndarray | None":
    """Plain layers put on top of each other, for a PSD that was saved without its finished picture. None when a layer needs a real image editor (masks, effects, adjustments ...)."""
    from PIL import Image
    can = Image.new("RGBA", psd.size, (255, 255, 255, 255))

    def put(group, op) -> bool:
        for l in group:
            if not l.visible or l.opacity == 0:
                continue
            blend = str(getattr(l.blend_mode, "name", l.blend_mode)).upper()
            if l.has_mask() or bool(getattr(l, "clipping", False) if hasattr(type(l), "clipping") else getattr(l, "clipping_layer", False)) or (hasattr(l, "has_effects") and l.has_effects()):
                return False
            if l.is_group():
                if blend not in ("PASS_THROUGH", "NORMAL") or (l.opacity < 255 and blend != "PASS_THROUGH" and len(l) > 1):
                    return False
                if not put(l, op * l.opacity / 255.0):
                    return False
                continue
            if blend != "NORMAL" or l.kind not in ("pixel", "type", "smartobject"):
                return False
            im = l.topil()
            if im is None:
                if l.width and l.height:
                    return False
                continue
            im = im.convert("RGBA")
            o = op * l.opacity / 255.0
            if o < 0.999:
                im.putalpha(im.getchannel("A").point(lambda v, o=o: int(v * o + 0.5)))
            full = Image.new("RGBA", psd.size, (0, 0, 0, 0))
            full.paste(im, (l.left, l.top))
            can.alpha_composite(full)
        return True
    if not put(psd, 1.0):
        return None
    return cv2.cvtColor(np.asarray(can.convert("RGB")), cv2.COLOR_RGB2BGR)


def flatten_psd(path) -> np.ndarray:
    """The finished picture of a PSD, as the editor showed it when it was saved."""
    from PIL import Image
    from psd_tools import PSDImage
    psd = PSDImage.open(str(path))
    im = psd.topil() if psd.has_preview() else None
    if im is not None:
        if im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            bg.alpha_composite(im)
            im = bg
        im = im.convert("RGB")
        if any(lo != hi for lo, hi in im.getextrema()):
            return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    got = _flatten_layers(psd)  # no finished picture inside (or a blank one): build it from the layers
    if got is None:
        try:
            got = cv2.cvtColor(np.asarray(psd.composite(force=True).convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception:  # noqa: BLE001
            fault()
            got = None
    if got is None:
        raise ValueError("saved without its finished picture - in Photoshop save it again with 'Maximize compatibility' on")
    return got


def _flatten_one(job):
    p, d, colour = job
    src, dst = Path(p), Path(d)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() in (".psd", ".psb"):
            tmp.write_bytes(jpeg_bytes(flatten_psd(src), colour or None))
        else:
            import shutil
            shutil.copyfile(src, tmp)  # black-and-white pages and other ready pages: copied as they are
        os.replace(tmp, dst)  # an older copy is only replaced once the new one is complete
        return p, ""
    except Exception as e:  # noqa: BLE001
        fault()
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return p, f"{type(e).__name__}: {str(e)[:160]}"


def jpeg_dir(out_root) -> Path:
    """Where the flattened pages go: 'A' -> 'A - Jpeg', next to it."""
    r = Path(out_root)
    return r.with_name(r.name + " - Jpeg")


def _colour_pages(root) -> dict:
    """{finished page in the output folder, without its ending: the colour page it was made from}, from matches.json."""
    try:
        rows = json.loads((work_dir(root) / "matches.json").read_text(encoding="utf-8"))
        names = out_folders([r["color"] for r in rows])
        return {str(flat_out(root, Path(r["color"]), names).with_suffix("")).lower(): r["color"] for r in rows if Path(r["color"]).is_file()}
    except Exception:  # noqa: BLE001
        fault()
        return {}


def _flat_is_current(psd: Path, dst: Path, colour: str) -> bool:
    """Is the flattened page newer than the PSD, and saved with the quality settings of its colour page?"""
    if not (dst.exists() and dst.stat().st_mtime >= psd.stat().st_mtime):
        return False
    r = jpeg_recipe(colour) if colour else None
    if r is None:
        return True
    try:
        with Image.open(dst) as im:
            return im.mode == "RGB" and _jpeg_same(im, r)
    except Exception:  # noqa: BLE001
        fault()
        return False


def cmd_flatten(a) -> None:
    """The whole output folder as finished pages in '<output> - Jpeg', same sub-folders: every PSD becomes a JPEG, pages that are already plain pictures are copied.
    Nothing in the output folder itself is written or changed. Pages that did not change since the last time are skipped."""
    root = Path(a.out)
    if not root.is_dir():
        raise SystemExit(f"No such folder: {root}")
    try:
        import psd_tools  # noqa: F401
    except ImportError:
        raise SystemExit("Flatten needs the psd-tools package:   pip install psd-tools")
    dest = jpeg_dir(root)
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith(("~", ".")))
    psds = [p for p in files if p.suffix.lower() in (".psd", ".psb")]
    if not psds:
        print(f"no PSD files in {root} - nothing to flatten (choose 'PSD' or 'Both' under Settings to get them)")
        return
    have = {p.with_suffix("") for p in psds}
    plain = [p for p in files if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and p.with_suffix("") not in have]
    jobs = [(p, (dest / p.relative_to(root)).with_suffix(".jpg")) for p in psds] + [(p, dest / p.relative_to(root)) for p in plain]
    colour = _colour_pages(root)
    of = lambda p: colour.get(str(p.with_suffix("")).lower(), "") if p.suffix.lower() in (".psd", ".psb") else ""
    todo = [(str(p), str(d), of(p)) for p, d in jobs if not _flat_is_current(p, d, of(p))]
    if len(jobs) > len(todo):
        print(f"{len(jobs) - len(todo)} page(s) skipped: nothing changed since the last time", flush=True)
    if not todo:
        print(f"done. Everything in {dest} is up to date.")
        return
    free = hardware_info().get("ram_free_gb")
    nw = max(1, min(int(a.workers), len(todo), 8, int((free - 1.0) / 0.5) if free else 2))
    n_psd = sum(1 for p, _d, _c in todo if p.lower().endswith((".psd", ".psb")))
    print(f"flattening {n_psd} PSD(s) and copying {len(todo) - n_psd} ready page(s) -> {dest}  ({nw} at a time)", flush=True)
    if n_psd:
        print(f"JPEG quality, taken from each colour page: {jpeg_summary(c for p, _d, c in todo if p.lower().endswith(('.psd', '.psb')))}", flush=True)
    t0, bad = time.time(), []
    with ProcessPoolExecutor(nw, initializer=_worker_init) as ex:
        for n, (p, err) in enumerate(ex.map(_flatten_one, todo), 1):
            if err:
                bad.append(p)
                print(f"  NOT done: {Path(p).name} - {err}", flush=True)
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"done. {len(todo) - len(bad)} page(s) written to {dest}" + (f", {len(bad)} NOT done (listed above)" if bad else "") + ". Your PSDs were not changed.")

def _analyse_bubbles(C: np.ndarray, *, white_thr=244, inset=3, min_hole=0.004, max_hole=0.45):
    """Enclosed white regions with a dark outline that still contain something. For each, `h` is the pixel
    heuristic's verdict: does the content look like lettering?"""
    H, W = C.shape[:2]
    gc = cv2.cvtColor(C, cv2.COLOR_BGR2GRAY)
    wm = _white(C, white_thr)
    k = np.ones((2 * inset + 1, 2 * inset + 1), np.uint8)
    for bx_, by_, crop_, carea, farea in _bubble_candidates(C, white_thr, packed=True)._it:
        wx_, wy_ = max(0, bx_ - 8) & ~1, max(0, by_ - 8) & ~1  # everything below happens in this bubble's own part of the page
        win = (slice(wy_, min(H, by_ + crop_.shape[0] + 8)), slice(wx_, min(W, bx_ + crop_.shape[1] + 8)))
        full = np.zeros((win[0].stop - wy_, win[1].stop - wx_), np.uint8)
        full[by_ - wy_:by_ - wy_ + crop_.shape[0], bx_ - wx_:bx_ - wx_ + crop_.shape[1]] = crop_
        inner = erode_(full, k) > 0
        if sum_(inner) < 300:
            continue
        holes = inner & (wm[win] == 0)
        ratio = float(sum_(holes) / sum_(inner))
        if ratio < min_hole or ratio > max(max_hole, 0.6):
            continue
        ring = (dilate_(full, np.ones((9, 9), np.uint8)) > 0) & (full == 0)
        ring_dark = float(mean_((gc[win][ring] < 120))) if ring.any() else 0.0
        if ring.any() and ring_dark < 0.5:
            continue  # no dark outline: a cloud / white artwork, not a bubble
        ys, xs = nonzero_(full)
        bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        h = ratio <= max_hole
        if h:
            n, lab, st, _ = components_(holes.astype(np.uint8), connectivity=8)
            areas = st[1:, cv2.CC_STAT_AREA]
            ok = areas >= 4
            if sum_(ok) < 3:
                h = False  # a pupil, a highlight, a lone mark: not clearly lettering
            else:
                areas_ok = areas[ok]
                big = st[1:][int(np.argmax(areas))]
                dominant = areas_ok.max() > 0.5 * sum_(areas_ok) or max(big[cv2.CC_STAT_WIDTH], big[cv2.CC_STAT_HEIGHT]) > 0.5 * max(bw, bh)
                if dominant:
                    dt = cv2.distanceTransform(holes.astype(np.uint8), cv2.DIST_L2, 3)
                    stroke = float(np.percentile(dt[holes], 90))
                    cnts, _ = cv2.findContours(full.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    solidity = float(sum_(full) / max(1.0, cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))))
                    if not (stroke >= 4.5 and ratio >= 0.15 and solidity >= 0.75 and ring_dark >= 0.6):
                        h = False
        yield {"win": win, "full": full, "inner": inner, "holes": holes, "ratio": ratio, "h": h,
               "bbox": (int(xs.min()) + wx_, int(ys.min()) + wy_, bw, bh)}


def crop_for_ai(C: np.ndarray, bbox, pad=6) -> np.ndarray:
    x, y, w, h = bbox
    H, W = C.shape[:2]
    crop = C[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)]
    m = max(crop.shape[:2])
    if m > 400:
        s = 400.0 / m
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(crop)


def crop_key(crop: np.ndarray) -> str:
    return hashlib.sha1(crop.tobytes() + str(crop.shape).encode()).hexdigest()[:20]


_AI_MEMO: dict = {}


def _ai_cache_data(path: str) -> dict:
    p = Path(path)
    try:
        mt = p.stat().st_mtime
    except OSError:
        return {}
    hit = _AI_MEMO.get(path)
    if hit and hit[0] == mt:
        return hit[1]
    try:
        data = json.loads(p.read_text(encoding="utf-8")).get("verdicts", {})
    except Exception:  # noqa: BLE001
        fault()
        data = {}
    _AI_MEMO[path] = (mt, data)
    return data


def ai_verdict(key: str, ai: dict):
    """True = AI says lettering is present, False = none, None = not asked / unknown."""
    rec = _ai_cache_data(ai["cache_path"]).get(key)
    if not rec:
        return None
    vals = [rec[b] for b in ai["backends"] if b in rec]
    if not vals:
        return None
    full = len(vals) == len(ai["backends"])
    if ai.get("combine", "all") == "any":
        return True if any(vals) else (False if full else None)
    return all(vals) if full else (False if not all(vals) else None)


def clean_page(C: np.ndarray, **kw):
    """clean_bubbles at the working size; the page comes back at its own size."""
    s = work_scale(C.shape[1], C.shape[0])
    if s == 1:
        return clean_bubbles(C, **kw)
    big = _enlarge(C, s)
    _WS.update(page=C, big=big.shape[:2])
    try:
        out, cl = clean_bubbles(big.copy(), **kw)
    finally:
        _WS.clear()
    return _bring_back(out, big, C), cl


def _enlarge(C: np.ndarray, s: float) -> np.ndarray:
    H, W = C.shape[:2]
    return cv2.resize(C, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)


def _bring_back(big_out: np.ndarray, big_in: np.ndarray, C: np.ndarray) -> np.ndarray:
    """The finished page at the size of the page that came in. Every pixel nothing was done to is taken from that page itself, so the artwork stays exactly as it was."""
    H, W = C.shape[:2]
    ch = any3((big_out != big_in)).astype(np.uint8) * 255
    up = big_out.shape[0] < H
    ch = cv2.resize(ch, (W, H), interpolation=cv2.INTER_LINEAR if up else cv2.INTER_AREA) > (127 if up else 0)
    out = C.copy()
    out[ch] = cv2.resize(big_out, (W, H), interpolation=cv2.INTER_CUBIC if up else cv2.INTER_AREA)[ch]
    return out


def clean_bubbles(C: np.ndarray, *, white_thr=244, inset=3, min_hole=0.004, max_hole=0.45, ai=None):
    """Wipe leftover lettering (e.g. Japanese) from inside speech bubbles / caption boxes with a flat fill.

    Only touches enclosed white regions that have a dark outline. The pixel heuristic decides whether the content
    looks like lettering; when a look-only AI verdict is available (`ai`), it settles the uncertain cases (and, with
    scope "all", can also veto a wipe). Artwork outside bubbles is never changed.
    Returns (image, list_of_cleaned_bubbles)."""
    wm = _white(C, white_thr)
    out = C.copy()
    cleaned = []
    for it in _analyse_bubbles(C, white_thr=white_thr, inset=inset, min_hole=min_hole, max_hole=max_hole):
        wipe = it["h"]
        src = "pixels"
        if ai is not None:
            v = ai_verdict(crop_key(crop_for_ai(C, it["bbox"])), ai)
            if v is not None:
                if it["h"]:
                    if ai.get("scope") == "all" and v is False:
                        wipe, src = False, "ai-veto"
                else:
                    wipe, src = (v is True), "ai"
        if not wipe:
            continue
        full, holes, inner, win = it["full"], it["holes"], it["inner"], it["win"]
        if float(it["ratio"]) >= 0.28:  # a 'bubble' that is mostly ink with a ragged outline is white outlined lettering lying on artwork, not a bubble: left for you
            _cs, _ = cv2.findContours((full > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if _cs:
                _c0 = max(_cs, key=cv2.contourArea)
                if cv2.contourArea(_c0) / max(1.0, cv2.contourArea(cv2.convexHull(_c0))) < 0.65:
                    continue
        sel = (wm[win] > 0) & (full > 0)
        fill = np.median(C[win][sel], axis=0) if sel.any() else np.array([255, 255, 255])
        m = (dilate_(holes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & inner
        out[win][m] = fill.astype(np.uint8)
        x, y, w, h = it["bbox"]
        x_, y_ = x - win[1].start, y - win[0].start
        cleaned.append({"mask": m[y_:y_ + h, x_:x_ + w].copy(), "bbox": [x, y, w, h], "ink_ratio": round(it["ratio"], 3), "decided_by": src})
    return out, cleaned


def _retypeset_panel(out, base_out, text_layer, ge, alpha, ink_hard, lab_ink, st_ink, closed, inside, cov_here, covered, pills, c0, rt):
    """Replace the English lettering on a tinted panel by fresh font text (read with the look-only Gemini backend).
    Changes nothing and returns 0 unless every piece of English ink is accounted for."""
    H, W = ge.shape
    font = _font_path(rt.get("font"))
    if not font:
        return 0
    big = dilate_((cov_here & ~(pills | (dilate_(pills.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0  # the big speech box stays as it is
    ink = (alpha > 0.3) & inside & ~big
    ids = np.unique(lab_ink[ink & ink_hard])
    bad = [i for i in ids if i > 0 and st_ink[i, cv2.CC_STAT_AREA] >= 12000]
    if bad:
        ink &= ~np.isin(lab_ink, bad)
    if int(sum_(ink)) < 300:
        return 0
    ys, xs = nonzero_(ink)
    x0, x1, y0, y1 = max(0, xs.min() - 12), min(W, xs.max() + 13), max(0, ys.min() - 12), min(H, ys.max() + 13)
    crop = np.where(ink, ge, 255).astype(np.uint8)[y0:y1, x0:x1]
    lines = retype_read(crop, rt)
    if not lines:
        return 0
    ch, cw = crop.shape
    n, lab, st, cen = components_(ink.astype(np.uint8), connectivity=8)
    boxes = []
    for ln in lines:
        ymn, xmn, ymx, xmx = ln["box_2d"]
        boxes.append((x0 + xmn / 1000.0 * cw - 6, y0 + ymn / 1000.0 * ch - 6, x0 + xmx / 1000.0 * cw + 6, y0 + ymx / 1000.0 * ch + 6, ln["text"]))
    groups = [[] for _ in boxes]
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 12:
            continue
        cx, cy = cen[i]
        cx0, cy0, cw_, chh = (int(v) for v in st[i, :4])
        best, bi = 0.0, -1
        for k, bx in enumerate(boxes):  # the box that holds most of this piece of ink
            ow = min(cx0 + cw_, bx[2]) - max(cx0, bx[0]); oh = min(cy0 + chh, bx[3]) - max(cy0, bx[1])
            if ow > 0 and oh > 0:
                fr = ow * oh / float(max(1, cw_ * chh)) - 1e-9 * (bx[2] - bx[0]) * (bx[3] - bx[1])
                if fr > best:
                    best, bi = fr, k
        if bi < 0 or best < 0.5:
            return 0  # some English ink has no text assigned: do not guess
        groups[bi].append(i)
    fonts = {"text": font, "num": font}
    if not rt.get("font") and rt.get("auto_font", True):
        samples = {"text": [], "num": []}
        for (bx, grp) in zip(boxes, groups):
            if not grp:
                continue
            gx0 = int(min(st[i, 0] for i in grp)); gy0 = int(min(st[i, 1] for i in grp))
            gx1 = int(max(st[i, 0] + st[i, 2] for i in grp)); gy1 = int(max(st[i, 1] + st[i, 3] for i in grp))
            tgt = np.isin(lab[gy0:gy1, gx0:gx1], grp)
            if sum_(tgt) > 40:  # figures / signs are often a different face from the words
                samples["text" if re.search(r"[A-Za-z]", bx[4]) else "num"].append((bx[4], tgt))
        cp = Path(rt["cache_path"])
        for kind, smp in samples.items():
            if not smp:
                continue
            smp.sort(key=lambda t: -sum_(t[1]))
            fkey = f"font-{kind}:" + hashlib.sha1(("|".join(t[0] for t in smp)).encode() + str(crop.shape).encode()).hexdigest()[:16]
            try:
                fc = json.loads(cp.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                fault()
                fc = {}
            fp = fc.get(fkey)
            if not fp or (fp != "copy" and not os.path.exists(fp)):
                fp, _sc = match_font(smp[:24], rt.get("font_dir"))
                if _sc < rt.get("min_font_score", 0.62):
                    print(f"    no installed font matches the {kind} lines well enough ({_sc:.2f}) - the scan's own letters are kept for them", flush=True)
                    fp = "copy"
                if fp:
                    try:
                        fc = json.loads(cp.read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        fault()
                        fc = {}
                    fc[fkey] = fp
                    tmp = cp.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp, cp)
            fonts[kind] = None if fp == "copy" else fp
        if not samples["num"]:
            fonts["num"] = fonts["text"]
    new = np.zeros((H, W), np.float32)
    count = 0
    for (bx, grp) in zip(boxes, groups):
        if not grp:
            continue
        gx0 = min(st[i, 0] for i in grp); gy0 = min(st[i, 1] for i in grp)
        gx1 = max(st[i, 0] + st[i, 2] for i in grp); gy1 = max(st[i, 1] + st[i, 3] for i in grp)
        ff = fonts["text" if re.search(r"[A-Za-z]", bx[4]) else "num"]
        if ff is None:  # no good font: keep the scan's own letters for this line
            gm = dilate_(np.isin(lab[gy0:gy1, gx0:gx1], grp).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            m = np.where(gm & ~big[gy0:gy1, gx0:gx1], alpha[gy0:gy1, gx0:gx1], 0.0).astype(np.float32)
        else:
            m = render_line(bx[4], int(gx1 - gx0), int(gy1 - gy0), ff)
        new[gy0:gy1, gx0:gx1] = np.maximum(new[gy0:gy1, gx0:gx1], m)
        count += 1
    if not count:
        return 0
    zone = (closed & ~big) & ~(covered & ~pills)
    zone = zone | pills
    col = c0.astype(np.float32)[None, :]
    wipe = pills | ((dilate_(pills.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & closed & ~big) | (zone & (dilate_(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))
    core = dilate_((cov_here & ~(pills | (dilate_(pills.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    wipe |= closed & ~core & (min3(out) >= 246)  # any white scrap still lying on the panel
    for tgt in (out, base_out):
        if tgt is not None:
            tgt[wipe] = c0.astype(np.uint8)
    text_layer[pills] = 0
    halo = (dilate_((new > 0.3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & zone
    m = (new > 0) | halo
    base = np.where(halo[m][:, None], 255.0, col)
    out[m] = (base * (1.0 - new[m][:, None])).astype(np.uint8)
    text_layer[new > 0] = np.maximum(text_layer[new > 0], new[new > 0])
    return count



def _english_interior(ge_w, full):
    """The English page's own bubble interior around a colour shape: the paper-white regions that overlap the shape, closed and hole-filled, minus a thin edge,
    so the lettering is inside it and the bubble's outline (which lies just outside) is not."""
    wh = (ge_w >= 200).astype(np.uint8)
    n, lab, st, _ = components_(wh, connectivity=4)
    core = erode_(full, np.ones((9, 9), np.uint8)) > 0
    keep = np.zeros(wh.shape, np.uint8)
    for i in range(1, n):
        comp = lab == i
        if float(sum_((comp & core))) >= 0.25 * max(1, int(sum_(core))) and int(st[i, cv2.CC_STAT_AREA]) < 6 * int(sum_(full)):
            keep |= comp.astype(np.uint8)
    if not keep.any():
        return erode_(full, np.ones((9, 9), np.uint8)) > 0
    keep = morph_(keep, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    cs, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(keep)
    cv2.drawContours(filled, cs, -1, 1, -1)
    return erode_(filled, np.ones((5, 5), np.uint8)) > 0


def burst_bubbles(out, C, ge, gc, ink_hard, alpha, st_ink, lab_ink, n_lab, protect=None, dry=False, only=None, tint_list=None):
    """White ovals with a soft, hatched (radial-stroke) dark rim - thought / whisper / shout bubbles. They have no clean outline so the normal pass skips them.
    Where the colour page's oval is empty white and the English page has lettering in the same place, copy ONLY the lettering (its own ink components, not the
    English hatching), centred on the oval. Returns the number of bubbles filled."""
    H, W = gc.shape
    done = 0
    found = []
    _tint = tint_list is not None
    if _tint:
        n = len(tint_list) + 1
        lab = st = None
    else:
        wh0 = (gc >= 250).astype(np.uint8)
        wh = morph_(wh0, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n, lab, st, cen = components_(wh, connectivity=4)
    for i in range(1, n):
        _fillc = None
        if _tint:
            _mk, _fillc = tint_list[i - 1]
            _yy, _xx = nonzero_(_mk)
            x0, y0 = int(_xx.min()), int(_yy.min())
            bw, bh = int(_xx.max()) - x0 + 1, int(_yy.max()) - y0 + 1
            m = _mk[y0:y0 + bh, x0:x0 + bw].astype(np.uint8)
            if mean_((np.abs(out[_mk].astype(np.int16) - C[_mk].astype(np.int16)).max(axis=1) > 12)) > 0.02:
                continue  # something has already been drawn here
        else:
            bw, bh, ar = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT]), int(st[i, cv2.CC_STAT_AREA])
            if ar < 6000 or ar > 400000 or min(bw, bh) < 70:
                continue
            x0, y0 = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
            if x0 <= 1 or y0 <= 1 or x0 + bw >= W - 1 or y0 + bh >= H - 1:
                continue
            m = (lab[y0:y0 + bh, x0:x0 + bw] == i).astype(np.uint8)
            _cf, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(m, _cf, -1, 1, -1)  # old lettering still inside the oval leaves holes in its white: the oval is the whole shape
            ar = int(sum_(m))
            if ar < 0.62 * bw * bh or ar > 0.84 * bw * bh:  # an ellipse fills pi/4 = 0.785 of its box; a rectangle 1.0
                continue
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnt = max(cs, key=cv2.contourArea)
            if cv2.contourArea(cnt) / max(1.0, cv2.contourArea(cv2.convexHull(cnt))) < 0.93:
                continue
            raw = (wh0[y0:y0 + bh, x0:x0 + bw] & dilate_(m, np.ones((9, 9), np.uint8))).astype(np.uint8)
            rc, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not rc:
                continue
            rcn = max(rc, key=cv2.contourArea)
            if cv2.arcLength(rcn, True) / max(1.0, cv2.arcLength(cv2.convexHull(rcn), True)) < 1.47:
                continue
        pad = 32 if min(bw, bh) >= 90 else 70
        ya, yb, xa, xb = max(0, y0 - pad), min(H, y0 + bh + pad), max(0, x0 - pad), min(W, x0 + bw + pad)
        full = np.zeros((yb - ya, xb - xa), np.uint8)
        full[y0 - ya:y0 - ya + bh, x0 - xa:x0 - xa + bw] = m
        ring = (dilate_(full, np.ones((25, 25), np.uint8)) > 0) & (dilate_(full, np.ones((5, 5), np.uint8)) == 0)
        g = gc[ya:yb, xa:xb]
        sub = (slice(ya, yb), slice(xa, xb))
        if not _tint:
            ring45 = (dilate_(full, np.ones((61, 61), np.uint8)) > 0) & (dilate_(full, np.ones((5, 5), np.uint8)) == 0)
            dark = max(float(mean_((g[ring] < 100))), float(mean_((g[ring45] < 100))) * 0.8)  # a long hatched rim is only dark further out
            if dark < 0.08:
                continue
            sp = ring & (g >= 100)
            if float(mean_((g[ring] >= 235))) < 0.04:
                continue
            r9 = (dilate_(full, np.ones((9, 9), np.uint8)) > 0) & (full == 0)
            if float(mean_((g[r9] < 120))) >= 0.5:  # a crisp dark outline: the ordinary bubble pass owns it
                continue
        if protect is not None and protect[sub][full > 0].any():
            continue
        if only is not None:
            fm = np.zeros(gc.shape, bool); fm[sub] = full > 0
            if not any(float(sum_((fm & o_))) >= 0.6 * float(sum_(fm)) for o_ in only):
                continue
        r = max(4, int(0.05 * min(bw, bh)))
        core = erode_(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        core_hi = erode_(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r + 1, 4 * r + 1))) > 0
        e_ink = ink_hard[sub]
        if float(mean_((ge[sub][core_hi] >= 190))) < 0.55:
            continue
        _slim = min(bw, bh) < 90
        clip = dilate_(full, np.ones((2 * r + 1, 2 * r + 1), np.uint8) if not _slim else np.ones((2 * int(0.25 * bh) + 1, 2 * r + 1), np.uint8)) > 0
        _eint = _english_interior(ge[sub], full) if _tint else None
        ink_c = (e_ink & clip).astype(np.uint8) if not _tint else (e_ink & _eint).astype(np.uint8)  # a pale-tint bubble: keep the English page's ink whole, so a piece of its outline (which runs on outside the shape) can be told from a letter
        nn, ll, ss, _ = components_(ink_c, connectivity=8)
        dist_in = cv2.distanceTransform(np.pad(full, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        tm = np.zeros(full.shape, bool)
        nseed = 0
        for k in range(1, nn):
            a_ = int(ss[k, cv2.CC_STAT_AREA]); hh = int(ss[k, cv2.CC_STAT_HEIGHT]); ww = int(ss[k, cv2.CC_STAT_WIDTH])
            if os.environ.get("LT_DBGB") and a_ >= 10:
                print("  comp", (int(ss[k, 0]) + xa, int(ss[k, 1]) + ya), a_, hh, ww)
            if a_ < 25 or a_ > 6000 or hh > 0.45 * bh or ww > 0.9 * bw:
                continue
            xk, yk = int(ss[k, cv2.CC_STAT_LEFT]), int(ss[k, cv2.CC_STAT_TOP])
            cm = (ll[yk:yk + hh, xk:xk + ww] == k).astype(np.uint8)
            dtm = float(cv2.distanceTransform(np.pad(cm, 1), cv2.DIST_L2, 3).max())
            if dtm < (1.4 if not _slim else 1.1):
                continue
            ccy, ccx = yk + hh // 2, xk + ww // 2
            if float(dist_in[min(ccy, full.shape[0] - 1), min(ccx, full.shape[1] - 1)]) < 2.0 * r:  # near the rim: a letter stands free on white paper, a scrap of hatching does not
                _ys4 = slice(max(0, yk - 7), yk + hh + 7); _xs4 = slice(max(0, xk - 7), xk + ww + 7)
                _cm4 = (ll[_ys4, _xs4] == k).astype(np.uint8)
                _rg4 = (dilate_(_cm4, np.ones((11, 11), np.uint8)) > 0) & (dilate_(_cm4, np.ones((5, 5), np.uint8)) == 0) & (ll[_ys4, _xs4] == 0)
                _wf4 = float(mean_((ge[sub][_ys4, _xs4][_rg4] >= 200))) if _rg4.any() else 1.0
                if tracing():
                    say("  RIMC", xk + xa, yk + ya, a_, round(_wf4, 2))
                if _wf4 < 0.6 and min(bw, bh) < 90:  # a very narrow oval: the lettering runs over the hatching on its own thin white edge
                    _rg4 = (dilate_(_cm4, np.ones((7, 7), np.uint8)) > 0) & (dilate_(_cm4, np.ones((3, 3), np.uint8)) == 0) & (ll[_ys4, _xs4] == 0)
                    _wf4 = float(mean_((ge[sub][_ys4, _xs4][_rg4] >= 170))) if _rg4.any() else 1.0
                if _wf4 < 0.6:
                    continue
            di = float(dist_in[min(ccy, full.shape[0] - 1), min(ccx, full.shape[1] - 1)])
            if di < 0.9 * r and not _tint and not _slim:  # a piece that sits on the rim: only a solid letter-sized one is lettering, a spike is not
                if dtm < 1.9 and (max(hh, ww) >= 2.2 * min(hh, ww) or (a_ < 60 and max(hh, ww) >= 1.5 * min(hh, ww))):
                    continue
                if di < 0.2 * r and dtm < 2.4:
                    continue
            tm[ll == k] = True
            nseed += 1
        if nseed < 2:
            continue
        ys, xs = nonzero_(tm)
        tb = (xs.min(), ys.min(), xs.max(), ys.max())
        pbx, pby = tb[2] - tb[0] + 1, tb[3] - tb[1] + 1
        if pbx < 0.12 * bw or pby < 0.06 * bh:
            continue
        soft = ((ge[sub] < 175) & (clip if not _tint else _eint)).astype(np.uint8)  # thin strokes (an I, a stop) are only mid-grey on the scan, so they are found with a softer cut
        n2, l2, s2, _ = components_(soft, connectivity=8)
        grown_t = dilate_(tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        for k in range(1, n2):
            a_ = int(s2[k, cv2.CC_STAT_AREA])
            if a_ < 8 or a_ > 900:
                continue
            wk, hk = int(s2[k, cv2.CC_STAT_WIDTH]), int(s2[k, cv2.CC_STAT_HEIGHT])
            cxk = s2[k, cv2.CC_STAT_LEFT] + wk / 2.0; cyk = s2[k, cv2.CC_STAT_TOP] + hk / 2.0
            _tol = 24 if _tint else 6
            if not _tint and a_ >= 12 and max(wk, hk) <= 1.6 * min(wk, hk) and a_ >= 0.6 * wk * hk and max(wk, hk) <= 16:  # a dot of "..." or a comma's dot on its own line: solid, round, standing free
                _sx5, _sy5 = int(s2[k, cv2.CC_STAT_LEFT]), int(s2[k, cv2.CC_STAT_TOP])
                _bx5 = ge[sub][max(0, _sy5 - 5):_sy5 + hk + 5, max(0, _sx5 - 5):_sx5 + wk + 5]
                if float(mean_((_bx5 >= 200))) >= 0.45 and int(ge[sub][_sy5:_sy5 + hk, _sx5:_sx5 + wk].min()) < 90:
                    _tol = 32
            if not (tb[0] - 6 <= cxk <= tb[2] + 6 and tb[1] - _tol <= cyk <= tb[3] + _tol):
                continue
            if hk > 0.45 * bh or a_ < 0.22 * wk * hk:
                continue
            if not _tint and not _slim and float(dist_in[int(min(cyk, full.shape[0] - 1)), int(min(cxk, full.shape[1] - 1))]) < 0.25 * r:
                continue
            tm |= l2 == k
        if not _tint:  # the mark that closes a line (! , .) often stands right at the hatching: thin, but free, and set close behind the last letter
            _nt6, _lt6, _st6, _ = components_(tm.astype(np.uint8), connectivity=8)
            _big6 = [_j for _j in range(1, _nt6) if _st6[_j, 4] >= 45 and _st6[_j, 3] >= 9]
            if len(_big6) >= 4:
                _mh6 = float(np.median([_st6[_j, 3] for _j in _big6]))
                _nh6, _lh6, _sh6, _ = components_((e_ink & ~(dilate_(tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8), connectivity=8)
                _add6 = []
                for _j in range(1, _nh6):
                    _x6, _y6, _w6, _h6, _a6 = [int(v) for v in _sh6[_j]]
                    if not (max(6, 0.02 * _mh6 * _mh6) <= _a6 <= 0.5 * _mh6 * _mh6) or _h6 > 1.15 * _mh6 or _w6 > 0.75 * _mh6:
                        continue
                    _q6 = (slice(max(0, _y6 - 4), _y6 + _h6 + 4), slice(max(0, _x6 - 4), _x6 + _w6 + 4))
                    _c6 = (_lh6[_q6] == _j).astype(np.uint8)
                    _r6 = (dilate_(_c6, np.ones((7, 7), np.uint8)) > 0) & (dilate_(_c6, np.ones((3, 3), np.uint8)) == 0)
                    if not _r6.any() or float(mean_((ge[sub][_q6][_r6] >= 190))) < 0.8 or float(cv2.distanceTransform(np.pad(_c6, 1), cv2.DIST_L2, 3).max()) < 1.3:
                        continue
                    for _k6 in _big6:  # close behind a letter of the same row that has nothing else behind it
                        _lx6, _ly6, _lw6, _lh = [int(v) for v in _st6[_k6][:4]]
                        if _lh >= 0.7 * _mh6 and -0.15 * _mh6 <= _x6 - _lx6 - _lw6 <= 0.45 * _mh6 and _y6 + _h6 >= _ly6 + 0.5 * _lh and _y6 >= _ly6 - 0.2 * _mh6 and _y6 + _h6 <= _ly6 + 1.35 * _lh \
                                and not any(_st6[_o6, 0] >= _x6 + _w6 / 2 and _st6[_o6, 0] <= _x6 + _w6 + 2.0 * _mh6 and abs(_st6[_o6, 1] - _ly6) < 0.6 * _mh6 for _o6 in _big6 if _o6 != _k6):
                            _add6.append(_j)
                            break
                for _j in list(_add6):  # the point of the exclamation mark
                    _x6, _y6, _w6, _h6 = [int(v) for v in _sh6[_j][:4]]
                    for _o6 in range(1, _nh6):
                        if _o6 not in _add6 and 5 <= _sh6[_o6, 4] <= 0.12 * _mh6 * _mh6 and 0 <= _sh6[_o6, 1] - _y6 - _h6 + 1 <= 0.4 * _mh6 and abs(_sh6[_o6, 0] + _sh6[_o6, 2] / 2 - _x6 - _w6 / 2) <= 0.5 * _mh6:
                            _add6.append(_o6)
                if _add6:
                    tm |= np.isin(_lh6, _add6)
                    if tracing():
                        say("ENDMARK", "", [(int(_sh6[_j, 0]) + xa, int(_sh6[_j, 1]) + ya, *_sh6[_j, 2:5].tolist()) for _j in _add6])
        if not _tint:
            try:
                _we = ((ge[sub] >= 200) | (dilate_(tm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)).astype(np.uint8)
                _we = morph_(_we, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
                _nw, _lw4, _sw, _ = components_(_we, connectivity=4)
                _iw = int(np.bincount(_lw4[tm], minlength=_nw)[1:].argmax()) + 1 if _nw > 1 else 0
                _cw, _ = cv2.findContours((_lw4 == _iw).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                _hu = np.zeros(full.shape, np.uint8); cv2.fillPoly(_hu, [cv2.convexHull(max(_cw, key=cv2.contourArea))], 1)
                _ntm, _ltm, _stm, _ = components_(tm.astype(np.uint8), connectivity=8)
                _hs = [int(_stm[_j, 3]) for _j in range(1, _ntm) if _stm[_j, 4] >= 60]
                _mh4 = float(np.median(_hs)) if _hs else 0.0
                _ty, _tx = nonzero_(tm); _t0, _t1, _u0, _u1 = _ty.min(), _ty.max(), _tx.min(), _tx.max()
                _marg = 1
                if _mh4 > 0:
                    _rem = (e_ink & (erode_(np.pad(_hu, 1), np.ones((2 * _marg + 1,) * 2, np.uint8))[1:-1, 1:-1] > 0) & ~(dilate_(tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8)
                    _nr, _lr, _sr, _ = components_(_rem, connectivity=8)
                    for _j in range(1, _nr):
                        _rx, _ry, _rw, _rh, _ra = [int(v) for v in _sr[_j]]
                        if _ra >= 25 and _rh < 0.8 * _mh4 and _rw < 1.3 * _mh4 and _ra >= 0.3 * _rw * _rh:  # the other half of a letter cut in two by a pale spot in the scan
                            _hy0, _hy1 = max(0, _ry - int(0.7 * _mh4)), _ry + _rh + int(0.7 * _mh4)
                            _hp = tm[_hy0:_hy1, _rx:_rx + _rw]
                            _nl4, _ll4, _sl4, _ = components_(tm[max(0, _ry - 40):_ry + _rh + 40, max(0, _rx - 40):_rx + _rw + 40].astype(np.uint8), connectivity=8)
                            _half = False
                            for _h4 in range(1, _nl4):
                                _hx, _hy = int(_sl4[_h4, 0]) + max(0, _rx - 40), int(_sl4[_h4, 1]) + max(0, _ry - 40)
                                _hw, _hh4 = int(_sl4[_h4, 2]), int(_sl4[_h4, 3])
                                if _hh4 < 0.8 * _mh4 and min(_hx + _hw, _rx + _rw) - max(_hx, _rx) >= 0.4 * min(_hw, _rw) and max(_hy + _hh4, _ry + _rh) - min(_hy, _ry) <= 1.35 * _mh4:
                                    _half = True
                            if _half:
                                tm[_ry:_ry + _rh, _rx:_rx + _rw] |= _lr[_ry:_ry + _rh, _rx:_rx + _rw] == _j
                                if tracing():
                                    say("  HALF", "", _rx + xa, _ry + ya, _rw, _rh, _ra)
                            continue
                        if _ra < 0.12 * _mh4 * _mh4 or not (0.6 * _mh4 <= _rh <= 1.45 * _mh4) or _rw > 2.2 * _mh4:
                            continue
                        if not (_t0 - 4 <= _ry + _rh / 2.0 <= _t1 + 4) or _rx > _u1 + 1.3 * _mh4 or _rx + _rw < _u0 - 1.3 * _mh4:
                            continue
                        _pc = (_lr[_ry:_ry + _rh, _rx:_rx + _rw] == _j).astype(np.uint8)
                        if float(cv2.distanceTransform(np.pad(_pc, 1), cv2.DIST_L2, 3).max()) < 1.9:
                            continue
                        _nbx = tm[max(0, _ry):_ry + _rh, max(0, _rx - int(0.9 * _mh4)):_rx + _rw + int(0.9 * _mh4)]
                        if int(sum_(_nbx)) < 0.1 * _mh4 * _mh4:
                            continue
                        tm[_ry:_ry + _rh, _rx:_rx + _rw] |= _pc > 0
                        if tracing():
                            say("  FREED", "", _rx + xa, _ry + ya, _rw, _rh, _ra)
            except Exception as _e:  # noqa: BLE001
                fault()
                if tracing():
                    say("  FREEERR", _e)
        _ng, _lg = labels_(dilate_(tm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))), connectivity=8)
        if _ng > 2:
            _szg = np.bincount(_lg[tm], minlength=_ng).astype(float); _szg[0] = 0
            for _g in range(1, _ng):
                if _szg[_g] < 0.12 * _szg.max():
                    _gy, _gx = nonzero_(tm & (_lg == _g))
                    if float(np.median(dist_in[_gy, _gx])) < 3.0 * r:  # ... and it hugs the rim (a "..." in the middle stays)
                        tm[_gy, _gx] = False
        a0 = alpha[sub].astype(np.float32) * (dilate_(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        region = erode_(full, np.ones((3, 3), np.uint8)) > 0
        dilw = dilate_(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        def _lay(plans_):
            a_out = a0.copy()
            if not plans_:
                return a_out
            for p_ in plans_:
                a_out[(dilate_(p_["m"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & dilw] = 0.0
            for p_ in plans_:
                bd = (dilate_(p_["m"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & dilw
                yy, xx = nonzero_(bd)
                _put_patch(a_out, (a0 * bd)[yy.min():yy.max() + 1, xx.min():xx.max() + 1], yy.min(), xx.min(), p_["sc"], p_["cx"], p_["cy"], p_["dx"], p_["dy"])
            return a_out
        best = None
        for rr, gp in ((r, 5.0), (r + 4, 8.0), (r + 8, 11.0)):
            inner_fit = erode_(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0
            try:
                pl = fit_blocks(tm, inner_fit, gap=gp, max_shift=min(40, int(0.2 * min(bw, bh))), **({"scales": (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.65, 0.60)} if _tint else {}))
            except Exception:  # noqa: BLE001
                fault()
                pl = []
            cand = _lay(pl)
            lost = float(sum_(cand[~region])) / max(1e-6, float(sum_(cand)))
            if best is None or lost < best[0] - 1e-6:
                best = (lost, cand)
            if lost <= 0.004:
                break
        if best[0] > 0.004 and not dry and not _tint:  # letters would still be cut at the hatching: allow less margin and a little smaller, rather than lose any of them
            _nt8, _lt8, _st8, _ = components_(tm.astype(np.uint8), connectivity=8)
            if tracing():
                say("  PIECES", "", [(_st8[_j].tolist(), round(float(np.median(dist_in[_lt8 == _j])), 1)) for _j in range(1, _nt8)][:60])
            _mh8 = float(np.median([_st8[_j, 3] for _j in range(1, _nt8) if _st8[_j, 4] >= 45] or [18]))
            _bad8 = [_j for _j in range(1, _nt8) if _st8[_j, 2] > 3.2 * _mh8 or (float(np.median(dist_in[_lt8 == _j])) < 1.0 and _st8[_j, 3] < 0.6 * _mh8 and not (_st8[_j, 4] <= 24 and max(_st8[_j, 2], _st8[_j, 3]) <= 7))]  # a stretch of outline or a scrap of hatching, not lettering
            if _bad8:
                tm = tm & ~np.isin(_lt8, _bad8)
                a0 = alpha[sub].astype(np.float32) * (dilate_(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                dilw = dilate_(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                best = None
                for rr, gp in ((r, 5.0), (r + 4, 8.0), (r + 8, 11.0)):
                    inner_fit = erode_(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0
                    try:
                        pl = fit_blocks(tm, inner_fit, gap=gp, max_shift=min(40, int(0.2 * min(bw, bh))))
                    except Exception:  # noqa: BLE001
                        fault()
                        pl = []
                    cand = _lay(pl)
                    lost = float(sum_(cand[~region])) / max(1e-6, float(sum_(cand)))
                    if best is None or lost < best[0] - 1e-6:
                        best = (lost, cand)
                    if lost <= 0.004:
                        break
        if best[0] > 0.004 and not dry and not _tint:
            _yy8, _xx8 = nonzero_(tm)
            _s8 = (slice(max(0, _yy8.min() - 2), _yy8.max() + 3), slice(max(0, _xx8.min() - 2), _xx8.max() + 3))
            for rr in (r, max(3, int(0.6 * r)), 3):
                inner_fit = (erode_(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0).astype(np.uint8)
                _iy8, _ix8 = nonzero_(full)
                _f8 = _fit_words((a0 * dilw)[_s8], inner_fit, (float(mean_(_ix8)), float(mean_(_iy8))), scales=(1.0, 0.95, 0.9, 0.86, 0.82, 0.78, 0.74, 0.70) + ((0.66, 0.62) if rr == 3 else ()))
                if _f8 is not None:
                    cand = np.zeros_like(a0)
                    cand[_f8[1]:_f8[1] + _f8[0].shape[0], _f8[2]:_f8[2] + _f8[0].shape[1]] = _f8[0]
                    if tracing():
                        say("  OVALFIT", "", (x0, y0, bw, bh), "cut before", round(best[0], 3), "margin", rr, "scale", _f8[3])
                    best = (0.0, cand)
                    break
        a = best[1]
        if os.environ.get("LT_DBGB"):
            print("  fit", (x0, y0, bw, bh), "lost", round(best[0], 4), "seeds", nseed, "tm", (tb[0] + xa, tb[1] + ya, pbx, pby))
        if dry:
            fm = np.zeros(gc.shape, bool); fm[sub] = full > 0
            found.append(fm)
            continue
        a = a * erode_(full, np.ones((3, 3), np.uint8)).astype(np.float32)
        region = erode_(full, np.ones((3, 3), np.uint8)) > 0
        fill = np.asarray(_fillc, np.float32) if _fillc is not None else np.median(C[sub][(full > 0)], axis=0)
        cur = out[sub]
        if _tint:  # only the plain inside is repainted; the band next to the outline keeps the page's own pixels
            _core = erode_(full, np.ones((9, 9), np.uint8)) > 0
            _pure = _core & (max3(np.abs(C[sub].astype(np.int16) - fill.astype(np.int16))) <= 24)
            _band = region & ~_pure
            cur[_pure] = (fill[None, :] * (1.0 - np.clip(a[_pure], 0, 1)[:, None])).astype(np.uint8)
            cur[_band] = (cur[_band].astype(np.float32) * (1.0 - np.clip(a[_band], 0, 1)[:, None])).astype(np.uint8)
        else:
            cur[region] = (fill[None, :] * (1.0 - np.clip(a[region], 0, 1)[:, None])).astype(np.uint8)
        out[sub] = cur
        done += 1
    return found if dry else done

def dark_bubbles(out, C, ge, gc, skip_mask=None):
    """Speech bubbles filled with a flat DARK colour (a black bubble with white lettering in the scan; deep purple / navy in the colour edition).
    The normal pass looks for white bubbles, so these were left empty or half-lettered. Seeded from the English page (a black shape holding light
    lettering); the colour page must have a flat dark shape in the same place. The lettering is copied in (light ink on the dark fill), centred and
    shrunk to fit."""
    H, W = gc.shape
    dk0 = (ge < 70).astype(np.uint8)
    dk0 = morph_(dk0, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, st, _ = components_(dk0, connectivity=4)
    done = 0
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in st[i]]
        if a < 30000 or a > 260000 or min(w, h) < 100 or x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2:
            continue
        if a / float(w * h) < 0.5:
            continue
        pad = 60
        ya, yb, xa, xb = max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)
        sub = (slice(ya, yb), slice(xa, xb))
        g = ge[sub]
        efull = (lab[sub] == i).astype(np.uint8)
        cs2, _ = cv2.findContours(efull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ecn = max(cs2, key=cv2.contourArea)
        if cv2.contourArea(ecn) / max(1.0, cv2.contourArea(cv2.convexHull(ecn))) < 0.8:
            continue
        efull = np.zeros_like(efull); cv2.drawContours(efull, [ecn], -1, 1, -1)
        e_in = erode_(efull, np.ones((9, 9), np.uint8)) > 0
        let = (g > 150) & e_in
        let = morph_(let.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        nl, ll, sl_, _ = components_(let.astype(np.uint8), connectivity=8)
        tm = np.zeros(let.shape, bool)
        nlet = 0
        for j in range(1, nl):
            if 12 <= sl_[j, cv2.CC_STAT_AREA] <= 5000 and sl_[j, cv2.CC_STAT_HEIGHT] <= 0.5 * h:
                tm |= ll == j
                nlet += 1
        if nlet < 3 or int(sum_(tm)) < 250 or float(sum_(let)) > 0.3 * float(sum_(e_in)):
            continue
        _dts = []
        for j in range(1, nl):
            if 12 <= sl_[j, cv2.CC_STAT_AREA] <= 5000 and sl_[j, cv2.CC_STAT_HEIGHT] <= 0.5 * h:
                _x1, _y1, _w1, _h1 = sl_[j, 0], sl_[j, 1], sl_[j, 2], sl_[j, 3]
                _cm1 = (ll[_y1:_y1 + _h1, _x1:_x1 + _w1] == j).astype(np.uint8)
                _dts.append(float(cv2.distanceTransform(np.pad(_cm1, 1), cv2.DIST_L2, 3).max()))
        _sol = float(np.median(_dts)) if _dts else 0.0
        _cl, _ = cv2.findContours(let.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        _fill = np.zeros(let.shape, np.uint8); cv2.drawContours(_fill, _cl, -1, 1, -1)
        _hole_ratio = float(sum_(_fill)) / max(1.0, float(sum_(let)))
        print('HOLERATIO', (x, y, w, h), round(_hole_ratio, 2)) if os.environ.get('LT_DBGB') else None
        if _hole_ratio > 1.3:
            continue  # light OUTLINES round black lettering (black letters inside white halos): another pass copies those as they are
        print('SOLID', (x, y, w, h), round(_sol, 2)) if os.environ.get('LT_DBGB') else None
        if _sol < 2.4:
            continue  # thin light strokes are the white outline round black lettering, not white lettering
        Cs = C[sub]
        core = erode_(efull, np.ones((25, 25), np.uint8)) > 0
        if sum_(core) < 400:
            continue
        med = np.median(Cs[core].reshape(-1, 3), axis=0)
        if 0.114 * med[0] + 0.587 * med[1] + 0.299 * med[2] > 95:
            continue
        near = (max3(cv2.absdiff(Cs, med)) <= 16).astype(np.uint8)
        if float(mean_(near[core])) < 0.9:
            continue  # not flat: artwork
        near = morph_(near, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        nn, ln, sn, _ = components_(near, connectivity=4)
        ids = np.unique(ln[core]); ids = ids[ids > 0]
        if len(ids) == 0:
            continue
        j0 = max(ids, key=lambda q: int(sum_((ln[core] == q))))
        fm = (ln == j0).astype(np.uint8)
        fm &= (dilate_(efull, np.ones((41, 41), np.uint8)) > 0).astype(np.uint8)
        cs3, _ = cv2.findContours(fm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cn3 = max(cs3, key=cv2.contourArea)
        full = np.zeros_like(efull); cv2.drawContours(full, [cn3], -1, 1, -1)
        fa = int(sum_(full))
        if fa < 0.6 * int(sum_(efull)) or fa > 1.6 * int(sum_(efull)):
            continue
        _ol = (dilate_(full, np.ones((13, 13), np.uint8)) > 0) & ~(dilate_(full, np.ones((3, 3), np.uint8)) > 0)
        _dk_ol = float(mean_((gc[sub][_ol] < 60)))
        print('OUTLINE', (x, y, w, h), round(_dk_ol, 2)) if os.environ.get('LT_DBGB') else None
        if _dk_ol < 0.45:
            continue  # a speech bubble has a dark outline round it
        _ring = (dilate_(full, np.ones((19, 19), np.uint8)) > 0) & ~(dilate_(full, np.ones((5, 5), np.uint8)) > 0)
        if float(mean_((np.abs(Cs[_ring].astype(np.int16) - med.astype(np.int16)).max(axis=1) <= 22))) > 0.3:
            print('PANEL?') if False else None; continue  # the same flat colour carries on outside the shape: a panel background, not a bubble
        _drawn = max3(np.abs(out[sub].astype(np.int16) - Cs.astype(np.int16))) > 14
        _wide = dilate_(full, np.ones((7, 7), np.uint8)) > 0
        if int(sum_((_drawn & ~_wide))) > 30:
            continue  # something else was drawn round here
        _redo = bool((_drawn & _wide).any())
        print('DRAWNFRAC', (x, y, w, h), round(float(sum_((_drawn & _wide))) / max(1, int(sum_(full))), 4)) if os.environ.get('LT_DBGB') else None
        if skip_mask is not None and float(mean_(skip_mask[sub][full > 0])) > 0.05:
            print('DARKSKIP', (x, y, w, h)) if os.environ.get('LT_DBGB') else None
            continue  # another pass owns this shape (a caption box on a dark panel, say)
        ys_, xs_ = nonzero_(tm)
        if (xs_.max() - xs_.min() + 1) > 0.95 * w or (ys_.max() - ys_.min() + 1) > 0.95 * h:
            continue
        a0 = np.clip((g.astype(np.float32) - 90.0) / 110.0, 0.0, 1.0) * (dilate_(tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        dilw = dilate_(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        region = erode_(full, np.ones((3, 3), np.uint8)) > 0
        bw_, bh_ = w, h

        def _lay(plans_):
            a_out = a0.copy()
            if not plans_:
                return a_out
            for p_ in plans_:
                a_out[(dilate_(p_["m"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & dilw] = 0.0
            for p_ in plans_:
                bd = (dilate_(p_["m"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & dilw
                yy, xx = nonzero_(bd)
                _put_patch(a_out, (a0 * bd)[yy.min():yy.max() + 1, xx.min():xx.max() + 1], yy.min(), xx.min(), p_["sc"], p_["cx"], p_["cy"], p_["dx"], p_["dy"])
            return a_out
        best = None
        for rr, gp in ((7, 6.0), (11, 9.0), (15, 12.0)):
            inner_fit = erode_(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0
            try:
                pl = fit_blocks(tm, inner_fit, gap=gp, max_shift=min(40, int(0.2 * min(bw_, bh_))), scales=(1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.65, 0.60))
            except Exception:  # noqa: BLE001
                fault()
                pl = []
            cand_a = _lay(pl)
            lost = float(sum_(cand_a[~region])) / max(1e-6, float(sum_(cand_a)))
            if best is None or lost < best[0] - 1e-6:
                best = (lost, cand_a)
            if lost <= 0.004:
                break
        aa = best[1] * region
        cur = out[sub]
        if _redo:
            cur[region] = Cs[region]  # wipe what the normal pass half-lettered in there, then draw it properly
        fillc = med.astype(np.float32)
        cur[region] = (fillc[None, :] * (1.0 - aa[region][:, None]) + 255.0 * aa[region][:, None]).astype(np.uint8)
        out[sub] = cur
        done += 1
        if os.environ.get('LT_DBGB'):
            print('DARK', (x, y, w, h), 'redo', _redo, 'med', med, 'fa/ea', fa, int(sum_(efull)), 'nlet', nlet)
    return done


def tint_bubbles(C: np.ndarray, E: np.ndarray, M: np.ndarray):
    """Speech bubbles painted in a flat PALE TINT (lavender / grey, not paper white). The normal pass only
    sees pure-white bubbles, so these were left empty. Finds flat pale regions that are enclosed by a dark
    outline and whose English counterpart is a white bubble with lettering. Returns [(mask, tint_bgr)]."""
    H, W = C.shape[:2]
    gc = cv2.cvtColor(C, cv2.COLOR_BGR2GRAY)
    mn = min3(C).astype(np.int16); mx = max3(C).astype(np.int16)
    cand = ((mn >= 205) & (mn < 244) & ((mx - mn) <= 30)).astype(np.uint8)
    blur = cv2.GaussianBlur(gc, (0, 0), 1.2).astype(np.float32)
    lap = cv2.Laplacian(blur, cv2.CV_32F)
    cand &= (np.abs(lap) < 1.6).astype(np.uint8)
    cand = morph_(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, _ = components_(cand, connectivity=4)
    Ew = cv2.warpAffine(E, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    ge = cv2.cvtColor(Ew, cv2.COLOR_BGR2GRAY)
    out = []
    k5 = np.ones((5, 5), np.uint8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 2500 or a > 160000 or min(w, h) < 40 or x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2:
            continue
        m = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        hull = cv2.contourArea(cv2.convexHull(cnt))
        if hull <= 0 or cv2.contourArea(cnt) / hull < 0.84:
            continue
        if a / float(w * h) < 0.45:
            continue
        white = (mn >= 236).astype(np.uint8)
        grown = m | (dilate_(m, np.ones((31, 31), np.uint8)) & white)
        grown = morph_(grown, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts2, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt2 = max(cnts2, key=cv2.contourArea)
        full = np.zeros((H, W), np.uint8); cv2.drawContours(full, [cnt2], -1, 1, -1)
        if cv2.contourArea(cnt2) > 2.5 * cv2.contourArea(cnt):
            continue
        inner = erode_(full, np.ones((9, 9), np.uint8)).astype(bool)
        if sum_(inner) < 1200:
            continue
        med = np.median(C[m.astype(bool)].reshape(-1, 3), axis=0)
        mm = m.astype(bool) & erode_(m, np.ones((9, 9), np.uint8)).astype(bool)
        if sum_(mm) < 800 or mean_((np.abs(C[mm].astype(np.int16) - med.astype(np.int16)).max(axis=1) <= 9)) < 0.93:
            continue
        ring = (dilate_(full, np.ones((15, 15), np.uint8)) & (1 - erode_(full, np.ones((3, 3), np.uint8)))).astype(bool)
        dark_c = float(mean_((gc[ring] < 120))); dark_e = float(mean_((ge[ring] < 120)))
        if max(dark_c, dark_e) < 0.12:
            continue
        ei = ge[inner]
        if mean_((ei > 215)) < 0.55 or mean_((ei < 110)) > 0.2:
            continue
        core = erode_(full, np.ones((25, 25), np.uint8))
        if sum_(core) < 600:
            continue
        ink = ((ge < 110) & (core > 0)).astype(np.uint8)
        ink = morph_(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        nk, _, stk, _ = components_(ink, connectivity=8)
        letters = [j for j in range(1, nk) if 15 <= stk[j][4] <= 3000 and stk[j][3] >= 7 and stk[j][2] <= 0.8 * w]
        if len(letters) < 3 or sum(int(stk[j][4]) for j in letters) < 250:
            continue
        out.append((full.astype(bool), med.astype(np.uint8)))
    return out


def composite(C: np.ndarray, E: np.ndarray, M: np.ndarray, **kw):
    """Letters one page. The work is done at one fixed page size whatever the size of the files (all distances are meant for that size); what comes back has the size of the colour page."""
    if "text_hits" not in kw and not os.environ.get("LT_NO_TEXTFINDER"):
        kw["text_hits"] = text_hits_cached(C)
    H, W = C.shape[:2]
    s = work_scale(W, H)
    if s == 1:
        return _composite_ws(C, E, M, **kw)
    big = _enlarge(C, s)
    sx, sy = big.shape[1] / W, big.shape[0] / H
    M2 = np.array(M, np.float64)[:2].copy()
    M2[0] *= sx
    M2[1] *= sy
    M2[0, 2] += (sx - 1) / 2
    M2[1, 2] += (sy - 1) / 2
    if kw.get("text_hits"):
        kw["text_hits"] = [(k, p, *[int(round(v * s)) for v in b]) for k, p, *b in kw["text_hits"]]
    if kw.get("nudges"):
        kw["nudges"] = [{k: ([x * s for x in v] if isinstance(v, (list, tuple)) else v * s if k in ("x", "y", "dx", "dy") else v) for k, v in n.items()} for n in kw["nudges"]]
    _WS.update(page=C, big=big.shape[:2])
    try:
        out2, rep = _composite_ws(big.copy(), E, M2, **kw)
    finally:
        _WS.clear()
    out = _bring_back(out2, big, C)
    way = cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR
    small = lambda a: cv2.resize(a.astype(np.float32), (W, H), interpolation=way)
    n = lambda v: int(round(v / s))
    pd = rep.get("_psd")
    if pd is not None:
        lay = np.clip(small(pd["layer"]), 0, 1)
        lay[lay < 0.005] = 0
        base = _bring_back(pd["base"], big, C)
        pd["original"], pd["moves"] = C, []
        pd["base"], pd["layer"] = psd_match(base, lay, out)
    st = rep.get("_state")
    if st is not None:
        rep["_state"] = {"out": _bring_back(st["out"], big, C), "layer": small(st["layer"]), "covered": small(st["covered"]) > 0.5}
    for k in ("skipped", "unplaced_english", "clipped", "bubbles"):
        for u in rep.get(k) or []:
            if isinstance(u, dict) and u.get("bbox") is not None:
                u["bbox"] = tuple(n(v) for v in u["bbox"])
    rep["text_left"] = [(*[n(v) for v in q[:4]], *q[4:]) for q in rep.get("text_left") or []]
    rep["text_blocks"] = [{k: n(v) for k, v in b.items()} for b in rep.get("text_blocks") or []]
    rep["nudges_applied"] = [{k: ([n(x) for x in v] if isinstance(v, (list, tuple)) else n(v)) for k, v in b.items()} for b in rep.get("nudges_applied") or []]
    return out, rep


def _composite_ws(C: np.ndarray, E: np.ndarray, M: np.ndarray, **kw):
    """_composite_core plus the pale-tint bubble pass (bubbles painted in a flat pale tint rather than paper white)."""
    E, M = unsqueeze_spread(E, C, M)
    tb = []
    if not os.environ.get("LT_NOTINT"):
        try:
            tb = tint_bubbles(C, E, M)
        except Exception:  # noqa: BLE001
            fault()
            tb = []
    _EDGES.clear()
    out, report = _composite_core(C, E, M, tint_list=tb or None, **kw)
    if tb:
        out = out.copy()
        edge = _EDGES.get("m")
        if "w" in _EDGES:
            edge = _EDGES["w"] if edge is None else edge | _EDGES["w"]
        for mask, tint in tb:  # white patches the colour edition left where it wiped the Japanese: back to the bubble's own tint
            inside = erode_(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            patch = inside & (min3(out) >= 246)
            patch = dilate_(patch.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & inside & (min3(out) >= 232)
            if edge is not None and edge.shape == patch.shape:
                patch &= ~edge
            out[patch] = tint
    if report.get("_psd") is not None:
        report["_psd"]["base"], report["_psd"]["layer"] = psd_match(report["_psd"]["base"], report["_psd"]["layer"], out)
    return out, report


def _composite_core(C: np.ndarray, E: np.ndarray, M: np.ndarray, *, white_thr=244, inset=4,
              margin_text=False, max_hole=0.5, max_iou=0.38, clean_japanese=True, free_text=False, reunite=True, ai=None, eguide=True, nudges=None, report_blocks=False, want_layers=False, auto_centre=False, dark_boxes=True, tint_panels=True, retype=None, tables=True, leftover_bits=True, centre_all=False, use_model=True, tint_list=None, text_hits=None):
    """Return (result_bgr, report_dict). C = colour page, E = English page, M maps E->C."""
    H, W = C.shape[:2]
    text_hits = text_hits or []  # (no text finder installed: the passes that go by it find nothing, instead of failing)
    C_in = C  # the page exactly as it came in (for the optional hidden PSD layer)
    cleaned_pre = []
    if clean_japanese:  # wipe leftover lettering in the colour bubbles first
        C, cleaned_pre = clean_bubbles(C, white_thr=white_thr, ai=ai)
    _PAGE.clear()
    Ew = cv2.warpAffine(E, M, (W, H), flags=cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    ge = cv2.cvtColor(Ew, cv2.COLOR_BGR2GRAY)
    _PAGE.update(C=C_in, Cw=C, ge=ge)
    gc = cv2.cvtColor(C, cv2.COLOR_BGR2GRAY)

    ink_hard = ge < 110  # certain English ink
    c_ink = gc < 150  # colour-page ink (art lines, or leftover Japanese text)

    chr_in = max3(C_in).astype(np.int16) - min3(C_in)  # how colourful each pixel of the page is
    gray_in = cv2.cvtColor(C_in, cv2.COLOR_BGR2GRAY)

    def same_drawing(region: np.ndarray) -> float:
        """Jaccard overlap of English ink and colour ink inside a region. The same artwork on both
        sides overlaps almost perfectly after registration; Japanese vs English lettering does not."""
        b_ = _box_of(region.view(np.uint8)) or (0, 0, 1, 1)
        b_ = (slice(b_[1], b_[3]), slice(b_[0], b_[2]))
        e, c = ink_hard[b_] & region[b_], c_ink[b_] & region[b_]
        if sum_(e) < 20 or sum_(c) < 20:
            return 0.0
        return float(sum_((e & c)) / sum_((e | c)))
    alpha = np.clip((230.0 - ge) / (230.0 - 60.0), 0, 1)  # soft text alpha from the English page

    n_lab, lab_ink, st_ink, _ = components_(ink_hard.astype(np.uint8), connectivity=8)

    def crossing_ratio(full: np.ndarray, inner: np.ndarray) -> float:
        """Share of the English ink in this region that belongs to strokes continuing OUTSIDE the
        region (SFX lettering or linework crossing a white patch of artwork). Dialogue sits wholly
        inside its bubble, so it scores ~0."""
        ys, xs = nonzero_(full)
        y0, y1, x0, x1 = max(0, ys.min() - 5), ys.max() + 6, max(0, xs.min() - 5), xs.max() + 6
        fd = dilate_(full[y0:y1, x0:x1], np.ones((7, 7), np.uint8)) > 0
        ids = np.unique(lab_ink[y0:y1, x0:x1][inner[y0:y1, x0:x1] & ink_hard[y0:y1, x0:x1]])
        ids = ids[ids > 0]
        if not len(ids):
            return 0.0
        inside = np.bincount(lab_ink[y0:y1, x0:x1][fd].ravel(), minlength=n_lab)
        total = st_ink[ids, cv2.CC_STAT_AREA].astype(np.int64)
        small = total < 12000  # ignore bubble outlines / art networks glued to big linework
        if not small.any():
            return 0.0
        ids, total = ids[small], total[small]
        return float(sum_(np.clip(total - inside[ids], 0, None)) / max(1, sum_(total)))

    def foreign_ink(full: np.ndarray, inner: np.ndarray) -> np.ndarray:
        """English ink inside the region that belongs to strokes continuing outside it: the English
        bubble's own border (when it is smaller than the colour bubble) or artwork lines. Never text."""
        ys, xs = nonzero_(full)
        y0, y1, x0, x1 = max(0, ys.min() - 5), ys.max() + 6, max(0, xs.min() - 5), xs.max() + 6
        sl = (slice(y0, y1), slice(x0, x1))
        fd = dilate_(full[sl], np.ones((7, 7), np.uint8)) > 0
        ids = np.unique(lab_ink[sl][inner[sl] & ink_hard[sl]])
        ids = ids[ids > 0]
        bad = np.zeros((H, W), bool)
        if not len(ids):
            return bad
        inside = np.bincount(lab_ink[sl][fd].ravel(), minlength=n_lab)
        total = st_ink[ids, cv2.CC_STAT_AREA].astype(np.int64)
        drop = ids[(total - inside[ids]) / np.maximum(total, 1) >= 0.15]
        if len(drop):
            m = np.isin(lab_ink[sl], drop).astype(np.uint8)
            bad[sl] = dilate_(m, np.ones((5, 5), np.uint8)) > 0  # also remove the anti-aliased halo
        return bad

    e_cands = _bubble_candidates(Ew, 235, packed=True)  # white interiors on the English page
    e_union = np.zeros((H, W), bool)
    dark_near = dilate_((ge < 80).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    e_good = _Packed(H, W)  # English regions that really are bubbles / boxes
    e_bubble_union = np.zeros((H, W), bool)
    for _q in e_cands._it:
        bx, by, bw_, bh_ = rect_(_q[2])
        sub = _q[2][by:by + bh_, bx:bx + bw_]
        bx, by = bx + _q[0], by + _q[1]
        e_union[by:by + bh_, bx:bx + bw_] |= sub > 0
        edge = (sub > 0) & ~(erode_(sub, np.ones((3, 3), np.uint8)) > 0)
        if edge.any() and float(mean_(dark_near[by:by + bh_, bx:bx + bw_][edge])) >= 0.85:
            e_good._it.append(_q)
            e_bubble_union[by:by + bh_, bx:bx + bw_] |= sub > 0
    dark_near = e_cands = None

    out = C.copy()
    mark(out, 'first wipe of the bubbles', C_in)
    base_out = out.copy() if want_layers else None  # same page, but never receives lettering (for PSD)
    covered = np.zeros((H, W), bool)
    accepted, skipped, clipped = [], [], []
    accepted_fills, leftover_n = [], 0
    art_text = []  # white patches that are artwork with lettering on it: left exactly as the colour page has them
    accepted_text_masks = []  # colour regions that received English lettering
    text_layer = np.zeros((H, W), np.float32)  # every lettering pixel that was painted (for hand adjustments)
    k = np.ones((2 * inset + 1, 2 * inset + 1), np.uint8)

    C_det = C
    _hsv = cv2.cvtColor(C, cv2.COLOR_BGR2HSV)
    _sat = ((_hsv[..., 1] > 90) & (_hsv[..., 2] > 90)).astype(np.uint8)
    _hsv = None
    _nn, _ll, _ss, _ = components_(_sat, connectivity=8)
    _wh = _white(C, white_thr) > 0
    _fix = np.zeros((H, W), bool)
    for _i in range(1, _nn):
        if not (8 <= _ss[_i, cv2.CC_STAT_AREA] <= 2500 and max(_ss[_i, cv2.CC_STAT_WIDTH], _ss[_i, cv2.CC_STAT_HEIGHT]) <= 120):
            continue
        _x, _y, _w, _h = _ss[_i, 0], _ss[_i, 1], _ss[_i, 2], _ss[_i, 3]
        _sl = (slice(max(0, _y - 8), _y + _h + 8), slice(max(0, _x - 8), _x + _w + 8))
        _m = (_ll[_sl] == _i).astype(np.uint8)
        _ring = (dilate_(_m, np.ones((9, 9), np.uint8)) > 0) & (_m == 0)
        if sum_(_ring) and float(mean_(_wh[_sl][_ring])) >= 0.3:
            _fix[_sl] |= (dilate_(_m, np.ones((5, 5), np.uint8)) > 0)
    _wh = None
    if _fix.any():
        C_det = C.copy()
        C_det[_fix] = 255
    _white_C = None
    _near_hard = None
    covered_keep = np.zeros((H, W), bool)
    _e_union_d = None
    fit_zone = np.zeros((H, W), bool)  # bubbles whose lettering was fitted and centred by fit_blocks (the later centring pass leaves those alone)
    slid_old = np.zeros((H, W), bool)  # where lettering stood before it was slid / shrunk to fit its bubble (later passes must not paint the English original there again)
    c_cands = _bubble_candidates(C, white_thr)
    _merged_ids = set()
    if _fix.any():  # use the "lettering counted as white" shapes only where they join two or more slivers of one white shape
        _fixed_c = _bubble_candidates(C_det, white_thr)
        _rawlab = np.zeros((H, W), np.int32)
        for _i, _c in enumerate(c_cands):
            _rawlab[_c[0] > 0] = _i + 1
        _ra = np.bincount(_rawlab.ravel(), minlength=len(c_cands) + 1)
        _keep = [True] * len(c_cands)
        _extra = []
        for _f in _fixed_c:
            _bx, _by, _bw, _bh = rect_(_f[0])
            _crop = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
            _ov = np.bincount(_rawlab[_crop][_f[0][_crop] > 0], minlength=len(c_cands) + 1)
            _idx = [i for i in range(len(c_cands)) if _ra[i + 1] >= 200 and _ov[i + 1] >= 0.5 * _ra[i + 1]]
            if len(_idx) == 1:  # one white shape whose outline coloured lettering runs into: take the shape with the lettering counted as white
                _raw_m = c_cands[_idx[0]][0]
                _ex = (_f[0][_crop] > 0) & ~(_raw_m[_crop] > 0)
                _nex = int(sum_(_ex))
                if _nex >= 600 and int(sum_((_ex & _fix[_crop]))) >= 0.6 * _nex and _f[2] <= 1.25 * c_cands[_idx[0]][2]:
                    _idx = _idx + [-1]
            if len(_idx) >= 2:
                _idx = [i for i in _idx if i >= 0]
                _extra.append(_f)
                _merged_ids.add(id(_f[0]))
                for i in _idx:
                    _keep[i] = False
        c_cands = [c_ for c_, k_ in zip(c_cands, _keep) if k_] + _extra
        _fixed_c = _rawlab = _raw_m = _f = None  # (not needed again: gives their memory back)
    _fix = None
    _solid = []
    _boxed = set()
    for _c in c_cands:
        _m = _c[0]
        _a = int(_c[2])
        if 800 <= _a <= 4000:
            _bx, _by, _bw, _bh = rect_(_m)
            if _bw > 90 or _bh > 60:
                _solid.append(_c)
                continue
            _sl = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
            _cnts, _ = cv2.findContours(_m[_sl], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if _cnts:
                _hull = cv2.convexHull(max(_cnts, key=cv2.contourArea))
                _hm = np.zeros((_bh, _bw), np.uint8)
                cv2.fillPoly(_hm, [_hull], 1)
                _ha = int(sum_(_hm))
                if _ha >= 0.7 * _bw * _bh and _a < 0.85 * _ha:
                    _extra = (_hm > 0) & (_m[_sl] == 0)
                    if float(mean_((gc[_sl][_extra] < 150))) >= 0.25:
                        _full = np.zeros_like(_m)
                        _full[_sl] = _hm
                        _c = (_full, _c[1], _ha) + tuple(_c[3:])
                        _boxed.add(id(_full))
        _solid.append(_c)
    _extra = _full = None
    c_cands = _solid
    _solid = None
    _nc = []
    for _c in c_cands:
        try:
            _m = _c[0]; _a = int(_c[2])
            if 600 <= _a <= 12000 and id(_m) not in _boxed:
                _bx, _by, _bw, _bh = rect_(_m)
                _sl = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
                _cn, _ = cv2.findContours(_m[_sl], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if _cn:
                    _hm = np.zeros((_bh, _bw), np.uint8)
                    cv2.fillPoly(_hm, [cv2.convexHull(max(_cn, key=cv2.contourArea))], 1)
                    _ha = int(sum_(_hm))
                    _ex = (_hm > 0) & (_m[_sl] == 0)
                    _ne = int(sum_(_ex))
                    _chx = (max3(C[_sl]).astype(np.int16) - min3(C[_sl]).astype(np.int16))
                    _exin = _ex & (erode_(np.pad(_hm, 4), np.ones((9, 9), np.uint8))[4:-4, 4:-4] > 0)
                    if int(sum_(_exin)) >= 0.65 * _ne and 40 <= _ne <= 0.2 * _ha and _ha <= 1.25 * _a and float(mean_((gc[_sl][_ex] < 150))) >= 0.4 and float(mean_((_chx[_ex] > 40))) < 0.08 and float(mean_((gc[_sl][_ex] >= 244))) < 0.35:
                        _fl = np.zeros_like(_m); _fl[_sl] = _hm
                        _c = (_fl, _c[1], _ha) + tuple(_c[3:])
        except Exception:  # noqa: BLE001
            fault()
            pass
        _nc.append(_c)
    _m = None
    c_cands = _nc
    _nc = None
    try:
        _burst_masks = burst_bubbles(out, C, ge, gc, ink_hard, alpha, st_ink, lab_ink, n_lab, dry=True)
        mark(out, 'burst_bubbles')
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (soft-edged bubbles scan skipped:", exc_, ")")
        _burst_masks = []
    _dents = []
    _nout = []; _leave = []; _nolet = set(); _used_ids = set()  # English letters already placed in a bubble

    def _shp_full(sl_, shp_, H_, W_):
        r_ = np.zeros((H_, W_), np.uint8); r_[sl_] = shp_
        return r_
    _eu_d = _flat = _gsm = c_ink_d = None  # worked out once for the page, when first needed
    c_cands = _Shapes(c_cands, _boxed, _merged_ids)
    _c = _m = _extra = _hm = _fl = _cn = _cnts = _nn = _ll = _ss = _sat = None
    for full, carea, farea in c_cands.each(_boxed, _merged_ids):
        a = _al = inner = _newA = _aw = region = _wide = _tl5 = None  # (the big arrays of the bubble before this one)
        if _burst_masks and any(float(sum_(((full > 0) & _bm))) >= 0.5 * float(sum_((full > 0))) for _bm in _burst_masks):
            continue  # a soft-edged (hatched) oval: handled by its own pass at the end
        try:
            _bx, _by, _bw, _bh = rect_(full)
            if 1500 < farea < 90000 and id(full) not in _boxed and not (_bw >= 380 and 50 <= _bh <= 100):
                _small_sign = _bw <= 260 and _bh <= 160 and farea < 30000
                _sl = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
                _fs = (full[_sl] > 0).astype(np.uint8)
                _cn, _ = cv2.findContours(_fs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                _hl = np.zeros(_fs.shape, np.uint8); cv2.fillPoly(_hl, [cv2.convexHull(max(_cn, key=cv2.contourArea))], 1)
                _ha7 = int(sum_(_hl)); _ad = (_hl > 0) & (_fs == 0)
                if ((_small_sign and _ha7 >= 0.85 * _bw * _bh) or (farea >= 0.8 * _ha7 and farea >= 9000)) and (0.03 if _small_sign else 0.006) * farea < int(sum_(_ad)) <= 0.6 * farea:
                    _c7 = C_in[_sl]; _g7 = cv2.cvtColor(_c7, cv2.COLOR_BGR2GRAY); _ch7 = max3(_c7).astype(np.int16) - min3(_c7)
                    _dk7 = ((_g7 < 130) & (_ch7 < 60)).astype(np.uint8)
                    _n7, _l7, _s7, _ = components_(_dk7, connectivity=8)
                    _gl7 = np.zeros(_fs.shape, bool); _k7 = 0
                    for _i in range(1, _n7):
                        if 12 <= _s7[_i, 4] <= 900 and max(_s7[_i, 2], _s7[_i, 3]) <= 60:
                            _gl7 |= _l7 == _i; _k7 += 1
                    _gl7 = dilate_(_gl7.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    if _k7 >= 4 and float(mean_((_gl7 | (_g7 >= 225))[_ad])) >= (0.85 if _small_sign and _ha7 >= 0.85 * _bw * _bh else 0.88):
                        full = full.copy(); full[_sl] = _hl
                        farea = _ha7; _sign = True
                        if tracing():
                            say("SIGN", "", (_bx, _by, _bw, _bh), _k7)
        except Exception as _e:  # noqa: BLE001
            fault()
            if tracing():
                say("SIGNERR", _e)
        try:
            if 1200 < farea < 60000 and id(full) not in _boxed:
                _bx, _by, _bw, _bh = rect_(full)
                _P = 30
                _sl = (slice(max(0, _by - _P), min(H, _by + _bh + _P)), slice(max(0, _bx - _P), min(W, _bx + _bw + _P)))
                _fs = (full[_sl] > 0).astype(np.uint8)
                _cs7 = C_in[_sl].astype(np.int16); _mx7 = max3(_cs7); _cc = _mx7 - min3(_cs7)
                _satp = (_cc >= 55) & (_mx7 < 252)
                if int(sum_((_satp & (dilate_(_fs, np.ones((9, 9), np.uint8)) > 0)))) >= 60:
                    _wall = (_mx7 < 110) & (_cc < 45)  # the black outline
                    _pas = morph_((~_wall).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                    _np7, _lp7 = labels_(_pas, connectivity=4)
                    _cnt7 = np.bincount(_lp7[_fs > 0], minlength=_np7); _cnt7[0] = 0
                    _shp = (_lp7 == int(_cnt7.argmax())).astype(np.uint8)
                    _cn, _ = cv2.findContours(_shp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    _cq = max(_cn, key=cv2.contourArea)
                    _shp[:] = 0; cv2.drawContours(_shp, [_cq], -1, 1, -1)
                    _ar7 = int(sum_(_shp))
                    _hul = max(1.0, cv2.contourArea(cv2.convexHull(_cq)))
                    _rg7 = (dilate_(_shp, np.ones((9, 9), np.uint8)) > 0) & (_shp == 0)
                    _new7 = (_shp > 0) & (_fs == 0)
                    _edge7 = _shp[0].any() or _shp[-1].any() or _shp[:, 0].any() or _shp[:, -1].any()
                    _wht7 = min3(_cs7) >= 225
                    if tracing():
                        say("DENTTRY", "", (_bx, _by, _bw, _bh), farea, _ar7, _edge7, round(_ar7 / _hul, 2), round(float(mean_((_mx7[_rg7] < 130))), 2), round(float(mean_((_wht7 | (dilate_(_satp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))[_new7])), 2) if _new7.any() else None, round(float(mean_(_wht7[_shp > 0])), 2))
                    if (not _edge7) and 1.04 * farea < _ar7 <= (4.5 if farea < 4000 else 3.0) * farea and _ar7 / _hul >= 0.72 and not (_bw >= 380 and 50 <= _bh <= 100) and float(mean_((_mx7[_rg7] < 130))) >= 0.6 \
                            and float(mean_((_wht7 | (dilate_(((_cc >= 35) & (_mx7 < 252)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))[_new7])) >= 0.8 and float(mean_(_wht7[_shp > 0])) >= 0.5:
                        _e8 = (ink_hard[_sl] & (dilate_(_shp, np.ones((15, 15), np.uint8)) > 0)).astype(np.uint8)
                        _n8, _l8, _s8, _ = components_(_e8, connectivity=8)
                        _nl8 = 0
                        for _j8 in range(1, _n8):
                            _w8, _h8, _a8 = int(_s8[_j8, 2]), int(_s8[_j8, 3]), int(_s8[_j8, 4])
                            if 1200 <= _a8 <= 14000 and _a8 >= 0.15 * _w8 * _h8:  # joined-up heavy lettering is one big piece
                                _c8 = (_l8[_s8[_j8, 1]:_s8[_j8, 1] + _h8, _s8[_j8, 0]:_s8[_j8, 0] + _w8] == _j8).astype(np.uint8)
                                if float(cv2.distanceTransform(np.pad(_c8, 1), cv2.DIST_L2, 3).max()) >= 4.0:
                                    _nl8 += 2
                                    continue
                            if _h8 >= 14 and _w8 >= 6 and 60 <= _a8 <= 6000 and max(_w8, _h8) <= 130 and _a8 >= 0.15 * _w8 * _h8:
                                _c8 = (_l8[_s8[_j8, 1]:_s8[_j8, 1] + _h8, _s8[_j8, 0]:_s8[_j8, 0] + _w8] == _j8).astype(np.uint8)
                                if float(cv2.distanceTransform(np.pad(_c8, 1), cv2.DIST_L2, 3).max()) >= 1.9:
                                    _nl8 += 1
                        _rim8 = (_shp > 0) & ~(erode_(np.pad(_shp, 1), np.ones((7, 7), np.uint8))[1:-1, 1:-1] > 0)
                        if _rim8.any() and float(mean_((dilate_(_satp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[_rim8])) > 0.38:
                            _nl8 = 0  # the colour runs along the edge (a bloodshot eye), it is not lettering in the middle
                        if tracing():
                            say("RIM8", "", (_bx, _by, _bw, _bh), round(float(mean_((dilate_(_satp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[_rim8])), 2), _nl8)
                        if _nl8 < 2:
                            raise ValueError("no lettering on the English side")
                        _dents.append(_shp_full(_sl, _shp, H, W))
                        full = np.zeros_like(full); full[_sl] = _shp
                        farea = _ar7
                        carea = int(sum_(((_shp > 0) & _wht7)))
                        if tracing():
                            say("DENT", "", (_bx, _by, _bw, _bh), _ar7)
        except Exception as _e:  # noqa: BLE001
            fault()
            if tracing():
                say("DENTERR", _e)
        ys, xs = nonzero_(full)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        info = {"bbox": [int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)]}
        hole = 1.0 - carea / farea
        _fb = (slice(int(y0), int(y1) + 1), slice(int(x0), int(x1) + 1))  # this bubble's own rectangle, and one with some room round it
        _fr = (slice(max(0, int(y0) - 14), int(y1) + 15), slice(max(0, int(x0) - 14), int(x1) + 15))
        _fp, _fa7 = full[_fb] > 0, int(sum_(full))
        inner = erode_(full, k) > 0
        if sum_(inner) < 200:
            continue
        _inb = inner[_fb]
        n_ink = int(sum_((ink_hard[_fb] & _inb)))
        e_white = float(mean_((ge[_fb][_inb] >= 190)))
        agree = same_drawing(inner)
        info.update(hole=round(hole, 3), e_ink=n_ink, e_white=round(e_white, 2), agree=round(agree, 2))

        if hole > max_hole:
            skipped.append({**info, "why": "too many non-white pixels (art, not a bubble)"})
            continue
        _inside_en = n_ink >= 200 and sum_((ink_hard[_fb] & _inb & e_union[_fb])) >= 0.8 * n_ink  # English lettered box lies wholly inside this bigger colour box
        if e_white < (0.4 if id(full) in _boxed else 0.55) and not _inside_en:
            skipped.append({**info, "why": "English page has no open bubble here"})
            continue
        if _fa7 > 60000:  # a huge, ragged white region is lettering's white halo spread over artwork (e.g. a menu list over a drawing), not a bubble
            _cs, _ = cv2.findContours(full.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if _cs:
                _cnt = max(_cs, key=cv2.contourArea)
                _sol = float(_fa7) / max(1.0, cv2.contourArea(cv2.convexHull(_cnt)))
                _rg4 = (dilate_(full, np.ones((9, 9), np.uint8)) > 0) & (full == 0)
                _rd4 = float(mean_((gc[_rg4] < 120))) if _rg4.any() else 0.0
                if tracing():
                    say("IRREG", "", info["bbox"], "sol", round(_sol, 2), "rd", round(_rd4, 2), "ew", round(e_white, 2), "ink", n_ink, "hole", round(hole, 3), "area", _fa7)
                if _sol < 0.6 and not (_rd4 >= 0.6 and e_white >= (0.8 if _rd4 < 0.75 or _sol < 0.5 else 0.75) and n_ink >= 200 and hole < 0.03):
                    skipped.append({**info, "why": "large irregular white region (lettering halo on artwork, left for you)"})
                    art_text.append(full)
                    continue
        ring4 = (dilate_(full[_fr], np.ones((9, 9), np.uint8)) > 0) & (full[_fr] == 0)
        ring_dark = float(mean_((gc[_fr][ring4] < 120))) if ring4.any() else 0.0
        info["outline"] = round(ring_dark, 2)
        if ring_dark < 0.35 and hole > 0.3 and _fa7 < 4000 and _fa7 >= 300 and e_white < 0.65 and agree < 0.15:
            skipped.append({**info, "why": "small sign box with handwriting across its border (left for you)"})
            art_text.append(full); continue
        _glow_ok = (id(full) in _merged_ids and hole < 0.1 and 100 <= n_ink < 3500 and e_white >= 0.7 and 600 < _fa7 < 30000 and ring_dark >= 0.12)
        if ring_dark < 0.6 and id(full) in _merged_ids and not _glow_ok:
            skipped.append({**info, "why": "white gap in the artwork with coloured lettering on it (left for you)"})
            art_text.append(full)
            continue
        if ring_dark < 0.10:
            skipped.append({**info, "why": "no dark outline around it (cloud / white artwork)"})
            continue
        if hole >= 0.08:  # Japanese glyphs still inside a small white shape on a dark panel = lettering's halo, not a bubble
            _wide = (dilate_(full, np.ones((31, 31), np.uint8)) > 0) & (dilate_(full, np.ones((13, 13), np.uint8)) == 0)
            if _wide.any() and float(mean_((gc[_wide] < 110))) >= 0.7 and _fa7 < 40000:
                skipped.append({**info, "why": "outlined Japanese lettering on a dark panel (left for you)"})
                art_text.append(full)
                continue
        if not _glow_ok and ring_dark < 0.4 and _fa7 > 8000 and (float(mean_(((gc[_fr][ring4] >= 150) & (gc[_fr][ring4] < 244)))) >= 0.5 or 0 < n_ink < 600):
            skipped.append({**info, "why": "big pale area with only a faint outline (sky / gradient panel, not a bubble; left for you)"})
            art_text.append(full)
            continue
        if _inside_en and e_white < 0.65 and ring_dark < 0.6 and hole > 0.0 and _fa7 < 40000 and id(full) not in _boxed:
            skipped.append({**info, "why": "English side is mostly lettering/art and the patch has only a weak outline (text on artwork, left for you)"})
            art_text.append(full)
            continue
        if e_white < 0.62 and ring_dark < 0.6 and not _inside_en and id(full) not in _boxed:
            skipped.append({**info, "why": "English side is mostly lettering/art and the patch has only a weak outline (text on artwork, left for you)"})
            art_text.append(full)
            continue
        cross = crossing_ratio(full, inner) if n_ink >= 20 else 0.0
        info["cross"] = round(cross, 2)
        if cross >= 0.2 and n_ink < 400 and ring_dark < 0.5 and _fa7 < 6000:
            skipped.append({**info, "why": "small pale patch with a weak outline whose English strokes run on outside it (a bit of sound-effect lettering, left for you)"})
            continue
        _bx, _by, _bw, _bh = rect_(full)
        _rect_ok = bool(ring_dark >= 0.7 and e_white >= 0.85 and hole < 0.01 and cross < 0.5 and 200 <= n_ink <= 4000
                        and _fa7 >= 0.93 * _bw * _bh and 3000 < _fa7 < 60000)  # a plain white caption rectangle with a solid outline: its border is what 'crosses'
        _spike_ok = (cross < 0.35 and ring_dark >= 0.6 and e_white >= 0.8 and hole < 0.03 and agree < 0.1 and 300 <= n_ink <= 4500 and 6000 < _fa7 < 120000)  # a spiky speech shape with a firm outline whose English lettering is a little bigger than the colour shape (staggered letters touch its edge): the fit step shrinks / centres it
        if (cross >= 0.25 or (cross >= 0.15 and ring_dark < 0.5)) and not _rect_ok and not _spike_ok:
            skipped.append({**info, "why": "English strokes continue outside this region (SFX lettering / artwork)"})
            continue
        _oval_ok = (agree < 0.5 and e_white >= 0.9 and hole < 0.03 and 150 <= n_ink <= 1500 and 2000 < _fa7 < 25000 and cross < 0.1)  # a small well-formed white oval whose strokes only brush the face / hair linework
        if agree >= max_iou and not _oval_ok:
            skipped.append({**info, "why": "English ink matches colour linework (artwork)"})
            continue
        _blank_en = False
        if n_ink < 20 and hole > 0.002 and not _blank_en:
            skipped.append({**info, "why": "colour bubble has content but English side is empty"})
            continue

        if n_ink >= 1 and not any(_dd is not None and float(mean_((_dd > 0)[full > 0])) > 0.95 for _dd in _dents):
            try:
                _bx, _by, _bw, _bh = info["bbox"]
                _slq = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
                _idq = np.unique(lab_ink[_slq][inner[_slq] & ink_hard[_slq]]); _idq = _idq[_idq > 0]
                _lq, _dq, _hq, _tq, _sq9 = 0, 0, 0, 0, 0
                _pd9, _pl9 = [], []
                _cq0, _ = cv2.findContours((full[_slq] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                _neat = ring_dark >= 0.4 and int(sum_((full > 0))) < 20000 and float(sum_((full > 0))) >= 0.88 * cv2.contourArea(cv2.convexHull(max(_cq0, key=cv2.contourArea)))
                for _q in _idq[np.argsort(-st_ink[_idq, cv2.CC_STAT_AREA])][:400]:
                    _x9, _y9, _w9, _h9, _a9 = [int(v) for v in st_ink[_q][:5]]
                    if _a9 < 18:
                        break
                    if max(_w9, _h9) > 400 or _a9 > 40000:
                        continue
                    if float(sum_((inner[_y9:_y9 + _h9, _x9:_x9 + _w9] & (lab_ink[_y9:_y9 + _h9, _x9:_x9 + _w9] == _q)))) < 0.5 * _a9:
                        continue  # mostly outside: a neighbour's lettering, a sound effect or linework running through
                    _sq = (slice(max(0, _y9 - 6), _y9 + _h9 + 6), slice(max(0, _x9 - 6), _x9 + _w9 + 6))
                    _cq9 = (lab_ink[_sq] == _q).astype(np.uint8)
                    _d9 = float(cv2.distanceTransform(np.pad(_cq9, 1), cv2.DIST_L2, 3).max())
                    if _d9 >= 5.0 and _a9 >= 900 and _a9 >= 0.12 * _w9 * _h9:
                        _hq += 1  # heavy sound-effect lettering
                        break
                    if _neat and _h9 >= 11 and 5 <= _w9 <= 60 and _h9 <= 60 and 25 <= _a9 and _d9 >= 1.2:
                        _tq += 1  # thin lettering in a small neat bubble
                    if max(_w9, _h9) > 150 or _d9 < 1.7:
                        continue
                    if _w9 >= 10 and 3 <= _h9 <= 10 and _a9 >= 0.6 * _w9 * _h9:
                        _sq9 += 1  # a dash
                        _pd9.append((_x9, _y9, _w9, _h9))
                    _rq9 = (dilate_(_cq9, np.ones((9, 9), np.uint8)) > 0) & (dilate_(_cq9, np.ones((5, 5), np.uint8)) == 0) & (lab_ink[_sq] == 0)
                    if _rq9.any() and float(mean_((ge[_sq][_rq9] >= 190))) < 0.75:
                        continue
                    if _h9 >= 11 and _a9 >= 45 and max(_w9, _h9) <= 7.5 * min(_w9, _h9) and _h9 >= 0.5 * _w9:
                        _lq += 1
                        _pl9.append((_x9, _y9, _w9, _h9))
                    elif max(_w9, _h9) <= 1.7 * min(_w9, _h9) and _d9 >= 2.3:
                        _dq += 1
                    if _lq >= 2:
                        break
                if not _hq and cross >= 0.15 and _lq and not _neat and max([int(st_ink[_q, 4]) for _q in _idq if float(sum_((lab_ink[_slq] == _q)[inner[_slq]])) >= 0.5 * st_ink[_q, 4]] or [0]) < 150:
                    _lq = _dq = _tq = 0  # screentone crumbs inside a big sound effect that runs across
                if not (_hq or _lq >= 2 or (_lq >= 1 and _dq >= 1) or (_lq == 0 and 2 <= _dq <= 6) or _tq >= 2 or any(abs(_d[1] + _d[3] / 2 - _l[1] - _l[3] / 2) <= 0.6 * _l[3] and _d[0] < _l[0] + _l[2] + 1.5 * _l[3] and _l[0] < _d[0] + _d[2] + 1.5 * _l[3] for _d in _pd9 for _l in _pl9)):
                    if tracing():
                        say("NOLETTER", "", info["bbox"], n_ink, _lq, _dq)
                    skipped.append({**info, "why": "no lettering on the English side (artwork)"})
                    art_text.append(full); _leave.append(full); _nolet.add(id(full))
                    continue
            except Exception as _e:  # noqa: BLE001
                fault()
                if tracing():
                    say("NLERR", _e)
        if _white_C is None:
            _white_C = _white(C, white_thr) > 0
        fill = np.median(C[(full > 0) & _white_C], axis=0) if carea else np.array([255, 255, 255])
        _al = alpha
        _slide = None
        _Tm = None
        _trust = None
        _plans = []
        _refit = False
        _noise_mask = None
        try:
            if n_ink >= 20 and hole < 0.1:
                _bx0, _by0, _bw0, _bh0 = info["bbox"]
                _sl0 = (slice(max(0, _by0 - 30), min(H, _by0 + _bh0 + 30)), slice(max(0, _bx0 - 30), min(W, _bx0 + _bw0 + 30)))
                if _e_union_d is None:
                    _e_union_d = dilate_(e_union.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                _lab0 = lab_ink[_sl0]
                _ids0 = np.unique(_lab0[inner[_sl0] & ink_hard[_sl0]]); _ids0 = _ids0[_ids0 > 0]
                if _ids0.size >= 2:
                    _tot0 = st_ink[_ids0, cv2.CC_STAT_AREA].astype(np.float64)
                    _ine0 = np.bincount(_lab0[_e_union_d[_sl0]].ravel(), minlength=n_lab)[_ids0].astype(np.float64)
                    _rat0 = _ine0 / np.maximum(_tot0, 1)
                    _real0 = (_rat0 >= 0.8) & (_tot0 >= 40)
                    _nz0 = (_rat0 < 0.35) & (_tot0 <= 900)
                    if _real0.any() and _nz0.any():
                        _noise_mask = np.zeros((H, W), bool)
                        _noise_mask[_sl0] = dilate_(np.isin(_lab0, _ids0[_nz0]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        except Exception:  # noqa: BLE001
            fault()
            _noise_mask = None
        try:
            _jp_in = 0.1 <= hole < 0.4 and ring_dark >= 0.45 and cross < 0.15 and n_ink >= 100
            if n_ink >= 20 and (hole < 0.1 or _jp_in) and ring_dark >= 0.45:
                _inm = inner & ink_hard
                _ids2 = np.unique(lab_ink[_inm]); _ids2 = _ids2[_ids2 > 0]
                if len(_ids2):
                    _tot2 = st_ink[_ids2, cv2.CC_STAT_AREA].astype(np.float64)
                    _in2 = np.bincount(lab_ink[_inm].ravel(), minlength=n_lab)[_ids2].astype(np.float64)
                    _T = _ids2[(_in2 / np.maximum(_tot2, 1)) >= 0.1]
                    try:  # a letter pushed wholly outside this bubble by the colour page's artwork (the L of a word, say) still belongs to the lettering: it joins the block so the fit pulls it back in
                        _near_in = dilate_(inner.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
                        if _eu_d is None:
                            _eu_d = dilate_(e_union.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                        _ys_n, _xs_n = nonzero_(_near_in)
                        _wn2 = (slice(_ys_n.min(), _ys_n.max() + 1), slice(_xs_n.min(), _xs_n.max() + 1))
                        _lw = lab_ink[_wn2]
                        _all = np.unique(_lw[(_lw > 0) & _near_in[_wn2]])
                        _all = np.setdiff1d(_all, _T)  # (also one that only just pokes into it)
                        if _all.size:
                            _tt = st_ink[_all, cv2.CC_STAT_AREA].astype(np.float64)
                            _hh2 = st_ink[_all, cv2.CC_STAT_HEIGHT]
                            _ine = np.bincount(_lw[_eu_d[_wn2]].ravel(), minlength=n_lab)[_all].astype(np.float64)
                            _ww2 = st_ink[_all, cv2.CC_STAT_WIDTH]
                            _okx = (_tt >= 80) & (_tt <= 2500) & (_hh2 >= 18) & (_hh2 <= 110) & (_ww2 >= 9) & (_ww2 >= 0.35 * _hh2) & (_tt >= 0.25 * _ww2 * _hh2) & (_ine / np.maximum(_tt, 1) >= 0.9)
                            for _q in nonzero_(_okx)[0]:  # a letter has thick strokes; scan crumbs and screentone bits are thin and ragged
                                _qx, _qy, _qw, _qh = (int(st_ink[_all[_q], cv2.CC_STAT_LEFT]), int(st_ink[_all[_q], cv2.CC_STAT_TOP]), int(st_ink[_all[_q], cv2.CC_STAT_WIDTH]), int(st_ink[_all[_q], cv2.CC_STAT_HEIGHT]))
                                _qm = (lab_ink[_qy:_qy + _qh, _qx:_qx + _qw] == _all[_q]).astype(np.uint8)
                                if cv2.distanceTransform(np.pad(_qm, 2), cv2.DIST_L2, 3).max() < 4.0:
                                    _okx[_q] = False
                            _hmed = float(np.median(st_ink[_T, cv2.CC_STAT_HEIGHT])) if len(_T) else 0.0
                            if _hmed > 0:
                                _okx &= (_hh2 >= 0.5 * _hmed) & (_hh2 <= 1.6 * _hmed)
                            _T = np.concatenate([_T, _all[_okx]])
                    except Exception:  # noqa: BLE001
                        fault()
                        pass
                    _Tm = has_ids(lab_ink, st_ink, _T)
                    if _noise_mask is not None:
                        _Tm &= ~_noise_mask
                    if _T.size:  # marks that sit inside the lettering's own box (an apostrophe, a stop, a dot) travel with it
                        _yb, _xb = nonzero_(_Tm)
                        _x0b, _x1b, _y0b, _y1b = _xb.min(), _xb.max(), _yb.min(), _yb.max()
                        _ai = np.arange(1, n_lab)
                        _cxs = st_ink[_ai, cv2.CC_STAT_LEFT] + st_ink[_ai, cv2.CC_STAT_WIDTH] / 2.0
                        _cys = st_ink[_ai, cv2.CC_STAT_TOP] + st_ink[_ai, cv2.CC_STAT_HEIGHT] / 2.0
                        _sel = _ai[(_cxs >= _x0b) & (_cxs <= _x1b) & (_cys >= _y0b) & (_cys <= _y1b) & (st_ink[_ai, cv2.CC_STAT_AREA] >= 3) & (st_ink[_ai, cv2.CC_STAT_AREA] <= 600)]
                        if _sel.size:  # a real mark (apostrophe, stop, dot) is a solid blob; ragged screentone crumbs inside the block's box are not lettering
                            _wsel = st_ink[_sel, cv2.CC_STAT_WIDTH].astype(np.float64); _hsel = st_ink[_sel, cv2.CC_STAT_HEIGHT].astype(np.float64)
                            _sel = _sel[st_ink[_sel, cv2.CC_STAT_AREA] >= 0.55 * _wsel * _hsel]
                        _Tm = _Tm | has_ids(lab_ink, st_ink, _sel)
                        if _noise_mask is not None:
                            _Tm &= ~_noise_mask
                        _ysT, _xsT = nonzero_(_Tm)
                        _pad = 130  # (room for the letters that join the block from outside)
                        _wy = slice(max(0, _ysT.min() - _pad), min(H, _ysT.max() + _pad + 1)); _wx = slice(max(0, _xsT.min() - _pad), min(W, _xsT.max() + _pad + 1))
                        _plans = fit_blocks(_Tm[_wy, _wx], inner[_wy, _wx]) if not _jp_in else []
                        if _ysT.min() > 0.92 * H and np.ptp(_ysT) < 50 and np.ptp(_xsT) < 115 and bool((C_in[_ysT.max():, (_xsT.min() + _xsT.max()) // 2] > 230).all()):
                            _plans = []  # a page number in the bottom margin stays where the English page has it
                        _edge = info["bbox"][0] <= 2 or info["bbox"][1] <= 2 or info["bbox"][0] + info["bbox"][2] >= W - 2 or info["bbox"][1] + info["bbox"][3] >= H - 2
                        if _edge and _plans and os.environ.get("LT_DBG"):
                            print("EDGE", info["bbox"], [(round(_p["sc"], 2), _p["dx"], _p["dy"]) for _p in _plans])
                        if _edge:  # a bubble cut by the page edge keeps the older path (it cleans the Japanese lettering round the outline) unless the text really has to shrink or move a long way
                            _plans = [_p for _p in _plans if _p["sc"] <= 0.94 or max(abs(_p["dx"]), abs(_p["dy"])) >= 30]
                        _refit = False
                        if not os.environ.get("LT_NOREFIT"):
                            if _e_union_d is None:
                                _e_union_d = dilate_(e_union.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                            _trust = np.zeros((_wy.stop - _wy.start, _wx.stop - _wx.start), bool)
                            _lw3 = lab_ink[_wy, _wx]
                            for _q3 in np.unique(_lw3[_Tm[_wy, _wx]]):
                                if _q3 == 0:
                                    continue
                                _qx3, _qy3, _qw3, _qh3, _qa3 = [int(v) for v in st_ink[_q3][:5]]
                                if not (12 <= _qa3 <= 6000) or max(_qw3, _qh3) > 130 or _qa3 < 0.12 * _qw3 * _qh3:
                                    continue
                                _sl3 = (slice(max(0, _qy3 - 7), _qy3 + _qh3 + 7), slice(max(0, _qx3 - 7), _qx3 + _qw3 + 7))
                                _cm3 = (lab_ink[_sl3] == _q3).astype(np.uint8)
                                _dt3 = float(cv2.distanceTransform(np.pad(_cm3, 1), cv2.DIST_L2, 3).max())
                                if _dt3 < (1.7 if _fa7 >= 12000 else 1.2) or (_qa3 < 60 and _fa7 >= 12000 and (max(_qw3, _qh3) > 2.2 * min(_qw3, _qh3) or _dt3 < 2.3)):
                                    continue
                                _rg3 = (dilate_(_cm3, np.ones((11, 11), np.uint8)) > 0) & (dilate_(_cm3, np.ones((5, 5), np.uint8)) == 0) & (lab_ink[_sl3] == 0)
                                if _rg3.any() and float(mean_((ge[_sl3][_rg3] >= 200))) >= 0.9:
                                    _trust |= _lw3 == _q3
                            if _trust.any():  # thin strokes (an I, an apostrophe, a hyphen) standing among those letters belong to them
                                _gt3 = dilate_(_trust.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
                                _nt3, _, _st3, _ = components_(_gt3, connectivity=8)
                                for _q3 in np.unique(_lw3[_Tm[_wy, _wx] & ~_trust]):
                                    if _q3 == 0:
                                        continue
                                    _qx3, _qy3, _qw3, _qh3, _qa3 = [int(v) for v in st_ink[_q3][:5]]
                                    if not (6 <= _qa3 <= 6000) or max(_qw3, _qh3) > 130 or _qa3 < 0.25 * _qw3 * _qh3:
                                        continue
                                    _cx3, _cy3 = _qx3 + _qw3 / 2.0 - _wx.start, _qy3 + _qh3 / 2.0 - _wy.start
                                    if any(_st3[_i3, 0] - 6 <= _cx3 <= _st3[_i3, 0] + _st3[_i3, 2] + 6 and _st3[_i3, 1] + 4 <= _cy3 <= _st3[_i3, 1] + _st3[_i3, 3] - 4 for _i3 in range(1, _nt3)):
                                        _sl3 = (slice(max(0, _qy3 - 6), _qy3 + _qh3 + 6), slice(max(0, _qx3 - 6), _qx3 + _qw3 + 6))
                                        _cm3 = (lab_ink[_sl3] == _q3).astype(np.uint8)
                                        _rg3 = (dilate_(_cm3, np.ones((9, 9), np.uint8)) > 0) & (dilate_(_cm3, np.ones((5, 5), np.uint8)) == 0) & (lab_ink[_sl3] == 0)
                                        if not _rg3.any() or float(mean_((ge[_sl3][_rg3] >= 180))) >= 0.6:
                                            _trust |= _lw3 == _q3
                            _Tm2 = _Tm[_wy, _wx].copy()
                            if _trust.any():
                                _tyy, _txx = nonzero_(_trust & _Tm2)
                                _hs3 = [int(st_ink[_q3, cv2.CC_STAT_HEIGHT]) for _q3 in np.unique(_lw3[_trust]) if _q3 and st_ink[_q3, cv2.CC_STAT_AREA] >= 60]
                                _mh3 = float(np.median(_hs3)) if _hs3 else 0.0
                                if len(_tyy) and _mh3 >= 12:
                                    _col3 = (_tyy.max() - _tyy.min()) > 3.0 * (_txx.max() - _txx.min())  # lettering set in one column, a letter to a line
                                    _kd3 = np.ones((3, int(1.3 * _mh3) | 1), np.uint8) if not _col3 else np.ones((int(1.6 * _mh3) | 1, 5), np.uint8)
                                    _gd3 = dilate_((_trust & _Tm2).astype(np.uint8), _kd3) > 0
                                    for _rnd3 in range(5):
                                        for _q3 in np.setdiff1d(np.unique(_lw3[_gd3]), np.append(np.unique(_lw3[_Tm2]), 0)):
                                            _qx3, _qy3, _qw3, _qh3, _qa3 = [int(v) for v in st_ink[_q3][:5]]
                                            if not (info["bbox"][0] - (_mh3 if _col3 else 2.4 * _mh3) <= _qx3 + _qw3 / 2.0 <= info["bbox"][0] + info["bbox"][2] + (_mh3 if _col3 else 2.4 * _mh3) and info["bbox"][1] - (2.2 * _mh3 if _col3 else 0) <= _qy3 + _qh3 / 2.0 <= info["bbox"][1] + info["bbox"][3] + (3.2 * _mh3 if _col3 else 0)):
                                                continue
                                            _dot3 = (not _col3 and 0.1 * _mh3 <= _qh3 <= 0.4 * _mh3 and 0.6 * _qh3 <= _qw3 <= 1.7 * _qh3 and _qa3 >= max(10, 0.55 * _qw3 * _qh3)
                                                     and any(abs(int(st_ink[_u3, 1] + st_ink[_u3, 3]) - (_qy3 + _qh3)) <= 0.2 * _mh3 and 0 <= _qx3 - int(st_ink[_u3, 0] + st_ink[_u3, 2]) <= 0.5 * _mh3 and st_ink[_u3, 3] >= 0.6 * _mh3 for _u3 in np.unique(_lw3[_trust]) if _u3))  # the full stop after the last letter
                                            if not _dot3 and not (0.25 * _mh3 <= _qh3 <= 1.4 * _mh3) or _qw3 > 1.8 * _mh3 or (not _dot3 and _qa3 < 0.03 * _mh3 * _mh3) or _qa3 < 0.25 * _qw3 * _qh3:
                                                continue
                                            _sl3 = (slice(max(0, _qy3 - 7), _qy3 + _qh3 + 7), slice(max(0, _qx3 - 7), _qx3 + _qw3 + 7))
                                            _cm3 = (lab_ink[_sl3] == _q3).astype(np.uint8)
                                            _rg3 = (dilate_(_cm3, np.ones((9, 9), np.uint8)) > 0) & (dilate_(_cm3, np.ones((5, 5), np.uint8)) == 0) & (lab_ink[_sl3] == 0)
                                            if float(cv2.distanceTransform(np.pad(_cm3, 1), cv2.DIST_L2, 3).max()) < (1.1 if _dot3 else 2.3 if not _col3 else 1.2) or not _rg3.any() or float(mean_((ge[_sl3][_rg3] >= (200 if not _col3 else 170)))) < (0.6 if _dot3 else 0.92 if not _col3 else 0.7):
                                                continue
                                            _Tm2 |= _lw3 == _q3; _trust |= _lw3 == _q3
                                            if tracing():
                                                say("JOIN", "", info["bbox"], (_qx3, _qy3, _qw3, _qh3))
                                        _gd3 = dilate_((_trust & _Tm2).astype(np.uint8), _kd3) > 0
                            _sc7 = chr_in[_wy, _wx] >= 60
                            _nf7 = (dilate_(full[_wy, _wx].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (full[_wy, _wx] == 0)
                            _colj = not any(_dd is not None and float(mean_((_dd > 0)[full > 0])) > 0.95 for _dd in _dents) and int(sum_((_sc7 & (full[_wy, _wx] > 0)))) >= 60 and int(sum_((_sc7 & _nf7))) >= 60 and _fa7 < 40000
                            if tracing():
                                say('PREFIT', "", info['bbox'], 'colj', _colj, 'trust', int(sum_(_trust)), 'edge', _edge)
                            if not _colj:
                                _plans, _refit = refit_lossy(_Tm2, inner[_wy, _wx], _plans, _trust, other=(ink_hard & inner)[_wy, _wx], loss_max=0.01 if not (_Tm2 & ~_Tm[_wy, _wx]).any() else 0.002)
                                if _refit:
                                    _Tm[_wy, _wx] = _Tm2
                                elif _plans and (_Tm2 & ~_Tm[_wy, _wx]).any():  # the block was already made smaller and the joined letter / full stop fits with it: take it along
                                    _add3 = _Tm2 & ~_Tm[_wy, _wx]
                                    _dm3 = [cv2.distanceTransform((~(_p["m"] > 0)).astype(np.uint8), cv2.DIST_L2, 3)[_add3].min() for _p in _plans]
                                    _p3 = _plans[int(np.argmin(_dm3))]
                                    if min(_dm3) <= 30:
                                        _ya3, _xa3 = nonzero_(_add3)
                                        _yb3 = np.rint((_ya3 - _p3["cy"]) * _p3["sc"] + _p3["cy"] + _p3["dy"]).astype(int); _xb3 = np.rint((_xa3 - _p3["cx"]) * _p3["sc"] + _p3["cx"] + _p3["dx"]).astype(int)
                                        _in3 = inner[_wy, _wx]
                                        _ok3 = (_yb3 >= 0) & (_xb3 >= 0) & (_yb3 < _in3.shape[0]) & (_xb3 < _in3.shape[1])
                                        if _ok3.all() and float(mean_(_in3[_yb3, _xb3])) >= 0.98:
                                            _p3["m"] = (_p3["m"] > 0) | _add3
                                            _Tm[_wy, _wx] = _Tm2
                        for _p in list(_plans or []):  # a stretch of the English bubble's own outline taken for a block of lettering
                            _yo, _xo = nonzero_(_p["m"])
                            if not len(_yo):
                                continue
                            _wo, _ho = int(np.ptp(_xo)) + 1, int(np.ptp(_yo)) + 1
                            _oi = np.bincount(lab_ink[_wy, _wx][_p["m"] > 0]); _oi[0] = 0
                            _oj = int(_oi.argmax()) if len(_oi) else 0
                            if tracing() and max(_wo, _ho) >= 3 * min(_wo, _ho):
                                say("THINB", "", info["bbox"], _wo, _ho, len(_yo), st_ink[_oj].tolist())
                            _lone = False
                            if max(_wo, _ho) >= 25 and max(_wo, _ho) >= 5 * min(_wo, _ho) and min(_wo, _ho) <= 7:  # a thin bar standing well away from every letter: a broken-off piece of the outline, not a dash
                                _rest = (_Tm[_wy, _wx] & ~(dilate_((_p["m"] > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)).astype(np.uint8)
                                _rest[max(0, _yo.min() - 45):_yo.max() + 46, max(0, _xo.min() - 45):_xo.max() + 46] *= 2
                                _lone = bool(_rest.any()) and not bool((_rest == 2).any())
                            if _lone or _oj and max(_wo, _ho) >= 3.5 * min(_wo, _ho) and len(_yo) <= 9 * max(_wo, _ho) and max(int(st_ink[_oj, 2]), int(st_ink[_oj, 3])) >= 2.2 * max(_wo, _ho) and int(st_ink[_oj, 4]) >= 2 * _oi[_oj]:
                                _plans = [q for q in _plans if q is not _p]
                                _Tm[_wy, _wx] &= ~(dilate_((_p["m"] > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                                _nout.append((_wy, _wx, _p["m"] > 0))
                        if ((not _edge) and not _jp_in) or _plans:
                            fit_zone |= full > 0
                        if _plans:
                            _y0w, _x0w = _wy.start, _wx.start
                            _dilw = (dilate_(_Tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)[_wy, _wx]
                            _aw = alpha[_wy, _wx].astype(np.float32)
                            if _refit:  # the black round an English sign is not lettering: when the words are placed anew it stays behind
                                _bk5 = [i for i in np.unique(lab_ink[_wy, _wx]) if i > 0 and st_ink[i, 4] >= 20000]
                                if _bk5:
                                    _aw = _aw.copy()
                                    _aw[(dilate_(np.isin(lab_ink[_wy, _wx], _bk5).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~(dilate_(_Tm[_wy, _wx].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)] = 0.0
                            _newA = _aw.copy()
                            _oldm = np.zeros(_aw.shape, np.uint8)
                            _newm = np.zeros(_aw.shape, np.uint8)
                            _oldt = np.zeros(_aw.shape, np.uint8)
                            _bds = []
                            for _p in _plans:
                                _bd = (dilate_(_p["m"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & _dilw
                                _bds.append(_bd)
                                _newA[_bd] = 0.0
                                _oldm |= _bd.astype(np.uint8)
                                _oldt |= (dilate_(_p["m"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).astype(np.uint8)
                            for _p, _bd in zip(_plans, _bds):
                                _yy, _xx = nonzero_(_bd)
                                _ya, _yb2, _xa, _xb2 = _yy.min(), _yy.max() + 1, _xx.min(), _xx.max() + 1
                                _put_patch(_newA, (_aw * _bd)[_ya:_yb2, _xa:_xb2], _ya, _xa, _p["sc"], _p["cx"], _p["cy"], _p["dx"], _p["dy"])
                                _put_patch(_newm, _bd[_ya:_yb2, _xa:_xb2].astype(np.uint8), _ya, _xa, _p["sc"], _p["cx"], _p["cy"], _p["dx"], _p["dy"], nearest=True)
                            _expect = sum(float(sum_(_bd)) * _p["sc"] * _p["sc"] for _p, _bd in zip(_plans, _bds))
                            if _expect > 0 and float(sum_((_newm > 0))) < 0.7 * _expect:
                                raise RuntimeError("fit lost lettering")
                            _al = alpha.copy()
                            _al[_wy, _wx] = _newA
                            _big = any(_p["sc"] != 1.0 or max(abs(_p["dx"]), abs(_p["dy"])) >= 10 for _p in _plans)
                            _slide = (_wy, _wx, _newm > 0, _oldt > 0, _big, _oldm > 0)
        except Exception:  # noqa: BLE001
            fault()
            _al = alpha
        a = np.zeros((H, W), _al.dtype)
        a[_fb] = _al[_fb] * _inb
        if _noise_mask is not None:
            a[_noise_mask] = 0.0
        if _near_hard is None:
            _near_hard = dilate_(ink_hard.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        a[_fb][~_near_hard[_fb]] = 0.0
        a[_fb][foreign_ink(full, inner)[_fb]] = 0.0
        if _slide is not None:
            _sy, _sx, _sm, _so, _big, _zm = _slide
            slid_old[_sy, _sx] |= _so
            if _refit or _big and not (info["bbox"][0] <= 2 or info["bbox"][1] <= 2 or info["bbox"][0] + info["bbox"][2] >= W - 2 or info["bbox"][1] + info["bbox"][3] >= H - 2):
                slid_old |= dilate_(full.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
            a[_sy, _sx] = np.where(_zm, 0.0, a[_sy, _sx])
            a[_sy, _sx] = np.where(_sm, (_al[_sy, _sx] * inner[_sy, _sx]), a[_sy, _sx])
        _keep_art = None
        try:
            _ys_, _xs_ = nonzero_(inner)
            _sl_ = (slice(_ys_.min(), _ys_.max() + 1), slice(_xs_.min(), _xs_.max() + 1))
            _cs_ = C_in[_sl_].astype(np.int16)
            _ch_ = max3(_cs_) - min3(_cs_)
            _bt = (_ch_ >= 25) & (_ch_ <= 90) & (_cs_.mean(axis=2) >= 170) & (_cs_[..., 2] >= _cs_[..., 1]) & (_cs_[..., 1] >= _cs_[..., 0]) & inner[_sl_]
            if sum_(_bt) >= 400:
                _n2, _l2, _s2, _ = components_(_bt.astype(np.uint8), connectivity=8)
                _kp = np.zeros(_bt.shape, np.uint8)
                for _j in range(1, _n2):
                    if 400 <= _s2[_j, cv2.CC_STAT_AREA] <= 6000 and max(_s2[_j, cv2.CC_STAT_WIDTH], _s2[_j, cv2.CC_STAT_HEIGHT]) <= 130:
                        _bx2, _by2, _bw2, _bh2 = _s2[_j, 0], _s2[_j, 1], _s2[_j, 2], _s2[_j, 3]
                        _drk = (_cs_[max(0, _by2 - 10):_by2 + _bh2 + 10, max(0, _bx2 - 6):_bx2 + _bw2 + 6].mean(axis=2) < 110)
                        _cm_ = (_l2[_by2:_by2 + _bh2, _bx2:_bx2 + _bw2] == _j).astype(np.uint8)
                        if cv2.distanceTransform(np.pad(_cm_, 2), cv2.DIST_L2, 3).max() < 7.0:
                            continue
                        if int(sum_(_drk)) < 0.04 * int(_s2[_j, cv2.CC_STAT_AREA]):
                            continue
                        _kp[max(0, _by2 - 37):_by2 + _bh2 + 14, max(0, _bx2 - 6):_bx2 + _bw2 + 14] = 1
                if _kp.any() and float(mean_((_ch_[_kp > 0] >= 130))) >= 0.12:
                    _kp[:] = 0
                if _kp.any():
                    _kp = _kp > 0
                    _keep_art = np.zeros((H, W), bool)
                    _keep_art[_sl_] = _kp
                    _keep_art &= inner
        except Exception:  # noqa: BLE001
            fault()
            _keep_art = None
        if _keep_art is not None:
            a[_keep_art] = 0.0
        if n_ink and sum_((ink_hard[_fb] & _inb & e_union[_fb])) >= 0.6 * n_ink:
            a[_fb][~e_union[_fb]] = 0.0
            if _slide is not None:
                _sy, _sx, _sm = _slide[0], _slide[1], _slide[2]
                _keepm = _sm if _keep_art is None else (_sm & ~_keep_art[_sy, _sx])
                a[_sy, _sx] = np.where(_keepm, (_al[_sy, _sx] * inner[_sy, _sx]), a[_sy, _sx])
        region = inner if _keep_art is None else (inner & ~_keep_art)
        if ring_dark < 0.74 and n_ink >= 60 and not any(_dd is not None and float(mean_((_dd > 0)[full > 0])) > 0.95 for _dd in _dents) and not (info["bbox"][2] >= 380 and 50 <= info["bbox"][3] <= 100):
            try:
                _bx, _by, _bw, _bh = info["bbox"]
                _slj = (slice(max(0, _by - 14), min(H, _by + _bh + 14)), slice(max(0, _bx - 14), min(W, _bx + _bw + 14)))
                _cg = cv2.cvtColor(C_in[_slj], cv2.COLOR_BGR2GRAY)
                _nj, _lj, _sj, _ = components_((_cg < 120).astype(np.uint8), connectivity=8)
                _fz = full[_slj] > 0
                _fzd = dilate_(_fz.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
                _eid = dilate_(ink_hard[_slj].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                _cj, _aj = 0, 0
                for _q in range(1, _nj):
                    _jx, _jy, _jw, _jh, _ja = [int(v) for v in _sj[_q]]
                    if not (9 <= _jh <= 75 and 5 <= _jw <= 75 and 35 <= _ja <= 1800):
                        continue
                    _jm = _lj[_jy:_jy + _jh, _jx:_jx + _jw] == _q
                    if not _fzd[_jy:_jy + _jh, _jx:_jx + _jw][_jm].any() or float(mean_(_fz[_jy:_jy + _jh, _jx:_jx + _jw][_jm])) > (0.6 if ring_dark >= 0.62 else 0.9) or float(mean_(_eid[_jy:_jy + _jh, _jx:_jx + _jw][_jm])) > 0.5:
                        continue
                    _jy0, _jy1, _jx0, _jx1 = max(0, _jy - 5), _jy + _jh + 5, max(0, _jx - 5), _jx + _jw + 5
                    _jc = (_lj[_jy0:_jy1, _jx0:_jx1] == _q).astype(np.uint8)
                    _jr = (dilate_(_jc, np.ones((9, 9), np.uint8)) > 0) & (dilate_(_jc, np.ones((5, 5), np.uint8)) == 0)
                    _wj = float(mean_((_cg[_jy0:_jy1, _jx0:_jx1][_jr] >= 200))) if _jr.any() else 0.0
                    _dj = float(cv2.distanceTransform(np.pad(_jc, 1), cv2.DIST_L2, 3).max())
                    if _wj >= 0.6 and _dj >= 1.3:
                        _cj += 1; _aj += _ja
                if (_cj >= 2 and _aj >= 250) or (ring_dark < 0.62 and _cj >= 1 and _aj >= 250 and _by + _bh > 0 and int(sum_((full > 0))) > 20000):
                    if tracing():
                        say("JPREST", "", info["bbox"], _cj, _aj, info["outline"])
                    skipped.append({**info, "why": "Japanese lettering runs past this patch (sign / lettering on artwork, left for you)"})
                    art_text.append(full); _leave.append(full)
                    continue
            except Exception as _e:  # noqa: BLE001
                fault()
                if tracing():
                    say("JPERR", _e)
        try:
            _bx, _by, _bw, _bh = info["bbox"]
            _slc = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
            _nc9, _lc9, _sc9, _ = components_((a[_slc] > 0.25).astype(np.uint8), connectivity=8)
            for i in range(1, min(_nc9, 3000)):
                _w9o, _h9o, _a9o = int(_sc9[i, 2]), int(_sc9[i, 3]), int(_sc9[i, 4])
                if max(_w9o, _h9o) < 90 or _a9o > 9 * (_w9o + _h9o):
                    continue
                _po = _lc9 == i
                if float(cv2.distanceTransform(np.pad(_po[_sc9[i, 1]:_sc9[i, 1] + _h9o, _sc9[i, 0]:_sc9[i, 0] + _w9o].astype(np.uint8), 1), cv2.DIST_L2, 3).max()) > 5.5:
                    continue
                _rim = (full[_slc] > 0) & ~(erode_(np.pad((full[_slc] > 0).astype(np.uint8), 1), np.ones((91, 91), np.uint8))[1:-1, 1:-1] > 0)
                if float(mean_(_rim[_po])) >= 0.85:
                    a[_slc][dilate_(_po.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0.0
                    if tracing():
                        say("OUTL", "", info["bbox"], _w9o, _h9o, _a9o)
            for i in range(1, min(_nc9, 3000)):
                _w9o, _h9o, _a9o = int(_sc9[i, 2]), int(_sc9[i, 3]), int(_sc9[i, 4])
                if not (28 <= max(_w9o, _h9o) < 90) or _a9o > 7 * max(_w9o, _h9o) or max(_w9o, _h9o) < 3.5 * min(_w9o, _h9o):
                    continue
                _po = _lc9 == i
                _oi = np.bincount(lab_ink[_slc][_po]); _oi[0] = 0
                _oj = int(_oi.argmax()) if len(_oi) else 0
                if _oj and _oi[_oj] >= 0.5 * sum_(_po) and max(int(st_ink[_oj, 2]), int(st_ink[_oj, 3])) >= 3 * max(_w9o, _h9o) and st_ink[_oj, 4] < 0.25 * st_ink[_oj, 2] * st_ink[_oj, 3]:
                    a[_slc][dilate_(_po.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0.0
                    if tracing():
                        say("OUTL2", "", _bx + int(_sc9[i, 0]), _by + int(_sc9[i, 1]), _w9o, _h9o, _a9o)
            if 1 < _nc9 < 3000:
                _small = [i for i in range(1, _nc9) if _sc9[i, 4] < 90 and max(_sc9[i, 2], _sc9[i, 3]) <= 22]

                _hb9 = [int(_sc9[i, 3]) for i in range(1, _nc9) if _sc9[i, 4] >= 110 and _sc9[i, 3] >= 14]
                _hb9 = float(np.median(_hb9)) if len(_hb9) >= 3 else 0.0

                def _letterish(i):
                    if _sc9[i, 3] < 0.6 * _hb9:
                        return False
                    _p9 = (_lc9[_sc9[i, 1]:_sc9[i, 1] + _sc9[i, 3], _sc9[i, 0]:_sc9[i, 0] + _sc9[i, 2]] == i).astype(np.uint8)
                    return _sc9[i, 3] >= 9 and _sc9[i, 2] >= 5 and _sc9[i, 4] >= 28 and float(cv2.distanceTransform(np.pad(_p9, 1), cv2.DIST_L2, 3).max()) >= 1.4
                _small = [i for i in _small if not _letterish(i)]
                _bigl = np.isin(_lc9, [i for i in range(1, _nc9) if _sc9[i, 4] >= 90 and _sc9[i, 3] >= 11])
                _dtl = {}
                for i in range(1, _nc9):
                    if 90 <= _sc9[i, 4] <= 4000 and _sc9[i, 3] >= 9:
                        _pq = (_lc9[_sc9[i, 1]:_sc9[i, 1] + _sc9[i, 3], _sc9[i, 0]:_sc9[i, 0] + _sc9[i, 2]] == i).astype(np.uint8)
                        _dtl[i] = float(cv2.distanceTransform(np.pad(_pq, 1), cv2.DIST_L2, 3).max())
                if len(_dtl) >= 3 and _hb9:
                    _md9 = float(np.percentile(list(_dtl.values()), 60))
                    _fat = np.isin(_lc9, [i for i, d_ in _dtl.items() if d_ >= 0.65 * _md9])
                    _nfat = dilate_(_fat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0
                    _cdk = dilate_((cv2.cvtColor(C_in[_slc], cv2.COLOR_BGR2GRAY) < 150).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
                    _cdk2 = dilate_(_cdk.astype(np.uint8), np.ones((45, 45), np.uint8)) > 0
                    def _tex9(i):
                        _pq = np.pad((_lc9[_sc9[i, 1]:_sc9[i, 1] + _sc9[i, 3], _sc9[i, 0]:_sc9[i, 0] + _sc9[i, 2]] == i).astype(np.uint8), 6)
                        return float(sum_(_pq)) / max(1.0, float(sum_(morph_(_pq, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))))) < 0.78
                    _ton = [i for i, d_ in _dtl.items() if d_ < 0.5 * _md9 and d_ < 3.2 and not _nfat[_lc9 == i].any()
                            and (_tex9(i) or (float(mean_(_cdk[_lc9 == i])) < 0.35 and not (max(_sc9[i, 2], _sc9[i, 3]) >= 25 and _sc9[i, 4] <= 7 * max(_sc9[i, 2], _sc9[i, 3]) and _cdk2[_lc9 == i].any())))]
                    if _ton:
                        _tz9 = dilate_(np.isin(_lc9, _ton).astype(np.uint8), np.ones((71, 71), np.uint8)) > 0
                        _nf2 = dilate_(_fat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
                        _ton += [i for i in range(1, _nc9) if i not in _ton and _sc9[i, 4] < 400 and max(_sc9[i, 2], _sc9[i, 3]) < 40 and _tz9[_lc9 == i].any() and not _nf2[_lc9 == i].any()
                                 and float(cv2.distanceTransform(np.pad((_lc9[_sc9[i, 1]:_sc9[i, 1] + _sc9[i, 3], _sc9[i, 0]:_sc9[i, 0] + _sc9[i, 2]] == i).astype(np.uint8), 1), cv2.DIST_L2, 3).max()) < 0.5 * _md9]
                        a[_slc][dilate_(np.isin(_lc9, _ton).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 0.0
                        if tracing():
                            say("TONE", "", [(_bx + int(_sc9[i, 0]), _by + int(_sc9[i, 1]), int(_sc9[i, 4])) for i in _ton], round(_md9, 1))
                if _small and _bigl.any():
                    _nearl = dilate_(_bigl.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0
                    _cdark = dilate_((cv2.cvtColor(C_in[_slc], cv2.COLOR_BGR2GRAY) < 170).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
                    _dots = [i for i in range(1, _nc9) if 18 <= _sc9[i, 4] <= 400 and max(_sc9[i, 2], _sc9[i, 3]) <= 1.6 * min(_sc9[i, 2], _sc9[i, 3]) and _sc9[i, 4] >= 0.6 * _sc9[i, 2] * _sc9[i, 3]]
                    for i in _small:
                        _px, _py = _sc9[i, 0] + _sc9[i, 2] // 2, _sc9[i, 1] + _sc9[i, 3] // 2
                        if _nearl[_py, _px] or _cdark[_py, _px]:
                            continue
                        if i in _dots and sum(1 for j in _dots if j != i and abs(_sc9[j, 0] - _sc9[i, 0]) <= 45 and abs(_sc9[j, 1] - _sc9[i, 1]) <= 45 and 0.5 <= _sc9[j, 4] / _sc9[i, 4] <= 2.0) >= 1:
                            continue
                        _cmx = dilate_((_lc9 == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        a[_slc][_cmx & ~_bigl] = 0.0
                        if tracing():
                            say("CRUMB", "", _bx + int(_px), _by + int(_py), int(_sc9[i, 4]))
        except Exception as _e:  # noqa: BLE001
            fault()
            if tracing():
                say("CRUMBERR", _e)
        if _Tm is not None and _trust is not None:
            _tl5 = np.zeros((H, W), np.uint8); _tl5[_wy, _wx] = (_Tm[_wy, _wx] & _trust)
            _tl5 = dilate_(_tl5, np.ones((3, 3), np.uint8)) > 0
            _tb5 = _box_of(_tl5.view(np.uint8)) or (0, 0, 1, 1)
            _tb5 = (slice(_tb5[1], _tb5[3]), slice(_tb5[0], _tb5[2]))
            _exp5 = float(sum_((alpha[_tb5] * _tl5[_tb5])))
            for _p in _plans:
                _exp5 -= float(sum_((alpha[_wy, _wx] * ((dilate_(_p["m"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & _tl5[_wy, _wx])))) * (1 - _p["sc"] ** 2)
            _got5 = float(sum_(a[_fb][region[_fb]]))
            _own5 = int(sum_(_fp))
            _dirty5 = int(sum_((_fp & ((gray_in[_fb] < 150) | (chr_in[_fb] >= 80)))))
            _used_ids.update(int(v) for v in np.unique(lab_ink[_wy, _wx][_Tm[_wy, _wx] & _trust]))
            if _exp5 > 1500 and _got5 < 0.15 * _exp5 and _own5 >= 12000:
                if tracing():
                    say("NOTMINE", "", info["bbox"], round(_got5 / _exp5, 2), int(_exp5), _own5, _dirty5)
                skipped.append({**info, "why": "white area of the drawing, the lettering beside it is not in it"})
                art_text.append(full)
                continue
            _jnk5 = float(sum_((a[_fb] * ((dilate_(_Tm.astype(np.uint8), np.ones((3, 3), np.uint8))[_fb] > 0) & ~_tl5[_fb] & _fp)))) if not _plans else float(max(0.0, sum_((_al[_fb] * _inb)) - _exp5))
            if 100 < _exp5 < 2500 and _jnk5 > 0.4 * _exp5 and _own5 < 60000:
                if tracing():
                    pass; say("JUNK", "", info["bbox"], round(_jnk5 / _exp5, 2), int(_exp5), _own5, _dirty5, info.get("outline"))
                _ti5 = np.unique(lab_ink[_wy, _wx][_Tm[_wy, _wx] & _trust]); _ti5 = _ti5[_ti5 > 0]
                _alld = False
                if len(_ti5) >= 5 and _exp5 < 500:
                    _ct5 = np.stack([st_ink[_ti5, 0] + st_ink[_ti5, 2] / 2.0, st_ink[_ti5, 1] + st_ink[_ti5, 3] / 2.0], axis=1)
                    _alld = float(mean_((st_ink[_ti5, cv2.CC_STAT_AREA] < 110))) >= 0.7 and int(st_ink[_ti5, cv2.CC_STAT_AREA].max()) < 400 and float(np.sqrt(max(0.0, np.linalg.eigvalsh(np.cov((_ct5 - _ct5.mean(axis=0)).T))[0]))) > 4.0
                if tracing():
                    say("  specks", [int(st_ink[i, 4]) for i in _ti5][:20], _alld)
                _shr = bool(_plans) and min(_p["sc"] for _p in _plans) < 0.9 and _jnk5 > 0.5 * _exp5 and _own5 < 15000 and _dirty5 >= 0.1 * _own5
                if _alld or _shr:
                    skipped.append({**info, "why": "the English words are not wholly on this white patch (left for you rather than half-done)"})
                    art_text.append(full); _leave.append(full)
                    continue
            if 150 < _exp5 < 700 and _got5 < 0.3 * _exp5 and _own5 < 60000:
                skipped.append({**info, "why": "only a few specks of the English page would land here"})
                art_text.append(full); _leave.append(full)
                continue
            if _exp5 > 150 and _got5 < 0.7 * _exp5 and _own5 < 60000 and _dirty5 >= max(40, 0.01 * _own5) and not (info["bbox"][2] >= 380 and 50 <= info["bbox"][3] <= 100):
                if tracing():
                    say("INCOMPLETE", "", info["bbox"], round(_got5 / _exp5, 2), int(_exp5))
                if not os.environ.get("LT_KEEPINC"):
                    skipped.append({**info, "why": "only part of the English lettering would fit here (left for you rather than half-done)"})
                    art_text.append(full); _leave.append(full)
                    continue
        if _keep_art is not None:
            covered_keep |= _keep_art
            out[_keep_art] = C_in[_keep_art]
            if base_out is not None:
                base_out[_keep_art] = C_in[_keep_art]
        try:
            _ry2, _rx2 = nonzero_(region)
            if len(_ry2) and int(sum_(region)) >= 0.9 * (int(_ry2.max()) - int(_ry2.min()) + 1) * (int(_rx2.max()) - int(_rx2.min()) + 1):
                _s2 = (slice(int(_ry2.min()), int(_ry2.max()) + 1), slice(int(_rx2.min()), int(_rx2.max()) + 1))
                _am = ((a[_s2] > 0.02) & region[_s2]).astype(np.uint8)
                _rh, _rw = _am.shape
                _n2, _l2, _st2, _ = components_(_am, connectivity=8)
                for _q2 in range(1, _n2):
                    _bw2, _bh2, _ar2 = _st2[_q2, cv2.CC_STAT_WIDTH], _st2[_q2, cv2.CC_STAT_HEIGHT], _st2[_q2, cv2.CC_STAT_AREA]
                    _x2, _y2 = _st2[_q2, cv2.CC_STAT_LEFT], _st2[_q2, cv2.CC_STAT_TOP]
                    _edge2 = _x2 <= 3 or _y2 <= 3 or _x2 + _bw2 >= _rw - 3 or _y2 + _bh2 >= _rh - 3
                    if ((_bw2 >= 0.8 * _rw or _bh2 >= 0.8 * _rh) and _ar2 < 0.12 * _bw2 * _bh2 and max(_bw2, _bh2) >= 60) or \
                       (_edge2 and (_bw2 >= 0.4 * _rw or _bh2 >= 0.4 * _rh) and _ar2 < 0.2 * _bw2 * _bh2 and max(_bw2, _bh2) >= 60):
                        _kill = _l2 == _q2
                        a[_s2][_kill] = 0.0
        except Exception:  # noqa: BLE001
            fault()
            pass
        if info["bbox"][2] * info["bbox"][3] > 0.05 * H * W and _fa7 < 0.3 * info["bbox"][2] * info["bbox"][3]:
            region = region & (dilate_((a > 0.02).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0)
        out[region] = (fill[None, :] * (1.0 - a[region][:, None])).astype(np.uint8)
        if _slide is not None or fit_zone[full > 0].any():
            try:
                _ry, _rx = nonzero_(full)
                _rs = (slice(max(0, _ry.min() - 2), _ry.max() + 3), slice(max(0, _rx.min() - 2), _rx.max() + 3))
                _ik = ((gc[_rs] < 175) & ~inner[_rs]).astype(np.uint8)
                _nr, _lr, _sr, _ = components_(_ik, connectivity=8)
                _fm = full[_rs] > 0
                _core = erode_(full[_rs], np.ones((5, 5), np.uint8)) > 0
                for _q in range(1, _nr):
                    _qa = _sr[_q, cv2.CC_STAT_AREA]
                    if _qa < 6 or _qa > 500:
                        continue
                    _qm = _lr == _q
                    if float(mean_(_core[_qm])) >= 0.98 and float(sum_((dilate_(_qm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)[~_fm])) == 0:
                        _qd = dilate_(_qm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        _tgt = np.zeros((H, W), bool); _tgt[_rs] = _qd & _fm
                        _tgt &= ~(a > 0.02)
                        out[_tgt] = fill.astype(np.uint8)
            except Exception:  # noqa: BLE001
                fault()
                pass
        _rb7 = region[_fb]
        text_layer[_fb][_rb7] = np.maximum(text_layer[_fb][_rb7], a[_fb][_rb7].astype(np.float32))
        if base_out is not None:
            base_out[region] = fill.astype(np.uint8)
        _loose = ring_dark < 0.45; _capd = False
        if n_ink >= 200 and hole < 0.1 and _slide is None or (n_ink >= 200 and _slide is not None and not _refit and hole < 0.1):
            try:
                if _flat is None:
                    _gsm = np.abs(cv2.Laplacian(cv2.GaussianBlur(gc, (0, 0), 1.5).astype(np.float32), cv2.CV_32F))
                    _flat = ((gc >= 185) & (dilate_(_gsm, np.ones((5, 5), np.uint8)) < 2.5)) | ((gc >= 222) & (_gsm < 12))
                _seen = _al if _slide is not None else alpha
                _idsg = np.unique(lab_ink[_fb][_inb & ink_hard[_fb]]); _idsg = _idsg[_idsg > 0]
                _idsg = _idsg[(st_ink[_idsg, cv2.CC_STAT_AREA] <= 6000) & (np.maximum(st_ink[_idsg, cv2.CC_STAT_HEIGHT], st_ink[_idsg, cv2.CC_STAT_WIDTH]) <= 130)] if len(_idsg) else _idsg
                if len(_idsg) and _slide is None:
                    _hh = float(np.median(st_ink[_idsg, cv2.CC_STAT_HEIGHT]))
                    for _it in range(14):
                        _nbg = dilate_(has_ids(lab_ink, st_ink, _idsg).astype(np.uint8), np.ones((9, 25), np.uint8)) > 0
                        _mo = np.setdiff1d(np.unique(lab_ink[_nbg & ink_hard]), np.append(_idsg, 0))
                        _mo = _mo[(st_ink[_mo, cv2.CC_STAT_HEIGHT] <= 1.8 * _hh) & (st_ink[_mo, cv2.CC_STAT_AREA] >= 12) & (st_ink[_mo, cv2.CC_STAT_AREA] <= 6000) & (st_ink[_mo, cv2.CC_STAT_WIDTH] <= 130)] if len(_mo) else _mo
                        if not len(_mo):
                            break
                        _idsg = np.union1d(_idsg, _mo)
                    _wx9, _hx9 = st_ink[_idsg, cv2.CC_STAT_WIDTH].astype(np.float64), st_ink[_idsg, cv2.CC_STAT_HEIGHT].astype(np.float64)
                    _idsg = _idsg[~((np.maximum(_wx9, _hx9) > 50) & (st_ink[_idsg, cv2.CC_STAT_AREA] < 4 * (_wx9 + _hx9)))]
                    _cmg = dilate_(has_ids(lab_ink, st_ink, _idsg).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    _exg = _cmg & ~inner
                    _nx = int(sum_(_exg))
                    _okg = False
                    if _nx >= 40 and not covered[_exg].any() and len(_idsg) >= 6 and int(sum_((_cmg & inner))) >= 0.35 * int(sum_(_cmg)):
                        _lit = (gc[_exg] >= 135) & (_gsm[_exg] < 40)
                        if tracing():
                            say("SKIN", "", info["bbox"], _nx, round(float(mean_((gc[_exg] >= 135))), 3), round(float(mean_(_lit)), 3), "dark", round(float(mean_((gc[_exg] < 90))), 3), "ring", round(ring_dark, 2), "ids", len(_idsg), "in", round(float(sum_((_cmg & inner)) / max(1, sum_(_cmg))), 2))
                        _okg = ring_dark < 0.45 and float(mean_((gc[_exg] >= 135))) >= 0.93 and float(mean_((gc[_exg] < 90))) <= 0.05
                    if _okg and _slide is None:
                        _cy9, _cx9 = nonzero_(_cmg)
                        _by9 = (slice(max(0, _cy9.min() - 60), min(H, _cy9.max() + 61)), slice(max(0, _cx9.min() - 60), min(W, _cx9.max() + 61)))
                        _cost = 255.0 - gc[_by9].astype(np.float32) + 160.0 * (gc[_by9] < 110) + 160.0 * covered[_by9]
                        _ms9 = _cmg[_by9].astype(np.float32); _cst = None
                        for _dy9 in range(-30, 31, 3):
                            for _dx9 in range(-48, 49, 3):
                                _mv9 = cv2.warpAffine(_ms9, np.float32([[1, 0, _dx9], [0, 1, _dy9]]), (_ms9.shape[1], _ms9.shape[0]), flags=cv2.INTER_NEAREST)
                                _v9 = float(sum_((_mv9 * _cost))) / max(1.0, float(sum_(_ms9))) + 0.12 * (abs(_dx9) + abs(_dy9)) + (1e6 if sum_(_mv9) < 0.999 * sum_(_ms9) else 0)
                                if _cst is None or _v9 < _cst[0]:
                                    _cst = (_v9, _dx9, _dy9)
                        _, _dx9, _dy9 = _cst
                        _lay9 = np.zeros((H, W), np.float32)
                        _lay9[_by9] = cv2.warpAffine((alpha[_by9] * _cmg[_by9]).astype(np.float32), np.float32([[1, 0, _dx9], [0, 1, _dy9]]), (_ms9.shape[1], _ms9.shape[0]))
                        a[_cmg] = 0.0; out[_cmg & inner] = fill.astype(np.uint8); text_layer[_cmg] = 0.0
                        _tg9 = _lay9 > 0.004
                        out[_tg9] = (out[_tg9].astype(np.float32) * (1.0 - _lay9[_tg9][:, None])).astype(np.uint8)
                        text_layer[_tg9] = np.maximum(text_layer[_tg9], _lay9[_tg9])
                        slid_old |= _cmg; _capd = True
                        covered |= dilate_(_tg9.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        if tracing():
                            say("CAPTION", "", info["bbox"], _dx9, _dy9)
                    elif _okg or _nx >= 40 and float(mean_((_flat[_exg] | covered[_exg] | (C[_exg].min(axis=1) >= 244)))) >= 0.99 and not covered[_exg].any():
                        _al2 = alpha * _cmg
                        out[_exg] = (C[_exg].astype(np.float32) * (1.0 - _al2[_exg][:, None])).astype(np.uint8)
                        _ing = _cmg & inner
                        a[_ing] = np.maximum(a[_ing], _al2[_ing])
                        out[_ing] = (np.minimum(out[_ing].astype(np.float32), C[_ing].astype(np.float32) * (1.0 - _al2[_ing][:, None]))).astype(np.uint8)
                        text_layer[_cmg] = np.maximum(text_layer[_cmg], _al2[_cmg].astype(np.float32))
                        if tracing():
                            say("GRAD", "", info["bbox"], _nx)
            except Exception as _e:  # noqa: BLE001
                fault()
                if tracing():
                    say("GRADERR", _e)
        _pt, _pf = (165, 0.6) if _loose else (240, 0.97)
        if n_ink >= 20 and hole < 0.1 and _slide is None and not _capd:
            _ids = np.unique(lab_ink[_fb][_inb & ink_hard[_fb]])
            _ids = _ids[_ids > 0]
            if len(_ids):
                _tot = st_ink[_ids, cv2.CC_STAT_AREA].astype(np.float64)
                _ins = np.bincount(lab_ink[_fb][_inb & ink_hard[_fb]].ravel(), minlength=n_lab)[_ids].astype(np.float64)
                _ids = _ids[((_ins / np.maximum(_tot, 1)) >= 0.25) & ((_tot > 5000) | (np.maximum(st_ink[_ids, cv2.CC_STAT_WIDTH], st_ink[_ids, cv2.CC_STAT_HEIGHT]) <= 150))]
                if len(_ids):
                    _nb = dilate_(has_ids(lab_ink, st_ink, _ids).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
                    _more = np.unique(lab_ink[_nb & ink_hard])
                    _more = _more[_more > 0]
                    _hh = st_ink[_ids, cv2.CC_STAT_HEIGHT].astype(np.float64)
                    _mh = st_ink[_more, cv2.CC_STAT_HEIGHT].astype(np.float64)
                    _okm = (_mh <= 1.8 * _hh.max()) & (_mh >= 0.4 * _hh.min()) & (st_ink[_more, cv2.CC_STAT_AREA] <= 4 * st_ink[_ids, cv2.CC_STAT_AREA].max())
                    _ids = np.union1d(_ids, _more[_okm])
                    _wx9, _hx9 = st_ink[_ids, cv2.CC_STAT_WIDTH].astype(np.float64), st_ink[_ids, cv2.CC_STAT_HEIGHT].astype(np.float64)
                    _ids = _ids[~(((np.maximum(_wx9, _hx9) > 90) & (st_ink[_ids, cv2.CC_STAT_AREA] < 9 * (_wx9 + _hx9))) | ((np.maximum(_wx9, _hx9) > 50) & (st_ink[_ids, cv2.CC_STAT_AREA] < 4 * (_wx9 + _hx9))))]
                if len(_ids):
                    _cm = dilate_(has_ids(lab_ink, st_ink, _ids).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    _ex = _cm & ~inner & ~covered & (gc >= _pt)
                    _ysx, _xsx = nonzero_(_cm)
                    _wn = (slice(max(0, _ysx.min() - 20), _ysx.max() + 21), slice(max(0, _xsx.min() - 20), _xsx.max() + 21))
                    _rg = (_cm[_wn] > 0) & ~(inner[_wn])
                    if _ex.any() and _rg.any() and float(mean_((gc[_wn][_rg] >= _pt))) >= _pf:
                        out[_ex] = (out[_ex].astype(np.float32) * (1.0 - alpha[_ex][:, None])).astype(np.uint8)
                        text_layer[_ex] = np.maximum(text_layer[_ex], alpha[_ex].astype(np.float32))
        covered |= inner
        if tracing() and n_ink >= 20 and _Tm is not None:
            try:
                _exp = float(sum_((alpha * (dilate_(_Tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))))
                _s0 = 1.0
                if _slide is not None:
                    _exp0 = _exp
                    for _p in _plans:
                        _exp -= float(sum_(_p["m"])) * (1 - _p["sc"] ** 2)
                _drw = float(sum_(a[region]))
                _pre = float(sum_((_al * inner)))
                say("CLIP", "", info["bbox"], "loss", round(1 - _drw / max(1, _exp), 3), "innerloss", round(1 - _pre / max(1, _exp), 3), "ink", int(_exp), "REFIT" if _refit else "", "slide", [(round(_p["sc"], 2), _p["dx"], _p["dy"]) for _p in _plans] if _slide is not None else None, "agree", info["agree"], "outl", info.get("outline"))
            except Exception as _e:
                fault()
                say("CLIPERR", _e)
        if n_ink >= 20:
            accepted_text_masks.append(full)
        near = (dilate_(full[_fr], np.ones((25, 25), np.uint8)) > 0) & (full[_fr] == 0)
        if c_ink_d is None:
            c_ink_d = dilate_(c_ink.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        spill = int(sum_((ink_hard[_fr] & near & ~c_ink_d[_fr])))
        if spill >= 150:
            clipped.append({"bbox": info["bbox"], "spill_px": spill})
        accepted.append(info)
        accepted_fills.append((full, fill))
    mark(out, 'main pass over the bubbles')
    _Tm = _al = _cmg = _e_union_d = _eu_d = _ex = _exg = _flat = _gsm = _inm = _nb = _nbg = _near_hard = _near_in = _rg4 = _seen = _tgt = _tl5 = _white_C = _wide = a = c_ink_d = e_union = gray_in = None

    if _leave:
        def _left9(em_):
            em_ = em_ > 0; _ea9 = float(sum_(em_))
            for _v in _leave:
                if float(sum_((em_ & (_v > 0)))) < 0.35 * min(_ea9, float(sum_((_v > 0)))):
                    continue
                if id(_v) in _nolet:
                    _yy9, _xx9 = nonzero_(em_)
                    _sl9 = (slice(_yy9.min(), _yy9.max() + 1), slice(_xx9.min(), _xx9.max() + 1))
                    _nq9, _, _sq9, _ = components_((ink_hard & (erode_(em_.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))[_sl9].astype(np.uint8), connectivity=8)
                    _nl9 = sum(1 for _q in range(1, _nq9) if _sq9[_q, 3] >= 11 and 45 <= _sq9[_q, 4] <= 2500 and max(_sq9[_q, 2], _sq9[_q, 3]) <= 6 * min(_sq9[_q, 2], _sq9[_q, 3]))
                    _m9 = em_[_sl9]; _cw9 = C_in[_sl9]
                    _wf9 = float(mean_((min3(_cw9)[_m9] >= 225))); _cf9 = float(mean_(((max3(_cw9).astype(np.int16) - min3(_cw9))[_m9] >= 55)))
                    if tracing():
                        say("LEFTEN", "", (int(_xx9.min()), int(_yy9.min()), int(np.ptp(_xx9)) + 1, int(np.ptp(_yy9)) + 1), "letters", _nl9, "white", round(_wf9, 2), "col", round(_cf9, 2), int(_ea9))
                    if _nl9 >= 3 and _wf9 >= 0.6 and _cf9 >= 0.03 and _wf9 + _cf9 >= 0.8:
                        continue
                return True
            return False
        e_good = e_good.keep(lambda q_: not _left9(e_good._full(q_)[0]))
    try:
        for _dm in _dents:
            _dy, _dx = nonzero_(_dm)
            if not covered[_dy, _dx].any():
                continue
            _sl9 = (slice(max(0, _dy.min() - 14), _dy.max() + 15), slice(max(0, _dx.min() - 14), _dx.max() + 15))
            _w9 = dilate_(_dm[_sl9], np.ones((13, 13), np.uint8)) > 0
            _ch9 = max3(C_in[_sl9]).astype(np.int16) - min3(C_in[_sl9])
            _n9, _l9, _s9, _ = components_((_ch9 >= 70).astype(np.uint8), connectivity=8)
            for _j9 in range(1, _n9):
                _c9 = _l9 == _j9
                if _s9[_j9, 4] <= 12000 and _s9[_j9, 4] >= 4 and _w9[_c9].all() and float(mean_((_dm[_sl9][_c9] > 0))) >= 0.3:
                    _r9 = (dilate_(_c9.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~covered[_sl9] & ~(cv2.cvtColor(C_in[_sl9], cv2.COLOR_BGR2GRAY) < 40)
                    out[_sl9][_r9] = 255
    except Exception as _e:  # noqa: BLE001
        fault()
        if tracing():
            say("DENTSWEEP", _e)
    mark(out, 'dents given back')

    try:
        _sat = ((max3(C).astype(np.int16) - min3(C)) >= 60) & (gc < 150)
        for full, fill in accepted_fills:
            ys_, xs_ = nonzero_(full)
            y0_, y1_, x0_, x1_ = max(0, ys_.min() - 6), ys_.max() + 7, max(0, xs_.min() - 6), xs_.max() + 7
            sl = (slice(y0_, y1_), slice(x0_, x1_))
            near_b = (dilate_(full[sl], np.ones((15, 15), np.uint8)) > 0)
            leftover = (_sat[sl] & near_b & ~covered[sl]).astype(np.uint8)
            if int(sum_(leftover)) < 8:
                continue
            nn, ll, ss, _ = components_(leftover, connectivity=8)
            for i in range(1, nn):
                if not (8 <= ss[i, cv2.CC_STAT_AREA] <= 6000):
                    continue
                cm = (ll == i).astype(np.uint8)
                ring_ = (dilate_(cm, np.ones((9, 9), np.uint8)) > 0) & (cm == 0)
                if not ring_.any():
                    continue
                sub_c = C[sl]
                wht = (gc[sl][ring_] >= 235)
                drk = (gc[sl][ring_] < 90) & ((max3(sub_c).astype(np.int16) - min3(sub_c))[ring_] < 40)
                if float(mean_(wht)) + float(mean_(drk)) >= 0.9 and float(mean_(wht)) >= 0.45:
                    m_ = (dilate_(cm, np.ones((3, 3), np.uint8)) > 0)
                    mm = np.zeros((H, W), bool)
                    mm[sl] = m_
                    mm &= ~covered
                    out[mm] = fill.astype(np.uint8)
    except Exception as exc_:
        fault()
        print("  (coloured lettering sweep skipped:", exc_, ")")
    mark(out, 'coloured lettering sweep')
    _sat = None

    try:
        _near_e = dilate_(ink_hard.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        _gout = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        for full, fill in []:
            ys_, xs_ = nonzero_(full)
            sl = (slice(max(0, ys_.min() - 2), ys_.max() + 3), slice(max(0, xs_.min() - 2), xs_.max() + 3))
            cand_ = ((full[sl] > 0) & (_gout[sl] < 150) & ~_near_e[sl] & ~text_layer[sl].astype(bool) & ~covered_keep[sl]).astype(np.uint8)
            if not cand_.any():
                continue
            nn, ll, ss, _ = components_(cand_, connectivity=8)
            for i in range(1, nn):
                if 3 <= ss[i, cv2.CC_STAT_AREA] <= 120 and max(ss[i, cv2.CC_STAT_WIDTH], ss[i, cv2.CC_STAT_HEIGHT]) <= 20:
                    mm = np.zeros((H, W), bool)
                    mm[sl] = ll == i
                    out[dilate_(mm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = fill.astype(np.uint8)
        _unch = (np.abs(out.astype(np.int16) - C_in.astype(np.int16)).sum(axis=2) < 30)
        _chr = max3(out).astype(np.int16) - min3(out)
        _spk = (((_gout < 110) & (_chr < 60)) | ((_chr >= 90) & (_gout < 170))) & _unch & ~covered_keep & ~(dilate_((text_layer > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        for full, fill in accepted_fills:
            ys_, xs_ = nonzero_(full)
            sl = (slice(max(0, ys_.min() - 16), ys_.max() + 17), slice(max(0, xs_.min() - 16), xs_.max() + 17))
            zone2 = (dilate_(full[sl], np.ones((31, 31), np.uint8)) > 0)
            zone3 = (dilate_(full[sl], np.ones((23, 23), np.uint8)) > 0)
            _art_here = np.zeros(zone2.shape, bool)
            for _am in art_text:
                _art_here |= (dilate_(_am[sl], np.ones((15, 15), np.uint8)) > 0)
            cand_ = (_spk[sl] & zone2).astype(np.uint8)
            if not cand_.any():
                continue
            nn, ll, ss, _ = components_(cand_, connectivity=8)
            for i in range(1, nn):
                if 20 <= ss[i, cv2.CC_STAT_AREA] <= 1200 and max(ss[i, cv2.CC_STAT_WIDTH], ss[i, cv2.CC_STAT_HEIGHT]) <= 60:
                    mm = (ll == i).astype(np.uint8)
                    if float(mean_(zone3[mm > 0])) < 0.9 or _art_here[mm > 0].any():
                        continue
                    if int(sum_(((dilate_(mm, np.ones((7, 7), np.uint8)) > 0) & covered[sl]))) < 8:
                        continue
                    ring_ = (dilate_(mm, np.ones((9, 9), np.uint8)) > 0) & (mm == 0)
                    if float(mean_((_gout[sl][ring_] >= 225))) >= 0.75:
                        m3 = np.zeros((H, W), bool)
                        m3[sl] = dilate_(mm, np.ones((3, 3), np.uint8)) > 0
                        out[m3] = fill.astype(np.uint8)
    except Exception as exc_:
        fault()
        pass
    mark(out, 'coloured letters joined to the outline')
    _am = _chr = _gout = _near_e = _spk = _unch = covered_keep = None

    _fas = [(_fa > 0, int(sum_((_fa > 0))), _box_of(_fa)) for _fa, _ in accepted_fills] if art_text else []
    for full in art_text:
        m_ = dilate_(full, np.ones((3, 3), np.uint8)) > 0
        _am9 = int(sum_((full > 0)))
        for _fa, _fn, _fq in _fas:
            if _fq and _fn > 1.5 * _am9:
                _fq = (slice(_fq[1], _fq[3]), slice(_fq[0], _fq[2]))
                m_[_fq] &= ~_fa[_fq]
        out[m_] = C_in[m_]
        if base_out is not None:
            base_out[m_] = C_in[m_]
    mark(out, 'patches of artwork put back')
    _fa = _fas = art_text = None

    if leftover_bits:
        c_dark = (max3(C).astype(np.int16) - min3(C) < 48) & (gc < 110)
        e_near = dilate_(ink_hard.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        for full, fill in accepted_fills:
            ys_, xs_ = nonzero_(full)
            y0_, y1_, x0_, x1_ = max(0, ys_.min() - 24), ys_.max() + 25, max(0, xs_.min() - 24), xs_.max() + 25
            sl = (slice(y0_, y1_), slice(x0_, x1_))
            zone_ = (morph_(full[sl], cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8)) > 0) & (full[sl] == 0) & ~covered[sl]
            zone_ |= (full[sl] > 0) & ~covered[sl]
            _wide_ = (dilate_(full[sl], np.ones((13, 13), np.uint8)) > 0) & ~covered[sl]
            cand_ = (c_dark[sl] & ~e_near[sl] & zone_).astype(np.uint8)
            if not cand_.any():
                continue
            _sp = (c_dark[sl] & ~e_near[sl] & _wide_ & ~zone_).astype(np.uint8)
            if _sp.any():
                _ns, _ls, _ss, _ = components_(_sp, connectivity=8)
                for _i in range(1, _ns):
                    if 4 <= _ss[_i, cv2.CC_STAT_AREA] <= 90 and max(_ss[_i, cv2.CC_STAT_WIDTH], _ss[_i, cv2.CC_STAT_HEIGHT]) <= 16:
                        _mm = np.zeros((H, W), bool)
                        _mm[sl] = _ls == _i
                        _ring = (dilate_(_mm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~_mm
                        if float(mean_((gc[_ring] >= 200))) >= 0.5:
                            out[dilate_(_mm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = fill.astype(np.uint8)
                            leftover_n += 1
            nn, ll, ss, _ = components_(cand_, connectivity=8)
            for i in range(1, nn):
                if 12 <= ss[i, cv2.CC_STAT_AREA] <= 2500 and max(ss[i, cv2.CC_STAT_WIDTH], ss[i, cv2.CC_STAT_HEIGHT]) <= 70:
                    m_ = np.zeros((H, W), bool)
                    m_[sl] = ll == i
                    m_ = dilate_(m_.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    out[m_ & ~covered] = fill.astype(np.uint8)
                    leftover_n += 1
    mark(out, 'Japanese strokes outside the white')
    c_dark = e_near = m_ = None

    dark_box_px = 0
    for em_full, _ea, _ef in (e_good if dark_boxes else []):
        ex, ey, ew_, eh_ = rect_(em_full)
        if ew_ * eh_ > 0.15 * H * W:
            continue
        pad = 45
        sl = (slice(max(0, ey - pad), min(H, ey + eh_ + pad)), slice(max(0, ex - pad), min(W, ex + ew_ + pad)))
        e_sub = em_full[sl]
        e_in = erode_(e_sub, np.ones((7, 7), np.uint8)) > 0
        if int(sum_(e_in)) < 300 or int(sum_((ink_hard[sl] & e_in))) < 60:
            continue
        if int(sum_((e_in & ~covered[sl]))) < 0.9 * int(sum_(e_in)):
            continue
        cn_e, _ = cv2.findContours((e_sub > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cn_e or float(sum_((e_sub > 0)) / max(1.0, cv2.contourArea(cv2.convexHull(max(cn_e, key=cv2.contourArea))))) < 0.9:
            continue
        if float(sum_((e_sub > 0))) < 0.9 * ew_ * eh_:
            continue
        ring = (dilate_(e_sub, np.ones((31, 31), np.uint8)) > 0) & ~(dilate_(e_sub, np.ones((9, 9), np.uint8)) > 0)
        cs, gs = C[sl], gc[sl]
        dark = ring & (gs < 110)
        if int(sum_(dark)) < 0.3 * int(sum_(ring)):
            continue
        q = (cs[dark] >> 4).astype(np.int32)
        keys, cnt = np.unique(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2], return_counts=True)
        kmode = keys[np.argmax(cnt)]
        sel = (q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]) == kmode
        P = np.median(cs[dark][sel], axis=0)
        if 0.114 * P[0] + 0.587 * P[1] + 0.299 * P[2] >= 110:
            continue
        near_all = max3(np.abs(C.astype(np.int16) - P[None, None, :])) <= 24
        if float(mean_(near_all[sl][ring])) < 0.45:
            continue
        white_all = _white(C, white_thr) > 0
        near_new = dilate_(em_full, np.ones((61, 61), np.uint8)) > 0
        erase = np.zeros((H, W), bool)
        ow, ocol = [], []
        for cf, _ca, _cfa in c_cands:
            if not (cf > 0)[near_new].any() or (covered & (cf > 0)).any():
                continue
            dil = dilate_(cf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))) > 0
            band = dil & ~(cf > 0)
            ring2 = (dilate_(cf, np.ones((75, 75), np.uint8)) > 0) & ~dil
            if not ring2.any() or float(mean_(near_all[ring2])) < 0.85:
                continue
            dark_band = band & (gc < 110) & ~near_all
            erase |= (cf > 0) | (band & ~near_all)
            if int(sum_(dark_band)) > 0.3 * int(sum_(band)):
                cn_o, _ = cv2.findContours((cf > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                per = max(1.0, sum(cv2.arcLength(c, True) for c in cn_o))
                ow.append(float(sum_(dark_band)) / per)
                ocol.append(np.median(C[dark_band], axis=0))
        R = e_sub > 0
        ok = near_all[sl] | white_all[sl] | erase[sl] | (gs < 60)
        if float(mean_(ok[R])) < 0.95:
            continue
        out[erase] = P.astype(np.uint8)
        if base_out is not None:
            base_out[erase] = P.astype(np.uint8)
        sub_out, sub_alpha = out[sl], alpha[sl]
        rx, ry, rw, rh = rect_(e_sub)
        rect = np.zeros(R.shape, bool)
        rect[ry:ry + rh, rx:rx + rw] = True
        txt_ok = erode_(e_sub, np.ones((5, 5), np.uint8)) > 0
        a_in = np.where(txt_ok, sub_alpha, 0.0)
        sub_out[rect] = (255.0 * (1.0 - a_in[rect][:, None])).astype(np.uint8)
        if ow:
            wpx = int(np.clip(round(float(np.median(ow))), 2, 8))
            oc = np.median(np.array(ocol), axis=0).astype(np.uint8)
            outer = np.zeros(R.shape, np.uint8)
            cv2.rectangle(outer, (rx - wpx, ry - wpx), (rx + rw - 1 + wpx, ry + rh - 1 + wpx), 1, -1)
            frame = (outer > 0) & ~rect
            sub_out[frame] = oc
            if base_out is not None:
                base_out[sl][frame] = oc
            k3 = np.ones((3, 3), np.uint8)
            soft = [(dilate_(outer, k3) > 0) & ~(outer > 0),
                    rect & ~(erode_(rect.astype(np.uint8), k3) > 0)]
            for ring_px in soft:
                sub_out[ring_px] = (0.5 * sub_out[ring_px].astype(np.float32) + 0.5 * oc.astype(np.float32)).astype(np.uint8)
                if base_out is not None:
                    bo = base_out[sl]
                    bo[ring_px] = (0.5 * bo[ring_px].astype(np.float32) + 0.5 * oc.astype(np.float32)).astype(np.uint8)
        _tl = text_layer[sl]
        _tl[rect] = np.maximum(_tl[rect], a_in[rect].astype(np.float32))
        if base_out is not None:
            base_out[sl][rect] = 255
        covered[sl] |= e_in
        accepted_text_masks.append(em_full)
        dark_box_px += int(sum_(R))
    mark(out, 'dark caption boxes')

    _oldlt = np.zeros((H, W), bool)
    try:
        _ch0 = chr_in >= 45
        _n0, _l0, _s0, _ = components_(_ch0.astype(np.uint8), connectivity=8)
        _wh0 = min3(C_in) >= 215
        _epap0 = (cv2.blur(ge, (9, 9)) >= 236) & ~(dilate_((ge < 190).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        for _i in range(1, _n0):
            _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _s0[_i]]
            if not (12 <= _a9 <= 9000) or max(_w9, _h9) > 260 or (max(_w9, _h9) >= 30 and min(_w9, _h9) <= 6):
                continue
            _sl = (slice(max(0, _y9 - 6), _y9 + _h9 + 6), slice(max(0, _x9 - 6), _x9 + _w9 + 6))
            _p9 = (_l0[_sl] == _i).astype(np.uint8)
            _r9 = (dilate_(_p9, np.ones((9, 9), np.uint8)) > 0) & ~(dilate_(_p9, np.ones((5, 5), np.uint8)) > 0)
            if not _r9.any() or float(mean_(_wh0[_sl][_r9])) < 0.55:
                continue
            _dr9 = float(mean_((gc[_sl][_r9] < 110)))
            if _dr9 < 0.06 or (_dr9 < 0.22 and float(mean_(_epap0[_sl][_p9 > 0])) >= 0.35 and float(gc[_sl][_p9 > 0].std()) < 14):
                _oldlt[_sl] |= dilate_(_p9, np.ones((5, 5), np.uint8)) > 0
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (old lettering map skipped:", exc_, ")")
    _ch0 = _epap0 = _l0 = _wh0 = None
    label_px = 0
    label_zone = np.zeros((H, W), bool)
    if dark_boxes:
        dk = (gc < 110)
        qd = (C[dk] >> 4).astype(np.int32) if dk.any() else None
        if qd is not None and qd.shape[0] > 0.10 * H * W:
            keys_, cnt_ = np.unique(qd[:, 0] * 256 + qd[:, 1] * 16 + qd[:, 2], return_counts=True)
            km_ = keys_[np.argmax(cnt_)]
            if cnt_.max() >= 0.10 * H * W:
                sel_ = (qd[:, 0] * 256 + qd[:, 1] * 16 + qd[:, 2]) == km_
                Pn = np.median(C[dk][sel_], axis=0)
                near_p = max3(np.abs(C.astype(np.int16) - Pn[None, None, :])) <= 24
                white_c = (_white(C, white_thr) > 0) | _oldlt
                _cs8 = ((max3(C).astype(np.int16) - min3(C)) >= 30).astype(np.uint8)
                _n8c, _l8c, _s8c, _ = components_(_cs8, connectivity=8)
                for _i in range(1, _n8c):
                    _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _s8c[_i]]
                    if 12 <= _a9 <= 1500 and max(_w9, _h9) <= 60:
                        _sl = (slice(max(0, _y9 - 4), _y9 + _h9 + 4), slice(max(0, _x9 - 4), _x9 + _w9 + 4))
                        _p9 = (_l8c[_sl] == _i).astype(np.uint8)
                        _r9 = (dilate_(_p9, np.ones((5, 5), np.uint8)) > 0) & (_p9 == 0)
                        if _r9.any() and float(mean_((C[_sl][_r9].min(axis=1) >= 170))) >= 0.6:
                            white_c[_sl] |= dilate_(_p9, np.ones((3, 3), np.uint8)) > 0
                e_br = (ge >= 190).astype(np.uint8)
                nl_, ll_, st_, _ = components_(e_br, connectivity=8)
                for i_ in range(1, nl_):
                    x_, y_, w_, h_, ar_ = st_[i_]
                    if ar_ < 600 or ar_ > 60000 or w_ > 0.45 * W or h_ > 0.45 * H:
                        continue
                    _s8 = (slice(max(0, y_ - 32), y_ + h_ + 32), slice(max(0, x_ - 32), x_ + w_ + 32))
                    comp_ = ll_[_s8] == i_
                    ink_in = ink_hard[_s8] & (dilate_(comp_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
                    if int(sum_((ink_in & ~comp_))) < 40:
                        continue
                    B = morph_((comp_ | ink_in).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                    ringE = (dilate_(B, np.ones((41, 41), np.uint8)) > 0) & ~(dilate_(B, np.ones((9, 9), np.uint8)) > 0)
                    if not ringE.any() or float(mean_((ge[_s8][ringE] < 70))) < 0.75:
                        continue
                    comp_ = ll_ == i_
                    ink_in = ink_hard & (dilate_(comp_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
                    if int(sum_((ink_in & ~comp_))) < 40:
                        continue
                    B = comp_ | (ink_in & (dilate_(comp_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0))
                    B = morph_(B.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
                    ringE = (dilate_(B.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & ~(dilate_(B.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
                    if not ringE.any() or float(mean_((ge[ringE] < 70))) < 0.75:
                        continue
                    _lq8 = [i for i in np.unique(lab_ink[ink_in]) if i > 0 and st_ink[i, 3] >= 9 and 20 <= st_ink[i, 4] <= 4000 and max(st_ink[i, 2], st_ink[i, 3]) <= 120]
                    if len(_lq8) < 2:
                        continue
                    _mh8 = float(np.median([st_ink[i, 3] for i in _lq8]))
                    _yb8, _xb8 = nonzero_(B)
                    _bx0, _bx1, _by0, _by1 = _xb8.min(), _xb8.max(), _yb8.min(), _yb8.max()
                    _sl8 = (slice(_by0, _by1 + 1), slice(max(0, _bx0 - int(1.2 * _mh8)), _bx1 + int(1.2 * _mh8) + 1))
                    _more8 = [i for i in np.setdiff1d(np.unique(lab_ink[_sl8]), _lq8) if i > 0 and 0.7 * _mh8 <= st_ink[i, 3] <= 1.35 * _mh8 and 0.15 * _mh8 <= st_ink[i, 2] <= 1.6 * _mh8 and st_ink[i, 1] >= _by0 - 2 and st_ink[i, 1] + st_ink[i, 3] <= _by1 + 3 and st_ink[i, 4] >= 0.25 * st_ink[i, 2] * st_ink[i, 3]
                              and (st_ink[i, 0] >= _bx1 - 0.6 * _mh8 or st_ink[i, 0] + st_ink[i, 2] <= _bx0 + 0.6 * _mh8)]
                    if len(_more8) >= 1:
                        if tracing():
                            say("LABELCUT", "", int(x_), int(y_), int(w_), int(h_), len(_more8))
                        continue
                    if any(int(sum_((B & (_v > 0)))) > 0.05 * int(sum_(B)) for _v in _leave):
                        continue
                    if int(sum_((B & covered))) > 0.05 * int(sum_(B)):
                        continue
                    erase_pre = dilate_(white_c.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    ringC = (dilate_(B.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & ~(dilate_(B.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
                    if float(mean_(near_p[ringC])) < 0.6:
                        continue
                    okp = near_p | white_c | erase_pre
                    if tracing():
                        say('LABEL', "", int(x_), int(y_), int(w_), int(h_), round(float(mean_(okp[B])), 3))
                    if float(mean_(okp[B])) < 0.93:
                        continue
                    nlc, llc, stc, _ = components_((white_c & ~covered).astype(np.uint8), connectivity=8)
                    zone = dilate_(B.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
                    erase_ = np.zeros((H, W), bool)
                    for j_ in np.unique(llc[zone & (llc > 0)]):
                        if stc[j_, cv2.CC_STAT_AREA] > 90000:
                            continue
                        mj = llc == j_
                        rj = (dilate_(mj.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & ~mj
                        if float(mean_(near_p[rj])) >= 0.85:
                            erase_ |= mj
                    erase_ = (dilate_(erase_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (near_p | white_c | erase_)
                    out[erase_ & ~covered] = Pn.astype(np.uint8)
                    if base_out is not None:
                        base_out[erase_ & ~covered] = Pn.astype(np.uint8)
                    Bp = B & (okp | erase_) & ~covered
                    out[Bp] = (255.0 * (1.0 - alpha[Bp][:, None])).astype(np.uint8)
                    label_zone |= Bp
                    text_layer[Bp] = np.maximum(text_layer[Bp], alpha[Bp].astype(np.float32))
                    if base_out is not None:
                        base_out[Bp] = 255
                    covered |= Bp
                    label_px += int(sum_(Bp))
    mark(out, 'labels on dark panels')
    Bp = _cs8 = _l8c = dk = e_br = erase_ = erase_pre = ll_ = llc = mj = near_p = okp = qd = ringC = rj = sel_ = None

    reunited_px = 0
    for em_full, _ea, _ef in (e_good if reunite else []):
        ex, ey, ew_, eh_ = rect_(em_full)
        sl = (slice(max(0, ey - 5), ey + eh_ + 5), slice(max(0, ex - 5), ex + ew_ + 5))
        e_int = em_full[sl] > 0
        e_in = erode_(em_full[sl], np.ones((5, 5), np.uint8)) > 0
        pieces = []
        for cf, _ca, _cfa in c_cands:
            sub = cf[sl] > 0
            n_c = int(sum_(sub))
            if n_c >= 150 and int(sum_((sub & e_int))) >= 0.6 * n_c:
                pieces.append(sub)
        if len(pieces) < 2 or len(pieces) > 5:
            continue
        if float(np.median(gc[sl][e_in])) < 150:
            continue
        if not any(int(sum_(((am[sl] > 0) & e_int))) >= 0.6 * int(sum_((am[sl] > 0))) for am in accepted_text_masks):
            continue
        union = np.logical_or.reduce(pieces)
        if int(sum_(e_int)) > 2.2 * int(sum_(union)):
            continue
        kk = int(np.clip(0.35 * min(ew_, eh_), 15, 61)) | 1
        closed = morph_(union.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))) > 0
        if int(sum_((closed & ~union))) > 0.5 * int(sum_(union)):
            continue
        hsv_s = cv2.cvtColor(C[sl], cv2.COLOR_BGR2HSV)
        letter0 = (gc[sl] < 130) | (hsv_s[..., 1] > 140) | (min3(C[sl]) >= white_thr)
        gap_px = closed & ~union & e_in
        if REUNITE_DEBUG:
            print('   reunite candidate', (ex, ey, ew_, eh_), 'pieces', len(pieces), 'gap', int(sum_(gap_px)), 'mid-tone fraction %.2f' % (int(sum_((gap_px & ~letter0))) / max(1, int(sum_(gap_px)))))
        if int(sum_(gap_px)) < 300 or int(sum_((gap_px & ~letter0))) > REUNITE_MAX_MID * int(sum_(gap_px)):
            continue
        letter_d = dilate_(letter0.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        todo = closed & e_in & ~covered[sl] & letter_d
        todo = todo & ~slid_old[sl]
        if int(sum_(todo)) < 40:
            continue
        sub_out, sub_alpha = out[sl], alpha[sl]
        sub_out[todo] = (255.0 * (1.0 - sub_alpha[todo][:, None])).astype(np.uint8)
        _tl = text_layer[sl]
        _tl[todo] = np.maximum(_tl[todo], sub_alpha[todo].astype(np.float32))
        if base_out is not None:
            base_out[sl][todo] = 255
        covered[sl] |= todo
        reunited_px += int(sum_(todo))
    accepted_text_masks = cf = None

    eguided_px = 0
    for em_full, _ea, _ef in (e_good if eguide else []):
        ex, ey, ew_, eh_ = rect_(em_full)
        sl = (slice(max(0, ey - 8), ey + eh_ + 8), slice(max(0, ex - 8), ex + ew_ + 8))
        e_int = em_full[sl] > 0
        e_in = erode_(em_full[sl], np.ones((7, 7), np.uint8)) > 0
        if int(sum_(e_in)) < 300 or int(sum_(e_in)) > 0.04 * H * W:
            continue
        _dbg = lambda why, *v: EGUIDE_DEBUG and print('   e-guide', (ex, ey, ew_, eh_), why, *v)
        cn_e, _ = cv2.findContours(e_int.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cn_e:
            continue
        c_big = max(cn_e, key=cv2.contourArea)
        _tint_paper = False
        _med0 = np.median(C[sl][e_in], axis=0)
        if 205 <= float(_med0.min()) < white_thr:
            _tm0 = max3(np.abs(C[sl].astype(np.int16) - _med0[None, None, :])) <= 10
            _tint_paper = float(mean_(_tm0[e_in])) >= 0.5
        if float(sum_(e_int) / max(1.0, cv2.contourArea(cv2.convexHull(c_big)))) < (0.7 if _tint_paper else 0.88):
            _dbg('skip: not a smooth bubble shape (spiky or full of notches)')
            continue
        band = (dilate_(em_full[sl], np.ones((7, 7), np.uint8)) > 0) & ~e_int
        _ofr = float(mean_((gc[sl][band] < 120))) if band.any() else 0.0
        _empty_paper = float(mean_((min3(C[sl])[e_in] >= white_thr))) >= 0.985
        if not band.any() or _ofr < (0.35 if _empty_paper else 0.6):
            _dbg('skip: colour outline on boundary only', round(_ofr, 2))
            continue
        if int(sum_((ink_hard[sl] & e_in))) < 60:
            continue
        if float(np.median(gc[sl][e_in])) < 150:
            continue
        todo = e_in & ~covered[sl]
        n_todo = int(sum_(todo))
        if n_todo < 60:
            _dbg('skip: little left to do', n_todo)
            continue
        white_c = min3(C[sl]) >= white_thr
        _bg = None
        _med = np.median(C[sl][e_in], axis=0)
        if 205 <= float(_med.min()) < white_thr:
            _tm = max3(np.abs(C[sl].astype(np.int16) - _med[None, None, :])) <= 10
            if float(mean_(_tm[e_in])) >= 0.5:
                white_c = white_c | _tm
                _bg = _med
        content = (todo & ~white_c) | (todo & ink_hard[sl])
        if int(sum_(content)) < 30:
            _dbg('skip: nothing to wipe/place', int(sum_(content)))
            continue
        hsv_s = cv2.cvtColor(C[sl], cv2.COLOR_BGR2HSV)
        letter0 = (gc[sl] < 130) | ((hsv_s[..., 1] > 140) & (hsv_s[..., 2] < 190)) | white_c
        _letter_raw = letter0
        letter0 = dilate_(letter0.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        _tint_guard = _bg is not None
        if int(sum_((todo & ~letter0))) > min(0.12 * n_todo, 250) or int(sum_((todo & white_c))) < 0.4 * n_todo:
            _dbg('skip: mid-tone artwork', round(int(sum_((todo & ~letter0))) / n_todo, 2), 'white', round(int(sum_((todo & white_c))) / n_todo, 2))
            continue
        if _tint_guard:
            _dkb = (gc[sl] < 150).astype(np.uint8)
            _nd, _ld, _sd, _ = components_(_dkb, connectivity=8)
            _small = np.zeros(_nd, bool); _small[1:] = _sd[1:, cv2.CC_STAT_AREA] <= 40
            _dots = _small[_ld].astype(np.float32)
            _tex = cv2.blur(_dots, (25, 25)) > 0.06
            if _tex.any():
                _texd = dilate_(_tex.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                letter0 = (letter0 & ~_texd) | (_texd & (alpha[sl] > 0.25))
        todo = todo & letter0
        todo = todo & ~slid_old[sl]
        sub_out, sub_alpha = out[sl], alpha[sl]
        _bgv = np.full(3, 255.0) if _bg is None else _bg.astype(np.float32)
        sub_out[todo] = (_bgv[None, :] * (1.0 - sub_alpha[todo][:, None])).astype(np.uint8)
        _tl = text_layer[sl]
        _tl[todo] = np.maximum(_tl[todo], sub_alpha[todo].astype(np.float32))
        if base_out is not None:
            base_out[sl][todo] = 255 if _bg is None else _bg.astype(np.uint8)
        covered[sl] |= todo
        eguided_px += int(sum_(todo))
        _dbg('APPLIED', n_todo)
    em_full = slid_old = white_c = None

    panel_px = 0
    if tint_panels:
        Ci = C.astype(np.int16)
        cb, cg, cr_ = Ci[..., 0], Ci[..., 1], Ci[..., 2]
        cream = (cb >= 225) & (cb <= 250) & (cg >= 240) & (cr_ >= 250) & (cr_ - cb >= 8)
        n_cr, lab_cr, st_cr, _ = components_(cream.astype(np.uint8), connectivity=8)
        keep_ids = [i for i in range(1, n_cr) if st_cr[i, cv2.CC_STAT_AREA] >= 3000]
        if keep_ids and int(st_cr[keep_ids, cv2.CC_STAT_AREA].max()) >= 15000:
            cr_mask = np.isin(lab_cr, keep_ids)
            c0 = np.median(C[cr_mask], axis=0)
            k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (301, 5))
            k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 121))
            n_cv, lab_cv = labels_(covered.astype(np.uint8), connectivity=8)
            near_cr = dilate_(cr_mask.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
            touch_ids = [i for i in np.unique(lab_cv[near_cr & covered]) if i > 0]
            cov_here = np.isin(lab_cv, touch_ids)
            cm8 = (cr_mask | (dilate_(cov_here.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)).astype(np.uint8)
            closed = (morph_(cm8, cv2.MORPH_CLOSE, k_h) > 0) | (morph_(cm8, cv2.MORPH_CLOSE, k_v) > 0)
            box = np.zeros((H, W), bool)
            for i in keep_ids:
                bx_, by_, bw__, bh__ = (int(v) for v in st_cr[i, :4])
                box[max(0, by_ - 6):by_ + bh__ + 6, max(0, bx_ - 6):bx_ + bw__ + 6] = True
            closed &= box
            white_px = min3(C) >= 250
            patches = closed & white_px & ~covered
            n_pl, _, st_pl, _ = components_(patches.astype(np.uint8), connectivity=8)
            n_pills = sum(1 for i in range(1, n_pl)
                          if st_pl[i, cv2.CC_STAT_WIDTH] >= 50 and 12 <= st_pl[i, cv2.CC_STAT_HEIGHT] <= 90
                          and st_pl[i, cv2.CC_STAT_WIDTH] >= 2.2 * st_pl[i, cv2.CC_STAT_HEIGHT])
            blank_zone = np.zeros((H, W), bool)
            _bx9 = [int(v) for v in rect_(closed.astype(np.uint8))] if n_pills >= 4 else [0, 0, 1, 1]
            _pz9 = C[_bx9[1]:_bx9[1] + _bx9[3], _bx9[0]:_bx9[0] + _bx9[2]].astype(np.int16)
            _art9 = float(mean_(((max3(_pz9) - min3(_pz9)) > 60)))
            if tracing():
                say("PANEL", "", _bx9, n_pills, round(_art9, 3))
            if n_pills >= 4 and _art9 < 0.25 and int(sum_(patches)) >= 0.03 * int(sum_(closed)):
                for i in keep_ids:
                    cnts_, _ = cv2.findContours((lab_cr == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    filled_ = np.zeros((H, W), np.uint8)
                    cv2.drawContours(filled_, cnts_, -1, 1, -1)
                    hw_ = (filled_ > 0) & box & (min3(C) >= 238) & ~cream & ~closed
                    n_h, lab_h, st_h, _ = components_(hw_.astype(np.uint8), connectivity=8)
                    for j in range(1, n_h):
                        if st_h[j, cv2.CC_STAT_AREA] >= 1500:
                            _bz = (dilate_((lab_h == j).astype(np.uint8), np.ones((27, 27), np.uint8)) > 0) & box & (min3(C) >= 225)
                            closed |= _bz
                            blank_zone |= _bz
                inside = erode_(closed.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
                strokes = (alpha > 0.15) & inside & ~covered & (min3(C) >= 130)
                strokes |= (alpha > 0.15) & inside & ~covered & blank_zone
                ids = np.unique(lab_ink[strokes & ink_hard])
                big_ids = [i for i in ids if i > 0 and st_ink[i, cv2.CC_STAT_AREA] >= 12000]
                if big_ids:
                    strokes &= ~np.isin(lab_ink, big_ids)
                _used_ids.discard(0)
                if _used_ids:
                    _uc = np.array([(st_ink[i, 0] + st_ink[i, 2] / 2.0, st_ink[i, 1] + st_ink[i, 3] / 2.0) for i in _used_ids])
                    _dup = [i for i in np.unique(lab_ink[strokes & ink_hard]) if i > 0 and (int(i) in _used_ids or (st_ink[i, 2] >= 40 and st_ink[i, 3] >= 40 and int(sum_(((_uc[:, 0] > st_ink[i, 0]) & (_uc[:, 0] < st_ink[i, 0] + st_ink[i, 2]) & (_uc[:, 1] > st_ink[i, 1]) & (_uc[:, 1] < st_ink[i, 1] + st_ink[i, 3])))) >= 3))]
                    if _dup:
                        strokes &= ~(dilate_(np.isin(lab_ink, _dup).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                if int(sum_((strokes & ink_hard))) >= 300:
                    n_b, lab_b, st_b, _ = components_(cov_here.astype(np.uint8), connectivity=8)
                    bigcov = np.isin(lab_b, [i for i in range(1, n_b) if st_b[i, cv2.CC_STAT_AREA] >= 70000])
                    bigring = dilate_(bigcov.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
                    paintable = closed & ~covered & ~bigring & (white_px | cream | strokes | blank_zone)
                    out[paintable] = c0.astype(np.uint8)
                    mark(out, 'tinted panel: fill')
                    n_pc, lab_pc, st_pc, _ = components_(cov_here.astype(np.uint8), connectivity=8)
                    pills = np.isin(lab_pc, [i for i in range(1, n_pc) if st_pc[i, cv2.CC_STAT_AREA] < 70000])
                    pills = erode_(pills.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    mul = (c0 / 255.0).astype(np.float32)[None, :]
                    out[pills] = np.clip(out[pills].astype(np.float32) * mul, 0, 255).astype(np.uint8)
                    mark(out, 'tinted panel: pills')
                    if base_out is not None:
                        base_out[paintable] = c0.astype(np.uint8)
                    retyped = 0
                    if retype:
                        try:
                            retyped = _retypeset_panel(out, base_out, text_layer, ge, alpha, ink_hard, lab_ink, st_ink, closed, inside,
                                                       cov_here, covered, pills, c0, retype)
                            mark(out, '_retypeset_panel')
                        except SystemExit:
                            raise
                        except Exception as e:  # noqa: BLE001
                            fault()
                            print(f"    retypeset skipped ({type(e).__name__}: {str(e)[:100]}) - lettering copied instead", flush=True)
                            retyped = 0
                    if retyped:
                        panel_px = int(sum_(paintable))
                        strokes = np.zeros_like(strokes)
                    a_t = np.where(strokes, alpha, 0.0).astype(np.float32)
                    halo = (dilate_((a_t > 0.3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & inside & ~covered & (min3(C) >= 130)
                    base_px = out[halo].astype(np.float32)
                    out[halo] = (base_px + (255.0 - base_px) * 1.0).astype(np.uint8)
                    mark(out, 'tinted panel: white edge')
                    out[strokes] = (np.where(halo[strokes][:, None], 255.0, c0[None, :]) * (1.0 - a_t[strokes][:, None])).astype(np.uint8)
                    mark(out, 'tinted panel: letters')
                    text_layer[strokes] = np.maximum(text_layer[strokes], a_t[strokes])
                    panel_px = int(sum_(paintable))
    Ci = blank_zone = box = cb = cg = closed = cm8 = cov_here = cr_ = cr_mask = cream = lab_cr = lab_cv = near_cr = patches = white_px = None

    margin_px = 0
    if margin_text:
        bright = erode_(_white(C, white_thr), np.ones((5, 5), np.uint8)) > 0
        cand = (ge < 110) & bright & ~covered
        n, lab, stats, _ = components_(cand.astype(np.uint8), connectivity=8)
        keep = np.zeros((H, W), bool)
        ng9_, lg9_, sg9_, _ = components_(dilate_((ge < 110).astype(np.uint8), np.ones((21, 41), np.uint8)), connectivity=8)
        own9_ = {}
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= 30:
                own9_.setdefault(int(lg9_[lab == i][0]), []).append(i)
        for g9_, is_ in own9_.items():
            y9_, h9_, w9_ = int(sg9_[g9_, 1]) + 10, int(sg9_[g9_, 3]) - 20, int(sg9_[g9_, 2]) - 40
            if len(is_) <= 4 and h9_ <= 0.022 * H and w9_ <= 0.05 * H and (y9_ > 0.86 * H or y9_ < 0.06 * H):
                continue
            for i in is_:
                keep |= lab == i
        keep = dilate_(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        keep &= erode_(_white(C, white_thr), np.ones((3, 3), np.uint8)) > 0
        keep &= ~covered
        out[keep] = (C[keep] * (1.0 - alpha[keep][:, None])).astype(np.uint8)
        margin_px = int(sum_(keep))
    mark(out, 'margin text')

    cwhite = _white(C, white_thr) > 0
    unplaced = []
    unplaced_mask = np.zeros((H, W), bool)
    for full, carea, farea in e_good:
        inner = erode_(full, k) > 0
        e_ink = ink_hard & inner
        if sum_(e_ink) < 60 or mean_(cwhite[inner]) < 0.8 or same_drawing(inner) >= max_iou:
            continue
        if sum_((covered & inner)) / max(1, sum_(inner)) < 0.5:
            ys, xs = nonzero_(full)
            unplaced_mask |= full > 0
            unplaced.append({"bbox": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
                             "e_ink": int(sum_(e_ink))})
    cwhite = e_ink = None

    free_px = 0
    if free_text:
        c_near = dilate_((gc < 150).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        skip = dilate_((covered | unplaced_mask | e_bubble_union).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        cand = (ink_hard & ~c_near & ~skip).astype(np.uint8)
        cand = morph_(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n_f, lab_f, st_f, _ = components_(cand, connectivity=8)
        comps = []
        for i in range(1, n_f):
            x, y, w, h, ar = st_f[i]
            if ar < 250 or h < 14 or h > 0.5 * H or w > 0.6 * W:
                continue
            sub = (lab_f[y:y + h, x:x + w] == i).astype(np.uint8)
            src_ids = lab_ink[y:y + h, x:x + w][sub > 0]
            src_ids = src_ids[src_ids > 0]
            if not len(src_ids):
                continue
            main = int(np.bincount(src_ids).argmax())
            if ar < 0.85 * st_ink[main, cv2.CC_STAT_AREA]:
                continue
            if cv2.distanceTransform(sub, cv2.DIST_L2, 3).max() < 3.0:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(cv2.findNonZero(sub))
            if max(rw, rh) > 5.0 * max(1.0, min(rw, rh)):
                continue
            cn, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier is not None and sum(1 for hh in hier[0] if hh[3] != -1) > 6:
                continue
            comps.append((x, y, w, h, sub))
        parent = list(range(len(comps)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                xi, yi, wi, hi, _ = comps[i]
                xj, yj, wj, hj, _ = comps[j]
                if max(hi, hj) > 2.2 * min(hi, hj):
                    continue
                dx = abs((xi + wi / 2) - (xj + wj / 2))
                dy = abs((yi + hi / 2) - (yj + hj / 2))
                if dx < 2.5 * max(hi, hj, wi, wj) and dy < 1.2 * max(hi, hj):
                    parent[find(i)] = find(j)
        sizes: dict = {}
        for i in range(len(comps)):
            sizes[find(i)] = sizes.get(find(i), 0) + 1
        keep = np.zeros((H, W), bool)
        for i, (x, y, w, h, sub) in enumerate(comps):
            if sizes[find(i)] >= 3:
                keep[y:y + h, x:x + w] |= sub > 0
        if keep.any():
            core = dilate_(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            halo = (dilate_(keep.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~core & (ge > 235) & ~covered
            out[halo] = 255
            out[core] = (out[core] * (1.0 - alpha[core][:, None])).astype(np.uint8)
            free_px = int(sum_(core))
    mark(out, 'free text')
    e_bubble_union = unplaced_mask = None

    blocks_out, nudges_applied, state, psd_data = [], [], None, None
    try:
        give_back_art(out, C_in, text_hits, ge, text_layer, base_out, covered)
        mark(out, 'give_back_art')
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (check for changed drawings skipped:", exc_, ")")
    _lab_px = np.zeros((H, W), bool)
    _wd9 = None
    centre_stats = {}
    _hand9 = list(nudges or [])
    _fixed = label_zone if label_zone.any() else None
    label_zone = None
    if auto_centre:
        centre_stats = {}
        _shapes = get_shapes(C_in) if use_model else []
        centre_stats['model_bubbles'] = len(_shapes)
        _mv = auto_centre_nudges(text_layer, covered, nudges or [], stats=centre_stats, respect_hand=not centre_all, skip=fit_zone, shapes=_shapes, page=out, fixed=_fixed)
        if os.environ.get("LT_MOVES"):
            import json as _j; os.makedirs(os.environ["LT_MOVES"], exist_ok=True); open(os.environ["LT_MOVES"] + "/" + os.environ.get("LT_PAGE", "x") + ".json", "w").write(_j.dumps(_mv))
        centre_stats["moved"] = len(_mv)
        nudges = _mv + ([] if centre_all else list(nudges or []))
    _fixed = fit_zone = None
    if nudges or report_blocks or want_layers:
        if report_blocks:
            state = {"out": out.copy(), "layer": text_layer, "covered": covered}
        if want_layers:
            base_final = out.copy()
            tm = text_layer > 0.005
            base_final[tm] = base_out[tm]
            psd_data = {"base": base_final, "layer": text_layer, "original": C_in}
        blocks_out, nudges_applied = apply_nudges(out, text_layer, covered, nudges or [])
        mark(out, 'apply_nudges')
        if os.environ.get("LT_AUD"):
            import json as _j; os.makedirs(os.environ["LT_AUD"], exist_ok=True)
            _ap = os.environ["LT_AUD"] + "/" + os.environ.get("LT_PAGE", "x")
            cv2.imwrite(_ap + ".png", covered.astype(np.uint8) * 255)
            _j.dump({"blocks": blocks_out, "moves": nudges_applied}, open(_ap + ".json", "w"), default=float)
        if psd_data is not None:
            psd_data["moves"] = []
            psd_data["layer"] = psd_placed(text_layer, covered, nudges, nudges_applied)

    table_px = 0
    tbase = psd_data["base"] if psd_data is not None else None
    if tables:
        cands_t = sorted((b["bbox"] for b in accepted if b["bbox"][2] >= 200 and 28 <= b["bbox"][3] <= 100 and b["bbox"][2] >= 4 * b["bbox"][3]), key=lambda b: b[1])
        chain = []
        for b0 in cands_t:
            ch = [b0]
            for b1 in cands_t:
                if b1[1] > ch[-1][1] and b1[1] - (ch[-1][1] + ch[-1][3]) <= 24 and abs(b1[0] - b0[0]) <= 14 and abs(b1[2] - b0[2]) <= 14:
                    ch.append(b1)
            if len(ch) > len(chain):
                chain = ch
        if len(chain) >= 4:
            cx0 = min(c[0] for c in chain); cx1 = max(c[0] + c[2] for c in chain)
            cy0 = chain[0][1]; cy1 = chain[-1][1] + chain[-1][3]
            px0 = max(0, cx0 - 400)
            pby0 = None
            for b in accepted:
                bx_, by_, bw_, bh_ = b["bbox"]
                if bx_ <= cx0 - 100 and bx_ + bw_ >= cx1 and by_ <= cy0 and by_ + bh_ >= cy1:
                    px0, pby0 = bx_, by_
                    break
            else:
                for sk in skipped:
                    if "large irregular white region" not in str(sk.get("why", "")) or not sk.get("bbox"):
                        continue
                    bx_, by_, bw_, bh_ = sk["bbox"]
                    if bx_ <= cx0 - 100 and bx_ + bw_ >= cx1 and by_ <= cy0 and by_ + bh_ >= cy1:
                        px0, pby0 = bx_, by_
                        break
            elong = (morph_(ink_hard.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 260), np.uint8)) > 0) | \
                    (morph_(ink_hard.astype(np.uint8), cv2.MORPH_OPEN, np.ones((90, 1), np.uint8)) > 0)
            elong = dilate_(elong.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            a_all = np.where(elong, 0.0, alpha).astype(np.float32)
            zone = np.zeros((H, W), bool)
            for (bx_, by_, bw_, bh_) in chain:
                sl = (slice(by_ + 2, by_ + bh_ - 1), slice(bx_ + 2, bx_ + bw_ - 1))
                out[sl] = (255.0 * (1.0 - a_all[sl])[..., None]).astype(np.uint8)
                zone[sl] = True
                if tbase is not None:
                    tbase[sl] = 255
            ly0, ly1, lx0, lx1 = max(0, cy0 - 8), min(H, cy1 + 2), px0 + 12, cx0 - 2
            sub = (slice(ly0, ly1), slice(lx0, lx1))
            Cs = C[sub].astype(np.int16)
            _chroma = max3(Cs) - min3(Cs)
            _bright = Cs.mean(axis=2)
            _art = ((_chroma >= 16) & (_bright > 120)) | (_chroma >= 48)
            _near_art = dilate_(_art.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            neutral = ((_chroma < 16) & (_bright >= 200)) | ((_chroma < 48) & (_bright < 200) & ~_near_art)
            base = np.where(neutral[..., None], 255.0, C[sub].astype(np.float32))
            out[sub] = (base * (1.0 - a_all[sub])[..., None]).astype(np.uint8)
            zone[sub] = True
            if tbase is not None:
                tbase[sub] = np.where(neutral[..., None], 255, C[sub]).astype(np.uint8)
            ty0 = (pby0 + 12) if pby0 is not None else max(0, cy0 - 150)
            ty1 = ly0 - 4
            tx0, tx1 = px0 + 14, cx1 - 2
            if ty1 - ty0 >= 40 and tx1 - tx0 >= 200:
                tsl = (slice(ty0, ty1), slice(tx0, tx1))
                if int(sum_((a_all[tsl] > 0.5))) >= 300:
                    out[tsl] = (255.0 * (1.0 - a_all[tsl])[..., None]).astype(np.uint8)
                    zone[tsl] = True
                    if tbase is not None:
                        tbase[tsl] = 255
            table_px = int(sum_(zone))
    mark(out, 'English labels and leader lines')
    zone = None

    sign_px = 0
    try:
        _done_sign = []
        chroma_c = max3(C).astype(np.int16) - min3(C).astype(np.int16)
        _raw_w = (ge >= 200).astype(np.uint8)
        for ew in (_raw_w, morph_(_raw_w, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))):
            n_s, lab_s, st_s, _ = components_(ew, connectivity=4)
            for i_s in range(1, n_s):
                bx, by, bw, bh, ar = st_s[i_s]
                if not (45 <= bw <= 100 and 36 <= bh <= 60) or ar < 0.5 * bw * bh:
                    continue
                if any(abs(bx - dx) < 12 and abs(by - dy) < 12 for dx, dy in _done_sign):
                    continue
                _cm = (lab_s[by:by + bh, bx:bx + bw] == i_s).astype(np.uint8)
                _cc, _ = cv2.findContours(_cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not _cc or cv2.contourArea(cv2.convexHull(max(_cc, key=cv2.contourArea))) < 0.9 * bw * bh:
                    continue
                def _sides(g_, thr):
                    x0_, x1_, y0_, y1_ = bx, bx + bw, by, by + bh
                    band = [g_[max(0, y0_ - 3):y0_ + 2, x0_:x1_] < thr, g_[y1_ - 2:y1_ + 3, x0_:x1_] < thr]
                    bandv = [g_[y0_:y1_, max(0, x0_ - 3):x0_ + 2] < thr, g_[y0_:y1_, x1_ - 2:x1_ + 3] < thr]
                    return min([float(mean_(b_.any(axis=0))) for b_ in band] + [float(mean_(b_.any(axis=1))) for b_ in bandv])
                if _sides(ge, 120) < 0.8 or _sides(gc, 130) < 0.6:
                    continue
                ix0, ix1, iy0, iy1 = bx + 2, bx + bw - 2, by + 2, by + bh - 2
                _yb = None
                for _y in range(min(C.shape[0] - 1, by + bh + 8), by + bh - 12, -1):
                    if float(mean_((gc[_y, ix0:ix1] < 130))) > 0.75:
                        _yb = _y
                        break
                if _yb is not None:
                    while _yb > iy0 + 10 and float(mean_((gc[_yb - 1, ix0:ix1] < 130))) > 0.5:
                        _yb -= 1
                    iy1 = _yb
                isl = (slice(iy0, iy1), slice(ix0, ix1))
                cin = C[isl]
                ok = (chroma_c[isl] < 28) & (gc[isl] >= 170)
                dark_c = gc[isl] < 120
                if float(mean_(ok)) < 0.5 or float(mean_((ok | dark_c))) < 0.93:
                    continue
                if int(sum_((alpha[isl] > 0.5))) < 60:
                    continue
                a_s = alpha[isl].copy()
                for _m_ in (a_s[:1], a_s[-1:], a_s[:, :1], a_s[:, -1:]):
                    _m_[...] = 0
                out[isl] = (255.0 * (1.0 - a_s)[..., None]).astype(np.uint8)
                sign_px += int(bw * bh)
                _done_sign.append((bx, by))

    except Exception as exc_:
        fault()
        print("  (sign boards skipped:", exc_, ")")
    mark(out, 'sign boards')
    _raw_w = ew = lab_s = None

    outline_px = 0
    try:
        if accepted_fills:
            _dk = ((gc < 100) & (chroma_c < 45)).astype(np.uint8)
            _nl, _ll, _stl, _ = components_(_dk, connectivity=8)
            _left = np.bincount(_ll[(_dk > 0) & (min3(out) < 140)].ravel(), minlength=_nl).astype(np.float64)
            _bigc = np.zeros(_nl, bool); _bigc[1:] = (_stl[1:, cv2.CC_STAT_AREA] >= 500) & (_left[1:] >= 0.6 * _stl[1:, cv2.CC_STAT_AREA])
            _big = _bigc[_ll]
            _big = (dilate_(_big.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (gc < 215)
            _zone = np.zeros((H, W), np.uint8)
            for _f, _fi in accepted_fills:
                _zone |= (_f > 0).astype(np.uint8)
            _zone = (dilate_(_zone, np.ones((13, 13), np.uint8)) > 0) & ~(erode_(_zone, np.ones((9, 9), np.uint8)) > 0)
            _zin = np.zeros((H, W), np.uint8)
            for _f, _fi in accepted_fills:
                _zin |= (_f > 0).astype(np.uint8)
            _zall = (dilate_(_zin, np.ones((13, 13), np.uint8)) > 0)
            _ext_ids = np.unique(_ll[(_dk > 0) & ~(dilate_(_zin, np.ones((31, 31), np.uint8)) > 0)])
            _ext = np.isin(_ll, _ext_ids[_ext_ids > 0])
            _lost = _big & (_zone | (_zall & _ext)) & (min3(out) >= 225) & ~(dilate_((text_layer > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            if _lost.any():
                out[_lost] = C[_lost]
                _seam = (dilate_(_lost.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (min3(out) >= 225) & (min3(C) < 225) & ~_oldlt & ~(dilate_((text_layer > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                out[_seam] = C[_seam]
                outline_px = int(sum_(_lost))
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (outline restore skipped:", exc_, ")")
    mark(out, 'outline restore')
    _big = _dk = _ext = _ll = _lost = _zall = _zin = _zone = chroma_c = None
    try:
        _zf = np.zeros((H, W), np.uint8)
        for _f, _fi in accepted_fills:
            _zf |= (_f > 0).astype(np.uint8)
        if _zf.any():
            _gci = cv2.cvtColor(C_in, cv2.COLOR_BGR2GRAY)
            _nw = min3(C_in) < 225
            _np9, _lp9, _sp9, _ = components_((_nw & (_zf > 0)).astype(np.uint8), connectivity=8)
            _out9 = dilate_((_nw & (_zf == 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            _ein9 = np.bincount(lab_ink[(_zf > 0) & (lab_ink > 0)], minlength=n_lab).astype(np.float64)
            _art9 = _ein9 < 0.8 * np.maximum(1, st_ink[:, cv2.CC_STAT_AREA]); _art9[0] = False
            _edk9 = dilate_(_art9[lab_ink].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            _epap = (cv2.blur(ge, (9, 9)) >= 236) & ~(dilate_((ge < 190).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
            _chi = chr_in
            for _i in np.unique(_lp9[_out9 & (_lp9 > 0)]):
                _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _sp9[_i]]
                if not (40 <= _a9 <= 6000):
                    continue
                _sl = (slice(max(0, _y9 - 2), _y9 + _h9 + 2), slice(max(0, _x9 - 2), _x9 + _w9 + 2))
                _p9 = _lp9[_sl] == _i
                _d9 = _p9 & (_gci[_sl] < 120)
                _ctr9 = float(sum_((_p9 & (_gci[_sl] < 90) & (_chi[_sl] < 45)))) / max(1, _a9)
                _own9 = _ctr9 >= 0.08 and float(mean_((_chi[_sl][_p9] >= 60))) >= 0.25
                if int(sum_(_d9)) < 12 or (not _own9 and float(mean_(_edk9[_sl][_d9])) < 0.7):
                    continue
                _s9c = _p9 & (_chi[_sl] >= 80)
                if float(mean_(_oldlt[_sl][_p9])) > 0.3:
                    continue
                if _ctr9 < 0.12 and int(sum_(_s9c)) >= 6 and int(sum_(_s9c)) >= 0.12 * _a9 and float(mean_(_epap[_sl][_s9c])) > 0.35:
                    continue
                if float(mean_((out[_sl][_p9].astype(np.int16) - C_in[_sl][_p9]).__abs__().max(axis=1))) < 6:
                    continue
                _p9 = dilate_(_p9.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                out[_sl][_p9] = C_in[_sl][_p9]
                text_layer[_sl][_p9] = 0
                if tracing():
                    say("TIP", "", _x9, _y9, _w9, _h9, _a9)
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (tips skipped:", exc_, ")")
    mark(out, 'letter tips')
    _chi = _edk9 = _epap = _gci = _lp9 = _nw = _oldlt = _out9 = _zf = None

    try:
        if _leave:
            _lv9 = np.zeros((H, W), np.uint8)
            for _v in _leave:
                if id(_v) not in _nolet:
                    _lv9 |= (_v > 0).astype(np.uint8)
            if _lv9.any():
                _lv9 = dilate_(_lv9, np.ones((91, 91), np.uint8)) > 0
                _df9 = (max3(cv2.absdiff(C_in, C)) > 12)
                _n9, _l9, _s9, _ = components_(dilate_((_df9 & _lv9).astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
                for _i in range(1, _n9):
                    _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _s9[_i]]
                    _sl = (slice(_y9, _y9 + _h9), slice(_x9, _x9 + _w9))
                    _p9 = _l9[_sl] == _i
                    if float(mean_(covered[_sl][_p9])) > 0.05 or float(mean_((text_layer[_sl][_p9] > 0.05))) > 0.02:
                        continue
                    out[_sl][_p9] = C_in[_sl][_p9]
                    if tracing():
                        say("UNCLEAN", "", _x9, _y9, _w9, _h9)
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (line restore skipped:", exc_, ")")
    mark(out, 'lines given back')
    _lv9 = None

    try:
        if accepted_fills:
            _zb = np.zeros((H, W), np.uint8)
            for _f, _fi in accepted_fills:
                if min(_fi) >= 250:
                    _zb |= (_f > 0).astype(np.uint8)
            _zb = dilate_(_zb, np.ones((25, 25), np.uint8)) > 0
            _cc9 = chr_in >= 70
            _n9, _l9, _s9, _ = components_((_cc9 & _zb).astype(np.uint8), connectivity=8)
            _df9 = max3(cv2.absdiff(out, C_in)) <= 40
            _still = _cc9 & _df9
            _still2 = _df9 & (chr_in >= 25)
            _gone = ~_still
            for _i in range(1, _n9):
                _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _s9[_i]]
                if not (80 <= _a9 <= 6000):
                    continue
                _sl = (slice(max(0, _y9 - 3), _y9 + _h9 + 3), slice(max(0, _x9 - 3), _x9 + _w9 + 3))
                _p9 = _l9[_sl] == _i
                _g9 = float(mean_(_gone[_sl][_p9]))
                if not (0.6 <= _g9 < 1.0):
                    continue
                _r9 = (dilate_((_p9 & _still[_sl]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & _still2[_sl]
                if int(sum_(_r9)) < 4:
                    continue
                out[_sl][_r9] = 255
                if tracing():
                    say("REMNANT", "", _x9, _y9, _w9, _h9, _a9, round(_g9, 2))
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (remnants skipped:", exc_, ")")
    mark(out, 'coloured remnants')
    _cc9 = _df9 = _gone = _still = _still2 = _zb = None

    try:
        if accepted_fills:
            _ch9 = chr_in
            _n9, _l9, _s9, _ = components_((_ch9 >= 60).astype(np.uint8), connectivity=8)
            _dif9 = max3(cv2.absdiff(out, C_in)) > 60
            _wh9 = min3(C_in) >= 215
            _gl = []
            for _i in range(1, _n9):
                _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _s9[_i]]
                if not (60 <= _a9 <= 9000) or max(_w9, _h9) > 220 or max(_w9, _h9) < 12:
                    continue
                _sl = (slice(max(0, _y9 - 6), _y9 + _h9 + 6), slice(max(0, _x9 - 6), _x9 + _w9 + 6))
                _p9 = (_l9[_sl] == _i).astype(np.uint8)
                _r9 = (dilate_(_p9, np.ones((9, 9), np.uint8)) > 0) & ~(dilate_(_p9, np.ones((5, 5), np.uint8)) > 0)
                _in9 = erode_(_p9, np.ones((3, 3), np.uint8)) > 0
                if not _r9.any() or float(mean_(_wh9[_sl][_r9])) < 0.8 or int(sum_(_in9)) < 15 or float(cv2.cvtColor(C_in[_sl], cv2.COLOR_BGR2GRAY)[_in9].std()) > 16:
                    continue
                _sw = (slice(max(0, _y9 - 24), _y9 + _h9 + 24), slice(max(0, _x9 - 24), _x9 + _w9 + 24))
                _pw = (_l9[_sw] == _i).astype(np.uint8)
                _rw9 = (dilate_(_pw, np.ones((41, 41), np.uint8)) > 0) & ~(dilate_(_pw, np.ones((17, 17), np.uint8)) > 0) & (_ch9[_sw] < 60)
                _mn9 = min3(C_in[_sw])
                _tone = float(mean_(((_mn9 > 110) & (_mn9 < 238))[_rw9])) if _rw9.any() else 0.0
                _gl.append((_i, _x9, _y9, _w9, _h9, _a9, float(mean_(_dif9[_sl][_p9 > 0])), np.median(C_in[_sl][_in9], axis=0), _sl, _p9, _tone))
            for _rn in range(3):
                _hit9 = False
                for _k9, _g in enumerate(_gl):
                    if _g[6] >= 0.6 or _g[10] > 0.12:
                        continue
                    _sib = [q for q in _gl if q[6] >= 0.6 and np.abs(q[7] - _g[7]).max() <= 40 and
                            max(q[1] - _g[1] - _g[3], _g[1] - q[1] - q[3]) <= 0.6 * max(_g[3], _g[4], 40) and max(q[2] - _g[2] - _g[4], _g[2] - q[2] - q[4]) <= 0.6 * max(_g[3], _g[4], 40)]
                    if not _sib or sum(q[5] for q in _sib) < 0.25 * _g[5]:
                        continue
                    _pd = dilate_(_g[9], np.ones((5, 5), np.uint8)) > 0
                    _pd |= (dilate_(_g[9], np.ones((41, 41), np.uint8)) > 0) & (_ch9[_g[8]] >= 40) & ((_l9[_g[8]] == 0) | (_s9[_l9[_g[8]], 4] < 60))
                    _sub = out[_g[8]]; _sc = C_in[_g[8]]
                    _pd &= (_ch9[_g[8]] >= 25) | (min3(_sc) > 120)
                    _pd &= text_layer[_g[8]] <= 0.02
                    _sub[_pd] = 255
                    _bg5 = (slice(max(0, _g[2] - 30), min(H, _g[2] + _g[4] + 30)), slice(max(0, _g[1] - 30), min(W, _g[1] + _g[3] + 30)))
                    _nc5, _lc5 = labels_((min3(C_in[_bg5]) < 246).astype(np.uint8), connectivity=8)
                    _gm5 = _l9[_bg5] == _g[0]
                    _id5 = np.unique(_lc5[_gm5]); _id5 = _id5[_id5 > 0]
                    _zn5 = dilate_(_gm5.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
                    _o5 = out[_bg5]; _tx5 = dilate_((text_layer[_bg5] > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    _ns5, _ls5, _ss5, _ = components_((min3(_o5) < 246).astype(np.uint8), connectivity=8)
                    for _j5 in range(1, _ns5):
                        _m5 = _ls5 == _j5
                        if _ss5[_j5, 4] <= 60 and _zn5[_m5].all() and not _tx5[_m5].any() and (np.isin(_lc5[_m5], _id5).any() or _ss5[_j5, 4] <= 14):
                            _o5[_m5] = 255
                    _zw5 = (dilate_(_gm5.astype(np.uint8), np.ones((57, 57), np.uint8)) > 0) | (dilate_(np.isin(_l9[_bg5], [q[0] for q in _sib]).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
                    _ns5, _ls5, _ss5, _ = components_((min3(_o5) < 222).astype(np.uint8), connectivity=8)
                    for _j5 in range(1, _ns5):
                        _m5 = _ls5 == _j5
                        if _ss5[_j5, 4] <= 24 and _zw5[_m5].all() and not _tx5[_m5].any() and int((_o5[_m5].max(axis=1).astype(np.int16) - _o5[_m5].min(axis=1)).max()) >= 25:
                            _m5 = (dilate_(_m5.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (min3(_o5) >= 60) | _m5
                            _o5[_m5 & ~_tx5] = 255
                    _f5 = _zn5 & (min3(_o5) >= 222) & ~_tx5 & (erode_((min3(_o5) >= 222).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                    _o5[_f5] = 255
                    _dk9 = (max3(_sc) < 90) & ~_pd
                    for _ax in (0, 1):
                        _D = _dk9 if _ax == 0 else _dk9.T; _Q = _pd if _ax == 0 else _pd.T
                        for _r in range(_D.shape[0]):
                            _q = nonzero_(_Q[_r])[0]
                            if not len(_q):
                                continue
                            _d = nonzero_(_D[_r])[0]
                            _lf, _rt = _d[_d < _q[0]], _d[_d > _q[-1]]
                            if len(_lf) >= 4 and len(_rt) >= 4 and _q[0] - _lf[-1] <= 4 and _rt[0] - _q[-1] <= 4 and len(_q) <= 60:
                                _col = np.median(np.concatenate([(_sc[_r] if _ax == 0 else _sc[:, _r])[_lf[-4:]], (_sc[_r] if _ax == 0 else _sc[:, _r])[_rt[:4]]]), axis=0)
                                if _ax == 0:
                                    _sub[_r, _lf[-1]:_rt[0] + 1] = _col
                                else:
                                    _sub[_lf[-1]:_rt[0] + 1, _r] = _col
                    _gl[_k9] = _g[:6] + (1.0,) + _g[7:]; _hit9 = True
                    if tracing():
                        say("KANA", "", _g[1:6], round(_g[6], 2), len(_sib))
                if not _hit9:
                    break
            _off = [q for q in _gl if q[6] < 0.3 and q[10] > 0.12]
            if tracing():
                for q in _off:
                    say("KANAOFF", "", q[1:6], round(q[10], 2))
            for _g in _gl:
                if _g[6] < 0.6 or not _off:
                    continue
                _chain = [_g]; _grew = True
                while _grew:
                    _grew = False
                    for q in _off:
                        if any(q is c_ for c_ in _chain):
                            continue
                        if any(np.abs(q[7] - c_[7]).max() <= 40 and max(q[1] - c_[1] - c_[3], c_[1] - q[1] - q[3]) <= 0.4 * max(c_[3], c_[4], 30) and max(q[2] - c_[2] - c_[4], c_[2] - q[2] - q[4]) <= 0.6 * max(c_[3], c_[4], 30) for c_ in _chain):
                            _chain.append(q); _grew = True
                if sum(q[5] for q in _chain[1:]) < 1.5 * _g[5]:
                    continue
                for _f, _fi in accepted_fills:
                    _ff = _f > 0
                    if int(sum_(_ff)) < 60000 and float(mean_(_ff[_g[8]][_g[9] > 0])) > 0.6 and sum(1 for q in _gl if q[6] >= 0.6 and float(mean_(_ff[q[8]][q[9] > 0])) > 0.6) <= 2:
                        _fd = dilate_(_f.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                        out[_fd] = C_in[_fd]; text_layer[_fd] = 0
                        if tracing():
                            say("KANABACK", "", _g[1:6], len(_chain))
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (left-over letters skipped:", exc_, ")")
    mark(out, 'left-over letters')
    _ch9 = _dif9 = _l9 = _wh9 = chr_in = None

    try:
        if accepted_fills:
            _tz = np.zeros((H, W), np.uint8)
            for _f, _fi in accepted_fills:
                _tz |= (_f > 0).astype(np.uint8)
            _tl_m = ((text_layer > 0.3) & (_tz > 0)).astype(np.uint8)
            _nt, _lt_, _stt, _ = components_(_tl_m, connectivity=8)
            _big_t = np.zeros((H, W), np.uint8)
            _bigids = [i for i in range(1, _nt) if _stt[i, cv2.CC_STAT_AREA] >= 150]
            if _bigids:
                _big_t[np.isin(_lt_, _bigids)] = 1
                _near_big, _dd9 = dilate_(_big_t, np.ones((141, 141), np.uint8)) > 0, None
                for i in range(1, _nt):
                    a_ = int(_stt[i, cv2.CC_STAT_AREA]); w_ = int(_stt[i, cv2.CC_STAT_WIDTH]); h_ = int(_stt[i, cv2.CC_STAT_HEIGHT])
                    if a_ >= 150 or a_ < 6:
                        continue
                    if max(w_, h_) < 2.0 * min(w_, h_) or max(w_, h_) > 60:
                        continue
                    _cm = _lt_ == i
                    if _dd9 is None:
                        _dd9 = dilate_(_big_t, np.ones((101, 101), np.uint8)) > 0
                    if _dd9[_cm].any():
                        continue
                    _yc9, _xc9 = int(_stt[i, 1]) + h_ // 2, int(_stt[i, 0]) + w_ // 2
                    if any(_f[_yc9, _xc9] > 0 and int(sum_((_f > 0))) < 20000 and not (_big_t[_f > 0]).any() for _f, _fi in accepted_fills):
                        continue
                    _m3 = dilate_(_cm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    out[_m3] = C[_m3]
                    text_layer[_m3] = 0
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (stray scraps skipped:", exc_, ")")
    mark(out, 'stray scraps')
    _big_t = _cm = _dd9 = _lt_ = _near_big = _tl_m = _tz = None

    halo_px = 0
    if dark_boxes:
        try:
            _prot = np.zeros((H, W), bool)
            for _f, _fi in accepted_fills:
                _prot |= _f > 0
            for _v in _leave:
                _prot |= dilate_((_v > 0).astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
            _b8 = out.copy()
            halo_px = halo_labels(out, C_in, Ew, _prot, text_hits)
            mark(out, 'halo_labels')
            far_from_words(out, _b8, text_hits)
            mark(out, 'far_from_words')
            _lab_px |= (max3(cv2.absdiff(out, _b8)) > 0) & (max3(cv2.absdiff(out, C_in)) > 0)
            del _b8
        except Exception as exc_:  # noqa: BLE001
            fault()
            print("  (panel labels skipped:", exc_, ")")
        try:
            halo_px += empty_panel_text(out, C_in, Ew)
            mark(out, 'empty_panel_text')
        except Exception as exc_:  # noqa: BLE001
            fault()
            print("  (empty panel text skipped:", exc_, ")")
    _prot = None

    try:
        small_signs(out, C_in, (_c[0] for _c in c_cands), [_f for _f, _fi in accepted_fills], alpha, st_ink, lab_ink, text_layer)
        mark(out, 'small_signs')
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (small signs skipped:", exc_, ")")
    _f = accepted_fills = None
    try:
        divided_signs(out, C_in, (_c[0] for _c in c_cands), alpha, st_ink, lab_ink, text_layer)
        mark(out, 'divided_signs')
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (ruled signs skipped:", exc_, ")")
    c_cands = None
    burst_n = 0
    try:
        _b7 = out.copy()
        burst_n = burst_bubbles(out, C, ge, gc, ink_hard, alpha, st_ink, lab_ink, n_lab, protect=None, only=_burst_masks) if _burst_masks else 0
        mark(out, 'burst_bubbles')
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (soft-edged bubbles skipped:", exc_, ")")
    if tint_list:
        try:
            burst_n += burst_bubbles(out, C, ge, gc, ink_hard, alpha, st_ink, lab_ink, n_lab, protect=None, tint_list=tint_list)
            mark(out, 'burst_bubbles')
        except Exception as exc_:  # noqa: BLE001
            fault()
            print("  (pale-tint bubbles skipped:", exc_, ")")
    try:
        _g7 = morph_((max3(cv2.absdiff(out, _b7)) > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)) > 0
        _wd9 = _g7 & (min3(out) < 215) if burst_n else None
        del _b7
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (soft-edged bubbles, last step skipped:", exc_, ")")
    _g7 = None
    dark_n = 0
    if dark_boxes:
        try:
            _b8 = out.copy()
            dark_n = dark_bubbles(out, C, ge, gc, skip_mask=covered)
            mark(out, 'dark_bubbles')
            far_from_words(out, _b8, text_hits)
            mark(out, 'far_from_words')
            del _b8
        except Exception as exc_:  # noqa: BLE001
            fault()
            print("  (dark bubbles skipped:", exc_, ")")
    covered = None
    second_n, second_left = 0, []
    if text_hits:
        try:
            _placed = set()
            for _i in _used_ids:
                _ly9, _lx9 = int(st_ink[_i, 1] + st_ink[_i, 3] // 2), int(st_ink[_i, 0] + st_ink[_i, 2] // 2)
                if not any((_v[max(0, _ly9 - 14):_ly9 + 15, max(0, _lx9 - 14):_lx9 + 15] > 0).any() for _v in _leave):
                    _placed.add(int(_i))
            drawn_twice(out, C_in, text_hits, text_layer)
            mark(out, 'drawn_twice')
            lab_ink, st_ink = cut_loose(ge, st_ink, lab_ink, C_in, text_hits)
            second_n, second_left = second_look(out, C_in, text_hits, alpha, ge, st_ink, lab_ink, text_layer, _placed)
            mark(out, 'second_look')
        except Exception as exc_:  # noqa: BLE001
            fault()
            print("  (second look skipped:", exc_, ")")
    try:
        _k9 = np.ones((5, 5), np.uint8)
        for _c in cleaned_pre:
            _x, _y, _w, _h = _c["bbox"]
            _sl = (slice(_y, _y + _h), slice(_x, _x + _w))
            _in = cv2.cvtColor(C_in[_sl], cv2.COLOR_BGR2GRAY)
            _ci, _ei = (_in < 150) & _c["mask"], (ge[_sl] < 150) & _c["mask"]
            _ar9 = _w * _h
            _boxed9 = any(_q[0] == "bubble" and _q[1] >= 0.3 and max(0, min(_x + _w, _q[2] + _q[4]) - max(_x, _q[2])) * max(0, min(_y + _h, _q[3] + _q[5]) - max(_y, _q[3])) >= 0.6 * _ar9 for _q in text_hits or [])
            if text_hits and not _boxed9 and _ar9 > 0.02 * H * W:
                _far = dilate_((text_layer[_sl] > 0.3).astype(np.uint8), np.ones((61, 61), np.uint8)) == 0
                for _q in text_hits:
                    if _q[0] in ("text", "bubble") and _q[1] >= 0.3:
                        _far[max(0, _q[3] - 6 - _y):max(0, _q[3] + _q[5] + 6 - _y), max(0, _q[2] - 6 - _x):max(0, _q[2] + _q[4] + 6 - _x)] = False
                _nq, _lq = labels_(dilate_(_c["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
                _kq = np.unique(_lq[~_far])
                _t9 = (_lq > 0) & ~np.isin(_lq, _kq)
                out[_sl][_t9] = C_in[_sl][_t9]
            if sum_(_ci) < 30 or sum_(_ei) < 30:
                continue
            _cd, _ed = dilate_(_ci.astype(np.uint8), _k9) > 0, dilate_(_ei.astype(np.uint8), _k9) > 0
            _nq, _lq, _sq, _ = components_(dilate_(_c["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
            for _q in range(1, _nq):
                _q0 = (slice(_sq[_q, 1], _sq[_q, 1] + _sq[_q, 3]), slice(_sq[_q, 0], _sq[_q, 0] + _sq[_q, 2]))
                _qm = _lq[_q0] == _q
                _qc, _qe = _ci[_q0] & _qm, _ei[_q0] & _qm
                if sum_(_qc) < 12 or sum_(_qe) < 8:
                    continue
                if float(mean_(_ed[_q0][_qc])) > 0.85 and float(mean_(_cd[_q0][_qe])) > 0.85:
                    _y0, _x0 = _y + _q0[0].start, _x + _q0[1].start
                    if (text_layer[max(0, _y0 - 14):_y + _q0[0].stop + 14, max(0, _x0 - 14):_x + _q0[1].stop + 14] > 0.3).any():
                        continue
                    _t9 = _qm & (text_layer[_sl][_q0] <= 0.004)
                    out[_sl][_q0][_t9] = C_in[_sl][_q0][_t9]
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (check for wiped drawings skipped:", exc_, ")")
    mark(out, 'check for wiped drawings')
    _sure, _made = None, []
    try:
        _rn, _rb, _made = rescue_bubbles(out, C_in, C_det, Ew, ge, alpha, st_ink, lab_ink, text_layer, hits=text_hits, white_thr=white_thr)
        mark(out, 'rescue_bubbles')
        second_n += _rn
        second_left = list(second_left) + _rb
        _b9 = out.copy()
        _rn, _rb = dark_words(out, C_in, text_hits, ge, text_layer)
        mark(out, 'dark_words')
        second_n += _rn
        second_left += _rb
        _pp9 = pale_panels(out, C_in, text_hits, ge, alpha, st_ink, lab_ink, text_layer)
        mark(out, 'pale_panels')
        _pp9 += paper_blocks(out, C_in, text_hits, ge, alpha, text_layer)
        mark(out, 'paper_blocks')
        second_n += len(_pp9)
        second_left = [q for q in second_left if not any(d[0] <= q[0] + q[2] / 2 <= d[2] and d[1] <= q[1] + q[3] / 2 <= d[3] for d in _pp9)]
        _rn, _rb = pale_words(out, C_in, [q for q in text_hits if not any(d[0] <= q[2] + q[4] / 2 <= d[2] and d[1] <= q[3] + q[5] / 2 <= d[3] for d in _pp9)] if _pp9 else text_hits, ge, alpha, st_ink, lab_ink, text_layer)
        mark(out, 'pale_words')
        second_n += _rn
        second_left += _rb
        _sure = (max3(cv2.absdiff(out, _b9)) > 0)
        _lab_px |= _sure
        del _b9
        _nz9, _, _sz9, _ = components_(dilate_(_sure.astype(np.uint8), np.ones((25, 25), np.uint8)), connectivity=8)
        _made = list(_made) + [tuple(int(v) for v in q[:4]) for q in _sz9[1:] if q[4] > 2000]
        _rn, _rb = finder_bubbles(out, C_in, text_hits, ge, alpha, st_ink, lab_ink, text_layer, _made)
        mark(out, 'finder_bubbles')
        second_n += _rn
        second_left += _rb
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (last look at the bubbles skipped:", exc_, ")")
    Ew = None
    try:
        _bx, _kp9 = [], np.zeros((H, W), bool)
        for _q0 in _bubble_candidates(C_det, white_thr, packed=True)._it:
            if _q0[4] > 0.045 * H * W:
                continue
            _c = _Packed(H, W)._full(_q0)
            _r9 = rect_(_c[0])
            _q9 = (slice(max(0, _r9[1] - 6), _r9[1] + _r9[3] + 6), slice(max(0, _r9[0] - 6), _r9[0] + _r9[2] + 6))
            _g9 = (dilate_(_c[0][_q9], np.ones((9, 9), np.uint8)) > 0) & (_c[0][_q9] == 0)
            if _g9.any() and float(mean_((gc[_q9][_g9] < 120))) < 0.45:
                continue
            _bx.append((*_r9, int(_c[2])))
        for _k9, _p9, _x9, _y9, _w9, _h9 in text_hits or []:
            if _k9 == "text" and any(q[0] == "sfx" and q[1] > _p9 and max(0, min(_x9 + _w9, q[2] + q[4]) - max(_x9, q[2])) * max(0, min(_y9 + _h9, q[3] + q[5]) - max(_y9, q[3])) > 0.5 * _w9 * _h9 for q in text_hits):
                continue
            if _k9 == "bubble" and _p9 >= 0.3 or _k9 == "text" and _p9 >= 0.5:
                _kp9[max(0, _y9):_y9 + _h9, max(0, _x9):_x9 + _w9] = True
        leave_sfx(out, C_in, text_hits, text_layer, _bx, _kp9)
        mark(out, 'leave_sfx')
        give_back_art(out, C_in, text_hits, ge, text_layer, placed=_lab_px)
        mark(out, 'give_back_art')
        give_back_colour(out, C_in, text_hits, text_layer, _lab_px)
        mark(out, 'give_back_colour')
        clear_remnants(out, C_in, text_hits, text_layer, _wd9)
        mark(out, 'clear_remnants')
        add_bits(out, text_hits, ge, alpha, st_ink, lab_ink, text_layer)
        mark(out, 'add_bits')
        second_left = list(second_left) + drop_half_words(out, C_in, text_hits, text_layer, st_ink, lab_ink, ge, _sure)
        mark(out, 'drop_half_words')
        _cb9 = out.copy()
        if table_cells(out, C_in, ge, alpha, text_layer):
            _lab_px |= any3((out != _cb9))
        _cb9 = out.copy()
        _bd9 = board_cells(out, C_in, text_hits, ge, text_layer)
        mark(out, 'board_cells')
        for _q9 in _bd9:
            _lab_px[max(0, _q9[1] - 40):_q9[3] + 40, max(0, _q9[0] - 90):_q9[2] + 90] |= any3((out != C_in))[max(0, _q9[1] - 40):_q9[3] + 40, max(0, _q9[0] - 90):_q9[2] + 90]
        del _cb9
        second_left += undo_partial(out, C_in, text_hits, text_layer, _lab_px, _bx, ge, _made)
        mark(out, 'undo_partial')
        _wb9 = whole_bubbles(out, C_in, text_hits, ge)
        mark(out, 'whole_bubbles')
        second_n += len(_wb9)
        second_left = [q for q in second_left if not any(d[0] - 8 <= q[0] + q[2] / 2 <= d[0] + d[2] + 8 and d[1] - 8 <= q[1] + q[3] / 2 <= d[1] + d[3] + 8 for d in _wb9)]
        _wl9, _wr9 = [], []
        for _nm9 in ("rest", "letters", "labels", "mixture", "difference"):
            _cb9 = out.copy()
            try:
                if _nm9 == "rest":
                    no_mixture(out, C_in, text_hits, ge, undo=False)
                elif _nm9 == "letters":
                    fill_letters(out, C_in, ge, text_hits)
                elif _nm9 == "labels":
                    _wl9, _wr9 = whole_labels(out, C_in, text_hits, ge)
                elif _nm9 == "mixture":
                    _wr9 = list(_wr9) + no_mixture(out, C_in, text_hits, ge)
                else:
                    _df9 = by_difference(out, C_in, text_hits, ge)
                    _wl9 = list(_wl9) + _df9
                    _wr9 = [q for q in _wr9 if not any(d[0] - 8 <= q[0] + q[2] / 2 <= d[0] + d[2] + 8 and d[1] - 8 <= q[1] + q[3] / 2 <= d[1] + d[3] + 8 for d in _df9)]
                mark(out, "whole words: " + _nm9)
            except Exception:  # noqa: BLE001
                fault()
                out[...] = _cb9
        del _cb9
        second_n += len(_wl9)
        _wb9 = list(_wb9) + list(_wl9)
        second_left = [q for q in second_left if not any(d[0] - 8 <= q[0] + q[2] / 2 <= d[0] + d[2] + 8 and d[1] - 8 <= q[1] + q[3] / 2 <= d[1] + d[3] + 8 for d in _wl9)] + list(_wr9)
        try:
            second_left = still_left(out, C_in, ge, second_left)
        except Exception:  # noqa: BLE001
            fault()
        if auto_centre:
            settle_words(out, C_in, keep=[] if centre_all else [(h["x"] + h["dx"], h["y"] + h["dy"]) for h in _hand9], fresh=_wb9, hits=text_hits)
            mark(out, 'settle_words')
        _cb9 = out.copy()
        try:
            give_back_ground(out, C_in, text_hits)
            mark(out, 'give_back_ground')
        except Exception:  # noqa: BLE001
            fault()
            out[...] = _cb9
        _cb9[...] = out
        _sl9 = list(second_left)
        try:
            _oc9, _no9 = one_colour(out, C_in, ge, [q for q in second_left], text_hits)
            for _q9 in _no9:
                say("ONE COLOUR no", _q9)
            for d in _oc9:
                say("ONE COLOUR yes", d[:8])
                second_left = [q for q in second_left if not (d[0] - 8 <= q[0] + q[2] / 2 <= d[0] + d[2] + 8 and d[1] - 8 <= q[1] + q[3] / 2 <= d[1] + d[3] + 8)]
                second_left.append((*d[4:8], d[11] if len(d) > 11 else NOW_ENGLISH))
            second_n += len(_oc9)
            mark(out, 'one_colour')
            for d in _oc9:
                if len(d) > 11:
                    _EDGES.setdefault("w", np.zeros(ge.shape, bool))[max(0, min(d[1], d[5]) - 12):max(d[1] + d[3], d[5] + d[7]) + 12, max(0, min(d[0], d[4]) - 12):max(d[0] + d[2], d[4] + d[6]) + 12] = True
            say("WHITE EDGES", white_edges(out, C_in, ge, _oc9))
            mark(out, 'white_edges')
        except Exception:  # noqa: BLE001
            fault()
            out[...], second_left = _cb9, _sl9
        del _cb9
    except Exception as exc_:  # noqa: BLE001
        fault()
        print("  (sound-effect check skipped:", exc_, ")")
    trace_spots(out, C_in, text_hits, text_layer, skipped)
    C_det = _c = _kp9 = _lab_px = _sure = alpha = gc = ge = text_layer = None
    _PAGE.clear()
    report = {"second_look": second_n, "text_left": second_left, "dark_bubbles": dark_n, "burst_bubbles": burst_n, "accepted": len(accepted), "skipped": skipped, "unplaced_english": unplaced, "clipped": clipped, "cleaned_first": len(cleaned_pre),
              "margin_text_px": margin_px, "free_text_px": free_px, "reunited_px": reunited_px, "eguided_px": eguided_px, "dark_box_px": dark_box_px, "label_px": label_px, "panel_px": panel_px, "table_px": table_px, "halo_labels": halo_px, "leftover_bits": leftover_n, "centre": centre_stats, "text_blocks": blocks_out, "nudges_applied": nudges_applied, "_state": state, "_psd": psd_data, "bubbles": accepted}
    return out, report


def small_ink(path) -> np.ndarray:
    img = imread(path)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t = cv2.resize(g, (64, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (255.0 - cv2.GaussianBlur(t, (0, 0), 1.2)).astype(np.float32), img.shape[1] / img.shape[0]


def _norm(t: np.ndarray) -> np.ndarray:
    t = t - mean_(t)
    return (t / (np.linalg.norm(t) + 1e-6)).ravel()


def load_thumbs(paths: list[Path], cache: Path, workers: int):
    store = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        store = z["store"].item()
    todo = [p for p in paths if (str(p), p.stat().st_mtime) not in store]
    if todo:
        print(f"  reading {len(todo)} page thumbnails ...")
        with ProcessPoolExecutor(workers, initializer=_worker_init) as ex:
            for p, r in zip(todo, ex.map(small_ink, todo, chunksize=8)):
                store[(str(p), p.stat().st_mtime)] = r
        np.savez_compressed(cache, store=np.array(store, dtype=object))
    return [store[(str(p), p.stat().st_mtime)] for p in paths]


_G: dict = {}


def _verify(job):
    """Which of the English pages `cands` this colour page is. The first `n_sure` of them are where the page order points: when one of those fits, no other is looked at."""
    cpath, cands, is_spread = job[:3]
    n_sure = job[3] if len(job) > 3 else 0
    C = imread(cpath)
    gc = cv2.cvtColor(C, cv2.COLOR_BGR2GRAY)
    best, score = None, {}
    pics: dict = {}

    def grey(cand):
        if cand not in pics:
            imgs = [imread(p) for p in cand]
            pics[cand] = cv2.cvtColor(join_spread(imgs[0], imgs[1]) if len(imgs) == 2 else imgs[0], cv2.COLOR_BGR2GRAY)
        return pics[cand]
    small = lambda cand: register(sift_feats(grey(cand), 800), sift_feats(gc, 800))
    large = lambda cand: register(sift_feats(grey(cand)), sift_feats(gc))
    blur = lambda cand: register_gray(grey(cand), gc)

    def look(some, sure: bool) -> bool:
        """Compares with these pages: small first, then larger, then blurred, each only when nothing has settled it before. True when the search is over."""
        nonlocal best
        for way in (small, large, blur):
            for cand in some:
                r = way(cand)
                score[cand] = max(score.get(cand, 0), int(r[1]) if r else 0)
                if r and (best is None or r[1] > best[1][1]):
                    best = (cand, r, way is blur, _SHARE[0])
                if len(cand) == 2 and sure and way is small:
                    continue
                if r and (r[1] >= 150 or sure and r[1] >= (40 if way is blur else 60) and r[2] <= 1.0):
                    return True
            if best is not None and best[1][1] >= (150 if sure else 60):
                return best[1][1] >= 150
        return False
    if not (n_sure and look(cands[:n_sure], True)):
        near, best = best, None
        look(cands[n_sure:], False)
        if near is not None and (best is None or best[1][1] < max(100, 2.5 * near[1][1])):
            best = near
    if best is None:
        return cpath, None
    cand, (M, n, err), blurred, share = best
    if gc.shape[1] <= gc.shape[0] and (share < 0.8 or n < 100):
        g = grey(cand)
        ways = [(M, n, err), large(cand), register(sift_feats(g, 800), sift_feats(gc, 800), 0.85), register(sift_feats(g), sift_feats(gc), 0.85)]
        if max(page_likeness(gc, g, w[0]) for w in ways if w) < 0.64:
            ways += [register(sift_feats(cv2.GaussianBlur(g, (0, 0), q)), sift_feats(cv2.GaussianBlur(gc, (0, 0), q))) for q in (3, 5, 8)]
        ways = [(page_likeness(gc, g, w[0]) - 0.003 * bool(k), -k, w) for k, w in enumerate(ways) if w and w[1] >= 25]
        k, w = max(ways)[1:]
        if k:
            M, err, n = w[0], w[2], max(n, w[1])
            blurred = k <= -4
    return cpath, {"english": [str(p) for p in cand], "inliers": n, "err": round(err, 2), "M": M.tolist(), "blurred": blurred,
                   "tried": [("+".join(Path(p).stem for p in c), n_) for c, n_ in score.items()]}


def _in_order(pairs: list) -> list:
    """The longest run of (colour place, English place) in which both only go up: a page matched somewhere else entirely drops out."""
    if not pairs:
        return []
    n = len(pairs)
    best, prev = [1] * n, [-1] * n
    for i in range(n):
        for j in range(i):
            if pairs[j][1] < pairs[i][1] and pairs[i][1] - pairs[j][1] <= 2 * (pairs[i][0] - pairs[j][0]) + 6 and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    i = max(range(n), key=lambda k: best[k])
    out = []
    while i >= 0:
        out.append(pairs[i])
        i = prev[i]
    return out[::-1]


def _expected(i: int, known: list) -> list:
    """The English places the page order points to for colour page i, likeliest first. known: [(colour place, English place)] in order."""
    lo = [q for q in known if q[0] < i][-1:]
    hi = [q for q in known if q[0] > i][:1]
    g = [lo[0][1] + (i - lo[0][0])] if lo else []
    h = [hi[0][1] - (hi[0][0] - i)] if hi else []
    if g and h:
        a, b = min(g[0], h[0]), max(g[0], h[0])
        near = g if i - lo[0][0] <= hi[0][0] - i else h
        out = near + [x for x in range(a, b + 1)] if b - a <= 6 else g + h
    else:
        out = g or h
    return list(dict.fromkeys(out))


def page_likeness(gc: np.ndarray, ge: np.ndarray, M) -> float:
    """How alike two grey pages are over their whole surface when the English one is laid on the colour one (1 = the same). Matching points alone can be fooled: the pages of a series made
    from one template (profiles, fact sheets) share their frame, and the frame has most of the points."""
    h = 600
    k = h / gc.shape[0]
    w = max(8, int(gc.shape[1] * k))
    f = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5) - cv2.GaussianBlur(x, (0, 0), 12)
    a = f(cv2.warpAffine(ge, np.array(M, float) * k, (w, h), flags=cv2.INTER_AREA, borderValue=255).astype(np.float32))
    b = f(cv2.resize(gc, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32))
    return float(sum_((a * b)) / max(1e-6, np.sqrt(float(sum_((a * a))) * float(sum_((b * b))))))


def _settle(job):
    """A doubtful match looked at again: of the pages that come into question (the one found, and those the page order points to) the one that really looks the same, in the place where it does."""
    cpath, cands, now = job
    gc = cv2.cvtColor(imread(cpath), cv2.COLOR_BGR2GRAY)
    best, base = None, -1.0
    for cand in cands:
        imgs = [imread(q) for q in cand]
        ge = cv2.cvtColor(join_spread(imgs[0], imgs[1]) if len(imgs) == 2 else imgs[0], cv2.COLOR_BGR2GRAY)
        mine = bool(now) and [str(q) for q in cand] == now["english"]
        tries = [(np.array(now["M"], float), now["inliers"], now["err"])] if mine else []
        if mine:
            base = page_likeness(gc, ge, now["M"])
        r = register_gray(ge, gc)
        tries += [r] if r else []
        r = register(sift_feats(ge), sift_feats(gc), 0.85)
        tries += [r] if r else []
        if max([page_likeness(gc, ge, t[0]) for t in tries] or [0.0]) < 0.55 and abs(ge.shape[1] / ge.shape[0] - gc.shape[1] / gc.shape[0]) < 0.12:
            try:
                h = 600
                f = lambda x: cv2.GaussianBlur(x, (0, 0), 2) - cv2.GaussianBlur(x, (0, 0), 15)
                a, b = (f(cv2.resize(q, (max(8, int(q.shape[1] * h / q.shape[0])), h), interpolation=cv2.INTER_AREA).astype(np.float32)) for q in (gc, ge))
                _, W_ = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, (3, 200, 1e-6), None, 5)
                iv = cv2.invertAffineTransform(W_)
                kc, ke = gc.shape[0] / h, ge.shape[0] / h
                sc = 0.5 * (np.hypot(iv[0, 0], iv[1, 0]) + np.hypot(iv[0, 1], iv[1, 1])) * kc / ke
                an = np.arctan2(iv[1, 0] - iv[0, 1], iv[0, 0] + iv[1, 1])
                M = np.array([[sc * np.cos(an), -sc * np.sin(an), iv[0, 2] * kc], [sc * np.sin(an), sc * np.cos(an), iv[1, 2] * kc]])
                tries.append((M, 40, 1.0))
            except cv2.error:
                pass
        for M, n, err in tries:
            v = page_likeness(gc, ge, M)
            if best is None or v > best[0]:
                best = (v, cand, M, n, err)
    if best is None or best[0] < max(0.4, base + 0.05):
        return cpath, None
    return cpath, {"english": [str(q) for q in best[1]], "inliers": int(best[3]), "err": round(float(best[4]), 2), "M": np.array(best[2]).tolist(), "blurred": True, "like": round(best[0], 3)}


def _match_ok(r, min_inliers: int) -> bool:
    """A match is trusted with enough agreeing points. The blur fallback finds fewer points by nature, so it is
    trusted at a lower count as long as they agree to within a pixel."""
    if not r:
        return False
    if r["inliers"] >= min_inliers or r.get("like", 0) >= 0.55:
        return True
    return bool(r.get("blurred")) and r["inliers"] >= 25 and (r.get("err") or 9) <= 1.0


def _file_sig(paths) -> str:
    """Size and modified time of the page files, so a finished matching can be reused when none of them changed."""
    out = []
    for q in paths:
        try:
            st = Path(q).stat()
            out.append(f"{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            out.append("?")
    return "|".join(out)


def cmd_match(a) -> list[dict]:
    cfolders = collect_folders(a.color, a.color_glob)
    efolders = collect_folders(a.english, a.english_glob)
    if not cfolders or not efolders:
        sys.exit("No colour or English folders found - check --color/--english and the globs.")
    cpages = [p for f in cfolders for p in pages_in(f)]
    epages = [p for f in efolders for p in pages_in(f)]
    print(f"colour: {len(cfolders)} folders / {len(cpages)} pages   english: {len(efolders)} folders / {len(epages)} pages")
    out_dir = Path(a.out) if a.out else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_run(out_dir, "match")
    mp = Path(a.map) if getattr(a, "map", None) else work_dir(out_dir) / "matches.json"
    try:
        old_rows = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None
        if old_rows and [r["color"] for r in old_rows] == [str(p) for p in cpages] and \
                all(r.get("sig") == _file_sig([r["color"], *r["english"]]) and r.get("sig") for r in old_rows):
            c = {s_: sum(r["status"] == s_ for r in old_rows) for s_ in ("ok", "weak", "none")}
            print(f"matches reused from the last run (no page file changed)   ok={c['ok']} weak={c['weak']} none={c['none']}")
            return old_rows
    except Exception:
        fault()
        pass
    cache = work_dir(out_dir) / "thumbs_cache.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    ct = load_thumbs(cpages, cache, a.workers)
    et = load_thumbs(epages, cache, a.workers)

    s_idx = list(range(len(epages)))
    s_mat = np.stack([_norm(t[0]) for t in et])
    p_idx, p_rows = [], []
    for i in range(len(epages) - 1):
        if epages[i].parent == epages[i + 1].parent:
            p_idx.append(i)
            p_rows.append(_norm(np.hstack([et[i + 1][0], et[i][0]])))
    p_mat = np.stack(p_rows) if p_rows else np.zeros((0, 128 * 96), np.float32)

    l_idx = [i for i, t in enumerate(et) if t[1] > 0.95]
    l_mat = np.stack([_norm(et[i][0]) for i in l_idx]) if l_idx else np.zeros((0, 64 * 96), np.float32)

    place = {p: i for i, p in enumerate(epages)}
    wide_e = {i for i, t in enumerate(et) if t[1] > 0.95}
    at_c = {p: i for i, p in enumerate(cpages)}

    def alike(ci: int) -> list:
        """The English pages that look most like this one, from the whole set."""
        cp, (t, aspect) = cpages[ci], ct[ci]
        if aspect > 0.95:
            g = cv2.cvtColor(imread(cp), cv2.COLOR_BGR2GRAY)
            tt = 255.0 - cv2.GaussianBlur(cv2.resize(g, (128, 96), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 1.2)
            cands = []
            if len(p_idx):
                sc = p_mat @ _norm(tt)
                cands += [(float(sc[j]), (epages[p_idx[j]], epages[p_idx[j] + 1])) for j in np.argsort(-sc)[: a.shortlist]]
            if len(l_idx):
                sc = l_mat @ _norm(cv2.resize(tt, (64, 96), interpolation=cv2.INTER_AREA))
                cands += [(float(sc[j]), (epages[l_idx[j]],)) for j in np.argsort(-sc)[: a.shortlist]]
            cands.sort(key=lambda x: -x[0])
            return [c for _, c in cands[: a.shortlist]]
        sc = s_mat @ _norm(t)
        return [(epages[j],) for j in np.argsort(-sc)[: a.shortlist]]

    def by_order(cp, i: int, known: list) -> list:
        """The pages the order of the volume points to."""
        out = []
        for g in _expected(i, known):
            if not 0 <= g < len(epages):
                continue
            if ct[at_c[cp]][1] > 0.95 and g not in wide_e:
                for q in (g, g - 1):
                    if 0 <= q < len(epages) - 1 and epages[q].parent == epages[q + 1].parent and q not in wide_e and q + 1 not in wide_e:
                        out.append((epages[q], epages[q + 1]))
            else:
                out.append((epages[g],))
        return list(dict.fromkeys(out))

    results, t0, n_done = {}, time.time(), 0

    def known_in(fp: list) -> list:
        k = [(i, place[Path(results[p]["english"][0])]) for i, p in enumerate(fp) if results.get(p) and results[p]["inliers"] >= 100]
        return _in_order(k)

    def verify(ex, jobs: list) -> None:
        nonlocal n_done
        for cp, res in ex.map(_verify, jobs, chunksize=1):
            if res and (not results.get(cp) or res["inliers"] > results[cp]["inliers"]):
                results[cp] = res
            results.setdefault(cp, None)
            n_done += 1
            if n_done % 25 == 0 or n_done == len(cpages):
                print(f"    {min(n_done, len(cpages))}/{len(cpages)}  ({time.time() - t0:.0f}s)", flush=True)

    print(f"  verifying {len(cpages)} pages with SIFT ...")
    with ProcessPoolExecutor(a.workers, initializer=_worker_init) as ex:
        folds = [pages_in(f) for f in cfolders]
        first = []
        for fp in folds:
            n = min(len(fp), max(5, len(fp) // 16))
            first += [fp[int((q + 0.5) * len(fp) / n)] for q in range(n)] if len(fp) > 8 else fp
        verify(ex, [(p, alike(at_c[p]), ct[at_c[p]][1] > 0.95) for p in dict.fromkeys(first)])
        jobs = []
        for fp in folds:
            known = known_in(fp)
            for i, p in enumerate(fp):
                if p in results and results[p] and results[p]["inliers"] >= 100:
                    continue
                if p in results:
                    n_done -= 1
                exp = by_order(p, i, known) if len(known) >= 2 else []
                jobs.append((p, exp + [c for c in alike(at_c[p]) if c not in exp], ct[at_c[p]][1] > 0.95, len(exp)))
        verify(ex, jobs)

        epos = place
        jobs = []
        for fp in folds:
            ok = [(i, epos[Path(results[p]["english"][0])]) for i, p in enumerate(fp)
                  if _match_ok(results.get(p), a.min_inliers) and len(results[p]["english"]) == 1]
            for i, p in enumerate(fp):
                r = results.get(p)
                if _match_ok(r, a.min_inliers) or ct[at_c[p]][1] > 0.95:
                    continue
                had = {t[0] for t in (r or {}).get("tried", [])}
                guesses = [epages[g] for g in sorted({e + (i - j) for j, e in ok if abs(j - i) <= 3}) if 0 <= g < len(epages)]
                guesses = [g for g in guesses if g.stem not in had]
                if guesses:
                    jobs.append((p, [(g,) for g in guesses], False))
        for p, rr in ex.map(_verify, jobs, chunksize=1):
            if rr and (not results.get(p) or rr["inliers"] > results[p]["inliers"]):
                results[p] = rr

    print(f"    settling doubtful pages  ({time.time() - t0:.0f}s)", flush=True)
    jobs = []
    used = {}
    for p, r in results.items():
        if r:
            used.setdefault(tuple(r["english"]), []).append(p)
    for f in cfolders:
        fp = pages_in(f)
        at = {i: epos[Path(results[p]["english"][0])] for i, p in enumerate(fp) if results.get(p)}
        for i, p in enumerate(fp):
            r = results.get(p)
            if _is_spread(p):
                continue
            want = {at[j] + (i - j) for j in range(i - 4, i + 5) if j in at and j != i}
            want = {g for g in want if 0 <= g < len(epages)}
            near = [at[j] + (i - j) for j in range(i - 2, i + 3) if j in at and j != i]
            if r and _match_ok(r, a.min_inliers) and r["inliers"] >= 60 and len(used[tuple(r["english"])]) == 1 and (at[i] in near or len(near) < 2):
                continue
            if r and len(r["english"]) == 1:
                want.add(at[i])
            if want:
                jobs.append((p, [(epages[g],) for g in sorted(want)][:9], r))
    if jobs:
        with ProcessPoolExecutor(a.workers, initializer=_worker_init) as ex:
            for cp, res in ex.map(_settle, jobs, chunksize=1):
                if res:
                    if results.get(cp) is None or results[cp]["english"] != res["english"]:
                        print(f"    {Path(cp).name}: the page that looks the same is {Path(res['english'][0]).name}")
                    results[cp] = res

    rows = []
    for cp in cpages:
        r = results.get(cp)
        if _match_ok(r, a.min_inliers):
            status = "ok"
        elif r:
            status = "weak"
        else:
            status = "none"
        row = {"color": str(cp), "status": status, **(r or {"english": [], "inliers": 0, "err": None, "M": None})}
        row["sig"] = _file_sig([row["color"], *row["english"]])
        rows.append(row)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    c = {s: sum(r["status"] == s for r in rows) for s in ("ok", "weak", "none")}
    print(f"matches -> {mp}   ok={c['ok']} weak={c['weak']} none={c['none']}")
    return rows


def _is_spread(p) -> bool:
    try:
        with Image.open(p) as im:
            return im.width / im.height > 0.95
    except Exception:
        fault()
        return False


def flat_out(out_root, cpath, names=None) -> Path:
    """Where a finished page is saved. Pages from one source folder go straight into the output folder. Pages from several source folders
    (several volumes at once) go into one sub-folder per source folder."""
    cpath = Path(cpath)
    sub = (names or {}).get(str(cpath.parent))
    return Path(out_root) / sub / cpath.name if sub else Path(out_root) / cpath.name


def out_folders(paths) -> dict:
    """{source folder: name of its sub-folder in the output}, or {} when every page comes from the same folder.
    The sub-folder has the source folder's name, without a trailing "- Clean"."""
    parents = list(dict.fromkeys(str(Path(p).parent) for p in paths))
    if len(parents) < 2:
        return {}
    short = {q: (re.sub(r"[\s_-]*clean(ed)?\s*$", "", Path(q).name, flags=re.I).strip() or Path(q).name) for q in parents}
    for pick in (lambda q: Path(q).name, lambda q: f"{Path(q).parent.name} - {Path(q).name}"):
        seen: dict = {}
        for q in parents:
            seen.setdefault(short[q].lower(), []).append(q)
        for qs in seen.values():
            if len(qs) > 1:
                for q in qs:
                    short[q] = pick(q)
    seen_n: dict = {}
    for q in parents:
        k = short[q].lower()
        seen_n[k] = seen_n.get(k, 0) + 1
        if seen_n[k] > 1:
            short[q] = f"{short[q]} ({seen_n[k]})"
    return short


_NO_MEMORY = re.compile(r"unable to allocate|insufficient memory|bad allocation|bad_alloc|outofmemory|out of memory|memoryerror|paging file", re.I)


def _process_safe(args):
    """One page failing must not stop the whole run. accepted = -1: a real error. accepted = -2: no memory for it right now, make it again later
    (also when just one step was skipped for lack of memory: a half-treated page must not pass as finished)."""
    import contextlib
    import io
    row = args[0]
    said, res, err = io.StringIO(), None, None
    try:
        with contextlib.redirect_stdout(said):
            res = _process(args)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        fault()
        err = e
    text = said.getvalue()
    starved = isinstance(err, MemoryError) or bool(_NO_MEMORY.search(str(err or ""))) or (isinstance(err, SystemError) and "exception set" in str(err)) \
        or any("skipped" in ln and (_NO_MEMORY.search(ln) or "exception set" in ln) for ln in text.splitlines())
    if res is not None and not starved:
        if text:
            print(text, end="", flush=True)
        return res
    if not _TR["on"] and os.environ.get("LT_TRACE_DIR"):
        trace_begin(row)
        say(*[q[1] for q in list(_FAULTS.values())[-1:]])
    if text.strip():
        say("printed: " + text.strip()[-1500:])
    trace_save(row, flat_out(args[1], Path(row["color"]), args[3]), None, "no memory, tried again later" if starved else f"FAILED: {type(err).__name__}: {str(err)[:200]}")
    dst = flat_out(args[1], Path(row["color"]), args[3])
    if starved:
        if args[2].get("draft"):
            try:
                draft_path(args[1], dst).with_suffix(".json").unlink(missing_ok=True)
            except OSError:
                pass
        import gc
        gc.collect()
    else:
        print(f"FAILED page, left unmade: {Path(row['color']).name}  ({type(err).__name__}: {str(err)[:120]})", flush=True)
    return (row["color"], str(dst), {"accepted": -2 if starved else -1, "unplaced_english": [], "clipped": [], "skipped": [], "margin_text_px": 0, "centre": {}}, False)


def draft_dir(out_root) -> Path:
    return work_dir(out_root) / "_drafts"


def draft_path(out_root, dst) -> Path:
    """The draft of the finished page `dst`. Next to it: .json (what it is, new / edited / saved) and .edit.npz (your version, so the program's own version can be brought back)."""
    d = Path(dst)
    try:
        d = d.resolve().relative_to(Path(out_root).resolve())
    except ValueError:
        d = Path(d.name)
    return draft_dir(out_root) / d.with_suffix(".npz")


def _put_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def draft_pack(C: np.ndarray, base: np.ndarray, lay: np.ndarray) -> bytes:
    """Only what differs from the source page is stored, so a draft is small."""
    import io
    m = any3((base != C))
    buf = io.BytesIO()
    np.savez_compressed(buf, shape=np.array(C.shape[:2]), mask=np.packbits(m), px=base[m], lay=lay)
    return buf.getvalue()


def draft_unpack(path, C: np.ndarray):
    with np.load(str(path), allow_pickle=False) as z:
        H, W = [int(v) for v in z["shape"]]
        if (H, W) != C.shape[:2]:
            raise ValueError("the source page has changed size since this draft was made - run Start again")
        m = np.unpackbits(z["mask"], count=H * W).reshape(H, W).astype(bool)
        base = C.copy()
        base[m] = z["px"]
        return base, z["lay"].copy()


def draft_meta(npz) -> "dict | None":
    try:
        return json.loads(Path(npz).with_suffix(".json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        fault()
        return None


def draft_set(npz, meta: dict) -> None:
    _put_file(Path(npz).with_suffix(".json"), json.dumps(meta, ensure_ascii=False).encode("utf-8"))


def draft_write(out_root, dst, row: dict, C, base, layer, doubts=(), untouched=False) -> None:
    p = draft_path(out_root, dst)
    lay = np.zeros(C.shape[:2], np.uint8) if layer is None else (np.clip(layer, 0, 1) * 255 + 0.5).astype(np.uint8)
    _put_file(p, draft_pack(C, base, lay))
    p.with_suffix(".edit.npz").unlink(missing_ok=True)
    draft_set(p, {"color": str(row["color"]), "english": [str(e) for e in row.get("english") or []], "M": row.get("M"), "dst": str(dst), "state": "new",
                  "untouched": bool(untouched), "complete": 1, "engine": ENGINE, "doubts": [[int(v) for v in d[:4]] + [str(d[4])] for d in doubts]})


def drafts_to_keep(out_root, dsts) -> set:
    """Pages you already edited or saved: a new run leaves those alone, so no work of yours is ever replaced."""
    keep = set()
    for d in dsts:
        p = draft_path(out_root, d)
        m = draft_meta(p)
        if m and (m.get("state") == "edited" or p.with_suffix(".edit.npz").exists() or (m.get("state") == "saved" and m.get("engine") == ENGINE)):
            keep.add(str(d))
    return keep


def drafts_ready(out_root, pairs) -> set:
    """Drafts that a stopped run had already finished (and whose page hasn't changed since): the next run carries on after them."""
    ok = set()
    for src, dst in pairs:
        j = draft_path(out_root, dst).with_suffix(".json")
        try:
            if j.stat().st_mtime >= os.path.getmtime(src) and j.with_suffix(".npz").exists() and (draft_meta(j) or {}).get("complete") and (draft_meta(j) or {}).get("engine") == ENGINE:
                ok.add(str(dst))
        except OSError:
            pass
    return ok


def review_index(out_root, dsts) -> None:
    _put_file(draft_dir(out_root) / "pages.json", json.dumps([str(d) for d in dsts], ensure_ascii=False).encode("utf-8"))


def review_pages(out_root) -> list:
    """Every page of the last review run, in page order."""
    try:
        return json.loads((draft_dir(out_root) / "pages.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        fault()
        return []


def lay_over(base: np.ndarray, lay: np.ndarray) -> np.ndarray:
    """Black English lettering (0-255 = how solid) on the page."""
    a = 255 - lay.astype(np.uint16)
    return ((base.astype(np.uint16) * a[..., None] + 127) // 255).astype(np.uint8)


class PageEdit:
    """One page being reviewed: `base` (page without English) and `lay` (the English lettering), with undo. No window code in here."""

    def __init__(self, C, base, lay, eng=None):
        self.C, self.base, self.lay, self.eng = C, base, lay, eng
        self.H, self.W = lay.shape
        self._b0, self._l0 = base.copy(), lay.copy()
        self.undo_, self.redo_ = [], []
        self.sel = None
        self._lab = None

    def push(self) -> bool:
        """Everything changed since the last step becomes one undo step."""
        ch = (self.lay != self._l0) | any3((self.base != self._b0))
        self._lab = None
        ys = np.flatnonzero(ch.any(axis=1))
        if not len(ys):
            return False
        xs = np.flatnonzero(ch.any(axis=0))
        s = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        self.undo_.append((s, self._b0[s].copy(), self._l0[s].copy(), self.base[s].copy(), self.lay[s].copy()))
        self.undo_ = self.undo_[-100:]
        self.redo_.clear()
        self._b0[s], self._l0[s] = self.base[s], self.lay[s]
        return True

    def _go(self, a, b, i) -> bool:
        self.drop()
        if not a:
            return False
        st = a.pop()
        b.append(st)
        s = st[0]
        self.base[s], self.lay[s] = st[i], st[i + 1]
        self._b0[s], self._l0[s] = st[i], st[i + 1]
        self._lab = None
        return True

    def undo(self) -> bool:
        return self._go(self.undo_, self.redo_, 1)

    def redo(self) -> bool:
        self.drop()
        return self._go(self.redo_, self.undo_, 3)

    def _blocks(self):
        if self._lab is None:
            k = max(9, self.H // 62) | 1
            t = (self.lay > 12).astype(np.uint8)
            self._lab = labels_(dilate_(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), connectivity=8)[1]
        return self._lab

    def _lift(self, m) -> bool:
        m = m & (self.lay > 0)
        ys, xs = nonzero_(m)
        if len(ys) < 4:
            return False
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        a = np.where(m[y0:y1, x0:x1], self.lay[y0:y1, x0:x1], 0).astype(np.uint8)
        self.lay[y0:y1, x0:x1][m[y0:y1, x0:x1]] = 0
        self.sel = {"a": a, "x": float(x0), "y": float(y0), "w": float(x1 - x0), "h": float(y1 - y0)}
        self._lab = None
        return True

    def pick_at(self, x, y) -> bool:
        self.drop()
        x, y = int(x), int(y)
        if not (0 <= x < self.W and 0 <= y < self.H):
            return False
        lab = self._blocks()
        i = int(lab[y, x])
        return bool(i) and self._lift(lab == i)

    def pick_box(self, x0, y0, x1, y1) -> bool:
        self.drop()
        x0, y0, x1, y1 = self._box(x0, y0, x1, y1)
        m = np.zeros((self.H, self.W), bool)
        m[y0:y1, x0:x1] = True
        return self._lift(m)

    def _box(self, x0, y0, x1, y1):
        x0, x1 = sorted((int(round(x0)), int(round(x1))))
        y0, y1 = sorted((int(round(y0)), int(round(y1))))
        return max(0, x0), max(0, y0), min(self.W, x1), min(self.H, y1)

    def sel_now(self):
        """(lettering at its present size, x, y) of what is picked up."""
        s = self.sel
        w, h = max(1, int(round(s["w"]))), max(1, int(round(s["h"])))
        c = s.get("_c")
        if c is None or c.shape != (h, w):
            a = s["a"]
            c = a if a.shape == (h, w) else cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_CUBIC)
            s["_c"] = c
        return c, int(round(s["x"])), int(round(s["y"]))

    def drop(self) -> bool:
        """Put the picked-up text down where it is. True when that changed the page."""
        if self.sel is None:
            return False
        c, x, y = self.sel_now()
        self.sel = None
        x0, y0, x1, y1 = max(0, x), max(0, y), min(self.W, x + c.shape[1]), min(self.H, y + c.shape[0])
        if x1 > x0 and y1 > y0:
            t = self.lay[y0:y1, x0:x1]
            np.maximum(t, c[y0 - y:y1 - y, x0 - x:x1 - x], out=t)
        return self.push()

    def delete(self) -> bool:
        if self.sel is None:
            return False
        self.sel = None
        return self.push()

    def copy_box(self, x0, y0, x1, y1) -> str:
        """The lettering inside the box of the English page, put on the same place. "" = done, otherwise what to tell the user."""
        self.drop()
        if self.eng is None:
            return "This page has no English page to copy from."
        x0, y0, x1, y1 = self._box(x0, y0, x1, y1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return "Draw a bigger box around the lettering."
        g = self.eng[y0:y1, x0:x1]
        t = list(self._letters(x0, y0, x1, y1, 0.4)) if float(np.median(g)) < 200 else []
        if sum(1 for _s, _m, d in t if d[1] > self.H / 130) >= 2:
            z = np.zeros((self.H, self.W), bool)
            for s, m, _d in t:
                z[s] |= m
            k = near_(z, 1.5)
            self.lay[y0:y1, x0:x1] = 0
            self.lay[k] = np.maximum(self.lay[k], np.where(z[k], 255 - self.eng[k], np.clip(250 - self.eng[k].astype(np.int16), 0, 255)).astype(np.uint8))
            return "" if self._lift(k) else "No whole letters in that box."
        if float(np.median(g)) < 90:
            self.base[y0:y1, x0:x1] = g[..., None]
            self.lay[y0:y1, x0:x1] = 0
            self.push()
            return "White lettering on black: the whole box was copied as a picture, so it can't be dragged. Undo if it doesn't fit."
        paper, ink = min(243.0, float(np.percentile(g, 90)) - 10), float(np.percentile(g, 1)) + 12
        if paper - ink < 40:
            return "No lettering found in that box."
        a = (np.clip((paper - g.astype(np.float32)) / (paper - ink), 0, 1) * 255 + 0.5).astype(np.uint8)
        n, lab, st, _ = components_((a > 24).astype(np.uint8), connectivity=8)
        h, w = a.shape
        keep = np.zeros(n, bool)
        for i in range(1, n):
            x, y, cw, ch, ar = st[i]
            keep[i] = x > 0 and y > 0 and x + cw < w and y + ch < h and ar >= 4
        k = keep[lab]
        k = dilate_(k.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ((lab == 0) | k)
        a = np.where(k, a, 0).astype(np.uint8)
        if not (a > 100).any():
            return "No whole letters in that box. Make it a little bigger, so no letter touches its edge."
        self.lay[y0:y1, x0:x1] = 0
        ys, xs = nonzero_(a)
        y2, y3, x2, x3 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        self.sel = {"a": a[y2:y3, x2:x3].copy(), "x": float(x0 + x2), "y": float(y0 + y2), "w": float(x3 - x2), "h": float(y3 - y2)}
        self._lab = None
        return ""

    def stroke_mask(self, pts, size) -> np.ndarray:
        m = np.zeros((self.H, self.W), np.uint8)
        p = [(int(round(x)), int(round(y))) for x, y in pts]
        for a, b in zip(p, p[1:] or p):
            cv2.line(m, a, b, 1, max(1, int(size)))
        cv2.circle(m, p[0], max(0, int(size) // 2), 1, -1)
        return m.astype(bool)

    def box_mask(self, x0, y0, x1, y1) -> np.ndarray:
        x0, y0, x1, y1 = self._box(x0, y0, x1, y1)
        m = np.zeros((self.H, self.W), bool)
        m[y0:y1, x0:x1] = True
        return m

    def erase(self, m, what="page") -> str:
        """what="page": fill with the one flat colour the spot already has. what="text": remove English lettering. No drawing, no guessing of artwork."""
        self.drop()
        if not m.any():
            return ""
        if what == "text":
            self.lay[m] = 0
            self.push()
            return ""
        ys, xs = nonzero_(m)
        r = 14
        s = np.s_[max(0, ys.min() - r):ys.max() + r + 1, max(0, xs.min() - r):xs.max() + r + 1]
        mm = m[s]
        near = dilate_(mm.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        px = self.base[s][near].astype(np.int32)
        q = (px[:, 0] >> 4) * 256 + (px[:, 1] >> 4) * 16 + (px[:, 2] >> 4)
        top = int(np.bincount(q).argmax())
        col = np.median(px[q == top], axis=0)
        col = np.median(px[(np.abs(px - col) <= 14).all(axis=1)], axis=0)
        flat = float(mean_((np.abs(px - col) <= 16).all(axis=1)))
        if col.min() >= 240:
            col = np.array([255, 255, 255])
        self.base[s][mm] = col.astype(np.uint8)
        self.push()
        return "" if flat >= 0.45 else "The background here isn't one flat colour, so this may show as a patch. Undo if it does."

    def restore(self, m) -> None:
        self.drop()
        self.base[m] = self.C[m]
        self.push()

    def _word(self):
        """The room the white edge of the English takes."""
        return near_(self.lay > 60, max(3.0, self.H / 300))

    def _signs(self, im, x0, y0, x1, y1):
        """Whole signs inside the box of picture im: [(slices, mask, colour round it)]. Whatever runs out of the box is a bubble line or the drawing."""
        g = im[y0:y1, x0:x1].astype(np.int16)
        q = (g[..., 0] >> 4) * 256 + (g[..., 1] >> 4) * 16 + (g[..., 2] >> 4)
        px = g[q == int(np.bincount(q.ravel()).argmax())]
        bg = np.median(px, axis=0)
        dist = np.abs(g - bg).max(axis=2)
        flat = float((dist <= 24).mean()) >= 0.45
        h, w = g.shape[:2]
        out = []

        def place(s):
            return slice(y0 + s[0].start, min(y1, y0 + s[0].stop)), slice(x0 + s[1].start, min(x1, x0 + s[1].stop))

        for ink in ((dist > 60) if flat else (g.max(axis=2) < 130),):
            n, lab, st, _ = components_(ink.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                x, y, cw, ch, a = (int(v) for v in st[i])
                if a < 4 or x == 0 or y == 0 or x + cw == w or y + ch == h:
                    continue
                s = (slice(max(0, y - 8), y + ch + 8), slice(max(0, x - 8), x + cw + 8))
                m = lab[s] == i
                ds = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
                ring = g[s][(ds > 2) & (ds <= 4.5) & ~ink[s]]
                if len(ring) < 4:
                    continue
                c = np.median(ring, axis=0)
                if not flat and float((ring.min(axis=1) > 195).mean()) < 0.5:
                    continue
                out.append((place(s), ds <= 2.3, np.array([255, 255, 255]) if c.min() >= (238 if flat else 0) else c))
        return out

    def clean_box(self, x0, y0, x1, y1) -> str:
        """Japanese inside the box goes, sign by sign: each sign gets the colour right round it (its white edge, or the bubble). The English stays."""
        self.drop()
        x0, y0, x1, y1 = self._box(x0, y0, x1, y1)
        t = self._signs(self.base, x0, y0, x1, y1) if min(x1 - x0, y1 - y0) > 3 else []
        for s, m, c in t:
            self.base[s][m] = np.asarray(c).astype(np.uint8)
        return "" if self.push() else "No whole Japanese characters found in the box. Make it a little bigger, so none of them touches its edge - or paint over them with Erase."

    def unpatch(self, x0, y0, x1, y1) -> str:
        """The coloured page comes back everywhere the program changed it inside the box, except the Japanese signs themselves and the white edge of the English."""
        self.drop()
        x0, y0, x1, y1 = self._box(x0, y0, x1, y1)
        if min(x1 - x0, y1 - y0) < 4:
            return "Draw a bigger box."
        m = self.box_mask(x0, y0, x1, y1) & any3(self.base != self.C) & (self.base.min(axis=2) > 235) & ~self._word()
        ink = max3(self.base) < 130
        m &= ~near_(ink & any3(self.base != self.C), max(3.0, self.H / 300))
        m &= ~near_((max3(self.C) < 130) & near_(self.C.min(axis=2) > 225, 3), 1.5)
        if not m.any():
            return "Only the characters themselves were painted over here, and nothing is behind them. Try 'Fill patch with colour' or 'Return Japanese text'."
        g = 40
        for s, k, c in self._signs(self.C, max(0, x0 - g), max(0, y0 - g), min(self.W, x1 + g), min(self.H, y1 + g)):
            m[s] &= ~k
        if not m.any():
            return "Only the characters themselves were painted over here, and nothing is behind them. Try 'Fill patch with colour' or 'Return Japanese text'."
        self.base[m] = self.C[m]
        self.push()
        return "The drawing is back. White that's still there is where the characters were: nothing is behind it. Try 'Fill patch with colour' or 'Return Japanese text'."

    def fill_patch(self, x0, y0, x1, y1) -> str:
        """White left where Japanese stood gets the one colour most of the box has. Only where the program put white; the English keeps its white edge."""
        self.drop()
        b = self.box_mask(x0, y0, x1, y1)
        ch, v = any3(self.base != self.C), self.base.min(axis=2)
        en = near_((max3(self.base) < 130) & ch, max(3.0, self.H / 300)) | self._word()
        w = b & near_(b & ch & (v > 235) & ~en, max(5.0, self.H / 200)) & (v > 200) & ~en
        if int(w.sum()) < 12:
            return "There is no white patch inside this box."
        w = near_(w, 1.5) & b & ~en
        px = self.base[b & ~near_(w, 1.5) & ~near_(en, 1.5) & (v < 235)].astype(np.int16)
        if len(px) < 30:
            return "There is only white in this box. Make it bigger, so some of the colour around is inside."
        q = (px[:, 0] >> 4) * 256 + (px[:, 1] >> 4) * 16 + (px[:, 2] >> 4)
        c = np.median(px[q == int(np.bincount(q).argmax())], axis=0)
        self.base[w] = c.astype(np.uint8)
        self.push()
        return "" if float((np.abs(px - c).max(axis=1) <= 26).mean()) > 0.6 else "Filled. There are several colours here, so it may show. Undo if it does, or use smaller boxes."

    def japanese_back(self, x0, y0, x1, y1) -> str:
        """The box is as on the coloured page again: Japanese back, English gone."""
        self.drop()
        x0, y0, x1, y1 = self._box(x0, y0, x1, y1)
        self.base[y0:y1, x0:x1] = self.C[y0:y1, x0:x1]
        self._drop_ink(x0, y0, x1, y1)
        return "" if self.push() else "This is already the original."

    def _drop_ink(self, x0, y0, x1, y1):
        n, lab, st, _ = components_((self.lay > 0).astype(np.uint8), connectivity=8)
        inside = np.bincount(lab[y0:y1, x0:x1].ravel(), minlength=n)
        k = inside * 2 > st[:, 4]
        k[0] = False
        self.lay[k[lab]] = 0

    def edge_box(self, x0, y0, x1, y1) -> str:
        """A white edge round the English in the box (for text that was moved or copied onto the drawing)."""
        self.drop()
        m = self.box_mask(x0, y0, x1, y1) & (self.lay > 100)
        if not m.any():
            return "No English text in this box."
        self.base[near_(m, max(3.0, self.H / 300))] = 255
        return "" if self.push() else "It has a white edge already."

    def centre_box(self, x0, y0, x1, y1) -> str:
        """The English in the box goes to the middle of its speech bubble (or of the box, when no closed bubble is round it)."""
        self.drop()
        bx = self._box(x0, y0, x1, y1)
        x0, y0, x1, y1 = bx
        n, lab, st, cen = components_((self.lay > 60).astype(np.uint8), connectivity=8)
        mine = np.zeros(n, bool)
        for i in range(1, n):
            mine[i] = x0 <= cen[i][0] < x1 and y0 <= cen[i][1] < y1
        bl = self._blocks()
        q = [bl[min(self.H - 1, int(c[1])), min(self.W - 1, int(c[0]))] for c in cen]
        cnt, got = np.bincount(q, minlength=int(bl.max()) + 1), np.bincount(q, weights=mine, minlength=int(bl.max()) + 1)
        mine |= got[q] > 0.6 * cnt[q]
        mine[0] = False
        if not mine.any():
            return "No English text in this box."
        ink = mine[lab]
        ys, xs = nonzero_(ink)
        a0, b0, a1, b1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        near = near_(ink, 6)
        px = self.base[near].astype(np.int16)
        q = (px[:, 0] >> 4) * 256 + (px[:, 1] >> 4) * 16 + (px[:, 2] >> 4)
        col = np.median(px[q == int(np.bincount(q).argmax())], axis=0)
        same = (np.abs(self.base.astype(np.int16) - col).max(axis=2) <= 26).astype(np.uint8)
        same = cv2.morphologyEx(same, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        k, l2, s2, _ = components_(same, connectivity=4)
        c = np.bincount(l2[near & (same > 0)], minlength=k)
        c[0] = 0
        i = int(c.argmax())
        x, y, w, h, ar = (int(v) for v in s2[i])
        room, note = None, ""
        if c[i] and x > 1 and y > 1 and x + w < self.W - 1 and y + h < self.H - 1 and ar < 0.3 * self.H * self.W:
            z = np.zeros((h + 2, w + 2), np.uint8)
            z[1:-1, 1:-1] = l2[y:y + h, x:x + w] == i
            cv2.drawContours(z, cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1)
            t = max(5, int(0.22 * min(w, h))) | 1
            z = cv2.morphologyEx(cv2.copyMakeBorder(z, t, t, t, t, cv2.BORDER_CONSTANT), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t, t)))[t + 1:-t - 1, t + 1:-t - 1] > 0
            room = np.zeros((self.H, self.W), bool)
            room[y:y + h, x:x + w] = z
            if float(room[ink].mean()) < 0.6 or int(room.sum()) < 1.15 * (a1 - a0) * (b1 - b0) * 0.8:
                room = None
        if room is None:
            room, note = self.box_mask(*bx), "No closed bubble found round this text, so it was centred in your box."
        else:
            oth = near_((self.lay > 60) & ~ink, 4) & room
            if oth.any():
                room &= self.box_mask(*bx)
                note = "There's another text in this bubble, so it was centred in the part inside your box."
        w, h = a1 - a0, b1 - b0
        ry = np.flatnonzero(room.any(axis=1))
        ny = (ry[0] + ry[-1] + 1 - h) / 2
        nx = float(a0)
        for _ in range(3):
            j = int(round(ny))
            rows = [np.flatnonzero(v) for v in room[max(0, j):j + h]]
            rows = [(v[0], v[-1] + 1) for v in rows if len(v)]
            if not rows:
                break
            lo, hi = max(v[0] for v in rows), min(v[1] for v in rows)
            if hi - lo < w:
                lo, hi = float(np.mean([v[0] for v in rows])), float(np.mean([v[1] for v in rows]))
            nx = (lo + hi - w) / 2
        dx, dy = int(round(nx)) - a0, int(round(ny)) - b0
        dx, dy = min(max(dx, -a0), self.W - a1), min(max(dy, -b0), self.H - b1)
        if abs(dx) + abs(dy) < 2:
            return "It's in the middle already."
        g = 2
        m = near_(ink, g) & ((lab == 0) | ink)
        a = np.where(m, self.lay, 0)
        self.lay[m] = 0
        yy, xx = nonzero_(a)
        v = a[yy, xx]
        yy, xx = yy + dy, xx + dx
        ok = (yy >= 0) & (yy < self.H) & (xx >= 0) & (xx < self.W)
        np.maximum.at(self.lay, (yy[ok], xx[ok]), v[ok])
        self.push()
        return note

    def _letters(self, x0=0, y0=0, x1=None, y1=None, white=0.8):
        """Black letters with a white edge on the English page: [(slices, mask, their size)]."""
        e = self.eng[y0:y1, x0:x1]
        H, W = e.shape
        n, lab, st, _ = components_((e < 120).astype(np.uint8), connectivity=8)
        f = self.H / 1200
        for i in range(1, n):
            x, y, w, h, a = (int(v) for v in st[i])
            if a < 5 or h > 90 * f or w > 120 * f or x == 0 or y == 0 or x + w == W or y + h == H:
                continue
            s = (slice(max(0, y - 4), y + h + 4), slice(max(0, x - 4), x + w + 4))
            m = lab[s] == i
            ds = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
            if float((e[s][(ds > 1.6) & (ds <= 3.6)] > 200).mean() if ds.max() > 1.6 else 0) >= white:
                yield (slice(s[0].start + y0, min(y0 + H, s[0].stop + y0)), slice(s[1].start + x0, min(x0 + W, s[1].stop + x0))), m, (w, h, a)

    def lift_ink(self) -> None:
        """English on the drawing comes from the program as part of the picture. Here it goes onto the text layer, so it can be moved and hidden like the rest."""
        if self.eng is None:
            return
        v, ch = max3(self.base), any3(self.base != self.C)
        for s, m, (w, h, a) in self._letters(white=0.6):
            if not ch[s].any() or float((v[s][m] < 150).mean()) < 0.7 or float((self.lay[s][m] > 90).mean()) > 0.3 or float(ch[s][near_(m, 3)].mean()) < 0.4:
                continue
            k = near_(m, 2) & (self.lay[s] == 0) & (v[s] < 250)
            if float((v[s][near_(m, 4.5) & ~near_(m, 2)] > 200).mean()) < 0.6:
                continue
            self.lay[s][k] = 255 - v[s][k]
            self.base[s][k] = 255
        self._b0[:], self._l0[:] = self.base, self.lay

    def missing(self) -> np.ndarray:
        """Letters of the English page that are nowhere near their place on the finished page (True = missing)."""
        k = len(self.undo_), id(self.undo_[-1]) if self.undo_ else 0
        if getattr(self, "_miss", (None,))[0] == k:
            return self._miss[1]
        out = np.zeros((self.H, self.W), bool)
        if self.eng is not None:
            now, e = self.picture(), self.eng
            now = cv2.cvtColor(now, cv2.COLOR_BGR2GRAY)
            f = self.H / 1200
            R = int(34 * f)
            for q, m, (w, h, a) in self._letters():
                if h < 9 * f or w < 2 * f or a < 0.12 * w * h:
                    continue
                y, x = q[0].start + 4, q[1].start + 4
                s = np.s_[y - 4:y + h + 4, x - 4:x + w + 4]
                if m.shape != out[s].shape:
                    continue
                p = np.s_[max(0, y - 4 - R):y + h + 4 + R, max(0, x - 4 - R):x + w + 4 + R]
                if float(cv2.matchTemplate(now[p], e[s], cv2.TM_CCOEFF_NORMED).max()) < 0.62:
                    out[s] |= m
        self._miss = (k, out)
        return out

    def layers(self, page=True, clean=True, text=True, y0=0, y1=None, x0=0, x1=None) -> np.ndarray:
        """The page with only some of its layers showing."""
        if page and clean and text:
            return self.picture(y0, y1, x0, x1)
        y1, x1 = self.H if y1 is None else y1, self.W if x1 is None else x1
        s = np.s_[y0:y1, x0:x1]
        b, c = self.base[s], self.C[s]
        if clean:
            o = b.copy() if page else np.where(any3(b != c)[..., None], b, np.uint8(150))
        else:
            o = c.copy() if page else np.full_like(c, 150)
        if not text:
            return o
        keep = self.base
        self.base = np.empty((self.H, self.W, 3), np.uint8)
        self.base[s] = o
        try:
            return self.picture(y0, y1, x0, x1)
        finally:
            self.base = keep

    def picture(self, y0=0, y1=None, x0=0, x1=None) -> np.ndarray:
        y1, x1 = self.H if y1 is None else y1, self.W if x1 is None else x1
        l = self.lay[y0:y1, x0:x1]
        if self.sel is not None:
            c, sx, sy = self.sel_now()
            a0, b0, a1, b1 = max(x0, sx), max(y0, sy), min(x1, sx + c.shape[1]), min(y1, sy + c.shape[0])
            if a1 > a0 and b1 > b0:
                l = l.copy()
                t = l[b0 - y0:b1 - y0, a0 - x0:a1 - x0]
                np.maximum(t, c[b0 - sy:b1 - sy, a0 - sx:a1 - sx], out=t)
        return lay_over(self.base[y0:y1, x0:x1], l)


def review_load(npz) -> dict:
    """Everything the Review tab needs for one page."""
    npz = Path(npz)
    meta = draft_meta(npz)
    if meta is None:
        raise FileNotFoundError(f"no draft for {npz.stem}")
    C = imread(meta["color"])
    ed = npz.with_suffix(".edit.npz")
    base, lay = draft_unpack(ed if ed.exists() else npz, C)
    eng = None
    try:
        if meta.get("english") and meta.get("M"):
            im = [imread(p) for p in meta["english"]]
            E = join_spread(im[0], im[1]) if len(im) == 2 else im[0]
            eng = cv2.cvtColor(cv2.warpAffine(E, np.array(meta["M"], np.float64), (C.shape[1], C.shape[0]), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT,
                                              borderValue=(255, 255, 255)), cv2.COLOR_BGR2GRAY)
    except Exception as e:  # noqa: BLE001
        fault()
        meta["_note"] = f"The English page could not be opened ({e})."
    pe = PageEdit(C, base, lay, eng)
    try:
        pe.lift_ink()
    except Exception:  # noqa: BLE001
        fault()
    return {"npz": npz, "meta": meta, "ed": pe}


def review_save(npz, meta, C, base, lay, fmt="jpg", keep_orig=False) -> None:
    """Writes the finished page: exactly what the Review tab showed."""
    dst = Path(meta["dst"])
    if meta.get("untouched") and not lay.any() and np.array_equal(base, C):
        import shutil
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(meta["color"], tmp)
        os.replace(tmp, dst)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if fmt in ("jpg", "both"):
        save_page(dst, lay_over(base, lay), meta["color"])
    if fmt in ("psd", "both"):
        write_psd(dst.with_suffix(".psd"), base, lay.astype(np.float32) / 255.0, None, C if keep_orig else None)


def _process(args):
    row, out_root, opts, dup_names = args
    cpath = Path(row["color"])
    dst = flat_out(out_root, cpath, dup_names)
    C = imread(cpath)
    imgs = [imread(p) for p in row["english"]]
    E = join_spread(imgs[0], imgs[1]) if len(imgs) == 2 else imgs[0]
    M = np.array(row["M"], np.float64)
    o = dict(opts)
    if os.environ.get("LT_TRACE_DIR"):
        trace_begin(row, C, E, opts)
    nd = _nudges_for(o.pop("nudge_path", None)).get(cpath.name)
    fmt, keep_orig, draft = o.pop("fmt", "jpg"), o.pop("psd_original", False), o.pop("draft", False)
    if draft:
        fmt = "draft"
    out, rep = composite(C, E, M, nudges=nd, want_layers=fmt in ("psd", "both", "draft"), **o)
    pd = rep.pop("_psd", None)
    if fmt in ("jpg", "both"):
        save_page(dst, out, cpath)
    if draft:
        doubts = [(*q[:4], str(q[4]) if len(q) > 4 else "Japanese may be left here") for q in rep.get("text_left", [])]
        doubts += [(*u["bbox"], "English text without a bubble") for u in rep["unplaced_english"]] + [(*u["bbox"], "text may run past the bubble") for u in rep["clipped"]]
        draft_write(out_root, dst, row, C, pd["base"] if pd else out, pd["layer"] if pd else None, doubts)
    elif pd is not None:
        write_psd(dst.with_suffix(".psd"), pd["base"], pd["layer"], pd["moves"], pd["original"] if keep_orig else None)
    trace_save(row, dst, rep, "made")
    flag = bool(rep["unplaced_english"] or rep["clipped"])
    if not draft and (flag or rep["accepted"] == 0):
        try:
            h = 1100 / C.shape[0]
            imwrite(work_dir(out_root) / "_review" / (cpath.parent.name + "__" + dst.stem + ".jpg"), np.hstack([cv2.resize(C, None, fx=h, fy=h), cv2.resize(out, None, fx=h, fy=h)]), 85)
        except Exception as e:  # noqa: BLE001
            fault()
            print(f"  (side-by-side picture for {dst.name} not saved: {type(e).__name__})", flush=True)
    slim = {k: rep[k] for k in ("accepted", "margin_text_px", "second_look", "text_left", "centre") if k in rep}
    slim.update({k: [0] * len(rep[k]) for k in ("unplaced_english", "clipped", "skipped")})
    return str(cpath), str(dst), slim, flag


def _mostly_bw(paths) -> bool:
    """Is the set to be lettered a black-and-white edition? Looks at up to 40 pages spread over all of them, so a colour volume with some B/W pages is not mistaken for one."""
    pick = paths if len(paths) <= 40 else [paths[int(i * (len(paths) - 1) / 39)] for i in range(40)]
    n = bw = 0
    for p in pick:
        try:
            im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_REDUCED_COLOR_8)
            im = imread(p) if im is None else im
            im = cv2.resize(im, (95, 150), interpolation=cv2.INTER_AREA).astype(int)
        except Exception:  # noqa: BLE001
            fault()
            continue
        n += 1
        bw += float(mean_((max3(im) - min3(im)))) < 3.0
    return n > 0 and bw > 0.6 * n


COVER_NAMES = "*p000*; *cover*"


def is_cover(path, names: str = COVER_NAMES) -> bool:
    """Is this page a cover, going by its file name? A number at the end of a pattern part is a whole number: *p000* is p000, not p0001."""
    stem = re.split(r"[\\/]", str(path))[-1].rsplit(".", 1)[0].lower()
    for w in (w.strip().lower() for w in re.split(r"[;,]", names or "")):
        if w.strip("*? ") and re.fullmatch(re.sub(r"(\d)\.\*", r"\1(?!\\d).*", "".join({"*": ".*", "?": "."}.get(ch, re.escape(ch)) for ch in w)), stem):
            return True
    return False


def cmd_run(a, rows=None):
    trace_run(a.out, "letter")
    rows = rows or json.loads(Path(a.map).read_text(encoding="utf-8"))
    if getattr(a, "skip_cover", True):
        rows = [dict(r, status="cover") if is_cover(r["color"], getattr(a, "cover_names", COVER_NAMES)) else r for r in rows]
        _nc = sum(1 for r in rows if r["status"] == "cover")
        print(f"{_nc} cover page(s) skipped: not lettered, they go in as they are" if _nc else "no cover page found by its name - see the box beside \"Skip the cover page\" / --cover-names", flush=True)
    todo = [r for r in rows if r["status"] == "ok" or (a.include_weak and r["status"] == "weak")]
    skipped = sum(1 for r in rows if r["status"] != "cover") - len(todo)
    out_root = Path(a.out)
    dup_names = out_folders([r["color"] for r in rows])
    if dup_names:
        print(f"{len(dup_names)} source folders - one sub-folder each in {out_root}:", flush=True)
        for _q in dup_names.values():
            print("   " + _q, flush=True)
    review = bool(getattr(a, "review", False))
    if review:
        _clean_too = getattr(a, "clean_unmatched", False)
        _inrun = {r["color"] for r in todo}
        _all = list(rows)
        _keepd = drafts_to_keep(out_root, [flat_out(out_root, Path(r["color"]), dup_names) for r in _all])
    if getattr(a, "skip_existing", False):
        _fmt = getattr(a, "format", "jpg")
        _dn0 = dup_names
        _keep, _had = [], 0
        for r in todo:
            _d = flat_out(out_root, Path(r["color"]), _dn0)
            _need = []
            if _fmt in ("jpg", "both"):
                _need.append(_d)
            if _fmt in ("psd", "both"):
                _need.append(_d.with_suffix(".psd"))
            if _need == [_d] and _d.exists() and _d.stat().st_size == Path(r["color"]).stat().st_size:
                _keep.append(r)
            elif _need and all(x.exists() for x in _need) and not (review and draft_meta(draft_path(out_root, _d))):
                _had += 1
            else:
                _keep.append(r)
        if _had:
            print(f"{_had} page(s) already in the output folder are left exactly as they are (skip existing is on)")
        if review:
            _gone = _inrun - {r["color"] for r in _keep}
            _all = [r for r in _all if r["color"] not in _gone or str(flat_out(out_root, Path(r["color"]), dup_names)) in _keepd]
        todo = _keep
    if review:
        _hand = set(_keepd)
        review_index(out_root, [flat_out(out_root, Path(r["color"]), dup_names) for r in _all])
        _n0 = len(todo)
        todo = [r for r in todo if str(flat_out(out_root, Path(r["color"]), dup_names)) not in _keepd]
        _ready: set = set()
        if getattr(a, "skip_existing", False):
            _ready = drafts_ready(out_root, [(r["color"], flat_out(out_root, Path(r["color"]), dup_names)) for r in _all])
            _n1 = len(todo)
            todo = [r for r in todo if str(flat_out(out_root, Path(r["color"]), dup_names)) not in _ready]
            _n0 -= _n1 - len(todo)
            if _n1 != len(todo):
                print(f"carrying on: {_n1 - len(todo)} page(s) already have a finished draft and are not made again (to redo them, untick \"Don't overwrite pages already in the output folder\")")
            _keepd = _keepd | _ready
        for r in todo:
            draft_path(out_root, flat_out(out_root, Path(r["color"]), dup_names)).with_suffix(".json").unlink(missing_ok=True)
        if _n0 != len(todo):
            print(f"{_n0 - len(todo)} page(s) you already edited or saved in Review are left as they are")
    if todo and not getattr(a, "bw_process", False) and _mostly_bw([r["color"] for r in rows if r["status"] == "ok"]):
        print("Most of the pages to letter are black-and-white, so this is taken to be a B/W edition and they are lettered too")
        a.bw_process = True
    if not getattr(a, "bw_process", False):
        import shutil
        dn = dup_names
        keep_rows, bw = [], 0

        def _is_grey(r) -> bool:
            try:
                im_ = cv2.resize(imread(Path(r["color"])), (380, 600), interpolation=cv2.INTER_AREA).astype(int)
                return float(mean_((max3(im_) - min3(im_)))) < 3.0
            except Exception:  # noqa: BLE001
                fault()
                return False
        for r, gray_ in zip(todo, _several(_is_grey, todo)):
            cp_ = Path(r["color"])
            if gray_:
                dst_ = flat_out(out_root, cp_, dn)
                if review:
                    _im0 = imread(cp_)
                    draft_write(out_root, dst_, r, _im0, _im0, None, untouched=True)
                else:
                    dst_.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(cp_, dst_)
                bw += 1
            else:
                keep_rows.append(r)
        if bw:
            print(f"{bw} black-and-white page(s) taken to be in English already, copied through unchanged (to letter them, turn on \"Also letter black-and-white pages\" / --process-bw)")
        todo = keep_rows
    _none = [r for r in rows if not (r["status"] == "ok" or (a.include_weak and r["status"] == "weak"))]
    if getattr(a, "clean_unmatched", False):
        _none = [r for r in _none if r["status"] == "cover"]
    if _none:
        import shutil
        put = []
        for r in _none:
            cp_ = Path(r["color"])
            dst_ = flat_out(out_root, cp_, dup_names)
            try:
                if review:
                    if not draft_meta(draft_path(out_root, dst_)) or r["status"] == "cover" and str(dst_) not in _hand:
                        _im0 = imread(cp_)
                        draft_write(out_root, dst_, r, _im0, _im0, None, untouched=True)
                        if r["status"] != "cover":
                            put.append(cp_)
                elif not dst_.exists() or r["status"] == "cover" and not getattr(a, "skip_existing", False):
                    dst_.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(cp_, dst_)
                    if r["status"] != "cover":
                        put.append(cp_)
            except Exception as e:  # noqa: BLE001
                fault()
                print(f"  {cp_.name}: could not be added ({type(e).__name__})", flush=True)
        if put:
            print(f"{len(put)} page(s) without a sure English page were added as they are, still in Japanese:", flush=True)
            for p in put:
                print(f"   {p.parent.name} / {p.name}", flush=True)
    ai = run_ai_scan(a, [Path(r["color"]) for r in rows if r["status"] != "cover"], out_root)
    if ai == "dryrun":
        return
    from collections import deque
    _found: deque = deque()
    _finder = None
    if getattr(a, "no_text_finder", False):
        os.environ["LT_NO_TEXTFINDER"] = "1"
    else:
        _sq = sorted(todo, key=lambda r: (lambda wh: wh[0] > 1.15 * wh[1])(page_size(r["color"])))
        _finder = run_text_finder([Path(r["color"]) for r in _sq], ready=lambda p: _found.append(str(p)))
    npath = getattr(a, "nudges", None) or str(NUDGE_FILE)
    nd_all = load_nudges(npath)
    if nd_all:
        print(f"using hand adjustments for {len(nd_all)} page(s) from {npath}", flush=True)
    opts = dict(white_thr=a.white_thr, inset=a.inset, margin_text=a.margin_text,
                clean_japanese=a.clean_japanese, free_text=False, ai=ai, nudge_path=npath, auto_centre=getattr(a, "auto_centre", True), centre_all=getattr(a, "centre_all", False), dark_boxes=getattr(a, "dark_boxes", True), tint_panels=getattr(a, "tint_panels", True), tables=getattr(a, "tables", True), retype=_retype_cfg(a, Path(a.out)),
                fmt=getattr(a, "format", "jpg"), psd_original=getattr(a, "psd_original", False), draft=review)
    print(f"compositing {len(todo)} pages ({skipped} unmatched pages not lettered) -> " + (f"drafts for review, nothing is saved in {out_root} yet" if review else str(out_root)))
    if getattr(a, "format", "jpg") in ("jpg", "both") and todo and not review:
        print(f"JPEG quality, taken from each colour page: {jpeg_summary(r['color'] for r in todo)}", flush=True)
    review_dir = work_dir(out_root) / "_review"
    work_dir(out_root).mkdir(parents=True, exist_ok=True)
    log = []
    left_rows: list = []
    second_total = 0
    t0 = time.time()
    failed_pages: list = []
    _force = bool(getattr(a, "force_workers", False))
    _want = max(1, int(a.workers))

    def _fit(gb: float) -> int:
        """How many workers to start right now, for pages that need `gb` of memory each."""
        if _force:
            tot = hardware_info().get("ram_total_gb")
            most = max(1, int((tot - 3.0) // gb)) if tot else _want
            return min(_want, most) if gb <= 1.05 * GB_PER_WORKER else min(most, max(1, (_want + 1) // 2))
        free = hardware_info().get("ram_free_gb")
        return _want if not free else max(1, min(_want, int((free - 1.2) // gb)))

    _sizes = {r["color"]: page_size(r["color"]) for r in todo}
    _doubles = {c for c, (w, h) in _sizes.items() if w > 1.15 * h}

    def _need(dbl: bool) -> float:
        """Memory for one worker: goes by the real size of these pages, so small pages get more workers."""
        g = sorted(page_gb(_sizes[c]) for c in _sizes if (c in _doubles) == dbl)
        return g[int(0.95 * (len(g) - 1))] if g else GB_PER_WORKER
    _gb1, _gb2 = _need(False), _need(True)
    if _force:
        _fr = hardware_info().get("ram_free_gb")
        print(f"using {_fit(_gb1)} worker(s)" + (", as you asked" if _fit(_gb1) == _want else f" - you asked for {_want}, but this PC's memory carries no more at once") + f" (double pages: {_fit(_gb2)})", flush=True)
        if _fr and _fr < _fit(_gb1) * _gb1 + 1.0:
            print(f"  note: that needs about {_fit(_gb1) * _gb1 + 1.0:.0f} GB of free memory and {_fr:.1f} GB is free, so other programs (browser tabs) may reload or slow down", flush=True)
    from concurrent.futures import FIRST_COMPLETED, wait as _wait
    from concurrent.futures.process import BrokenProcessPool
    _late = {str(p) for p in _finder.todo} if _finder is not None else set()
    _late = {str(Path(r["color"])): r for r in todo if str(Path(r["color"])) in _late}
    _now = [r for r in todo if str(Path(r["color"])) not in _late]
    _pending = deque([r for r in _now if r["color"] not in _doubles] + [r for r in _now if r["color"] in _doubles])
    _total, _done_n, _limit, _last_nw = len(todo), 0, 10 ** 6, 0

    def _more() -> bool:
        """Takes over the pages the text finder has finished. True while others still wait for it."""
        gone = _finder is not None and not _finder.busy()
        while _found:
            q = _late.pop(_found.popleft(), None)
            if q is not None:
                _pending.append(q)
        if gone and _late:
            _pending.extend(_late.values())
            _late.clear()
        return bool(_late)
    _tries: dict = {}

    def _take(res) -> None:
        nonlocal second_total, left_rows
        cp, dst, rep, _flag = res
        if rep["accepted"] == -1:
            failed_pages.append(Path(cp).name)
            return
        log.append({"color": cp, "output": dst, "bubbles": rep["accepted"], "unplaced_english": len(rep["unplaced_english"]), "clipped": len(rep["clipped"]),
                    "skipped": len(rep["skipped"]), "margin_px": rep["margin_text_px"], "centre_hand_kept": rep.get("centre", {}).get("hand", 0)})
        second_total += rep.get("second_look", 0)
        left_rows += [(Path(cp).name, *q) for q in rep.get("text_left", []) if str(q[4] if len(q) > 4 else "") not in (NOW_ENGLISH, NOW_WHITE)]

    while _more() or _pending:
        if not _pending:
            time.sleep(0.1)
            continue
        _dbl = _pending[0]["color"] in _doubles
        _nw = max(1, min(_limit, _fit(_gb2 if _dbl else _gb1), len(_pending) + len(_late)))
        _look = None if _nw >= _want else max(48, 12 * _nw)
        if _nw != _last_nw and not (_force and _last_nw == 0):
            print(f"  {_nw} worker(s)" + (" (double pages)" if _dbl else "") + (" - more do not fit in the free memory right now" if _nw < min(_want, _limit, len(_pending)) else ""), flush=True)
        _last_nw = _nw
        _run: dict = {}
        _starved, _broke, _sent = [], False, 0
        try:
            with ProcessPoolExecutor(_nw, initializer=_worker_init) as ex:
                while True:
                    _wt = _more()
                    while not _starved and _pending and len(_run) < _nw + 2 and (_look is None or _sent < _look) and (_pending[0]["color"] in _doubles) == _dbl:
                        r = _pending.popleft()
                        try:
                            _run[ex.submit(_process_safe, (r, out_root, opts, dup_names))] = r
                        except BaseException:
                            fault()
                            _pending.appendleft(r)
                            raise
                        _sent += 1
                    if not _run:
                        if _wt and not _pending and not _starved and (_look is None or _sent < _look):
                            time.sleep(0.1)
                            continue
                        break
                    for fu in _wait(list(_run), timeout=0.3 if _wt else None, return_when=FIRST_COMPLETED)[0]:
                        res = fu.result()
                        r = _run.pop(fu)
                        if res[2]["accepted"] == -2:
                            _starved.append(r)
                            continue
                        _take(res)
                        _done_n += 1
                        if _done_n % 10 == 0 or _done_n == _total:
                            print(f"  {_done_n}/{_total}  ({time.time() - t0:.0f}s)", flush=True)
        except (BrokenProcessPool, MemoryError, OSError) as e:  # noqa: BLE001
            if isinstance(e, OSError) and not _NO_MEMORY.search(str(e)) and getattr(e, "winerror", None) not in (8, 14, 1450, 1455):
                raise
            _broke = True
        if _broke:
            _starved += list(_run.values())
        if not _starved and _limit < _want:
            _limit = min(_want, _limit + max(1, _limit // 3))
        if _starved:
            for r in reversed(_starved):
                _tries[r["color"]] = _tries.get(r["color"], 0) + 1
                if _nw == 1 and _tries[r["color"]] >= 4:
                    failed_pages.append(Path(r["color"]).name)
                    _done_n += 1
                else:
                    _pending.appendleft(r)
            if _nw > 1:
                _limit = max(1, _nw * 3 // 4)
                print(f"memory is full: {len(_starved)} page(s) go back in the queue, carrying on with {_limit} worker(s). No page is lost", flush=True)
            else:
                print("memory is full even with one worker - waiting 20 seconds. Closing other programs helps", flush=True)
                time.sleep(20)
    if failed_pages:
        print(f"{len(failed_pages)} page(s) could not be made. Run again and only these are redone:", flush=True)
        for nm in failed_pages:
            print("   " + nm, flush=True)
    _rows_out = list(log)
    if getattr(a, "skip_existing", False) and log and (work_dir(out_root) / "report.csv").exists():
        try:
            with open(work_dir(out_root) / "report.csv", newline="", encoding="utf-8-sig") as f0:
                _old = [r0 for r0 in csv.DictReader(f0)]
            _now = {r0["color"] for r0 in log}
            _rows_out = [r0 for r0 in _old if r0.get("color") not in _now and set(r0.keys()) == set(log[0].keys())] + list(log)
        except Exception:  # noqa: BLE001
            fault()
            pass
    with open(work_dir(out_root) / "report.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()) if log else ["color"])
        w.writeheader()
        w.writerows(_rows_out)
    try:
        lf = work_dir(out_root) / "Japanese left for you.csv"
        keep_ = []
        if getattr(a, "skip_existing", False) and lf.exists():
            now_ = {Path(r["color"]).name for r in log}
            with open(lf, newline="", encoding="utf-8-sig") as f0:
                keep_ = [r0 for r0 in list(csv.reader(f0))[1:] if r0 and r0[0] not in now_]
        if left_rows or keep_ or second_total:
            with open(lf, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["page", "x", "y", "width", "height", "why it was left"])
                w.writerows(sorted(keep_ + [list(map(str, q)) for q in left_rows]))
            print(f"second look: {second_total} missed place(s) put into English; {len(left_rows)} place(s) of ordinary text left for you - see {lf.name}")
    except Exception as e:  # noqa: BLE001
        fault()
        print(f"  (list of left-over Japanese not saved: {e})", flush=True)
    flagged = sum(1 for r in log if r["unplaced_english"] or r["clipped"] or r["bubbles"] == 0)
    kept = sum(r.get("centre_hand_kept", 0) for r in log)
    if kept:
        print(f"note: {kept} block(s) on {sum(1 for r in log if r.get('centre_hand_kept'))} page(s) were NOT centred because you moved them by hand "
              f"(see report.csv, column centre_hand_kept; run with --centre-all to centre them too)")
    print(f"done. {flagged} pages flagged - side-by-sides in {review_dir}, full log in report.csv")
    if getattr(a, "clean_unmatched", False):
        _did = {r["color"] for r in rows if r["status"] == "ok" or (a.include_weak and r["status"] == "weak")}
        left = [Path(r["color"]) for r in rows if r["status"] != "cover" and (r["color"] not in _did if review else r not in todo)]
        if left:
            print(f"{len(left)} pages had no English match - cleaning them only")
            if review:
                left = [q for q in left if str(flat_out(out_root, q, dup_names)) not in _keepd]
            cmd_clean(a, pages=left, out_root=out_root, names=dup_names)
    if review:
        print("The pages are ready in the Review tab. The output folder stays empty until then: press \"Save page and go on\" for one page, or \"Save ALL pages\".")


GEMINI_PROMPT = (
    "Each image below is a crop of ONE speech bubble or caption box from a manga page, numbered. "
    "For each image decide whether any lettering is visible INSIDE the bubble: Japanese kana or kanji, Latin letters, "
    "digits, punctuation such as ! or ?, or sound-effect characters. Ignore the bubble's outline and anything outside it. "
    'Reply with JSON only: a list with one object per image, e.g. [{"i":0,"has_text":true},{"i":1,"has_text":false}].')


def parse_gemini_json(text, n: int):
    """Tolerant parser: model reply -> list of n verdicts (True / False / None when unusable)."""
    out = [None] * n
    if not text:
        return out
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(t)
    except Exception:  # noqa: BLE001
        fault()
        m = re.search(r"\[.*\]", t, re.S)
        if not m:
            return out
        try:
            data = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            fault()
            return out
    if isinstance(data, dict):
        for key in ("results", "images", "items", "verdicts"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        return out
    for pos, it in enumerate(data):
        if isinstance(it, bool):
            idx, val = pos, it
        elif isinstance(it, dict):
            idx, val = it.get("i", it.get("index", pos)), it.get("has_text", it.get("text"))
        else:
            continue
        try:
            idx = int(idx)
        except Exception:  # noqa: BLE001
            fault()
            continue
        if 0 <= idx < n and isinstance(val, bool):
            out[idx] = val
    return out


class GeminiBackend:
    """Sends small bubble crops to the Gemini API and reads back yes/no. Never receives whole pages and never
    returns or edits pixels."""
    name = "gemini"

    def __init__(self, api_key, model="auto", rps=0.5):
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            raise SystemExit("The Gemini option needs Google's SDK:   pip install google-genai")
        if not api_key:
            raise SystemExit("No Gemini API key found. Set the GEMINI_API_KEY environment variable "
                             "(or use --gemini-key-file path\\to\\key.txt).")
        try:
            self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90000))
        except Exception:  # noqa: BLE001
            fault()
            self.client = genai.Client(api_key=api_key)
        self.types, self.model = types, model
        self.min_gap, self._last, self.errors = 1.0 / max(rps, 0.01), 0.0, 0

    def pick_model(self) -> str:
        if self.model != "auto":
            return self.model
        best = None
        for m in self.client.models.list():
            name = (m.name or "").replace("models/", "")
            low = name.lower()
            if "generateContent" not in (m.supported_actions or []) or not low.startswith("gemini"):
                continue
            if any(x in low for x in ("image", "tts", "live", "embed", "audio", "robotics", "computer-use", "imagen", "veo")):
                continue
            mv = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
            ver = float(mv.group(1)) if mv else 0.0
            flash, lite = "flash" in low, "lite" in low
            preview = any(x in low for x in ("preview", "exp"))
            score = (not preview, ver, flash and not lite, not lite)
            if flash and (best is None or score > best[0]):
                best = (score, name)
        if not best:
            raise SystemExit("Could not find a suitable Gemini model for your key. Pass --gemini-model NAME.")
        self.model = best[1]
        return self.model

    def check(self, pngs: list):
        model = self.pick_model()
        contents: list = [GEMINI_PROMPT]
        for i, png in enumerate(pngs):
            contents += [f"Image {i}:", self.types.Part.from_bytes(data=png, mime_type="image/png")]
        cfg = self.types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0)
        for attempt in range(6):
            gap = self.min_gap - (time.time() - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.time()
            try:
                resp = self.client.models.generate_content(model=model, contents=contents, config=cfg)
                return parse_gemini_json(getattr(resp, "text", None), len(pngs))
            except Exception as e:  # noqa: BLE001
                fault()
                msg = str(e)
                if re.search(r"API key|API_KEY_INVALID|PERMISSION_DENIED|UNAUTHENTICATED|\b40[13]\b", msg, re.I):
                    raise SystemExit(f"Gemini rejected the request (key or permission problem): {msg[:300]}")
                if re.search(r"NOT_FOUND|\b404\b", msg):
                    raise SystemExit(f"Gemini model '{model}' was not found for your key. Use --gemini-model auto, "
                                     f"or run selftest-ai to see what works. ({msg[:200]})")
                wait = min(60.0, 2 ** attempt + random.random())
                print(f"    gemini error ({msg[:110]}) - retrying in {wait:.0f}s", flush=True)
                time.sleep(wait)
        self.errors += 1
        return [None] * len(pngs)


    def read_lines(self, png: bytes):
        """Look-only: returns [{'text':..., 'box_2d':[ymin,xmin,ymax,xmax] (0-1000)}] for the text lines in a small crop of the
        ENGLISH page. Only words and positions come back - never pixels."""
        model = self.pick_model()
        prompt = ("This image is part of an English manga page: a table / information panel with black lettering on white. "
                  "List EVERY separate piece of text, one entry per table cell or per line, transcribed exactly (keep capitals, "
                  "digits, punctuation, +/-/% signs; do not translate or correct). Return JSON only: "
                  '[{"text": "...", "box_2d": [ymin, xmin, ymax, xmax]}] with boxes normalised to 0-1000 over this image.')
        cfg = self.types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0)
        if time.time() < getattr(self, "rest", 0):
            return None
        for attempt in range(2):
            gap = self.min_gap - (time.time() - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.time()
            try:
                resp = self.client.models.generate_content(
                    model=model, contents=[prompt, self.types.Part.from_bytes(data=png, mime_type="image/png")], config=cfg)
                data = json.loads(getattr(resp, "text", "") or "[]")
                out = []
                for d in data:
                    t, b = str(d.get("text", "")).strip(), d.get("box_2d")
                    if t and isinstance(b, list) and len(b) == 4:
                        out.append({"text": t, "box_2d": [float(v) for v in b]})
                return out or None
            except Exception as e:  # noqa: BLE001
                fault()
                msg = str(e)
                if re.search(r"API key|API_KEY_INVALID|PERMISSION_DENIED|UNAUTHENTICATED|\b40[13]\b", msg, re.I):
                    raise SystemExit(f"Gemini rejected the request (key or permission problem): {msg[:300]}")
                if attempt or "RESOURCE_EXHAUSTED" in msg or "429" in msg:
                    self.rest = time.time() + 600
                    return None
                time.sleep(2)
        return None


def _font_path(want=None):
    cands = [want] if want else []
    wd = os.environ.get("WINDIR", r"C:\Windows")
    cands += [os.path.join(wd, "Fonts", n) for n in ("ARIALNB.TTF", "arialnb.ttf", "bahnschrift.ttf", "arialbd.ttf")]
    cands += ["/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"]
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def font_candidates(extra=None) -> list:
    """Every .ttf/.otf the program may try: your Windows fonts, an optional folder you name, and a 'fonts' folder next to the script."""
    dirs = []
    if extra:
        dirs.append(Path(extra))
    dirs.append(Path(__file__).resolve().parent / "fonts")
    wd = os.environ.get("WINDIR")
    if wd:
        dirs.append(Path(wd) / "Fonts")
    la = os.environ.get("LOCALAPPDATA")
    if la:
        dirs.append(Path(la) / "Microsoft" / "Windows" / "Fonts")
    dirs += [Path("/usr/share/fonts"), Path.home() / ".fonts", Path("/Library/Fonts"), Path.home() / "Library" / "Fonts"]
    seen, out = set(), []
    for d in dirs:
        if d.is_dir():
            for f in d.rglob("*"):
                if f.suffix.lower() in (".ttf", ".otf") and f.name.lower() not in seen:
                    seen.add(f.name.lower())
                    out.append(str(f))
    return out


def match_font(samples: list, extra=None, log=True):
    """Pick the installed font whose letters best fit the English lettering.
    samples = [(text, target_mask_bool(h x w))]. Each candidate draws every line, fitted to the line's box (so a stretched
    original is allowed), and is scored by how much of the real ink it covers (dice overlap). Returns (path, score)."""
    from PIL import ImageFont
    cands = font_candidates(extra)
    best, scored = (None, -1.0), []
    for fp in cands:
        try:
            ImageFont.truetype(fp, 40)
            tot = 0.0
            for text, tgt in samples:
                h, w = tgt.shape
                r = render_line(text, w, h, fp) > 0.5
                inter = float(sum_((r & tgt)))
                tot += 2 * inter / max(1.0, float(sum_(r) + sum_(tgt)))
            sc = tot / len(samples)
        except Exception:  # noqa: BLE001
            fault()
            continue
        scored.append((sc, fp))
        if sc > best[1]:
            best = (fp, sc)
    if log and scored:
        top = sorted(scored, reverse=True)[:3]
        say("    font match: " + ", ".join(f"{Path(f).name} {s:.2f}" for s, f in top) + f"  (of {len(scored)} fonts)", flush=True)
    return best


_RETYPE_BACKEND: dict = {}


def retype_read(gray_crop: np.ndarray, rt: dict):
    """Text lines of a panel crop, from the cache or (once) from Gemini."""
    ok, buf = cv2.imencode(".png", gray_crop)
    png = buf.tobytes()
    key = hashlib.sha1(png).hexdigest()[:20]
    cp = Path(rt["cache_path"])
    try:
        cache = json.loads(cp.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        fault()
        cache = {}
    if key in cache:
        return cache[key]
    be = _RETYPE_BACKEND.get("gemini")
    if be is None:
        be = _RETYPE_BACKEND["gemini"] = GeminiBackend(rt.get("key") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
                                                      rt.get("model", "auto"), 0.5)
    lines = be.read_lines(png)
    if lines:
        try:
            cache = json.loads(cp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            fault()
            cache = {}
        cache[key] = lines
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, cp)
    return lines


def render_line(text: str, w: int, h: int, font_file: str) -> np.ndarray:
    """Crisp text mask (float 0-1, h x w) drawn with a font, fitted to the footprint of the English line it replaces."""
    from PIL import ImageDraw, ImageFont
    f = ImageFont.truetype(font_file, 200)
    l, t, r, b = f.getbbox(text)
    im = Image.new("L", (r - l + 8, b - t + 8), 0)
    ImageDraw.Draw(im).text((4 - l, 4 - t), text, font=f, fill=255)
    m = np.asarray(im, np.float32) / 255.0
    ys, xs = nonzero_(m > 0.05)
    if not len(xs):
        return np.zeros((h, w), np.float32)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    rh, rw = m.shape
    sx, sy = w / rw, h / rh
    if not 0.45 <= sx / sy <= 2.2:
        sx = sy = min(sx, sy)
    nw, nh = max(1, round(rw * sx)), max(1, round(rh * sy))
    m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w), np.float32)
    oy = max(0, (h - nh) // 2)
    out[oy:oy + min(h, nh), :min(w, nw)] = m[:h, :w]
    return out


class LocalBackend:
    """manga-ocr on your own machine: if it can read any characters in the crop, lettering is present."""
    name = "local"

    def __init__(self, force_cpu=False):
        try:
            from manga_ocr import MangaOcr
        except ImportError:
            raise SystemExit("The local option needs manga-ocr:   pip install manga-ocr\n"
                             "(it also installs PyTorch; the ~400 MB model downloads the first time it runs)")
        self.mocr = MangaOcr(force_cpu=force_cpu)

    def check(self, pngs: list):
        import io
        from PIL import Image
        res = []
        for png in pngs:
            try:
                text = self.mocr(Image.open(io.BytesIO(png)).convert("RGB"))
                res.append(bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff\uff10-\uff19\uff21-\uff5aA-Za-z0-9]", text)))
            except Exception:  # noqa: BLE001
                fault()
                res.append(None)
        return res


def _backend_names(mode: str) -> list:
    return {"none": [], "gemini": ["gemini"], "local": ["local"], "both": ["gemini", "local"]}[mode]


def _gemini_key(a):
    kf = getattr(a, "gemini_key_file", None)
    if kf:
        return Path(kf).read_text(encoding="utf-8").strip()
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def _retype_cfg(a, out):
    if not getattr(a, "retype_panels", False):
        return None
    key = _gemini_key(a)
    if not key:
        print("Retypeset needs a Gemini key (GEMINI_API_KEY or the key box) - lettering will be copied instead.", flush=True)
        return None
    return {"cache_path": str(work_dir(out) / "retype_cache.json"), "key": key,
            "model": getattr(a, "gemini_model", "auto"), "font": getattr(a, "retype_font", None),
            "font_dir": getattr(a, "font_dir", None)}


def make_backend(name: str, a):
    if name == "gemini":
        return GeminiBackend(_gemini_key(a), getattr(a, "gemini_model", "auto"), getattr(a, "ai_rps", 0.5))
    if name == "local":
        return LocalBackend(force_cpu=getattr(a, "local_cpu", False) or cpu_only())
    raise SystemExit(f"unknown AI backend {name}")


def _load_cache_file(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("verdicts", {})
    except Exception:  # noqa: BLE001
        fault()
        return {}


def _save_cache_file(path: Path, verdicts: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": 1, "verdicts": verdicts}), encoding="utf-8")
    os.replace(tmp, path)


def _ai_extract(job):
    path, white_thr, scope = job
    C = imread(path)
    items = []
    for it in _analyse_bubbles(C, white_thr=white_thr, inset=3, min_hole=0.004, max_hole=0.45):
        if scope == "all" or not it["h"]:
            crop = crop_for_ai(C, it["bbox"])
            items.append((crop_key(crop), cv2.imencode(".png", crop)[1].tobytes()))
    return str(path), items


def run_ai_scan(a, pages: list, out_root: Path):
    """Collect the bubbles whose lettering status is uncertain, ask the chosen backend(s), cache the answers.
    Returns the settings dict the cleaner uses, 'dryrun', or None when AI is off."""
    mode = getattr(a, "check_japanese", "none")
    names = _backend_names(mode)
    if not names:
        return None
    scope = getattr(a, "ai_scope", "ambiguous")
    cache_path = Path(a.ai_cache) if getattr(a, "ai_cache", None) else work_dir(out_root) / "ai_cache.json"
    cache = _load_cache_file(cache_path)
    workers = getattr(a, "workers", 2)
    print(f"AI check ({'+'.join(names)}): looking for uncertain bubbles on {len(pages)} pages ...", flush=True)
    wanted: dict = {}
    with ProcessPoolExecutor(workers, initializer=_worker_init) as ex:
        for _p, items in ex.map(_ai_extract, [(p, getattr(a, "white_thr", 244), scope) for p in pages], chunksize=4):
            for k, png in items:
                wanted.setdefault(k, png)
    todo = {n: [k for k in wanted if n not in cache.get(k, {})] for n in names}
    batch = max(1, int(getattr(a, "ai_batch", 12)))
    est = {n: math.ceil(len(v) / batch) for n, v in todo.items()}
    print(f"  {len(wanted)} distinct bubble crops; already answered in cache: "
          f"{sum(1 for k in wanted if all(n in cache.get(k, {}) for n in names))}", flush=True)
    for n in names:
        if n == "local":
            print(f"  local: {len(todo[n])} crops to read on this PC (nothing is sent anywhere)", flush=True)
        else:
            print(f"  {n}: {len(todo[n])} crops to check = about {est[n]} request(s) of up to {batch} crops", flush=True)
    if getattr(a, "ai_dry_run", False):
        print("  (estimate only - nothing was sent)")
        return "dryrun"
    for n in names:
        if n == "gemini" and est[n] > getattr(a, "ai_max_calls", 3000):
            raise SystemExit(f"Gemini would need about {est[n]} requests, above the safety limit of "
                             f"{a.ai_max_calls}. Raise --ai-max-calls or narrow the pages.")
    for n in names:
        keys = todo[n]
        if not keys:
            continue
        t0 = time.time()
        if n == "local":
            print("  loading the local model ... (the very first time this downloads about 400 MB and can take several "
                  "minutes with no other output; later runs start in seconds)", flush=True)
        be = make_backend(n, a)
        nb = batch if n == "gemini" else min(batch, 4)
        print(f"  {n} ready after {time.time() - t0:.0f}s - checking {len(keys)} crops", flush=True)
        t1 = time.time()
        for i in range(0, len(keys), nb):
            chunk = keys[i:i + nb]
            for k, v in zip(chunk, be.check([wanted[k] for k in chunk])):
                if v is not None:
                    cache.setdefault(k, {})[n] = bool(v)
            done = min(i + nb, len(keys))
            if (i // nb) % 5 == 4:
                _save_cache_file(cache_path, cache)
            el = time.time() - t1
            eta = el / done * (len(keys) - done)
            print(f"    {done}/{len(keys)}  ({el:.0f}s, about {eta:.0f}s left)  {n} crops checked", flush=True)
        _save_cache_file(cache_path, cache)
    _save_cache_file(cache_path, cache)
    return {"cache_path": str(cache_path), "backends": names, "combine": getattr(a, "ai_combine", "all"), "scope": scope}


def cmd_selftest_ai(a):
    names = _backend_names(a.check_japanese) or ["gemini", "local"]
    blank = np.full((120, 90, 3), 255, np.uint8)
    cv2.rectangle(blank, (1, 1), (88, 118), (0, 0, 0), 3)
    text = blank.copy()
    cv2.putText(text, "A7", (14, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    pngs = [cv2.imencode(".png", im)[1].tobytes() for im in (blank, text)]
    bad = 0
    for n in names:
        try:
            print(f"[{n}] starting ...", flush=True)
            be = make_backend(n, a)
            if n == "gemini":
                print(f"[{n}] model: {be.pick_model()}", flush=True)
            t0 = time.time()
            r = be.check(pngs)
            ok = r == [False, True]
            print(f"[{n}] blank bubble -> {r[0]}   bubble with 'A7' -> {r[1]}   ({time.time() - t0:.1f}s)   "
                  f"{'OK' if ok else 'UNEXPECTED (expected False, True)'}", flush=True)
            bad += 0 if ok else 1
        except SystemExit as e:
            print(f"[{n}] PROBLEM: {e}", flush=True)
            bad += 1
        except Exception as e:  # noqa: BLE001
            fault()
            print(f"[{n}] PROBLEM: {type(e).__name__}: {e}", flush=True)
            bad += 1
    print("self-test " + ("passed" if not bad else f"finished with {bad} problem(s)"), flush=True)
    sys.exit(1 if bad else 0)


def _clean_one(args):
    src, dst, white_thr, ai, out_root, review = args
    review_name = Path(src).parent.name + "__" + Path(dst).stem + ".jpg"
    src, dst = Path(src), Path(dst)
    C = imread(src)
    out, cl = clean_page(C, white_thr=white_thr, ai=ai)
    if review:
        draft_write(out_root, dst, {"color": str(src)}, C, out, None, untouched=True)
        return str(src), str(dst), cl
    if cl:
        save_page(dst, out, src)
        h = 1100 / C.shape[0]
        both = np.hstack([cv2.resize(C, None, fx=h, fy=h), cv2.resize(out, None, fx=h, fy=h)])
        imwrite(work_dir(out_root) / "_review_clean" / review_name, both, 85)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(src, dst)
    return str(src), str(dst), cl


def cmd_clean(a, pages: list[Path] | None = None, out_root: Path | None = None, names: dict | None = None):
    out_root = Path(out_root or a.out)
    if pages is None:
        folders = collect_folders(a.color, a.color_glob)
        pages = [p for f in folders for p in pages_in(f)]
    ai = run_ai_scan(a, pages, out_root)
    if ai == "dryrun":
        return
    dup_names = out_folders(pages) if names is None else names
    review = bool(getattr(a, "review", False))
    jobs = [(p, flat_out(out_root, p, dup_names), a.white_thr, ai, out_root, review) for p in pages]
    print(f"cleaning {len(jobs)} colour pages -> {out_root}")
    log, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers, initializer=_worker_init) as ex:
        for n, (src, dst, cl) in enumerate(ex.map(_clean_one, jobs, chunksize=2), 1):
            log.append({"page": src, "output": dst, "bubbles_cleaned": len(cl)})
            if n % 25 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}  ({time.time() - t0:.0f}s)", flush=True)
    work_dir(out_root).mkdir(parents=True, exist_ok=True)
    work_dir(out_root).mkdir(parents=True, exist_ok=True)
    with open(work_dir(out_root) / "clean_report.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["page", "output", "bubbles_cleaned"])
        w.writeheader()
        w.writerows(log)
    changed = sum(1 for r in log if r["bubbles_cleaned"])
    print(f"done. {changed} of {len(log)} pages needed cleaning - before/after images in {work_dir(out_root) / '_review_clean'}")


def cmd_pair(a):
    C, E = imread(a.color), imread(a.english)
    r = register_gray(cv2.cvtColor(E, cv2.COLOR_BGR2GRAY), cv2.cvtColor(C, cv2.COLOR_BGR2GRAY))
    if r is None:
        sys.exit("Could not align these two pages (not the same artwork?).")
    M, n, err = r
    print(f"aligned: {n} inliers, median error {err:.2f}px, scale {np.hypot(M[0,0], M[1,0]):.3f}")
    ai = run_ai_scan(a, [Path(a.color)], Path(a.out).parent)
    if ai == "dryrun":
        return
    out, rep = composite(C, E, M, white_thr=a.white_thr, inset=a.inset, margin_text=a.margin_text,
                         clean_japanese=a.clean_japanese, free_text=False, ai=ai, auto_centre=getattr(a, "auto_centre", True), centre_all=getattr(a, "centre_all", False), dark_boxes=getattr(a, "dark_boxes", True), tint_panels=getattr(a, "tint_panels", True), tables=getattr(a, "tables", True), retype=_retype_cfg(a, Path(a.out)),
                         nudges=load_nudges(getattr(a, "nudges", None)).get(Path(a.color).name),
                         want_layers=(getattr(a, "format", "jpg") in ("psd", "both") or Path(a.out).suffix.lower() == ".psd"))
    pd = rep.pop("_psd", None)
    if Path(a.out).suffix.lower() != ".psd" and getattr(a, "format", "jpg") != "psd":
        save_page(a.out, out, a.color)
    if pd is not None:
        write_psd(Path(a.out).with_suffix(".psd"), pd["base"], pd["layer"], pd["moves"], pd["original"] if getattr(a, "psd_original", False) else None)
        print(f"layered PSD written: {Path(a.out).with_suffix('.psd')}")
    print(f"bubbles filled: {rep['accepted']}   skipped: {len(rep['skipped'])}   unplaced English: {len(rep['unplaced_english'])}"
          f"   clipped: {len(rep['clipped'])}"
          f"   margin-text px: {rep['margin_text_px']}")
    if rep.get("centre"):
        print(f"centring: moved {rep['centre'].get('moved', 0)} block(s); left alone because you moved them by hand: {rep['centre'].get('hand', 0)}"
              + ("  (use --centre-all to centre those too)" if rep['centre'].get('hand') else ""))
    if a.debug:
        for s in rep["skipped"]:
            print("  skipped", s["bbox"], s["why"], f"(hole={s['hole']} ink={s['e_ink']} agree={s['agree']})")
        for u in rep["unplaced_english"]:
            print("  UNPLACED English text near", u["bbox"])
        for u in rep["clipped"]:
            print("  CLIPPED English text at bubble", u["bbox"], u["spill_px"], "px spill")
        dbg = C.copy()
        for b in rep["bubbles"]:
            x, y, w, h = b["bbox"]
            cv2.rectangle(dbg, (x, y), (x + w, y + h), (0, 200, 0), 4)
        for s in rep["skipped"]:
            x, y, w, h = s["bbox"]
            cv2.rectangle(dbg, (x, y), (x + w, y + h), (0, 0, 255), 4)
        imwrite(Path(a.out).with_suffix(".debug.jpg"), dbg, 80)


def add_ai_args(p):
    p.add_argument("--check-japanese", choices=["none", "gemini", "local", "both"], default="none",
                   help="look-only AI check: is there still lettering inside a bubble? The AI answers yes/no; it never edits pixels")
    p.add_argument("--gemini-model", default="auto", help="Gemini model name, or 'auto' to pick a current Flash model")
    p.add_argument("--gemini-key-file", help="text file holding your Gemini API key (or set GEMINI_API_KEY)")
    p.add_argument("--ai-scope", choices=["ambiguous", "all"], default="ambiguous",
                   help="ambiguous: only ask about bubbles the pixel rules are unsure of; all: also let the AI veto a wipe")
    p.add_argument("--ai-combine", choices=["all", "any"], default="all",
                   help="with --check-japanese both: wipe only if both say lettering (all) or if either does (any)")
    p.add_argument("--ai-cache", help="where answers are stored so nothing is asked twice (default: in the work-files folder next to the output)")
    p.add_argument("--ai-batch", type=int, default=12, help="bubble crops per Gemini request")
    p.add_argument("--ai-rps", type=float, default=0.5, help="max Gemini requests per second")
    p.add_argument("--ai-max-calls", type=int, default=3000, help="refuse to start if it would need more Gemini requests than this")
    p.add_argument("--ai-dry-run", action="store_true", help="only count the crops/requests that would be needed")
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu",
                   help="where the look-only AI models run: gpu (default; falls back to the CPU, and says so, when there is no usable GPU) or cpu (the GPU is never touched). The page work itself always runs on the CPU")
    p.add_argument("--local-cpu", action="store_true", help="run the local model on the CPU even if a GPU exists")


def cli_main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--white-thr", type=int, default=244, help="min RGB value that counts as bubble-white (lower if bubbles are slightly grey)")
        p.add_argument("--inset", type=int, default=4, help="px kept clear of the bubble outline")
        p.add_argument("--no-clean-japanese", dest="clean_japanese", action="store_false", default=True,
                       help="do NOT wipe leftover Japanese lettering inside the colour bubbles first (wiping is on by default)")
        p.add_argument("--clean-japanese", dest="clean_japanese", action="store_true", help=argparse.SUPPRESS)
        p.add_argument("--review", action="store_true", default=False,
                       help="save nothing yet: make drafts, to be looked through, fixed and saved page by page in the window's Review tab")
        p.add_argument("--skip-existing", dest="skip_existing", action="store_true", default=False,
                       help="do NOT overwrite pages that already exist in the output folder: only pages that are missing there are made (re-run a big batch without redoing finished pages)")
        p.add_argument("--no-skip-cover", dest="skip_cover", action="store_false", default=True, help="letter the cover pages too (by default they go in as they are)")
        p.add_argument("--cover-names", default=COVER_NAMES, help="how the file name of a cover page looks; several with ; between them (default: \"%(default)s\")")
        p.add_argument("--auto-centre", dest="auto_centre", action="store_true", default=True, help=argparse.SUPPRESS)
        p.add_argument("--centre-all", dest="centre_all", action="store_true",
                       help="centre every block, even ones you moved by hand (their hand moves are dropped)")
        p.add_argument("--model", dest="use_model_flag", action="store_true",
                       help="also use the built-in bubble-outline model (needs: pip install onnxruntime) to split bubbles that merge into one white area. Off by default: on the test volume it changed nothing")
        p.add_argument("--no-text-finder", dest="no_text_finder", action="store_true",
                       help="do not take the second look for missed Japanese (it is on by itself when rfdetr-seg-2xlarge.onnx is in Downloads / the models folder and onnxruntime is installed)")
        p.add_argument("--ai-bubbles", dest="ai_bubbles", action="store_true",
                       help="ask Gemini to outline the bubbles on each page (one request per page, cached) so touching bubbles are told apart. Look-only: it never changes pixels. Needs your Gemini key")
        p.add_argument("--no-model", dest="no_model", action="store_true", help=argparse.SUPPRESS)
        p.add_argument("--no-auto-centre", dest="auto_centre", action="store_false",
                       help="do NOT centre each block of lettering in its bubble (centring is on by default; hand-moved blocks are always left alone)")
        p.add_argument("--no-dark-boxes", dest="dark_boxes", action="store_false",
                       help="do not rebuild caption boxes on flat dark panels (fill the old box with the panel colour, place the English box)")
        p.add_argument("--process-bw", dest="bw_process", action="store_true",
                       help="also letter black-and-white pages: needed when the pages to letter are a B/W edition (by default B/W pages are taken to be in English already and are copied through unchanged)")
        p.add_argument("--no-tables", dest="tables", action="store_false",
                       help="do not rebuild menu-table rows (cells and label column)")
        p.add_argument("--no-tint-panels", dest="tint_panels", action="store_false",
                       help="do not rebuild lettering on tinted information panels (tables)")
        p.add_argument("--retypeset-panels", dest="retype_panels", action="store_true",
                       help="on tinted panels (tables) draw the English with a font instead of copying the scan (reads the words with Gemini; needs a key)")
        p.add_argument("--retype-font", help="force this font file (.ttf/.otf) for --retypeset-panels (default: the program picks the best match itself)")
        p.add_argument("--font-dir", help="extra folder of fonts to try when matching (a 'fonts' folder next to the script is tried too)")
        p.add_argument("--free-text", action="store_true", help=argparse.SUPPRESS)
        p.add_argument("--format", choices=["jpg", "psd", "both"], default="jpg",
                       help="output format: jpg (default), psd (layered: white background, cleaned page, one text layer) or both")
        p.add_argument("--psd-original", action="store_true", help="PSD only: also include the untouched colour page as a hidden layer")
        p.add_argument("--nudges", help="hand-adjustment file (default: lettering_transplant_nudges.json next to this script)")
        p.add_argument("--clean-unmatched", action="store_true",
                       help="colour pages with no English match are written cleaned-only instead of being skipped")
        add_ai_args(p)
        p.add_argument("--margin-text", action="store_true", help="also copy loose English dialogue that sits on the white page margin")

    def matching(p):
        p.add_argument("--color", action="append", required=True, help="folder(s) of colour pages (repeatable)")
        p.add_argument("--color-glob", default="*")
        p.add_argument("--english", action="append", required=True, help="folder(s) of English pages (repeatable)")
        p.add_argument("--english-glob", default="*")
        p.add_argument("--workers", type=parse_workers, default=recommend_workers("balanced"), help="a number, or light / balanced / full (default balanced: half the cores, so the PC stays usable)")
        p.add_argument("--force-workers", dest="force_workers", action="store_true", default=False, help="use exactly --workers workers even when the free memory looks too small for them")
        p.add_argument("--shortlist", type=int, default=6)
        p.add_argument("--min-inliers", type=int, default=60)

    p = sub.add_parser("pair"); p.add_argument("--color", required=True); p.add_argument("--english", required=True)
    p.add_argument("--out", required=True); p.add_argument("--debug", action="store_true"); common(p)

    p = sub.add_parser("match"); matching(p); p.add_argument("--out", default=".", help="where matches.json goes"); p.add_argument("--map")

    p = sub.add_parser("run"); p.add_argument("--map", required=True); p.add_argument("--out", required=True)
    p.add_argument("--workers", type=parse_workers, default=recommend_workers("balanced"), help="a number, or light / balanced / full (default balanced: half the cores, so the PC stays usable)")
    p.add_argument("--force-workers", dest="force_workers", action="store_true", default=False, help="use exactly --workers workers even when the free memory looks too small for them")
    p.add_argument("--include-weak", action="store_true"); common(p)

    p = sub.add_parser("clean", help="wipe leftover lettering inside colour bubbles; no English pages needed")
    p.add_argument("--color", action="append", required=True); p.add_argument("--color-glob", default="*")
    p.add_argument("--out", required=True); p.add_argument("--workers", type=parse_workers, default=recommend_workers("balanced"), help="a number, or light / balanced / full (default balanced: half the cores, so the PC stays usable)")
    p.add_argument("--white-thr", type=int, default=244)
    add_ai_args(p)

    p = sub.add_parser("flatten", help="finished pages of the whole output folder in '<output> - Jpeg' (after editing the PSDs by hand)")
    p.add_argument("--out", required=True); p.add_argument("--workers", type=int, default=4)
    sub.add_parser("check-pc", help="show how strong this PC is and how many workers to use")

    p = sub.add_parser("selftest-ai", help="check that the Gemini key / local model work (sends two tiny test crops)")
    add_ai_args(p)

    p = sub.add_parser("install-model", help="one-time: copy bubble model file(s) (.onnx) into the models folder so no program version has to carry or re-download them")
    p.add_argument("files", nargs="*", help="path(s) to .onnx model file(s); with none, Downloads and the program folder are searched")

    p = sub.add_parser("bubbles-test", help="try the Gemini bubble outlines on a few pages and save a picture of what it found")
    p.add_argument("images", nargs="+", help="colour page image(s)")
    p.add_argument("--out", required=True, help="folder for the pictures")
    p.add_argument("--gemini-key-file", help="text file holding your Gemini API key (or set GEMINI_API_KEY)")
    p.add_argument("--gemini-model", default="auto")

    p = sub.add_parser("auto"); matching(p); p.add_argument("--out", required=True); p.add_argument("--include-weak", action="store_true"); common(p)

    a = ap.parse_args()
    if getattr(a, "device", "gpu") == "cpu":
        os.environ["LT_DEVICE"] = "cpu"
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if getattr(a, "use_model_flag", False):
        os.environ["LT_USE_MODEL"] = "1"
    if getattr(a, "no_model", False):
        os.environ["LT_NO_MODEL"] = "1"
    if getattr(a, "gemini_model", None) and a.gemini_model != "auto":
        os.environ["LT_GEMINI_MODEL"] = a.gemini_model
    if getattr(a, "ai_bubbles", False):
        _k = _gemini_key(a)
        if not _k:
            raise SystemExit("--ai-bubbles needs your Gemini key (GEMINI_API_KEY, or --gemini-key-file).")
        os.environ["GEMINI_API_KEY"] = _k
        os.environ["LT_GEMINI_BUBBLES"] = "1"
    if a.cmd == "bubbles-test":
        cmd_bubbles_test(a)
        raise SystemExit(0)
    if a.cmd == "install-model":
        cmd_install_model(a)
        raise SystemExit(0)
    if a.cmd == "pair":
        cmd_pair(a)
    elif a.cmd == "match":
        cmd_match(a)
    elif a.cmd == "clean":
        cmd_clean(a)
    elif a.cmd == "flatten":
        cmd_flatten(a)
    elif a.cmd == "check-pc":
        print(pc_report())
    elif a.cmd == "selftest-ai":
        cmd_selftest_ai(a)
    elif a.cmd == "run":
        cmd_run(a)
    else:
        a.map = str(work_dir(a.out) / "matches.json")
        rows = cmd_match(a)
        cmd_run(a, rows)


try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk
    _TkRoot, _TtkLabelFrame = tk.Tk, ttk.LabelFrame
except Exception:  # noqa: BLE001  - no tkinter: the command line still works
    tk = ttk = filedialog = messagebox = scrolledtext = None
    _TkRoot = _TtkLabelFrame = object

HERE = Path(__file__).resolve().parent
def _has(mod: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(mod) is not None


def find_cli() -> tuple[Path, bool, str]:
    """The command-line code lives in this same file; the window runs it as a child process."""
    me = Path(__file__).resolve()
    return me, True, me.name


SETTINGS = _appdata_file("lettering_transplant_gui.json")


def _protect(text: str):
    """Encrypt a secret for THIS Windows account only (DPAPI) and return base64 text, or None when that is not possible
    (not Windows). Nothing readable is ever written."""
    if os.name != "nt" or not text:
        return None
    try:
        import base64
        import ctypes
        from ctypes import wintypes

        class BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]
        raw = text.encode("utf-8")
        buf = ctypes.create_string_buffer(raw, len(raw))
        bin_, bout = BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), BLOB()
        crypt32, k32 = ctypes.windll.crypt32, ctypes.windll.kernel32  # type: ignore[attr-defined]
        k32.LocalFree.argtypes = [ctypes.c_void_p]
        if not crypt32.CryptProtectData(ctypes.byref(bin_), "lettering transplant", None, None, None, 0, ctypes.byref(bout)):
            return None
        try:
            return base64.b64encode(ctypes.string_at(bout.pbData, bout.cbData)).decode("ascii")
        finally:
            k32.LocalFree(bout.pbData)
    except Exception:  # noqa: BLE001
        fault()
        return None


def _unprotect(b64: str):
    if os.name != "nt" or not b64:
        return None
    try:
        import base64
        import ctypes
        from ctypes import wintypes

        class BLOB(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]
        raw = base64.b64decode(b64)
        buf = ctypes.create_string_buffer(raw, len(raw))
        bin_, bout = BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), BLOB()
        crypt32, k32 = ctypes.windll.crypt32, ctypes.windll.kernel32  # type: ignore[attr-defined]
        k32.LocalFree.argtypes = [ctypes.c_void_p]
        if not crypt32.CryptUnprotectData(ctypes.byref(bin_), None, None, None, None, 0, ctypes.byref(bout)):
            return None
        try:
            return ctypes.string_at(bout.pbData, bout.cbData).decode("utf-8")
        finally:
            k32.LocalFree(bout.pbData)
    except Exception:  # noqa: BLE001
        fault()
        return None
_work = work_dir


AUTOLOG = HERE / "lettering_transplant_last_run.log"
if os.name != "nt" and not os.access(HERE, os.W_OK) or ".app/Contents" in str(HERE):          # a Mac app or a system folder is not written to
    AUTOLOG = SETTINGS.with_name(AUTOLOG.name)
NUDGES = NUDGE_FILE


def _load_nudges() -> dict:
    try:
        return json.loads(NUDGES.read_text(encoding="utf-8")).get("pages", {})
    except Exception:  # noqa: BLE001
        fault()
        return {}


def _save_nudges(pages: dict) -> None:
    pages = {k: v for k, v in pages.items() if v}
    NUDGES.write_text(json.dumps({"version": 1, "pages": pages}, ensure_ascii=False, indent=1), encoding="utf-8")
IMG_TYPES = [("Images", "*.jpg *.jpeg *.png *.webp *.avif *.bmp"), ("All files", "*.*")]


def open_path(p) -> None:
    p = str(p)
    try:
        if sys.platform.startswith("win"):
            os.startfile(p)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", p])
        else:
            subprocess.Popen(["xdg-open", p])
    except Exception as e:  # noqa: BLE001
        fault()
        messagebox.showerror("Could not open", f"{p}\n\n{e}")


def _start_dir(remembered: str = "", current: str = "") -> str:
    """Where a folder / file dialog opens: beside whatever is already in that field, else where this same picker was last used."""
    for c in (current, remembered):
        if not c:
            continue
        try:
            q = Path(c).parent
            while not q.is_dir() and q != q.parent:
                q = q.parent
            if q.is_dir():
                return str(q)
        except Exception:  # noqa: BLE001
            fault()
            continue
    return ""


class VolumePicker(tk.Toplevel if tk else object):
    """The sub-folders of one folder; several can be selected (click and drag, Shift, Ctrl, or Select all)."""

    def __init__(self, master, parent: str):
        super().__init__(master)
        self.title("Add volumes")
        self.transient(master.winfo_toplevel())
        self.geometry("620x520")
        self.minsize(420, 300)
        self.result: list = []
        self.parent_dir = Path(parent)
        try:
            self.all = sorted((q.name for q in self.parent_dir.iterdir() if q.is_dir() and not q.name.startswith(".")), key=natkey)
        except OSError:
            self.all = []
        f = ttk.Frame(self, padding=10)
        f.pack(fill="both", expand=True)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(2, weight=1)
        ttk.Label(f, text=str(self.parent_dir), foreground="#666").grid(row=0, column=0, columnspan=2, sticky="w")
        a = ttk.Frame(f)
        a.grid(row=1, column=0, columnspan=2, sticky="ew", pady=8)
        ttk.Label(a, text="Show only names containing:").pack(side="left")
        self.v_find = tk.StringVar()
        self.e_find = ttk.Entry(a, textvariable=self.v_find, width=24)
        self.e_find.pack(side="left", padx=6)
        self.v_find.trace_add("write", lambda *_: self._fill())
        self.lb = tk.Listbox(f, selectmode="extended", activestyle="none", exportselection=False)
        self.lb.grid(row=2, column=0, sticky="nsew")
        sb = ttk.Scrollbar(f, command=self.lb.yview)
        sb.grid(row=2, column=1, sticky="ns")
        self.lb.configure(yscrollcommand=sb.set)
        ttk.Label(f, text="Shift + click selects a range, Ctrl + click adds one.", foreground="#666").grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        b = ttk.Frame(f)
        b.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Button(b, text="Select all", command=self.select_all).pack(side="left")
        ttk.Button(b, text="Select none", command=lambda: (self.lb.selection_clear(0, "end"), self._count())).pack(side="left", padx=6)
        ttk.Button(b, text="Cancel", command=self.destroy).pack(side="right")
        self.b_ok = ttk.Button(b, text="Add", command=self.ok)
        self.b_ok.pack(side="right", padx=6)
        self.lb.bind("<<ListboxSelect>>", lambda e: self._count())
        self.lb.bind("<Double-Button-1>", lambda e: self.ok())
        self.lb.bind("<Control-a>", lambda e: self.select_all() or "break")
        self.bind("<Return>", lambda e: self.ok())
        self.bind("<Escape>", lambda e: self.destroy())
        self._fill()

    def _fill(self):
        """The list for what is typed. What was selected and is still shown stays selected."""
        keep = {self.lb.get(i) for i in self.lb.curselection()}
        t = self.v_find.get().strip().lower()
        self.lb.delete(0, "end")
        for n in self.all:
            if t in n.lower():
                self.lb.insert("end", n)
                if n in keep:
                    self.lb.selection_set("end")
        self._count()

    def _count(self):
        n = len(self.lb.curselection())
        self.b_ok.configure(text=f"Add {n} folder{'s' if n != 1 else ''}" if n else "Add", state="normal" if n else "disabled")

    def select_all(self):
        self.lb.selection_set(0, "end")
        self._count()

    def ok(self):
        self.result = [str(self.parent_dir / self.lb.get(i)) for i in self.lb.curselection()]
        if self.result:
            self.destroy()

    def run(self) -> list:
        self.update_idletasks()
        self.grab_set()
        self.e_find.focus_set()
        self.wait_window()
        return self.result


class FolderList(_TtkLabelFrame):
    """A small list of folders (Add / Remove) plus a sub-folder name filter."""

    def __init__(self, master, title: str, glob: str, hint: str):
        super().__init__(master, text=title, padding=8)
        self.columnconfigure(0, weight=1)
        self.lb = tk.Listbox(self, height=4, activestyle="none", exportselection=False, selectmode="extended")
        self.lb.grid(row=0, column=0, sticky="nsew")
        self.lb.bind("<Delete>", lambda e: self.remove())
        self.lb.bind("<Control-a>", lambda e: self.lb.selection_set(0, "end") or "break")
        sb = ttk.Scrollbar(self, command=self.lb.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.lb.configure(yscrollcommand=sb.set)
        bt = ttk.Frame(self)
        bt.grid(row=0, column=2, sticky="ns", padx=(8, 0))
        ttk.Button(bt, text="Add folder…", command=self.add).pack(fill="x")
        ttk.Button(bt, text="Add volumes…", command=self.add_many).pack(fill="x", pady=(4, 0))
        ttk.Button(bt, text="Remove", command=self.remove).pack(fill="x", pady=(4, 0))
        row = ttk.Frame(self)
        row.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Label(row, text="Only sub-folders named like:").pack(side="left")
        self.glob = tk.StringVar(value=glob)
        ttk.Entry(row, textvariable=self.glob, width=22).pack(side="left", padx=6)
        ttk.Label(row, text=hint, foreground="#666").pack(side="left")
        self.last_dir = ""
        self.on_pick = None

    def add(self):
        d = filedialog.askdirectory(title="Choose a folder", initialdir=_start_dir(self.last_dir, (self.paths() or [""])[-1]) or None)
        if d:
            self.last_dir = str(Path(d))
            if self.on_pick:
                self.on_pick()
            if d not in self.paths():
                self.lb.insert("end", d)

    def add_many(self):
        """Pick the folder that holds the volumes, then tick off as many of them as you like in one go."""
        have = self.paths()
        d = filedialog.askdirectory(title="Choose the folder that holds the volumes", initialdir=_start_dir(self.last_dir, (have or [""])[-1]) or None)
        if not d:
            return
        self.last_dir = str(Path(d))
        if self.on_pick:
            self.on_pick()
        new = VolumePicker(self, d).run()
        if not new:
            return
        up = os.path.normcase(os.path.normpath(d))
        for i in reversed(range(len(have))):
            if os.path.normcase(os.path.normpath(have[i])) == up:
                self.lb.delete(i)
        seen = {os.path.normcase(os.path.normpath(p)) for p in self.paths()}
        for p in new:
            if os.path.normcase(os.path.normpath(p)) not in seen:
                self.lb.insert("end", p)
        self.lb.see("end")

    def remove(self):
        for i in reversed(self.lb.curselection()):
            self.lb.delete(i)

    def paths(self) -> list[str]:
        return list(self.lb.get(0, "end"))

    def set(self, paths: list[str]):
        self.lb.delete(0, "end")
        for p in paths:
            self.lb.insert("end", p)


class ReviewTab(ttk.Frame if tk else object):
    """Page by page before saving: left the finished page, right the English page lined up with it."""
    BOX = (("clean", "Clean Japanese text", "clean_box"), ("patch", "Undo white patch", "unpatch"), ("fill", "Fill patch with colour", "fill_patch"), ("back", "Return Japanese text", "japanese_back"),
           ("centre", "Centre text in bubble", "centre_box"), ("copy", "Copy English here", "copy_box"), ("edge", "White edge", "edge_box"))
    HINT = {"mark": "Drag a red box around a mistake, then press what should happen there (or keys 1-7). The box stays, so you can press more than one.",
            "move": "Click English text to pick it up, then drag it. Drag a corner to resize. Delete removes it. Arrow keys nudge. For part of a text, drag a box around it.",
            "copy": "Drag a box around missed lettering, on either picture. It lands in the same place, ready to drag.",
            "erase": "Paint over what should go. It's filled with the flat colour around it, never redrawn.",
            "restore": "Paint over a spot to bring back the original page there."}

    def __init__(self, master, app):
        super().__init__(master, padding=6)
        self.app = app
        self.pages, self.item, self.state_ = [], {}, {}
        self.cur, self.pg = None, None
        self.scale, self.ox, self.oy, self.fit = 1.0, 0.0, 0.0, True
        self.drag, self._ph, self._job, self._savejob, self._dirty = None, {}, None, None, False
        from concurrent.futures import ThreadPoolExecutor
        self.pool, self.saver, self.ahead, self.saving = ThreadPoolExecutor(1), ThreadPoolExecutor(1), {}, set()
        self.v_tool, self.v_shape = tk.StringVar(value="mark"), tk.StringVar(value="Brush")
        self.v_what, self.v_size = tk.StringVar(value="Japanese / page"), tk.IntVar(value=24)
        self.v_orig, self.v_doubt = tk.BooleanVar(value=False), tk.BooleanVar(value=True)
        self.v_msg, self.v_head = tk.StringVar(value=self.HINT["mark"]), tk.StringVar(value="Nothing to review yet. In Batch, tick \"Review pages before saving\" and press Start.")
        self.red = None
        self.v_lay = [tk.BooleanVar(value=True) for _ in range(3)]
        self.v_miss = tk.BooleanVar(value=False)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        a = ttk.Frame(self)
        a.grid(row=0, column=0, sticky="ew")
        ttk.Button(a, text="◀ Previous", command=lambda: self.step(-1)).pack(side="left")
        ttk.Button(a, text="Next ▶", command=lambda: self.step(1)).pack(side="left", padx=(4, 10))
        self.b_save = ttk.Button(a, text="Save page and go on  (Ctrl+Enter)", command=self.save_next)
        self.b_save.pack(side="left")
        self.b_all = ttk.Button(a, text="Save ALL pages", command=self.save_all)
        self.b_all.pack(side="left", padx=(6, 0))
        self._all = None
        ttk.Button(a, text="Undo", width=6, command=self.undo).pack(side="left", padx=(14, 2))
        ttk.Button(a, text="Redo", width=6, command=self.redo).pack(side="left")
        ttk.Button(a, text="Start this page over", command=self.reset).pack(side="left", padx=(6, 0))
        ttk.Button(a, text="Copy log of this page", command=lambda: self.app.copy_log(self.cur)).pack(side="left", padx=(6, 0))
        ttk.Label(a, textvariable=self.v_head).pack(side="left", padx=14)

        bb = ttk.Frame(self)
        bb.grid(row=1, column=0, sticky="ew", pady=6)
        b, d, l = ttk.Frame(bb), ttk.Frame(bb), ttk.Frame(bb)
        for f in (b, d, l):
            f.pack(fill="x", pady=(0, 4))
        ttk.Label(d, text="In the red box:").pack(side="left", padx=(0, 6))
        self.b_red = []
        for i, (k, t, _f) in enumerate(self.BOX):
            w = ttk.Button(d, text=f"{i + 1}  {t}", command=lambda k=k: self.in_box(k), state="disabled")
            w.pack(side="left", padx=(0, 4))
            self.b_red.append(w)
        ttk.Label(l, text="Layers:").pack(side="left", padx=(0, 6))
        for v, t in zip(self.v_lay, ("English text", "Cleaned parts", "Colour page")):
            ttk.Checkbutton(l, text=t, variable=v, command=self.draw).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(l, text="Show missing English in red", variable=self.v_miss, command=self.draw).pack(side="left", padx=(10, 8))
        for v, t in (("mark", "Red box"), ("move", "Move text"), ("copy", "Copy from English"), ("erase", "Erase"), ("restore", "Restore original")):
            ttk.Radiobutton(b, text=t, value=v, variable=self.v_tool, command=self._tool).pack(side="left", padx=(0, 8))
        ttk.Label(b, text="Erase:").pack(side="left", padx=(8, 3))
        ttk.Combobox(b, textvariable=self.v_what, values=["Japanese / page", "English text"], width=15, state="readonly").pack(side="left")
        ttk.Combobox(b, textvariable=self.v_shape, values=["Brush", "Box"], width=6, state="readonly").pack(side="left", padx=(8, 3))
        ttk.Label(b, text="size").pack(side="left")
        ttk.Spinbox(b, from_=2, to=300, increment=4, textvariable=self.v_size, width=4).pack(side="left", padx=(3, 12))
        ttk.Checkbutton(b, text="Show original page", variable=self.v_orig, command=self.draw).pack(side="left")
        ttk.Checkbutton(b, text="Mark doubtful spots", variable=self.v_doubt, command=self.draw).pack(side="left", padx=8)
        ttk.Button(b, text="Fit", width=4, command=self.zoom_fit).pack(side="right")
        ttk.Button(b, text="+", width=3, command=lambda: self.zoom(1.25)).pack(side="right", padx=2)
        ttk.Button(b, text="−", width=3, command=lambda: self.zoom(0.8)).pack(side="right")

        m = ttk.Frame(self)
        m.grid(row=2, column=0, sticky="nsew")
        m.rowconfigure(1, weight=1)
        m.columnconfigure(2, weight=1, uniform="p")
        m.columnconfigure(3, weight=1, uniform="p")
        ttk.Label(m, text="Pages").grid(row=0, column=0, sticky="w")
        ttk.Label(m, text="Finished page (work here)").grid(row=0, column=2, sticky="w")
        ttk.Label(m, text="English page").grid(row=0, column=3, sticky="w", padx=(6, 0))
        self.tree = ttk.Treeview(m, show="tree", selectmode="browse", height=8)
        self.tree.column("#0", width=170, stretch=False)
        self.tree.grid(row=1, column=0, sticky="ns")
        sb = ttk.Scrollbar(m, orient="vertical", command=self.tree.yview)
        sb.grid(row=1, column=1, sticky="ns", padx=(0, 6))
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.tag_configure("saved", foreground="#1a7f37")
        self.tree.tag_configure("doubt", foreground="#b35900")
        self.tree.tag_configure("wait", foreground="#999")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree)
        self.L = tk.Canvas(m, background="#2b2b2b", highlightthickness=0, width=300, height=300, takefocus=1)
        self.R = tk.Canvas(m, background="#2b2b2b", highlightthickness=0, width=300, height=300, takefocus=1)
        self.L.grid(row=1, column=2, sticky="nsew")
        self.R.grid(row=1, column=3, sticky="nsew", padx=(6, 0))
        for c in (self.L, self.R):
            c.bind("<Configure>", lambda e: self.later())
            c.bind("<ButtonPress-1>", self._down)
            c.bind("<B1-Motion>", self._move)
            c.bind("<ButtonRelease-1>", self._up)
            for n in (2, 3):
                c.bind(f"<ButtonPress-{n}>", self._pan0)
                c.bind(f"<B{n}-Motion>", self._pan)
            c.bind("<MouseWheel>", lambda e: self._wheel(e, 1 if e.delta > 0 else -1))
            c.bind("<Button-4>", lambda e: self._wheel(e, 1))
            if tk.TkVersion >= 9:                                 # a trackpad has an event of its own there
                c.bind("<TouchpadScroll>", self._touch)
            c.bind("<Button-5>", lambda e: self._wheel(e, -1))
            c.bind("<Motion>", self._hover)
            for k, dx, dy in (("Left", -1, 0), ("Right", 1, 0), ("Up", 0, -1), ("Down", 0, 1)):
                c.bind(f"<{k}>", lambda e, x=dx, y=dy: self.nudge(x, y))
                c.bind(f"<Shift-{k}>", lambda e, x=dx, y=dy: self.nudge(10 * x, 10 * y))
            for k in ("Delete", "BackSpace"):
                c.bind(f"<{k}>", lambda e: self.delete())
            c.bind("<Escape>", lambda e: self._esc())
            for i, (k, _t, _f) in enumerate(self.BOX):
                c.bind(f"<Key-{i + 1}>", lambda e, k=k: self.in_box(k))
        for c in (self.L, self.R, self.tree):
            c.bind("<Control-Return>", lambda e: self.save_next() or "break")
            c.bind("<Control-z>", lambda e: self.undo())
            c.bind("<Control-y>", lambda e: self.redo())
            if sys.platform == "darwin":
                c.bind("<Command-z>", lambda e: self.undo())
                c.bind("<Command-Shift-z>", lambda e: self.redo())
                c.bind("<Command-Return>", lambda e: self.save_next() or "break")
            c.bind("<Next>", lambda e: self.step(1) or "break")
            c.bind("<Prior>", lambda e: self.step(-1) or "break")
        ttk.Label(self, textvariable=self.v_msg, wraplength=1100, justify="left").grid(row=3, column=0, sticky="w", pady=(6, 0))
        self._out = None

    @staticmethod
    def _short(dst) -> str:
        s = Path(dst).stem
        m = re.search(r"\bp\d+(?:-\d+)?", s)
        return m.group(0) if m else s

    def _npz(self, dst) -> Path:
        return draft_path(self._out, dst)

    def _label(self, dst):
        st = self.state_.get(dst, "wait")
        mark = {"saved": "✓ ", "edited": "✎ ", "new": "   ", "doubt": "!  ", "wait": "… "}[st]
        self.tree.item(self.item[dst], text=mark + self._short(dst) + ("  saving" if dst in self.saving else ""), tags=(st,))

    def _read_state(self, dst) -> str:
        m = draft_meta(self._npz(dst))
        if not m:
            return "wait"
        return "doubt" if m["state"] == "new" and m.get("doubts") else m["state"]

    def refresh(self, full=False):
        """Reads the list again. While a run is going only pages that were not ready yet are looked at."""
        out = self.app.v_out.get().strip()
        pages = review_pages(out) if out else []
        if full or out != self._out or pages != self.pages:
            if out != self._out:
                self.keep()
                self.cur = self.pg = None
                self.L.delete("all")
                self.R.delete("all")
            self._out, self.pages, self.item, self.ahead = out, pages, {}, {}
            self.tree.delete(*self.tree.get_children())
            groups: dict = {}
            many = len({str(Path(p).parent) for p in pages}) > 1
            for p in pages:
                par = ""
                if many:
                    k = str(Path(p).parent)
                    par = groups.get(k) or groups.setdefault(k, self.tree.insert("", "end", text=Path(k).name, open=True))
                self.item[p] = self.tree.insert(par, "end", text=self._short(p))
                self.state_[p] = self._read_state(p)
                self._label(p)
        else:
            for p in pages:
                if self.state_.get(p) == "wait":
                    self.state_[p] = self._read_state(p)
                    if self.state_[p] != "wait":
                        self._label(p)
        self._head()
        if self.cur is None and pages:
            first = next((p for p in pages if self.state_[p] in ("new", "doubt", "edited")), None)
            if first:
                self.open(first)
        elif self.cur in self.item:
            self.tree.selection_set(self.item[self.cur])

    def _head(self):
        n = len(self.pages)
        if not n:
            self.v_head.set("Nothing to review yet. In Batch, tick \"Review pages before saving\" and press Start.")
            return
        s = sum(self.state_.get(p) == "saved" for p in self.pages)
        w = sum(self.state_.get(p) == "wait" for p in self.pages)
        self.v_head.set((f"{self._short(self.cur)}   |   " if self.cur else "") + f"{s} of {n} saved" + (f", {w} not ready yet" if w else ""))

    def _on_tree(self, _e=None):
        s = self.tree.selection()
        for p, i in self.item.items():
            if s and s[0] == i:
                if p != self.cur:
                    self.open(p)
                return

    def open(self, dst):
        self.keep()
        if self.state_.get(dst, "wait") == "wait":
            self.v_msg.set("This page isn't ready yet.")
            return
        fu = self.ahead.pop(dst, None)
        try:
            self.pg = fu.result() if fu else review_load(self._npz(dst))
        except Exception as ex:  # noqa: BLE001
            fault()
            self.cur, self.pg = dst, None
            self.L.delete("all")
            self.R.delete("all")
            self.v_msg.set(f"{self._short(dst)} can't be opened: {ex}")
            self._head()
            return
        self.cur, self._dirty, self.fit, self.red = dst, False, True, None
        if self.item.get(dst):
            self.tree.selection_set(self.item[dst])
            self.tree.see(self.item[dst])
        d = self.pg["meta"].get("doubts") or []
        self.v_msg.set(self.pg["meta"].get("_note") or (f"{len(d)} doubtful spot(s) marked in orange: " + "; ".join(dict.fromkeys(q[4] for q in d)) if d else self.HINT[self.v_tool.get()]))
        self._head()
        self.L.focus_set()
        self.draw()
        i = self.pages.index(dst) if dst in self.pages else -1
        nxt = next((p for p in self.pages[i + 1:i + 3] if self.state_.get(p) not in (None, "wait")), None)
        self.ahead = {k: v for k, v in self.ahead.items() if k == nxt}
        if nxt and nxt not in self.ahead and nxt not in self.saving:
            self.ahead[nxt] = self.pool.submit(review_load, self._npz(nxt))

    def keep(self):
        """Your changes go into the draft at once, so nothing is lost when the program is closed."""
        if self._savejob is not None:
            self.after_cancel(self._savejob)
            self._savejob = None
        if self.pg is None:
            return
        ed = self.pg["ed"]
        if ed.drop():
            self._dirty = True
        if not self._dirty:
            return
        self._dirty = False
        try:
            _put_file(self.pg["npz"].with_suffix(".edit.npz"), draft_pack(ed.C, ed.base, ed.lay))
            self._set_state("edited")
        except Exception as ex:  # noqa: BLE001
            fault()
            self._dirty = True
            messagebox.showerror("Changes not kept", f"The draft could not be written: {ex}")

    def _set_state(self, st, pg=None, dst=None):
        pg, dst = pg or self.pg, dst or self.cur
        pg["meta"]["state"] = st
        draft_set(pg["npz"], {k: v for k, v in pg["meta"].items() if not k.startswith("_")})
        self.state_[dst] = "doubt" if st == "new" and pg["meta"].get("doubts") else st
        if dst in self.item:
            self._label(dst)
        self._head()

    def changed(self):
        self._dirty = True
        if self._savejob is not None:
            self.after_cancel(self._savejob)
        self._savejob = self.after(4000, self._autokeep)
        self.draw()

    def _autokeep(self):
        self._savejob = None
        if self.drag or (self.pg and self.pg["ed"].sel is not None):
            self._savejob = self.after(4000, self._autokeep)
            return
        self.keep()

    def step(self, d):
        if not self.pages:
            return
        i = self.pages.index(self.cur) if self.cur in self.pages else -1
        j = i + d
        while 0 <= j < len(self.pages) and self.state_.get(self.pages[j]) == "wait":
            j += d
        if 0 <= j < len(self.pages):
            self.open(self.pages[j])
        else:
            self.v_msg.set("That was the last page." if d > 0 else "This is the first page.")

    def save_next(self):
        if self.pg is None or self.cur in self.saving:
            return
        self.keep()
        pg, dst, ed = self.pg, self.cur, self.pg["ed"]
        fmt = {"JPEG": "jpg", "PSD (layered)": "psd", "Both": "both"}.get(self.app.v_fmt.get(), "jpg")
        keep_o, meta = self.app.v_psdorig.get(), dict(pg["meta"])
        base, lay = ed.base.copy(), ed.lay.copy()
        self.saving.add(dst)
        self._label(dst)

        def work():
            err = ""
            try:
                review_save(pg["npz"], meta, ed.C, base, lay, fmt, keep_o)
            except (Exception, SystemExit) as ex:  # noqa: BLE001
                fault()
                err = f"{type(ex).__name__}: {ex}"
            self.app.ui_q.put(("review", (self._out, dst, pg, err)))
        self.saver.submit(work)
        i = self.pages.index(dst)
        nxt = next((p for p in self.pages[i + 1:] + self.pages[:i] if self.state_.get(p) in ("new", "doubt", "edited") and p not in self.saving), None)
        if nxt:
            self.open(nxt)
        else:
            self.v_msg.set("That was the last page that wasn't saved yet.")

    def save_all(self):
        """Every page that isn't saved yet, as it stands now. They stay in the list: a page can still be fixed and saved again."""
        if self._all is not None:
            self._all["stop"] = True
            self.b_all.configure(text="Stopping…", state="disabled")
            return
        self.keep()
        left = [p for p in self.pages if self.state_.get(p) in ("new", "doubt", "edited") and p not in self.saving]
        if not left:
            self.v_msg.set("Every page is saved already." if self.pages else "There are no pages to save yet.")
            return
        d = sum(self.state_[p] == "doubt" for p in left)
        if not messagebox.askyesno("Save all pages", f"Save {len(left)} page(s) to\n{self._out}\nas they are now?\n\n"
                                   + (f"{d} of them have spots the program is unsure about.\n\n" if d else "")
                                   + "You can still look through them afterwards: fix a page here and save it again, and it replaces the saved one."):
            return
        from concurrent.futures import ThreadPoolExecutor
        fmt = {"JPEG": "jpg", "PSD (layered)": "psd", "Both": "both"}.get(self.app.v_fmt.get(), "jpg")
        keep_o, out, st = self.app.v_psdorig.get(), self._out, {"stop": False, "n": 0, "of": len(left), "bad": []}
        self._all = st
        self.b_all.configure(text="Stop saving")

        def one(dst, npz):
            if st["stop"]:
                return
            err = ""
            try:
                meta = draft_meta(npz)
                C = imread(meta["color"])
                ed = npz.with_suffix(".edit.npz")
                base, lay = draft_unpack(ed if ed.exists() else npz, C)
                review_save(npz, meta, C, base, lay, fmt, keep_o)
                draft_set(npz, {**meta, "state": "saved"})
            except (Exception, SystemExit) as ex:  # noqa: BLE001
                fault()
                err = f"{type(ex).__name__}: {ex}"
            self.app.ui_q.put(("reviewall", (out, dst, err)))

        def work():
            with ThreadPoolExecutor(2 if fmt != "jpg" else 4) as ex:
                for p in left:
                    ex.submit(one, p, draft_path(out, p))
            self.app.ui_q.put(("reviewall", (out, None, "")))
        self._allthread = threading.Thread(target=work, daemon=True)
        self._allthread.start()

    def saved_all(self, val):
        out, dst, err = val
        st = self._all
        if dst is None:
            self._all = None
            self.b_all.configure(text="Save ALL pages", state="normal")
            if st:
                self.v_msg.set((f"Stopped: {st['n']} of {st['of']} pages saved" if st["stop"] else f"All done: {st['n']} page(s) saved") + f" in {out}"
                               + (f". {len(st['bad'])} could not be saved." if st["bad"] else ""))
                if st["bad"]:
                    messagebox.showerror("Some pages were not saved", "\n".join(st["bad"][:12]) + (f"\n… and {len(st['bad']) - 12} more" if len(st["bad"]) > 12 else ""))
            self._head()
            return
        if err:
            st["bad"].append(f"{Path(dst).parent.name}  {self._short(dst)}: {err}")
            return
        st["n"] += 1
        if out == self._out and dst in self.item:
            if dst == self.cur and self.pg is not None:
                if self._dirty or self.pg["ed"].sel is not None:
                    self._dirty = True
                    return
                self.pg["meta"]["state"] = "saved"
            self.state_[dst] = "saved"
            self._label(dst)
            if st["n"] % 10 == 0:
                self._head()
                self.v_msg.set(f"Saving all pages: {st['n']} of {st['of']}")

    def saved(self, val):
        out, dst, pg, err = val
        self.saving.discard(dst)
        if err:
            if out == self._out and dst in self.item:
                self._label(dst)
            messagebox.showerror("Page not saved", f"{self._short(dst)}: {err}")
            return
        if self._dirty and self.cur == dst:
            self._label(dst)
            return
        pg["meta"]["state"] = "saved"
        draft_set(pg["npz"], {k: v for k, v in pg["meta"].items() if not k.startswith("_")})
        if out == self._out and dst in self.item:
            self.state_[dst] = "saved"
            self._label(dst)
            self._head()

    def reset(self):
        if self.pg is None or not messagebox.askyesno("Start this page over", "Throw away your changes on this page and go back to what the program made?"):
            return
        self.pg["ed"].sel = None
        self._dirty = False
        self.pg["npz"].with_suffix(".edit.npz").unlink(missing_ok=True)
        self._set_state("new")
        self.pg, dst = None, self.cur
        self.ahead.pop(dst, None)
        self.open(dst)

    def later(self):
        if self._job is None:
            self._job = self.after(15, self._now)

    def _now(self):
        self._job = None
        self.draw()

    def draw(self):
        if self.pg is None:
            return
        from PIL import Image, ImageTk
        ed = self.pg["ed"]
        cw, ch = max(20, self.L.winfo_width()), max(20, self.L.winfo_height())
        if self.fit:
            self.scale = min(cw / ed.W, ch / ed.H)
        s = self.scale
        vw, vh = cw / s, ch / s
        self.ox = (ed.W - vw) / 2 if vw >= ed.W else min(max(0.0, self.ox), ed.W - vw)
        self.oy = (ed.H - vh) / 2 if vh >= ed.H else min(max(0.0, self.oy), ed.H - vh)
        x0, y0, x1, y1 = max(0, int(self.ox)), max(0, int(self.oy)), min(ed.W, int(self.ox + vw) + 2), min(ed.H, int(self.oy + vh) + 2)
        size = (max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s))))
        how = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR if s < 3 else cv2.INTER_NEAREST
        for c, im in ((self.L, ed.C[y0:y1, x0:x1] if self.v_orig.get() else ed.layers(self.v_lay[2].get(), self.v_lay[1].get(), self.v_lay[0].get(), y0, y1, x0, x1)), (self.R, None if ed.eng is None else ed.eng[y0:y1, x0:x1])):
            c.delete("all")
            if im is None:
                c.create_text(cw // 2, ch // 2, text="No English page for this one", fill="#aaa")
                continue
            if self.v_miss.get() and ed.eng is not None:
                z = near_(ed.missing()[y0:y1, x0:x1], 1.5)
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im.copy()
                im[z] = (30, 30, 255)
            im = cv2.resize(im, size, interpolation=how)
            ph = ImageTk.PhotoImage(Image.fromarray(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), master=self)
            self._ph[c] = ph
            c.create_image((x0 - self.ox) * s, (y0 - self.oy) * s, image=ph, anchor="nw")
        if self.v_doubt.get():
            for x, y, w, h, _why in self.pg["meta"].get("doubts") or []:
                for c in (self.L, self.R):
                    c.create_rectangle(*self._scr(x - 4, y - 4), *self._scr(x + w + 4, y + h + 4), outline="#ff8c1a", width=2, dash=(5, 4))
        if self.red is not None:
            for c in (self.L, self.R):
                c.create_rectangle(*self._scr(*self.red[:2]), *self._scr(*self.red[2:]), outline="#ff1f1f", width=3)
        for w in self.b_red:
            w.configure(state="normal" if self.red is not None else "disabled")
        if ed.sel is not None:
            x, y, w, h = (ed.sel[k] for k in "xywh")
            g = 6 / self.scale
            x, y, w, h = x - g, y - g, w + 2 * g, h + 2 * g
            self.L.create_rectangle(*self._scr(x, y), *self._scr(x + w, y + h), outline="#1f7aff", width=2)
            for px, py in ((x, y), (x + w, y), (x, y + h), (x + w, y + h)):
                a, b = self._scr(px, py)
                self.L.create_rectangle(a - 5, b - 5, a + 5, b + 5, fill="#1f7aff", outline="white")

    def _scr(self, x, y):
        return (x - self.ox) * self.scale, (y - self.oy) * self.scale

    def _pt(self, e):
        return e.x / self.scale + self.ox, e.y / self.scale + self.oy

    def zoom_fit(self):
        self.fit = True
        self.draw()

    def zoom(self, f, e=None):
        if self.pg is None:
            return
        cx, cy = (e.x, e.y) if e is not None else (self.L.winfo_width() / 2, self.L.winfo_height() / 2)
        px, py = cx / self.scale + self.ox, cy / self.scale + self.oy
        ed = self.pg["ed"]
        lo = min(self.L.winfo_width() / ed.W, self.L.winfo_height() / ed.H)
        self.scale = min(12.0, self.scale * f)
        self.fit = self.scale <= lo
        self.ox, self.oy = px - cx / self.scale, py - cy / self.scale
        self.draw()

    def _touch(self, e):
        """Two fingers on a trackpad (Tk 9): moves the page, with Ctrl it zooms."""
        dx, dy = (((int(e.delta) >> k & 0xFFFF) ^ 0x8000) - 0x8000 for k in (16, 0))
        if e.state & 0x4:
            if dy:
                self.zoom(1.03 if dy > 0 else 1 / 1.03, e)
            return
        self.ox -= dx / self.scale
        self.oy -= dy / self.scale
        self.later()

    def _wheel(self, e, d):
        if e.state & 0x4:
            self.zoom(1.2 if d > 0 else 1 / 1.2, e)
        else:
            if e.state & 0x1:
                self.ox -= d * 60 / self.scale
            else:
                self.oy -= d * 60 / self.scale
            self.later()
        return "break"

    def _pan0(self, e):
        self._p0 = (e.x, e.y, self.ox, self.oy)

    def _pan(self, e):
        x, y, ox, oy = self._p0
        self.ox, self.oy = ox - (e.x - x) / self.scale, oy - (e.y - y) / self.scale
        self.later()

    def _esc(self):
        self._settle()
        self.red = None
        self.draw()

    def in_box(self, k):
        """One of the buttons under the tools: do it inside the red box."""
        if self.pg is None or self.red is None or self.drag:
            return "break"
        ed, t, f = self.pg["ed"], *next((t, f) for a, t, f in self.BOX if a == k)
        note = getattr(ed, f)(*self.red)
        done = ed.sel is not None or not note or note.startswith(("There's another", "No closed", "White lettering", "Filled", "The drawing"))
        if k == "copy" and ed.sel is not None:
            ed.drop()
            z = ed.lay > 100
            x0, y0, x1, y1 = self.red
            z[:y0], z[y1:], z[:, :x0], z[:, x1:] = False, False, False, False
            if z.any() and float((ed.base[near_(z, 4) & ~z].min(axis=1) > 235).mean()) < 0.95:
                ed.edge_box(*self.red)
        if done:
            self._note(t)
            self.changed()
        else:
            self.draw()
        self.v_msg.set(note or f"{t}: done. Not right? Press Undo (Ctrl+Z).")
        return "break"

    def _note(self, what):
        """Every fix is also written down, so the program can be taught from it."""
        try:
            p = draft_dir(self._out).parent / "my fixes.csv"
            new = not p.exists()
            with open(p, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as h:
                w = csv.writer(h)
                if new:
                    w.writerow(["page", "x0", "y0", "x1", "y1", "what"])
                w.writerow([Path(self.cur).name, *(self.red or ("",) * 4), what])
        except OSError:
            fault()

    def _tool(self):
        self._settle()
        if self.v_tool.get() != "mark":
            self.red = None
            self.draw()
        self.v_msg.set(self.HINT[self.v_tool.get()])
        self.L.focus_set()

    def _settle(self):
        if self.pg and self.pg["ed"].sel is not None:
            if self.pg["ed"].drop():
                self.changed()
            else:
                self.draw()

    def _size(self) -> int:
        try:
            return max(1, int(self.v_size.get()))
        except Exception:  # noqa: BLE001
            fault()
            return 24

    def _hover(self, e):
        self.L.delete("cur")
        self.R.delete("cur")
        if self.pg and self.v_tool.get() in ("erase", "restore") and self.v_shape.get() == "Brush" and e.widget is self.L:
            r = self._size() * self.scale / 2
            self.L.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, outline="#ff3030", tags="cur")

    def _down(self, e):
        e.widget.focus_set()
        if self.pg is None:
            return
        t, ed, (x, y) = self.v_tool.get(), self.pg["ed"], self._pt(e)
        if self.v_orig.get() and t not in ("copy", "mark"):
            self.v_orig.set(False)
            self.draw()
        if e.widget is self.R and t not in ("copy", "mark"):
            return
        if t == "move" or (t == "copy" and ed.sel is not None and e.widget is self.L):
            s = ed.sel
            if s is not None:
                r = 13 / self.scale
                for i, (px, py) in enumerate(((s["x"], s["y"]), (s["x"] + s["w"], s["y"]), (s["x"], s["y"] + s["h"]), (s["x"] + s["w"], s["y"] + s["h"]))):
                    if abs(px - x) <= r and abs(py - y) <= r:
                        o = [(s["x"] + s["w"], s["y"] + s["h"]), (s["x"], s["y"] + s["h"]), (s["x"] + s["w"], s["y"]), (s["x"], s["y"])][i]
                        self.drag = ("size", i, o, s["w"], s["h"])
                        return
                if s["x"] <= x <= s["x"] + s["w"] and s["y"] <= y <= s["y"] + s["h"]:
                    self.drag = ("move", x - s["x"], y - s["y"])
                    return
                if ed.drop():
                    self.changed()
            if t == "move":
                if ed.pick_at(x, y):
                    self.drag = ("move", x - ed.sel["x"], y - ed.sel["y"])
                    self.draw()
                else:
                    self.draw()
                    self.drag = ("box", e.widget, x, y)
                return
        if t in ("copy", "mark") or self.v_shape.get() == "Box":
            self._settle()
            self.drag = ("box", e.widget, x, y)
        else:
            self.drag = ("paint", [(x, y)])
            self._trail(e, e)

    def _trail(self, a, b):
        w = max(1, self._size() * self.scale)
        self.L.create_line(a.x, a.y, b.x + 0.1, b.y, width=w, capstyle="round", fill="#ff5050" if self.v_tool.get() == "erase" else "#40a060", stipple="gray50", tags="trail")

    def _move(self, e):
        d = self.drag
        if not d or self.pg is None:
            return
        x, y = self._pt(e)
        s = self.pg["ed"].sel
        if d[0] == "move":
            s["x"], s["y"] = x - d[1], y - d[2]
            self.later()
        elif d[0] == "size":
            _k, i, (ox, oy), w0, h0 = d
            f = max(8.0 / min(w0, h0) if min(w0, h0) > 8 else 0.2, abs(x - ox) / w0, abs(y - oy) / h0)
            f = min(f, 6.0)
            s["w"], s["h"] = w0 * f, h0 * f
            s["x"] = ox - s["w"] if i in (0, 2) else ox
            s["y"] = oy - s["h"] if i in (0, 1) else oy
            self.later()
        elif d[0] == "box":
            for c in (self.L, self.R):
                c.delete("rub")
                c.create_rectangle(*self._scr(d[2], d[3]), *self._scr(x, y), outline="#ff1f1f" if self.v_tool.get() == "mark" else "#1f7aff", width=2, dash=(4, 3), tags="rub")
        elif d[0] == "paint":
            a = type("P", (), {})()
            a.x, a.y = self._scr(*d[1][-1])
            d[1].append((x, y))
            self._trail(a, e)

    def _up(self, e):
        d, self.drag = self.drag, None
        if not d or self.pg is None:
            return
        ed, t, (x, y) = self.pg["ed"], self.v_tool.get(), self._pt(e)
        if d[0] in ("move", "size"):
            self.draw()
            return
        note = ""
        if d[0] == "box":
            small = abs(x - d[2]) * self.scale < 5 or abs(y - d[3]) * self.scale < 5
            if t == "mark":
                b = ed._box(d[2], d[3], x, y)
                self.red = None if small or b[2] - b[0] < 4 or b[3] - b[1] < 4 else b
                self.v_msg.set(self.HINT["mark"])
                self.draw()
                return
            if t == "move":
                if small or not ed.pick_box(d[2], d[3], x, y):
                    note = "No English text there. If letters are part of the picture (white on black), use Erase and Copy from English."
                self.v_msg.set(note or self.HINT["move"])
                self.draw()
                return
            if small:
                self.draw()
                return
            if t == "copy":
                note = ed.copy_box(d[2], d[3], x, y)
                self.v_msg.set(note or "Copied. Drag it or its corners to fit, or draw the next box on the English page.")
                self.changed() if ed.sel is not None or ed.undo_ else self.draw()
                return
            m = ed.box_mask(d[2], d[3], x, y)
        else:
            m = ed.stroke_mask(d[1], self._size())
        if t == "erase":
            note = ed.erase(m, "text" if self.v_what.get().startswith("English") else "page")
        else:
            ed.restore(m)
        self.v_msg.set(note or self.HINT[t])
        self.changed()

    def nudge(self, dx, dy):
        if self.pg and self.pg["ed"].sel is not None:
            self.pg["ed"].sel["x"] += dx
            self.pg["ed"].sel["y"] += dy
            self.later()
        return "break"

    def delete(self):
        if self.pg and self.pg["ed"].delete():
            self.changed()
        return "break"

    def undo(self):
        if self.pg:
            if self.pg["ed"].undo():
                self._note("undo")
            self.changed()
        return "break"

    def redo(self):
        if self.pg:
            self.pg["ed"].redo()
            self.changed()
        return "break"

    def close(self):
        self.keep()
        if self._all is not None:
            self._all["stop"] = True
            self._allthread.join(60)
        self.saver.shutdown(wait=True)
        self.pool.shutdown(wait=False)
        try:
            while True:
                kind, val = self.app.ui_q.get_nowait()
                if kind == "review" and not val[3]:
                    val[2]["meta"]["state"] = "saved"
                    draft_set(val[2]["npz"], {k: v for k, v in val[2]["meta"].items() if not k.startswith("_")})
        except queue.Empty:
            pass


class App(_TkRoot):
    def __init__(self):
        super().__init__()
        self.title("Lettering Transplant")
        self.proc: subprocess.Popen | None = None
        self.last_dirs: dict = {}
        self.q: queue.Queue = queue.Queue()
        self.ui_q: queue.Queue = queue.Queue()
        self.imgs: dict = {}
        self._photo = None

        self.v_out = tk.StringVar()
        self.v_workers = tk.IntVar(value=recommend_workers("balanced"))
        self.v_profile = tk.StringVar(value="Balanced")
        self.v_thr = tk.IntVar(value=244)
        self.v_inset = tk.IntVar(value=4)
        self.v_margin = tk.BooleanVar(value=False)
        self.v_weak = tk.BooleanVar(value=False)
        self.v_cleanjp = tk.BooleanVar(value=True)
        self.v_free = tk.BooleanVar(value=False)
        self.v_skipex = tk.BooleanVar(value=False)
        self.v_cover = tk.BooleanVar(value=True)
        self.v_covname = tk.StringVar(value=COVER_NAMES)
        self.v_centre = tk.BooleanVar(value=True)
        self.v_centre_all = tk.BooleanVar(value=False)
        self.v_retype = tk.BooleanVar(value=False)
        self.v_ai = tk.StringVar(value="none")
        self.v_key = tk.StringVar(value=os.environ.get("GEMINI_API_KEY", ""))
        self.v_remember = tk.BooleanVar(value=False)
        self.v_model = tk.StringVar(value="auto")
        self.v_dry = tk.BooleanVar(value=False)
        self.v_dx, self.v_dy, self.v_step = tk.IntVar(value=0), tk.IntVar(value=0), tk.IntVar(value=2)
        self.v_pick = tk.StringVar(value="Nothing picked yet. Press Preview, then click a bubble's text in the Result view.")
        self.v_blocks = tk.BooleanVar(value=True)
        self.v_fmt = tk.StringVar(value="JPEG")
        self.v_psdorig = tk.BooleanVar(value=False)
        self._psd = None
        self.blocks, self.pick, self._scale, self._state, self._LT = [], None, 1.0, None, None
        self.v_cleanun = tk.BooleanVar(value=False)
        self.v_review = tk.BooleanVar(value=True)
        self.v_bw = tk.BooleanVar(value=False)
        self.v_aibub = tk.BooleanVar(value=False)
        self.v_tf = tk.BooleanVar(value=True)
        self.v_dev = tk.StringVar(value="GPU")
        self.v_force = tk.BooleanVar(value=True)
        self.v_pc = tk.StringVar()
        self.v_pe = tk.StringVar()
        self.v_view = tk.StringVar(value="Result")
        self.v_zoom = tk.StringVar(value="Fit")
        self.v_status = tk.StringVar(value="Ready.")
        self.v_pstatus = tk.StringVar(value="Pick a colour page and its English page, then press Preview.")

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.t_batch = ttk.Frame(nb, padding=8)
        self.t_one = ttk.Frame(nb, padding=8)
        self.t_set = ttk.Frame(nb, padding=8)
        nb.add(self.t_batch, text="  Batch  ")
        self.t_rev = ReviewTab(nb, self)
        nb.add(self.t_rev, text="  Review  ")
        nb.add(self.t_one, text="  Single page  ")
        self.nb = nb
        nb.add(self.t_set, text="  Settings  ")
        nb.bind("<<NotebookTabChanged>>", lambda e: self.after(80, self._tab_changed))
        self.v_logp = tk.StringVar(value="")
        self._build_batch()
        self._build_one()
        self._load()
        self._autosave()
        self.update_idletasks()
        rw, rh = self.winfo_reqwidth(), self.winfo_reqheight()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.minsize(min(rw, sw - 60), min(rh, sh - 100))
        self.geometry(f"{min(max(rw, 1000), sw - 40)}x{min(max(rh + 40, 760), sh - 80)}")
        self.last_lines: list[str] = []
        self.cancelled = False
        self.last_cmd, self.last_exit, self.last_preview_error = "", None, ""
        self.last_trace = ""
        self.report_callback_exception = self._gui_error
        self._autolog_fh = None
        self.bind_all("<Control-s>", lambda e: self.save_log())
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(100, self._poll)

    def _tab_changed(self):
        self.render()
        if self.nb.select() == str(self.t_rev):
            self.t_rev.refresh(full=self.t_rev.cur is None)
        else:
            self.t_rev.keep()

    def _build_batch(self):
        f = self.t_batch
        f.columnconfigure(0, weight=1)
        f.rowconfigure(6, weight=1)
        self.fl_c = FolderList(f, "1. Pages to letter: colour, or a better B/W edition (cleaned or not)", "*", "* = every sub-folder;  e.g.  *Clean = only folders ending in Clean")
        self.fl_c.grid(row=0, column=0, sticky="ew")
        self.fl_e = FolderList(f, "2. English pages (the black-and-white scans)", "*", "e.g.  My Manga v*")
        self.fl_c.on_pick = self.fl_e.on_pick = lambda: self._write_settings()
        self.fl_e.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        o = ttk.LabelFrame(f, text="3. Output folder", padding=8)
        o.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        o.columnconfigure(0, weight=1)
        ttk.Entry(o, textvariable=self.v_out).grid(row=0, column=0, sticky="ew")
        ttk.Button(o, text="Browse…", command=lambda: self._pick_dir(self.v_out, "out")).grid(row=0, column=1, padx=(6, 0))
        ttk.Button(o, text="Open", command=lambda: self._open_out("")).grid(row=0, column=2, padx=(6, 0))
        self.btn_flat = ttk.Button(o, text="Flatten PSDs to JPEG", command=lambda: self.start("flatten"))
        self.btn_flat.grid(row=0, column=3, padx=(6, 0))

        s = ttk.LabelFrame(self.t_set, text="Settings", padding=8)
        s.pack(fill="x")
        self._settings_widgets(s)

        ai = ttk.LabelFrame(self.t_set, text="Look-only AI check for leftover lettering (the AI answers yes/no per bubble; it never edits a pixel)", padding=8)
        ai.pack(fill="x", pady=(8, 0))
        r = ttk.Frame(ai)
        r.pack(fill="x")
        ttk.Label(r, text="Use").pack(side="left")
        ttk.Combobox(r, textvariable=self.v_ai, values=["none", "gemini", "local", "both"], width=8, state="readonly").pack(side="left", padx=(4, 12))
        ttk.Label(r, text="Gemini API key").pack(side="left")
        ttk.Entry(r, textvariable=self.v_key, show="•", width=30).pack(side="left", padx=(4, 4))
        ttk.Checkbutton(r, text="Remember (encrypted, this Windows account only)", variable=self.v_remember).pack(side="left", padx=(0, 12))
        ttk.Label(r, text="Model").pack(side="left")
        ttk.Entry(r, textvariable=self.v_model, width=16).pack(side="left", padx=4)
        r2 = ttk.Frame(ai)
        r2.pack(fill="x", pady=(6, 0))
        self.btn_test = ttk.Button(r2, text="Test AI setup", command=lambda: self.start("selftest"))
        self.btn_test.pack(side="left")
        ttk.Checkbutton(r2, text="Estimate only (count what would be sent, send nothing)", variable=self.v_dry).pack(side="left", padx=14)
        ttk.Label(r2, text="local = manga-ocr on your PC (a separate install); gemini = small bubble crops only, never whole pages",
                  foreground="#666").pack(side="left")

        b = ttk.Frame(f)
        b.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        self.btn_start = ttk.Button(b, text="Start (match + copy text)", command=lambda: self.start("auto"))
        self.btn_match = ttk.Button(b, text="Match only", command=lambda: self.start("match"))
        self.btn_run = ttk.Button(b, text="Copy text using matches.json", command=lambda: self.start("run"))
        self.btn_clean = ttk.Button(b, text="Clean colour pages only", command=lambda: self.start("clean"))
        self.btn_cancel = ttk.Button(b, text="Cancel", command=self.cancel, state="disabled")
        for w in (self.btn_start, self.btn_match, self.btn_run, self.btn_clean, self.btn_cancel):
            w.pack(side="left", padx=(0, 6))
        ttk.Checkbutton(b, text="Review pages before saving", variable=self.v_review).pack(side="left", padx=(6, 0))
        ttk.Button(b, text="Open review folder", command=lambda: self._open_out("_review")).pack(side="right")
        ttk.Button(b, text="Copy log", command=self.copy_log).pack(side="right", padx=(0, 6))
        ttk.Button(b, text="Save log…  (Ctrl+S)", command=self.save_log).pack(side="right", padx=(0, 6))

        lg = ttk.Frame(f)
        lg.grid(row=6, column=0, sticky="nsew", pady=(8, 0))
        lg.columnconfigure(0, weight=1)
        lg.rowconfigure(2, weight=1)
        self.pb = ttk.Progressbar(lg, mode="determinate", maximum=100)
        self.pb.grid(row=0, column=0, sticky="ew")
        sr = ttk.Frame(lg)
        sr.grid(row=1, column=0, sticky="ew", pady=(2, 4))
        ttk.Entry(sr, textvariable=self.v_logp, width=26).pack(side="right")
        ttk.Label(sr, text="Pages to explain in the log (e.g. v03 p112, p045):", foreground="#777").pack(side="right", padx=(12, 4))
        ttk.Label(sr, textvariable=self.v_status).pack(side="left")
        self.log = scrolledtext.ScrolledText(lg, height=10, state="disabled", font=("Consolas", 9) if os.name == "nt" else ("Monospace", 9))
        self.log.grid(row=2, column=0, sticky="nsew")

    def _apply_profile(self):
        k = {"Light": "light", "Balanced": "balanced", "Full speed": "full"}.get(self.v_profile.get())
        if k:
            self.v_workers.set(recommend_workers(k))

    def _check_pc(self):
        """Read this PC's cores and free memory, show what each load level means, and apply the balanced setting."""
        self.v_profile.set("Balanced")
        self._apply_profile()
        messagebox.showinfo("Check this PC", pc_report() + f"\n\nSet to Balanced: {self.v_workers.get()} workers.\n"
                            "Workers run at low priority, so other programs stay responsive either way.")

    def _settings_widgets(self, s):
        r = ttk.Frame(s)
        r.pack(fill="x")
        ttk.Label(r, text="PC load").pack(side="left")
        cb = ttk.Combobox(r, textvariable=self.v_profile, values=("Light", "Balanced", "Full speed", "Custom"), width=10, state="readonly")
        cb.pack(side="left", padx=(4, 6))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._apply_profile())
        ttk.Label(r, text="CPU workers").pack(side="left")
        sp = ttk.Spinbox(r, from_=1, to=32, textvariable=self.v_workers, width=4, command=lambda: self.v_profile.set("Custom"))
        sp.pack(side="left", padx=(4, 6))
        ttk.Checkbutton(r, text="Always use this many", variable=self.v_force).pack(side="left", padx=(0, 8))
        ttk.Button(r, text="Check this PC", command=self._check_pc).pack(side="left", padx=(0, 14))
        ttk.Label(r, text="AI models run on").pack(side="left")
        for _t in ("GPU", "CPU only"):
            ttk.Radiobutton(r, text=_t, value=_t, variable=self.v_dev).pack(side="left", padx=(4, 0))
        ttk.Label(r, text="     White threshold").pack(side="left")
        ttk.Spinbox(r, from_=200, to=255, textvariable=self.v_thr, width=5).pack(side="left", padx=(4, 14))
        ttk.Label(r, text="Edge margin (px)").pack(side="left")
        ttk.Spinbox(r, from_=0, to=12, textvariable=self.v_inset, width=4).pack(side="left", padx=(4, 14))
        r2 = ttk.Frame(s)
        r2.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(r2, text="Also copy loose dialogue on the white page margin", variable=self.v_margin).pack(side="left")
        ttk.Checkbutton(r2, text="Include weak page matches", variable=self.v_weak).pack(side="left", padx=14)
        ttk.Checkbutton(r2, text="Also letter black-and-white pages (for a B/W edition)", variable=self.v_bw).pack(side="left", padx=14)
        r3 = ttk.Frame(s)
        r3.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(r3, text="Wipe leftover Japanese in the bubbles first",
                        variable=self.v_cleanjp).pack(side="left")
        ttk.Checkbutton(r3, text="Also clean pages with no English match", variable=self.v_cleanun).pack(side="left", padx=14)
        ttk.Checkbutton(r3, text="Don't overwrite pages already in the output folder", variable=self.v_skipex).pack(side="left", padx=14)
        r3c = ttk.Frame(s)
        r3c.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(r3c, text="Skip the cover page (it goes in as it is)", variable=self.v_cover).pack(side="left")
        ttk.Label(r3c, text="Its file name looks like").pack(side="left", padx=(14, 4))
        ttk.Entry(r3c, textvariable=self.v_covname, width=24).pack(side="left")
        r5 = ttk.Frame(s)
        r5.pack(fill="x", pady=(6, 0))
        ttk.Label(r5, text="Save pages as").pack(side="left")
        ttk.Combobox(r5, textvariable=self.v_fmt, values=["JPEG", "PSD (layered)", "Both"], width=14, state="readonly").pack(side="left", padx=(4, 12))
        ttk.Checkbutton(r5, text="PSD: also keep the untouched colour page as a hidden layer", variable=self.v_psdorig).pack(side="left")
        ttk.Label(r5, text="" if _has("psd_tools") else "PSD needs:  pip install psd-tools", foreground="#666").pack(side="left", padx=12)
        r4 = ttk.Frame(s)
        r4.pack(fill="x", pady=(6, 0))
        ttk.Label(r4, text="Only text boxes and speech bubbles are lettered. Sound effects on the drawing are left as they are.", foreground="#666").pack(side="left")
        r4b = ttk.Frame(s)
        r4b.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(r4b, text="Centre the lettering in each bubble", variable=self.v_centre).pack(side="left")
        ttk.Checkbutton(r4b, text="  also centre blocks I moved by hand", variable=self.v_centre_all).pack(side="left")
        ttk.Checkbutton(r4b, text="  AI bubble outlines (Gemini key needed)", variable=self.v_aibub).pack(side="left")
        ttk.Checkbutton(r4b, text="  Second look for missed Japanese", variable=self.v_tf).pack(side="left", padx=(12, 0))
        r4c = ttk.Frame(s)
        r4c.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(r4c, text="Retypeset text on tinted panels / tables with a font (reads the words with Gemini - needs your key below)",
                        variable=self.v_retype).pack(side="left")

    def _build_one(self):
        f = self.t_one
        f.columnconfigure(1, weight=1)
        f.rowconfigure(4, weight=1)
        ttk.Label(f, text="Colour page").grid(row=0, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.v_pc).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="Browse…", command=lambda: self._pick_file(self.v_pc, "pc")).grid(row=0, column=2)
        ttk.Label(f, text="English page").grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Entry(f, textvariable=self.v_pe).grid(row=1, column=1, sticky="ew", padx=6, pady=(4, 0))
        ttk.Button(f, text="Browse…", command=lambda: self._pick_file(self.v_pe, "pe")).grid(row=1, column=2, pady=(4, 0))

        bar = ttk.Frame(f)
        bar.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.btn_prev = ttk.Button(bar, text="Preview", command=self.preview)
        self.btn_prev.pack(side="left")
        ttk.Button(bar, text="Save result as…", command=self.save_result).pack(side="left", padx=6)
        ttk.Button(bar, text="Save PSD…", command=self.save_psd).pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="Save log…", command=self.save_log).pack(side="left", padx=(0, 6))
        ttk.Label(bar, text="Show").pack(side="left", padx=(16, 4))
        for name in ("Result", "Colour", "English"):
            ttk.Radiobutton(bar, text=name, value=name, variable=self.v_view, command=self.render).pack(side="left", padx=2)
        ttk.Label(bar, text="Zoom").pack(side="left", padx=(16, 4))
        z = ttk.Combobox(bar, textvariable=self.v_zoom, values=["Fit", "50%", "100%", "200%"], width=6, state="readonly")
        z.pack(side="left")
        z.bind("<<ComboboxSelected>>", lambda e: self.render())
        nf = ttk.LabelFrame(f, text="Move lettering by hand (uses the settings from the Settings tab)", padding=6)
        nf.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(6, 4))
        ttk.Label(nf, textvariable=self.v_pick, wraplength=950, justify="left").pack(anchor="w")
        r2 = ttk.Frame(nf)
        r2.pack(fill="x", pady=(4, 0))
        for txt, ddx, ddy in (("◀", -1, 0), ("▶", 1, 0), ("▲", 0, -1), ("▼", 0, 1)):
            ttk.Button(r2, text=txt, width=3, command=lambda a=ddx, b=ddy: self._nudge_btn(a, b)).pack(side="left", padx=1)
        ttk.Label(r2, text="step").pack(side="left", padx=(8, 2))
        ttk.Spinbox(r2, from_=1, to=50, textvariable=self.v_step, width=3).pack(side="left")
        ttk.Label(r2, text="px     right").pack(side="left", padx=(10, 2))
        ttk.Spinbox(r2, from_=-400, to=400, textvariable=self.v_dx, width=5).pack(side="left")
        ttk.Label(r2, text="down").pack(side="left", padx=(8, 2))
        ttk.Spinbox(r2, from_=-400, to=400, textvariable=self.v_dy, width=5).pack(side="left")
        ttk.Button(r2, text="Show move", command=self.preview_move).pack(side="left", padx=(10, 2))
        ttk.Button(r2, text="Keep for every run", command=self.save_move).pack(side="left", padx=2)
        ttk.Button(r2, text="Forget this move", command=self.forget_move).pack(side="left", padx=2)
        ttk.Button(r2, text="Forget all on this page", command=self.clear_page_moves).pack(side="left", padx=2)
        ttk.Checkbutton(r2, text="outline the text blocks", variable=self.v_blocks, command=self.render).pack(side="left", padx=(10, 0))

        cv = ttk.Frame(f)
        cv.grid(row=4, column=0, columnspan=3, sticky="nsew")
        cv.columnconfigure(0, weight=1)
        cv.rowconfigure(0, weight=1)
        self.cv = tk.Canvas(cv, background="#2b2b2b", highlightthickness=0)
        hs = ttk.Scrollbar(cv, orient="horizontal", command=self.cv.xview)
        vs = ttk.Scrollbar(cv, orient="vertical", command=self.cv.yview)
        self.cv.configure(xscrollcommand=hs.set, yscrollcommand=vs.set)
        self.cv.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        self.cv.bind("<Configure>", lambda e: self.v_zoom.get() == "Fit" and self.render())
        self.cv.bind("<MouseWheel>", lambda e: self.cv.yview_scroll(int(-e.delta / 120) if abs(e.delta) >= 120 else (-1 if e.delta > 0 else 1), "units"))
        self.cv.bind("<Button-1>", self._on_click)
        if tk.TkVersion >= 9:
            self.cv.bind("<TouchpadScroll>", lambda e: self.cv.yview_scroll(-1 if ((int(e.delta) & 0xFFFF) ^ 0x8000) - 0x8000 > 0 else 1, "units") if e.serial % 5 == 0 else None)
        self.cv.bind("<Button-4>", lambda e: self.cv.yview_scroll(-3, "units"))
        self.cv.bind("<Button-5>", lambda e: self.cv.yview_scroll(3, "units"))
        ttk.Label(f, textvariable=self.v_pstatus, wraplength=900, justify="left").grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))

    def _pick_dir(self, var, key="out"):
        d = filedialog.askdirectory(title="Choose a folder", initialdir=_start_dir(self.last_dirs.get(key, ""), var.get().strip()) or None)
        if d:
            var.set(d)
            self.last_dirs[key] = d
            self._write_settings()

    def _pick_file(self, var, key="pc"):
        p = filedialog.askopenfilename(title="Choose an image", filetypes=IMG_TYPES,
                                       initialdir=_start_dir(self.last_dirs.get(key, ""), var.get().strip()) or None)
        if p:
            var.set(p)
            self.last_dirs[key] = p
            self._write_settings()

    def _open_out(self, sub: str):
        out = self.v_out.get().strip()
        p = (_work(out) / sub if sub else Path(out)) if out else None
        if not p or not p.exists():
            messagebox.showinfo("Nothing there yet", "That folder doesn't exist yet. Run the tool first.")
            return
        open_path(p)

    def _append(self, text: str):
        if self._autolog_fh:
            try:
                self._autolog_fh.write(text)
                self._autolog_fh.flush()
            except Exception:  # noqa: BLE001
                fault()
                self._autolog_fh = None
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _opts(self) -> dict:
        return dict(white_thr=int(self.v_thr.get()), inset=int(self.v_inset.get()), margin_text=bool(self.v_margin.get()),
                    clean_japanese=bool(self.v_cleanjp.get()), free_text=False,
                    auto_centre=bool(self.v_centre.get()))

    def start(self, cmd: str):
        if self.proc:
            return
        cli, ok, note = find_cli()
        if cli is None or not ok:
            messagebox.showerror(
                "Wrong version of lettering_transplant.py",
                f"{note}.\n\nFolder: {HERE}\n\nDownload the latest lettering_transplant.py, put it in this folder "
                "(delete the older copies, including the ones named '(1)', '(2)') and try again.")
            return
        mode = self.v_ai.get()
        if cmd == "selftest":
            a = [sys.executable, "-u", str(cli), "selftest-ai", "--check-japanese", mode if mode != "none" else "both",
                 "--gemini-model", self.v_model.get().strip() or "auto", "--device", self._device()]
            return self._launch(a, cli)
        out = self.v_out.get().strip()
        if not out:
            messagebox.showwarning("Output folder", "Choose an output folder first.")
            return
        if cmd == "clean" and not self.fl_c.paths():
            messagebox.showwarning("Folders", "Add at least one colour folder.")
            return
        if cmd in ("auto", "match") and (not self.fl_c.paths() or not self.fl_e.paths()):
            messagebox.showwarning("Folders", "Add at least one colour folder and one English folder.")
            return
        if cmd == "run" and not (_work(out) / "matches.json").exists():
            messagebox.showwarning("No matches yet", "There is no matches.json in the '- work files' folder next to the output folder. Use Start or Match only first.")
            return

        a = [sys.executable, "-u", str(cli), cmd]
        if cmd in ("auto", "match", "clean"):
            for d in self.fl_c.paths():
                a += ["--color", d]
            a += ["--color-glob", self.fl_c.glob.get() or "*"]
        if cmd in ("auto", "match"):
            for d in self.fl_e.paths():
                a += ["--english", d]
            a += ["--english-glob", self.fl_e.glob.get() or "*"]
        if cmd == "run":
            a += ["--map", str(_work(out) / "matches.json")]
        a += ["--out", out, "--workers", str(int(self.v_workers.get()))]
        if cmd in ("auto", "run"):
            o = self._opts()
            a += ["--white-thr", str(o["white_thr"]), "--inset", str(o["inset"])]
            if o["margin_text"]:
                a.append("--margin-text")
            if self.v_weak.get():
                a.append("--include-weak")
            if not o["clean_japanese"]:
                a.append("--no-clean-japanese")
            if o["free_text"]:
                a.append("--free-text")
            if self.v_review.get():
                a.append("--review")
            if self.v_skipex.get():
                a.append("--skip-existing")
            if not self.v_cover.get():
                a.append("--no-skip-cover")
            a.append("--cover-names=" + (self.v_covname.get().strip() or COVER_NAMES))
            a.append("--auto-centre" if o["auto_centre"] else "--no-auto-centre")
            if o["auto_centre"] and self.v_centre_all.get():
                a.append("--centre-all")
            if self.v_force.get():
                a += ["--force-workers"]
            if not self.v_tf.get():
                a.append("--no-text-finder")
            if self.v_aibub.get():
                a.append("--ai-bubbles")
            if self.v_retype.get():
                a.append("--retypeset-panels")
            if self.v_bw.get():
                a.append("--process-bw")
            if self.v_cleanun.get():
                a.append("--clean-unmatched")
        if cmd == "clean":
            a += ["--white-thr", str(int(self.v_thr.get()))]
        if cmd in ("auto", "run"):
            fm = {"JPEG": "jpg", "PSD (layered)": "psd", "Both": "both"}.get(self.v_fmt.get(), "jpg")
            a += ["--format", fm]
            if fm != "jpg" and self.v_psdorig.get():
                a.append("--psd-original")
        if cmd in ("auto", "run", "clean"):
            a += ["--device", self._device()]
        if cmd in ("auto", "run", "clean") and mode != "none":
            a += ["--check-japanese", mode, "--gemini-model", self.v_model.get().strip() or "auto"]
            if self.v_dry.get():
                a.append("--ai-dry-run")
        self._launch(a, cli)

    def _device(self) -> str:
        return "cpu" if self.v_dev.get().startswith("CPU") else "gpu"

    def _launch(self, a: list, cli: Path):
        self.last_lines = []
        self.cancelled = False
        self.last_exit = None
        self._review_run = "--review" in a
        self._rev_t = 0.0
        self.last_cmd = " ".join(f'"{x}"' if " " in x else x for x in a)
        try:
            if self._autolog_fh:
                self._autolog_fh.close()
            self._autolog_fh = open(AUTOLOG, "w", encoding="utf-8")
            self._autolog_fh.write(f"# started {time.strftime('%Y-%m-%d %H:%M:%S')}\n# {self.last_cmd}\n")
        except Exception:  # noqa: BLE001
            fault()
            self._autolog_fh = None
        self._append(f"\nUsing {cli.name}\n$ " + " ".join(f'"{x}"' if " " in x else x for x in a[3:]) + "\n")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        if self.v_key.get().strip():
            env["GEMINI_API_KEY"] = self.v_key.get().strip()
        kw: dict = {}
        if os.name == "nt":
            kw["creationflags"] = 0x08000000
        else:
            kw["start_new_session"] = True
        try:
            self.proc = subprocess.Popen(a, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                         errors="replace", env=env, cwd=str(HERE), **kw)
        except Exception as e:  # noqa: BLE001
            fault()
            messagebox.showerror("Could not start", str(e))
            return
        self._busy(True)
        self.pb.configure(mode="indeterminate")
        self.pb.start(12)
        self.v_status.set("Starting…")
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc: subprocess.Popen):
        assert proc.stdout is not None
        for line in proc.stdout:
            self.q.put(("line", line))
        proc.wait()
        self.q.put(("end", proc.returncode))

    def cancel(self):
        p = self.proc
        if not p:
            return
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, creationflags=0x08000000)
            else:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception:  # noqa: BLE001
            fault()
            p.terminate()
        self.cancelled = True
        self.v_status.set("Cancelling…")

    def _busy(self, on: bool):
        st = "disabled" if on else "normal"
        for b in (self.btn_start, self.btn_match, self.btn_run, self.btn_clean, self.btn_test, self.btn_flat):
            b.configure(state=st)
        self.btn_cancel.configure(state="normal" if on else "disabled")

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "line":
                    self._append(val)
                    self.last_lines = (self.last_lines + [val.rstrip()])[-25:]
                    m = re.match(r"^\s*(\d+)/(\d+)", val)
                    if m:
                        done, total = int(m.group(1)), int(m.group(2))
                        if str(self.pb.cget("mode")) != "determinate":
                            self.pb.stop()
                            self.pb.configure(mode="determinate")
                        self.pb.configure(maximum=max(1, total), value=done)
                        self.v_status.set(val.strip())
                    elif val.strip():
                        self.v_status.set(val.strip()[:140])
                        if re.search(r"verifying|compositing|reading|flattening", val):
                            self.pb.configure(mode="indeterminate")
                            self.pb.start(12)
                else:
                    self.pb.stop()
                    self.pb.configure(mode="determinate", value=0)
                    self.proc = None
                    self._busy(False)
                    ok = val == 0
                    self.last_exit = val
                    if self._autolog_fh:
                        try:
                            self._autolog_fh.write(f"\n# finished {time.strftime('%Y-%m-%d %H:%M:%S')}, exit code {val}\n")
                            self._autolog_fh.close()
                        except Exception:  # noqa: BLE001
                            fault()
                            pass
                        self._autolog_fh = None
                    self.v_status.set("Finished." if ok else f"Stopped (exit code {val}). See the log.")
                    if not ok and not self.cancelled:
                        tail = "\n".join(l for l in self.last_lines if l.strip()) or "(the tool printed nothing)"
                        messagebox.showerror("The run stopped", f"Exit code {val}. Last output:\n\n{tail[-1500:]}")
                    if ok:
                        self.pb.configure(value=self.pb.cget("maximum"))
                    if self._review_run:
                        self.t_rev.refresh(full=True)
                        if ok and self.t_rev.pages:
                            self.nb.select(self.t_rev)
        except queue.Empty:
            pass
        if self.proc and getattr(self, "_review_run", False) and time.time() - self._rev_t > 3 and self.nb.select() == str(self.t_rev):
            self._rev_t = time.time()
            self.t_rev.refresh()
        try:
            while True:
                item = self.ui_q.get_nowait()
                self._ui_event(item)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def preview(self):
        c, e = self.v_pc.get().strip(), self.v_pe.get().strip()
        if not (Path(c).is_file() and Path(e).is_file()):
            messagebox.showwarning("Pick two images", "Choose an existing colour page and an English page.")
            return
        opts = self._opts()
        self.btn_prev.configure(state="disabled")
        self.v_pstatus.set("Working… (a few seconds)")

        def work():
            try:
                LT = sys.modules[__name__]
                self._LT = LT
                C, E = LT.imread(c), LT.imread(e)
                r = LT.register_gray(cv2.cvtColor(E, cv2.COLOR_BGR2GRAY), cv2.cvtColor(C, cv2.COLOR_BGR2GRAY))
                if r is None:
                    raise RuntimeError("These two pages could not be aligned - are they the same page of the same book?")
                M, n, err = r
                saved = _load_nudges().get(Path(c).name, [])
                LT.trace_begin({"color": c, "english": [e], "M": np.asarray(M).tolist(), "inliers": n, "err": round(float(err), 2), "status": "single page"}, C, E, opts)
                try:
                    out, rep = LT.composite(C, E, M, nudges=saved, report_blocks=True, want_layers=True, **opts)
                except BaseException:
                    fault()
                    self.last_trace = LT.trace_end(None)[0]
                    raise
                self.last_trace = LT.trace_end(rep)[0]
                rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                self.ui_q.put(("preview", (rgb(C), rgb(E), rgb(out), rep, n, err)))
            except Exception as ex:  # noqa: BLE001
                fault()
                self.ui_q.put(("error", str(ex)))

        threading.Thread(target=work, daemon=True).start()

    def _ui_event(self, item):
        kind, val = item
        if kind == "review":
            self.t_rev.saved(val)
            return
        if kind == "reviewall":
            self.t_rev.saved_all(val)
            return
        if kind == "note":
            self.v_pstatus.set(val)
            messagebox.showinfo("Done", val)
            return
        self.btn_prev.configure(state="normal")
        if kind == "error":
            self.last_preview_error = val
            self.v_pstatus.set("Error: " + val)
            messagebox.showerror("Preview failed", val)
            return
        from PIL import Image
        C, E, out, rep, n, err = val
        self.imgs = {"Colour": Image.fromarray(C), "English": Image.fromarray(E), "Result": Image.fromarray(out)}
        self._state, self._psd, self.blocks, self.pick = rep.get("_state"), rep.get("_psd"), rep.get("text_blocks", []), None
        self.v_dx.set(0)
        self.v_dy.set(0)
        self.v_pick.set(f"{len(self.blocks)} text blocks found. Click one in the Result view to pick it, then nudge it.")
        self.v_view.set("Result")
        flags = []
        if rep["clipped"]:
            flags.append(f"{len(rep['clipped'])} bubble(s) where the English text runs past the colour bubble")
        if rep["unplaced_english"]:
            flags.append(f"{len(rep['unplaced_english'])} English text region(s) with no matching bubble")
        self.v_pstatus.set(f"Aligned on {n} points (median error {err:.2f}px). Bubbles filled: {rep['accepted']}. "
                           + ("Check: " + "; ".join(flags) + "." if flags else "Nothing flagged."))
        self.render()

    def render(self):
        from PIL import Image, ImageTk
        im = self.imgs.get(self.v_view.get())
        if im is None:
            return
        z = self.v_zoom.get()
        if z == "Fit":
            self.cv.update_idletasks()
            cw, ch = max(50, self.cv.winfo_width() - 4), max(50, self.cv.winfo_height() - 4)
            s = min(cw / im.width, ch / im.height, 1.0)
        else:
            s = int(z[:-1]) / 100
        w, h = max(1, int(im.width * s)), max(1, int(im.height * s))
        shown = im if (w, h) == im.size else im.resize((w, h), Image.LANCZOS if s < 1 else Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(shown)
        self._scale = s
        self.cv.delete("all")
        self.cv.create_image(0, 0, image=self._photo, anchor="nw")
        self.cv.configure(scrollregion=(0, 0, w, h))
        if self.v_view.get() == "Result" and self.v_blocks.get():
            for b in self.blocks:
                x0, y0 = (b["cx"] - b["w"] / 2) * s, (b["cy"] - b["h"] / 2) * s
                picked = self.pick is b
                self.cv.create_rectangle(x0, y0, x0 + b["w"] * s, y0 + b["h"] * s, outline="#ff3030" if picked else "#e6c200",
                                         width=3 if picked else 1, dash=() if picked else (3, 3))

    def _page_key(self) -> str:
        return Path(self.v_pc.get().strip()).name

    @staticmethod
    def _near(n: dict, b: dict) -> bool:
        return abs(n["x"] - b["cx"]) <= 40 and abs(n["y"] - b["cy"]) <= 40

    def _on_click(self, e):
        if self.v_view.get() != "Result" or not self.blocks:
            return
        x, y = self.cv.canvasx(e.x) / self._scale, self.cv.canvasy(e.y) / self._scale
        self.pick = min(self.blocks, key=lambda q: (q["cx"] - x) ** 2 + (q["cy"] - y) ** 2)
        dx = dy = 0
        for n in _load_nudges().get(self._page_key(), []):
            if self._near(n, self.pick):
                dx, dy = n["dx"], n["dy"]
        self.v_dx.set(dx)
        self.v_dy.set(dy)
        self.v_pick.set(f"Picked the text at ({self.pick['cx']}, {self.pick['cy']}), {self.pick['w']}x{self.pick['h']} px. "
                        f"Currently moved right {dx}, down {dy}.")
        self.render()

    def _nudge_btn(self, ddx: int, ddy: int):
        if not self.pick:
            self.v_pick.set("Click a bubble's text in the Result view first.")
            return
        st = int(self.v_step.get())
        self.v_dx.set(int(self.v_dx.get()) + ddx * st)
        self.v_dy.set(int(self.v_dy.get()) + ddy * st)
        self.preview_move()

    def preview_move(self):
        """Instant: re-lay the picked text block from the stored un-moved result (no need to redo the page)."""
        if not (self._state and self.pick and self._LT):
            messagebox.showinfo("Pick some text", "Press Preview, then click the text you want to move in the Result view.")
            return
        import cv2
        from PIL import Image
        b = self.pick
        nds = [n for n in _load_nudges().get(self._page_key(), []) if not self._near(n, b)]
        want = (int(self.v_dx.get()), int(self.v_dy.get()))
        nds.append({"x": b["cx"], "y": b["cy"], "dx": want[0], "dy": want[1]})
        out = self._state["out"].copy()
        _blocks, applied = self._LT.apply_nudges(out, self._state["layer"], self._state["covered"], nds)
        self.imgs["Result"] = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        mine = [a for a in applied if self._near(a, b)]
        done = tuple(mine[0]["moved"]) if mine else (0, 0)
        note = "" if done == want else f"  (asked for {want[0]}, {want[1]} - the text cannot leave the bubble, so this is the most that fits)"
        self.v_pick.set(f"Text at ({b['cx']}, {b['cy']}) moved right {done[0]}, down {done[1]}.{note}  "
                        "Press 'Keep for every run' to remember it.")
        self.render()

    def save_move(self):
        if not self.pick:
            messagebox.showinfo("Pick some text", "Click the text you want to move first.")
            return
        pages = _load_nudges()
        key, b = self._page_key(), self.pick
        lst = [n for n in pages.get(key, []) if not self._near(n, b)]
        dx, dy = int(self.v_dx.get()), int(self.v_dy.get())
        if dx or dy:
            lst.append({"x": b["cx"], "y": b["cy"], "dx": dx, "dy": dy})
        pages[key] = lst
        _save_nudges(pages)
        self.v_pstatus.set(f"Saved: {sum(len(v) for v in _load_nudges().values())} hand adjustment(s) on {len(_load_nudges())} page(s) "
                           f"in {NUDGES.name}. Every later run (window or command line) applies them.")

    def forget_move(self):
        self.v_dx.set(0)
        self.v_dy.set(0)
        if self.pick:
            self.save_move()
            self.preview_move()

    def clear_page_moves(self):
        pages = _load_nudges()
        if pages.pop(self._page_key(), None) is not None:
            _save_nudges(pages)
        self.v_dx.set(0)
        self.v_dy.set(0)
        self.v_pstatus.set("Forgot all hand adjustments on this page. Press Preview to see it without them.")

    def _out_dir(self) -> str | None:
        """The batch Output folder, so single-page saves open where the batch writes its pages."""
        o = self.v_out.get().strip()
        return o if o and Path(o).is_dir() else None

    def save_psd(self, path: str | None = None):
        """Layered PSD of the page in the preview, including the move currently shown for the picked text."""
        if not (self._psd and self._state and self._LT):
            messagebox.showinfo("Nothing to save", "Press Preview first.")
            return
        if path is None:
            path = filedialog.asksaveasfilename(title="Save layered PSD", defaultextension=".psd", filetypes=[("Photoshop", "*.psd")],
                                                initialfile=Path(self.v_pc.get()).stem + ".psd", initialdir=self._out_dir())
            if not path:
                return
        nds = [n for n in _load_nudges().get(self._page_key(), []) if not (self.pick and self._near(n, self.pick))]
        if self.pick and (int(self.v_dx.get()) or int(self.v_dy.get())):
            nds.append({"x": self.pick["cx"], "y": self.pick["cy"], "dx": int(self.v_dx.get()), "dy": int(self.v_dy.get())})
        keep = self.v_psdorig.get()
        LT, st, pd = self._LT, self._state, self._psd
        shown = np.asarray(self.imgs["Result"].convert("RGB"))[..., ::-1].copy()
        moved = bool(self.pick and (int(self.v_dx.get()) or int(self.v_dy.get())))
        self.v_pstatus.set("Writing the PSD… (a few seconds)")

        def work():
            try:
                _b, applied = LT.apply_nudges(st["out"].copy(), st["layer"], st["covered"], nds)
                base, lay = LT.psd_match(pd["base"], LT.psd_placed(st["layer"], st["covered"], nds, applied) if moved else pd["layer"], shown)
                LT.write_psd(path, base, lay, [], pd["original"] if keep else None)
                self.ui_q.put(("note", f"Saved {path}\nLayers (bottom to top): white background, "
                                       f"{'hidden original, ' if keep else ''}cleaned colour page, and one layer with all the English text."))
            except SystemExit as ex:
                self.ui_q.put(("error", str(ex)))
            except Exception as ex:  # noqa: BLE001
                fault()
                self.ui_q.put(("error", f"{type(ex).__name__}: {ex}"))

        threading.Thread(target=work, daemon=True).start()

    def save_result(self):
        im = self.imgs.get("Result")
        if im is None:
            messagebox.showinfo("Nothing to save", "Press Preview first.")
            return
        p = filedialog.asksaveasfilename(title="Save result as", defaultextension=".jpg", filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
                                         initialfile=(Path(self.v_pc.get()).stem + ".jpg") if self.v_pc.get().strip() else "",
                                         initialdir=self._out_dir())
        if p:
            try:
                if Path(p).suffix.lower() in (".jpg", ".jpeg"):
                    save_page(p, cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR), self.v_pc.get().strip() or None)
                else:
                    im.convert("RGB").save(p)
            except Exception as e:  # noqa: BLE001
                fault()
                messagebox.showerror("Not saved", str(e))
                return
            self.v_pstatus.set(f"Saved {p}")

    def _gui_error(self, et, ev, tb) -> None:
        """An error in the window itself: into the log, instead of nowhere."""
        try:
            raise ev.with_traceback(tb)
        except BaseException:  # noqa: BLE001
            fault()
            self._append("\n" + (list(_FAULTS.values()) or [[1, f"ERROR {et.__name__}: {ev}"]])[-1][1] + "\n")
            self.v_status.set(f"Something went wrong in the window: {et.__name__}. Press Copy log.")

    def _trace_dir(self) -> Path | None:
        o = self.v_out.get().strip()
        d = _work(Path(o)) / "trace" if o else None
        return d if d and d.is_dir() else None

    def _deep(self, only=None, room: int = 250_000) -> list:
        """What went on inside: errors with the code they came from, one line for every page with trouble, and the whole story of the pages that matter."""
        L, add = [], None
        add = L.append
        if _FAULTS:
            add("")
            add(f"--- errors caught in this window ({len(_FAULTS)} kinds) ---")
            for n, t in list(_FAULTS.values())[-25:]:
                add((f"[{n} times] " if n > 1 else "") + t)
        d = self._trace_dir()
        if d is None:
            add("")
            add("--- inside the pages ---")
            add("(nothing noted yet: the notes are made while pages are lettered, from this version on. Run the page again, then copy the log)")
        else:
            for n, t in (("_crash.txt", "a process was brought down"), ("_errors.txt", "errors caught outside the pages (matching, reading, saving)")):
                try:
                    x = (d / n).read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    x = ""
                if x:
                    add("")
                    add(f"--- {t} ---")
                    add(x[-20_000:])
            last, every = trace_read(d)
            v = list(last.values())
            bad = lambda q: 1000 * (q.get("state") != "made") + 30 * (q.get("errors") or 0) + 5 * (q.get("empty") or 0) + (q.get("left") or 0)
            add("")
            add("--- pages of the last lettering run ---")
            if v:
                sec = sorted(q.get("sec") or 0 for q in v)
                add(f"{len(v)} pages noted. Seconds a page: middle {sec[len(sec) // 2]}, slowest {sec[-1]}. Not made: {sum(q.get('state') != 'made' for q in v)}. With caught errors: {sum(bool(q.get('errors')) for q in v)}. "
                    f"Texts still Japanese: {sum(q.get('left') or 0 for q in v)}. Wiped but without English: {sum(q.get('empty') or 0 for q in v)}")
                w = [q for q in sorted(v, key=bad, reverse=True) if bad(q)]
                for q in w[:120]:
                    add(f"   {Path(q['color']).parent.name} / {Path(q['color']).name}: {q.get('state')}, {q.get('sec')}s, lettered {q.get('bubbles')}, left alone {q.get('skipped')}, still Japanese {q.get('left')}, empty {q.get('empty')}, errors {q.get('errors')}")
                if len(w) > 120:
                    add(f"   ... and {len(w) - 120} more")
            want, why = [], ""
            asked = [x for x in re.split(r"[,;\n]+", self.v_logp.get()) if x.strip()]
            if only:
                want, why = [q for q in every.values() if str(q.get("dst")) == str(only)], "the page asked for"
                if not want:
                    add(f"(no notes about {only}: it was made by an older version. \"Start\" makes it again)")
            elif asked:
                why = "pages asked for"
                for x in asked:
                    k = x.lower().split()
                    got = [q for c, q in every.items() if all(re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![0-9])", c.lower()) for w in k)]
                    if not got:
                        add(f"(no notes about a page like: {x.strip()})")
                    want += [q for q in got if q not in want]
            else:
                cur = getattr(self.t_rev, "cur", None)
                want = [q for q in every.values() if cur and str(q.get("dst")) == str(cur)]
                want += [q for q in sorted(v, key=bad, reverse=True) if bad(q) and q not in want][:6]
                why = "the page open in Review, and the ones with most trouble" if cur else "the ones with most trouble"
            for q in want[:40]:
                t = trace_text(d, q["color"])
                if room - len(t) < 0:
                    add(f"(more pages left out to keep the log short: name them in \"Pages to explain in the log\")")
                    break
                room -= len(t)
                add("")
                add(f"=== inside {Path(q['color']).name} ({why}) - {q.get('state')}, {q.get('sec')}s ===")
                add(t)
        if self.last_trace:
            add("")
            add("=== inside the last page of the Single page tab ===")
            add(self.last_trace[-60_000:])
        return L

    def diagnostics_text(self, only=None, short: bool = False) -> str:
        """Everything needed to see what is happening, in one text file. Safe to post: the API key is never included."""
        import importlib.metadata as md
        L: list[str] = []
        add = L.append
        add("=== Lettering Transplant - diagnostics ===")
        add(f"saved:    {time.strftime('%Y-%m-%d %H:%M:%S')}")
        add(f"system:   {platform.platform()}")
        add(f"python:   {sys.version.split()[0]} ({platform.architecture()[0]})   tkinter {tk.TkVersion}   cpu cores {os.cpu_count()}")
        _hw = hardware_info()
        add(f"memory:   {_hw['ram_total_gb'] and round(_hw['ram_total_gb'], 1)} GB total, {_hw['ram_free_gb'] and round(_hw['ram_free_gb'], 1)} GB free   suggested workers: light {recommend_workers('light', _hw)} / balanced {recommend_workers('balanced', _hw)} / full {recommend_workers('full', _hw)}")
        libs = []
        for label, names in (("opencv", ("opencv-python-headless", "opencv-python", "opencv-contrib-python")), ("numpy", ("numpy",)),
                             ("pillow", ("pillow",)), ("google-genai", ("google-genai",)), ("psd-tools", ("psd-tools",)), ("manga-ocr", ("manga-ocr", "manga_ocr")),
                             ("torch", ("torch",)), ("onnxruntime", ("onnxruntime-directml", "onnxruntime-gpu", "onnxruntime"))):
            ver = None
            for n in names:
                try:
                    ver = md.version(n)
                    break
                except Exception:  # noqa: BLE001
                    fault()
                    pass
            libs.append(f"{label} {ver or '-'}")
        add("packages: " + ", ".join(libs))
        try:
            import onnxruntime as _o
            add(f"AI can run on: {', '.join(_o.get_available_providers())}   text finder model: {_tf_find() or 'not found'}")
        except Exception as e:  # noqa: BLE001
            add(f"AI can run on: - ({type(e).__name__})")
        try:
            add(f"program:  engine {ENGINE}, {Path(__file__).stat().st_size} bytes, fingerprint {hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:12]}")
        except OSError:
            pass
        add(f"window:   {Path(__file__).name}   in {HERE}")
        cli, ok, note = find_cli()
        add(f"tool used: {cli.name if cli else '(none found)'}   -> {'OK, has all options the window needs' if ok else note}")
        add("files in the folder:")
        for p in sorted(HERE.glob("lettering_transplant*")):
            try:
                st = p.stat()
                add(f"   {p.name:<42} {st.st_size:>9} bytes   modified {time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))}")
            except OSError:
                pass
        add("")
        add("--- settings ---")
        add("colour folders:  " + (" | ".join(self.fl_c.paths()) or "(none)") + f"    filter: {self.fl_c.glob.get()}")
        add("english folders: " + (" | ".join(self.fl_e.paths()) or "(none)") + f"    filter: {self.fl_e.glob.get()}")
        add(f"output folder:   {self.v_out.get() or '(none)'}")
        add(f"workers {self.v_workers.get()}, white threshold {self.v_thr.get()}, edge margin {self.v_inset.get()}")
        add(f"margin text {self.v_margin.get()}, weak matches {self.v_weak.get()}, wipe leftover Japanese {self.v_cleanjp.get()}, "
            f"clean unmatched {self.v_cleanun.get()}, letter B/W pages {self.v_bw.get()}, review {self.v_review.get()}, free text {self.v_free.get()}, skip cover {self.v_cover.get()} ({self.v_covname.get()})")
        nd = _load_nudges()
        add(f"hand adjustments: {sum(len(v) for v in nd.values())} on {len(nd)} page(s) in {NUDGES.name}")
        add(f"AI models run on: {self.v_dev.get()}")
        add(f"save as: {self.v_fmt.get()}  (hidden original layer: {self.v_psdorig.get()})")
        add(f"AI check: {self.v_ai.get()}, model {self.v_model.get()}, estimate only {self.v_dry.get()}, "
            f"Gemini key {'set (hidden)' if self.v_key.get().strip() else 'not set'}")
        add("")
        add("--- last run ---")
        add(f"command:   {self.last_cmd or '(nothing has been run yet)'}")
        state = "running now" if self.proc else ("-" if self.last_exit is None else f"finished, exit code {self.last_exit}")
        add(f"state:     {state}   {'(cancelled by you)' if self.cancelled else ''}")
        add(f"status line: {self.v_status.get()}")
        add(f"single-page tab: {self.v_pstatus.get()}")
        if self.last_preview_error:
            add(f"last preview error: {self.last_preview_error}")
        out = Path(self.v_out.get().strip()) if self.v_out.get().strip() else None
        if out and out.exists():
            add("")
            add(f"--- output folder summary ({out}) ---")
            try:
                wk = _work(out)
                mj = wk / "matches.json"
                if mj.exists():
                    rows = json.loads(mj.read_text(encoding="utf-8"))
                    cnt: dict = {}
                    for r in rows:
                        cnt[r.get("status", "?")] = cnt.get(r.get("status", "?"), 0) + 1
                    weak = [Path(r["color"]).name for r in rows if r.get("status") != "ok"][:15]
                    add(f"matches.json: {len(rows)} colour pages  {cnt}")
                    if weak:
                        add("   not matched well: " + ", ".join(weak))
                ac = wk / "ai_cache.json"
                if ac.exists():
                    add(f"ai_cache.json: {len(json.loads(ac.read_text(encoding='utf-8')).get('verdicts', {}))} bubble answers stored")
                for rv in ("_review", "_review_clean"):
                    if (wk / rv).is_dir():
                        add(f"{rv}: {sum(1 for _ in (wk / rv).iterdir())} before/after images")
                for csvname in ("report.csv", "clean_report.csv"):
                    cp = wk / csvname
                    if cp.exists():
                        lines = cp.read_text(encoding="utf-8-sig", errors="replace").splitlines()
                        add(f"{csvname}: {len(lines) - 1} rows (first 40 below)")
                        add("\n".join("   " + l[:230] for l in lines[:41]))
            except Exception as e:  # noqa: BLE001
                fault()
                add(f"(could not read the output folder: {e})")
        L += self._deep(only, 110_000 if short else 3_000_000)
        add("")
        add("--- full log (everything shown in the window) ---")
        text = self.log.get("1.0", "end").rstrip()
        if short:
            keep, ls = [], text.splitlines()
            pr = [bool(re.match(r"^\s*(?:text finder )?\d+/\d+\s+\(\d+s\)\s*$", x)) for x in ls]
            for i, x in enumerate(ls):
                if not (pr[i] and i and pr[i - 1] and i + 1 < len(ls) and pr[i + 1]):
                    keep.append(x)
            text = "\n".join(keep)
            if len(text) > 60_000:
                text = text[:8_000] + "\n[... middle left out, \"Save log\" has it all ...]\n" + text[-50_000:]
        if len(text) > 400_000:
            text = "[... earlier lines omitted ...]\n" + text[-300_000:]
        add(text or "(the log is empty)")
        body = "\n".join(L) + "\n"
        key = self.v_key.get().strip()
        if key:
            body = body.replace(key, "[hidden key]")
        return scrub(body)

    def save_log(self, path: str | None = None):
        """Write the diagnostics to a text file. Works any time, including while a run is in progress."""
        body = self.diagnostics_text()
        if path is None:
            outd = Path(self.v_out.get().strip()) if self.v_out.get().strip() else None
            path = filedialog.asksaveasfilename(
                title="Save log", defaultextension=".txt", filetypes=[("Text file", "*.txt"), ("All files", "*.*")],
                initialfile=f"lettering_transplant_log_{time.strftime('%Y%m%d_%H%M%S')}.txt",
                initialdir=str(outd if outd and outd.exists() else HERE))
            if not path:
                return
        try:
            Path(path).write_text(body, encoding="utf-8")
        except OSError as e:
            messagebox.showerror("Could not save the log", str(e))
            return
        self.v_status.set(f"Log saved: {path}")
        messagebox.showinfo("Log saved", f"Saved to:\n{path}\n\nAttach this file when you ask for help. Your API key is not in it.")

    def copy_log(self, only=None):
        body = self.diagnostics_text(only, short=True)
        self.clipboard_clear()
        self.clipboard_append(body)
        self.update()
        self.v_status.set(f"Log copied to the clipboard ({len(body):,} characters). Paste it into the chat.")

    def _load(self):
        try:
            d = json.loads(SETTINGS.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            fault()
            return
        self.fl_c.set(d.get("color_dirs", []))
        self.fl_e.set(d.get("english_dirs", []))
        self.last_dirs = dict(d.get("last_dirs", {}))
        self.fl_c.last_dir = self.last_dirs.get("fl_c", "")
        self.fl_e.last_dir = self.last_dirs.get("fl_e", "")
        self.fl_c.glob.set(d.get("color_glob", self.fl_c.glob.get()))
        self.fl_e.glob.set(d.get("english_glob", self.fl_e.glob.get()))
        for var, key in ((self.v_out, "out"), (self.v_pc, "pc"), (self.v_pe, "pe")):
            if key in d:
                var.set(d[key])
        for var, key in ((self.v_workers, "workers"), (self.v_thr, "thr"), (self.v_inset, "inset")):
            if key in d:
                var.set(d[key])
        self.v_profile.set(d.get("profile", "Balanced"))
        if self.v_profile.get() != "Custom":
            self._apply_profile()
        self.v_margin.set(d.get("margin", False))
        self.v_weak.set(d.get("weak", False))
        self.v_cleanjp.set(d.get("cleanjp", True))
        self.v_free.set(d.get("free", False))
        self.v_skipex.set(d.get("skipex", False))
        self.v_cover.set(d.get("skip_cover", True))
        self.v_covname.set(d.get("cover_names") or COVER_NAMES)
        self.v_centre.set(d.get("centre_on", True))
        self.v_centre_all.set(d.get("centre_all", False))
        self.v_aibub.set(d.get("ai_bubbles", False))
        self.v_tf.set(d.get("second_look", True))
        self.v_dev.set("CPU only" if d.get("device") == "cpu" else "GPU")
        self.v_force.set(d.get("force_workers", False) if d.get("force_asked") else True)
        self.v_dry.set(d.get("estimate_only", False))
        self.v_retype.set(d.get("retype", False))
        self.v_ai.set(d.get("ai", "none"))
        self.v_fmt.set(d.get("fmt", "JPEG"))
        self.v_psdorig.set(d.get("psdorig", False))
        self.v_model.set(d.get("model", "auto"))
        self.v_cleanun.set(d.get("cleanun", False))
        self.v_bw.set(d.get("bw", False))
        self.v_review.set(d.get("review", True))
        if d.get("key_enc"):
            k = _unprotect(d["key_enc"])
            if k:
                self.v_remember.set(True)
                if not self.v_key.get().strip():
                    self.v_key.set(k)

    def _autosave(self):
        """From now on every changed option is saved by itself (half a second after the last change), so nothing is lost if the window is closed the hard way."""
        self._save_job = None

        def later(*_a):
            if self._save_job is not None:
                self.after_cancel(self._save_job)
            self._save_job = self.after(500, now)

        def now():
            self._save_job = None
            self._write_settings()
        for v in (self.v_workers, self.v_profile, self.v_thr, self.v_inset, self.v_margin, self.v_weak, self.v_cleanjp, self.v_cleanun, self.v_review, self.v_bw, self.v_free, self.v_skipex, self.v_cover, self.v_covname, self.v_centre, self.v_centre_all,
                  self.v_aibub, self.v_tf, self.v_dev, self.v_force, self.v_retype, self.v_fmt, self.v_psdorig, self.v_ai, self.v_model, self.v_remember, self.v_dry, self.v_out):
            v.trace_add("write", later)

    def _write_settings(self):
        self.last_dirs["fl_c"] = self.fl_c.last_dir
        self.last_dirs["fl_e"] = self.fl_e.last_dir
        try:
            SETTINGS.write_text(json.dumps({
                "color_dirs": self.fl_c.paths(), "english_dirs": self.fl_e.paths(),
                "color_glob": self.fl_c.glob.get(), "english_glob": self.fl_e.glob.get(),
                "out": self.v_out.get(), "pc": self.v_pc.get(), "pe": self.v_pe.get(),
                "workers": self.v_workers.get(), "profile": self.v_profile.get(), "thr": self.v_thr.get(), "inset": self.v_inset.get(),
                "margin": self.v_margin.get(), "weak": self.v_weak.get(),
                "cleanjp": self.v_cleanjp.get(), "cleanun": self.v_cleanun.get(), "bw": self.v_bw.get(), "review": self.v_review.get(), "free": self.v_free.get(), "skipex": self.v_skipex.get(), "skip_cover": self.v_cover.get(), "cover_names": self.v_covname.get(), "centre_on": self.v_centre.get(), "retype": self.v_retype.get(),
                "centre_all": self.v_centre_all.get(), "ai_bubbles": self.v_aibub.get(), "second_look": self.v_tf.get(), "device": self._device(), "force_workers": self.v_force.get(), "force_asked": True, "estimate_only": self.v_dry.get(),
                "last_dirs": self.last_dirs, "ai": self.v_ai.get(), "model": self.v_model.get(), "fmt": self.v_fmt.get(), "psdorig": self.v_psdorig.get(),
                **({"key_enc": _protect(self.v_key.get().strip())} if self.v_remember.get() and self.v_key.get().strip() and _protect("x") else {})},
                ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:  # noqa: BLE001
            fault()
            pass

    def _close(self):
        if self.proc and not messagebox.askyesno("Still running", "A run is in progress. Stop it and quit?"):
            return
        if self.proc:
            self.cancel()
        self.t_rev.close()
        self._write_settings()
        self.destroy()


def gui_main():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            fault()
            pass
    App().mainloop()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cli_main()
    else:
        if tk is None:
            sys.exit("tkinter is not installed, so the window cannot open (Debian/Ubuntu: sudo apt install python3-tk). "
                     "Use the command line instead: python lettering_transplant.py --help")
        gui_main()
