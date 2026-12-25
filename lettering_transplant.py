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
    if Path(__file__).resolve().with_name("portable.txt").exists():      # portable version: everything stays in its own folder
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
GB_PER_WORKER = 1.2        # peak memory of one page being lettered (a 1520x2400 colour page plus its English page and masks)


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
            kv = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, _, v = line.partition(":")
                kv[k] = float(v.split()[0]) / 2**20
            info["ram_total_gb"], info["ram_free_gb"] = kv.get("MemTotal"), kv.get("MemAvailable")
    except Exception:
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
        n = min(n, int((free - 2.0) // GB_PER_WORKER))      # keep ~2 GB for Windows and your other programs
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
    est = 178 * 1.1 / max(1, r["balanced"])          # rough minutes for a 178-page volume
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
    """Runs in every worker process: one OpenCV thread each (many workers x many threads each makes them fight for the CPU and
    runs far slower than it should) and below-normal priority, so the PC stays responsive for other work."""
    try:
        import multiprocessing as _mp
        if _mp.get_start_method(allow_none=True) == "spawn":      # Windows: a fresh process, so this is safe (after a fork it can hang)
            cv2.setNumThreads(1)
            cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    try:
        if "torch" in sys.modules:       # never import it just for this: torch alone costs every worker ~1 GB
            sys.modules["torch"].set_num_threads(1)
    except Exception:
        pass
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL
        else:
            os.nice(10)
    except Exception:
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


# --------------------------------------------------------------------------- #
# I/O (unicode-safe on Windows: cv2.imread cannot open Japanese paths)
# --------------------------------------------------------------------------- #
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
    for attempt in range(4):                       # a failed encode is nearly always a short memory shortage: free what we can, wait, try again
        try:
            ok, buf = cv2.imencode(ext, img, params)
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            break
        import gc
        gc.collect()
        time.sleep(3 * (attempt + 1))
    if not ok:
        raise IOError(f"could not encode {path} (out of memory? use fewer workers)")
    buf.tofile(str(path))


# ---------------------------------------------------------------- finished JPEGs: saved with the settings of the colour page they were made from
# No encoder default is ever used: the compression tables (what "quality" really is), the colour sampling and the progressive flag are read from the colour page's own file, handed
# over explicitly, and the saved file is opened again to prove they are the same. A page whose colour page is no JPEG gets 95 with full colour detail, also stated explicitly.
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
            # a sampling Pillow cannot write (4:4:0 for example) is saved with full colour detail: never with less than the page had
            return {"tables": tabs, "sampling": 0 if samp is None else samp, "progressive": bool(im.info.get("progressive") or im.info.get("progression")),
                    "icc": im.info.get("icc_profile"), "quality": q, "exact": exact}
    except Exception:  # noqa: BLE001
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
    ImageFile.MAXBLOCK = max(ImageFile.MAXBLOCK, im.width * im.height * 4)       # room for the whole page, so "optimize" cannot run out of buffer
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
    for attempt in range(4):                       # short of memory: free what we can, wait, try again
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


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def sift_feats(gray: np.ndarray, max_side: int = 1400, n: int = 3000):
    h, w = gray.shape
    s = min(1.0, max_side / max(h, w))
    g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    kp, des = cv2.SIFT_create(n).detectAndCompute(g, None)
    if des is None or len(kp) < 8:
        return np.zeros((0, 2), np.float32), None
    return np.float32([k.pt for k in kp]) / s, des


def register(feats_src, feats_dst, ratio=0.75):
    """Return (M 2x3 mapping src->dst, inliers, median_err) or None."""
    ps, ds = feats_src
    pd, dd = feats_dst
    if ds is None or dd is None or len(ps) < 8 or len(pd) < 8:
        return None
    m = cv2.BFMatcher().knnMatch(ds, dd, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < ratio * b.distance]
    if len(good) < 12:
        return None
    src = np.float32([ps[g.queryIdx] for g in good])
    dst = np.float32([pd[g.trainIdx] for g in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None:
        return None
    inl = inl.ravel().astype(bool)
    if inl.sum() < 12:
        return None
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    angle = abs(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
    if not (0.2 < scale < 5.0) or angle > 5.0:   # pages are upright; anything else is a false match
        return None
    pts = np.hstack([src[inl], np.ones((inl.sum(), 1), np.float32)]) @ M.T
    err = float(np.median(np.linalg.norm(pts - dst[inl], axis=1)))
    return M, int(inl.sum()), err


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
        good = [a for a, b in (x for x in cv2.BFMatcher().knnMatch(ds, dd, k=2) if len(x) == 2) if a.distance < 0.75 * b.distance]
        if len(good) < 60:
            return E, M
        src = np.float32([ps[g.queryIdx] for g in good])
        dst = np.float32([pd[g.trainIdx] for g in good])
        A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=8000, confidence=0.999)
        if A is None:
            return E, M
        n_aff = int(inl.sum())
        n_old = int((np.linalg.norm(np.hstack([src, np.ones((len(src), 1), np.float32)]) @ np.asarray(M, np.float64).T - dst, axis=1) < 4.0).sum())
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
        if M2 is None or int(inl2.sum()) < 0.8 * n_aff:
            return E, M
        if os.environ.get("LT_CLIP"):
            print("UNSQUEEZE", os.environ.get("LT_PAGE"), "sx %.4f sy %.4f" % (sx, sy), "fits", n_old, "->", int(inl2.sum()), "of", len(good))
        return E2, M2
    except Exception:  # noqa: BLE001
        return E, M


def join_spread(right: np.ndarray, left: np.ndarray) -> np.ndarray:
    h = min(right.shape[0], left.shape[0])
    rs = lambda im: cv2.resize(im, (int(round(im.shape[1] * h / im.shape[0])), h), interpolation=cv2.INTER_AREA)
    return np.hstack([rs(left), rs(right)])  # right-to-left reading: page 1 on the right


# --------------------------------------------------------------------------- #
# Compositing
# --------------------------------------------------------------------------- #
def _white(img: np.ndarray, thr: int) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return ((img.min(axis=2) >= thr) & (hsv[..., 1] < 40)).astype(np.uint8)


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


def _bubble_candidates(img: np.ndarray, thr: int, min_frac=0.00025, max_frac=0.10, notch_fill=True, packed=False):
    """Enclosed white regions (hole-filled). Yields (mask_uint8, comp_area, filled_area)."""
    H, W = img.shape[:2]
    W0 = _white(img, thr)
    W0 = cv2.morphologyEx(W0, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # cut hairline leaks
    n, lab, stats, _ = cv2.connectedComponentsWithStats(W0, connectivity=4)
    out = _Packed(H, W) if packed else []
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
            # Lettering that touches the outline leaves a small notch in the white region, so it would never be
            # wiped. Close notches that are narrow compared with the bubble (never large concavities, which is
            # where artwork overlaps the bubble's edge), and refuse if it would add more than a sliver.
            k = int(np.clip(0.12 * min(w, h), 7, 19)) | 1
            pad = k + 2
            fp = cv2.copyMakeBorder(filled, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            closed = cv2.morphologyEx(fp, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            closed = closed[pad:-pad, pad:-pad]
            if closed.sum() - filled.sum() <= min(0.04 * filled.sum(), 700):
                filled = closed
        if packed:
            out.add_crop(int(x), int(y), filled, int(area), int(filled.sum()))
            continue
        full = np.zeros((H, W), np.uint8)
        full[y:y + h, x:x + w] = filled
        out.append((full, int(area), int(filled.sum())))
    return out


def load_nudges(path=None) -> dict:
    """Hand adjustments: {colour page file name: [{"x":..,"y":..,"dx":..,"dy":..}, ...]}"""
    p = Path(path) if path else NUDGE_FILE
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("pages", {})
    except Exception:  # noqa: BLE001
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
    grown = cv2.dilate(txt.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    blocks = []
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        if (txt & (lab == i)).sum() < 6:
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
        _tol = 160 if nd.get("xr") else 60            # one piece of a block that spans two lobes: the block's own centre is further away
        cands = [b for b in blocks if abs(b["cx"] - nd["x"]) <= _tol and abs(b["cy"] - nd["y"]) <= _tol]
        if not cands:
            continue
        b = min(cands, key=lambda q: (q["cx"] - nd["x"]) ** 2 + (q["cy"] - nd["y"]) ** 2)
        _bm = ((lab_b == b["id"]) & (layer > 0.005)).astype(np.uint8)
        _nb, _lb, _sb, _ = cv2.connectedComponentsWithStats(_bm, connectivity=8)
        _keepb = np.zeros(_nb, bool)
        _keepb[1:] = _sb[1:, cv2.CC_STAT_AREA] >= 30            # scraps of a few pixels (dust, thin stray dashes) are not lettering: they never travel with the block
        _ltb = _keepb & (_sb[:, cv2.CC_STAT_AREA] >= 60) & (_sb[:, cv2.CC_STAT_HEIGHT] >= 11) & (_sb[:, cv2.CC_STAT_WIDTH] >= 5)
        _kb0 = cv2.dilate((_ltb[_lb]).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0
        for _q in range(1, _nb):                                # ... but a full stop, a dot of "...", an i-dot IS lettering: a small, dark, compact blob always travels
            if _keepb[_q] and max(_sb[_q, 2], _sb[_q, 3]) > 150 and _sb[_q, 4] < 0.12 * int(_sb[_q, 2]) * int(_sb[_q, 3]) + 6 * max(_sb[_q, 2], _sb[_q, 3]):
                _qm = (_lb[_sb[_q, 1]:_sb[_q, 1] + _sb[_q, 3], _sb[_q, 0]:_sb[_q, 0] + _sb[_q, 2]] == _q).astype(np.uint8)
                if float(cv2.distanceTransform(np.pad(_qm, 1), cv2.DIST_L2, 3).max()) < 5.0:
                    _keepb[_q] = False                      # a long thin line is a piece of an outline, not lettering
                continue
            if not _keepb[_q] and _sb[_q, cv2.CC_STAT_AREA] >= 6:
                _qx, _qy, _qw, _qh, _qa = [int(v) for v in _sb[_q]]
                if max(_qw, _qh) <= 2.2 * min(_qw, _qh) and _qa >= 0.5 * _qw * _qh and float(layer[_qy:_qy + _qh, _qx:_qx + _qw].max()) >= 0.5 and (_kb0[_qy + _qh // 2, _qx + _qw // 2]):
                    _keepb[_q] = True
        _bm = _keepb[_lb]
        if nd.get("xr"):
            _bm[:, :int(nd["xr"][0])] = False
            _bm[:, int(nd["xr"][1]) + 1:] = False
        ys_b, xs_b = np.nonzero(_bm)
        if len(ys_b) == 0:
            continue
        vals = layer[ys_b, xs_b].copy()
        sx = sy = 0
        for f in (1.0, 0.75, 0.5, 0.25, 0.0):
            sx, sy = int(round(nd["dx"] * f)), int(round(nd["dy"] * f))
            y2, x2 = ys_b + sy, xs_b + sx
            if (y2 >= 0).all() and (y2 < H).all() and (x2 >= 0).all() and (x2 < W).all() and covered[y2, x2].mean() >= 0.995:
                break
        if sx == 0 and sy == 0:
            continue
        # the paper under the lettering: white in a bubble
        _by0, _by1, _bx0, _bx1 = int(ys_b.min()), int(ys_b.max()) + 1, int(xs_b.min()), int(xs_b.max()) + 1
        _pap = cv2.dilate((layer[_by0:_by1, _bx0:_bx1] > 0.005).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        _pap &= covered[_by0:_by1, _bx0:_bx1]
        _pp = out[_by0:_by1, _bx0:_bx1][_pap]
        _paper = None
        if len(_pp) >= 50:
            _md = np.median(_pp, axis=0)
            if _md.min() < 250:
                # a flat tint is put back under the moved lettering; on anything uneven the block stays exactly where it was laid
                if (np.abs(_pp.astype(np.float32) - _md).max(1) > 8).mean() > 0.04:
                    continue
                _paper = _md
        if _paper is not None:
            _wm = np.zeros((H, W), np.uint8)
            _wm[ys_b, xs_b] = 1
            _wm = (cv2.dilate(_wm, np.ones((7, 7), np.uint8)) > 0) & covered & ~((layer > 0.005) & (_wm == 0))
            out[_wm] = _paper.astype(np.uint8)
        else:
            out[ys_b, xs_b] = 255                       # wipe the block where it was ...
        out[y2, x2] = (out[y2, x2].astype(np.float32) * (1.0 - vals[:, None])).astype(np.uint8)   # ... and lay it down again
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


def fit_blocks(Tw: np.ndarray, inw: np.ndarray, gap: float = 6.0, max_shift: int = 40,
               scales=(1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.80)) -> list:
    """Fit-and-centre for the lettering inside one bubble. Tw = the lettering's ink, inw = the bubble's usable interior (both windows of the page).
    Every block of lettering is placed where it has the most room from the bubble's outline (equal gaps on opposite sides, which is what the eye
    calls centred); when even the best place leaves less than `gap` px to the outline, the block is made a little smaller (never below 80 %).
    Returns one plan per block: {m, cx, cy, sc, dx, dy}; only blocks that really move or shrink are listed."""
    grown = cv2.dilate(Tw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab = cv2.connectedComponents(grown, connectivity=8)
    blocks = []
    for i in range(1, n):
        m = (lab == i) & Tw
        if int(m.sum()) >= 15:
            blocks.append(m)
    if not blocks:
        return []
    multi = len(blocks) > 1
    cur = Tw.copy()
    plans = []
    order = sorted(range(len(blocks)), key=lambda i: (int(np.nonzero(blocks[i])[0].mean() // 80), np.nonzero(blocks[i])[1].mean()))
    Hh, Ww = Tw.shape
    for i in order:
        m = blocks[i]
        others = cur & ~m
        free = inw & ~(cv2.dilate(others.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) if multi else inw
        fp = cv2.copyMakeBorder(free.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dt = cv2.distanceTransform(fp, cv2.DIST_L2, 3)[1:-1, 1:-1]
        if dt.max() < 20:
            continue                                    # a thin strip, not a speech bubble
        ys, xs = np.nonzero(m)
        if len(ys) > 4000:
            sel = np.linspace(0, len(ys) - 1, 4000).astype(int)
            ys_s, xs_s = ys[sel], xs[sel]
        else:
            ys_s, xs_s = ys, xs
        cx = (np.percentile(xs, 0.5) + np.percentile(xs, 99.5)) / 2.0
        cy = (np.percentile(ys, 0.5) + np.percentile(ys, 99.5)) / 2.0
        kk = max(1, int(0.015 * len(ys_s)))
        SY = 10 if multi else max_shift

        def evaluate(sc, DX, DY):
            px = (xs_s - cx) * sc + cx
            py = (ys_s - cy) * sc + cy
            X = np.rint(px[None, :] + DX[:, None]).astype(int)
            Y = np.rint(py[None, :] + DY[:, None]).astype(int)
            ok = (X >= 0) & (X < Ww) & (Y >= 0) & (Y < Hh)
            vals = np.where(ok, dt[Y.clip(0, Hh - 1), X.clip(0, Ww - 1)], 0.0)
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
            # staying put is preferred unless the best place is clearly better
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
        # update where this block now stands, for the blocks still to be placed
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
    grown = cv2.dilate(letters.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab = cv2.connectedComponents(grown, connectivity=8)
    items = []
    for i in range(1, n):
        m = (lab == i) & letters
        if int(m.sum()) < 15:
            continue
        p = next((q for q in plans if float((q["m"] & m).sum()) >= 0.5 * float(m.sum())), None)
        items.append([m, p])
    if not items:
        return plans, False

    def _pts(m, p):
        ys, xs = np.nonzero(m)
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
        return 1.0 - float(inw[y[ok], x[ok]].sum()) / max(1, len(y))
    changed = False

    def _place(m, free):
        """Biggest size, then roomiest spot, at which the whole mask m lies inside `free`."""
        dt = cv2.distanceTransform(cv2.copyMakeBorder(free, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 3)[1:-1, 1:-1]
        cn, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pt = np.concatenate([c.reshape(-1, 2) for c in cn]).astype(np.float64)
        if len(pt) > 1500:
            pt = pt[np.linspace(0, len(pt) - 1, 1500).astype(int)]
        cx, cy = (pt[:, 0].min() + pt[:, 0].max()) / 2.0, (pt[:, 1].min() + pt[:, 1].max()) / 2.0
        ih, iw = np.nonzero(free)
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
                    X = np.rint(px[None] + DX[a:a + 400, None]).astype(int); Y = np.rint(py[None] + DY[a:a + 400, None]).astype(int)
                    ok = (X >= 0) & (X < Ww) & (Y >= 0) & (Y < Hh)
                    r[a:a + 400] = np.where(ok, dt[Y.clip(0, Hh - 1), X.clip(0, Ww - 1)], 0.0).min(axis=1)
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

    def _trusted(m):                                             # most of the block already lies in this bubble: it is this bubble's lettering, not a neighbour's
        return float((m & inw).sum()) >= 0.55 * float(m.sum())
    failed = False
    mixed = (Tw | other if other is not None else Tw) & ~letters
    for it in items:                                             # ink that is not clearly a letter in the middle of the lettering: pulling the block apart would tear a word
        _yy, _xx = np.nonzero(it[0])
        if float(mixed[max(0, _yy.min() - 4):_yy.max() + 5, max(0, _xx.min() - 4):_xx.max() + 5].sum()) > 0.04 * float(it[0].sum()):
            return plans, False
        if other is not None:                                    # a letter fused with the English bubble's outline stands right beside the block (the T of a word): do not leave it behind
            _sd = (other & ~letters)[max(0, _yy.min() - 2):_yy.max() + 3, max(0, _xx.min() - 45):_xx.max() + 46]
            _sdt = cv2.distanceTransform(cv2.copyMakeBorder(_sd.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 3)
            if os.environ.get("LT_CLIP"):
                print("SIDE", int(_sd.sum()), int((_sdt >= 3.4).sum()), round(float(_sdt.max()), 1), "loss", round(_loss(*it), 3))
            if _loss(*it) > loss_max and _loss(*it) < 0.05 and int((_sdt >= 3.4).sum()) >= 12:
                return plans, False
    if len(items) >= 2:                                          # blocks that were placed on top of each other
        _acc = np.zeros((Hh, Ww), np.uint8); _o0 = np.zeros((Hh, Ww), np.uint8)
        for it in items:
            _mk = cv2.dilate(_mask(*it), np.ones((3, 3), np.uint8))
            if int((_acc & _mk).sum()) > 8 and _trusted(it[0]):
                failed = True
            _acc |= _mk
    for it in items:
        m, p = it
        if _loss(m, p) <= loss_max or not _trusted(m) or int(m.sum()) < 60:
            continue
        oth = np.zeros((Hh, Ww), np.uint8)
        for m2, p2 in items:
            if m2 is not m:
                oth |= _mask(m2, p2)
        q = _place(m, (inw & ~(cv2.dilate(oth, np.ones((13, 13), np.uint8)) > 0)).astype(np.uint8))
        if q is None:
            failed = True
            continue
        it[1] = q
        changed = True
    if failed:                                                   # the pieces are in each other's way: fit all of the bubble's lettering together, keeping its arrangement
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
    for q in plans:                                              # pieces that are not letters keep the plan they had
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
        x, y, w, h = cv2.boundingRect(full)
        ar = int((full > 0).sum())
        if not (1500 <= ar <= 20000 and 50 <= w <= 260 and 35 <= h <= 160) or ar < 0.35 * w * h:
            continue
        P = 24
        sl = (slice(max(0, y - P), min(H, y + h + P)), slice(max(0, x - P), min(W, x + w + P)))
        fs = full[sl] > 0
        if seen[sl][fs].mean() > 0.3:
            continue
        c = C_in[sl].astype(np.int16)
        mn, mx = c.min(axis=2), c.max(axis=2)
        dark = ((mx < 150) & (mx - mn < 50)).astype(np.uint8)
        col = ((mx - mn) >= 28).astype(np.uint8)
        ln = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, 41), np.uint8)) | cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((31, 1), np.uint8))
        for sh in (-1, 1):                                       # a frame line drawn a little askew
            for L, vert in ((41, False), (31, True)):
                k = np.zeros((3, L) if not vert else (L, 3), np.uint8)
                for t in range(L):
                    r = int(round(1 + sh * (t / (L - 1) * 2 - 1)))
                    if vert:
                        k[t, r] = 1
                    else:
                        k[r, t] = 1
                ln |= cv2.morphologyEx(dark, cv2.MORPH_OPEN, k)
        bar = (cv2.dilate(ln, np.ones((3, 3), np.uint8)) > 0) | (cv2.morphologyEx(col, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0)
        for f in fills:                                          # a speech bubble lying over the tag
            fz = f[sl] > 0
            if fz.any() and int(fz.sum()) and float((fz & fs).sum()) < 0.3 * fs.sum():
                bar |= cv2.dilate(fz.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        n, lab = cv2.connectedComponents((~bar).astype(np.uint8), connectivity=4)
        cnt = np.bincount(lab[fs], minlength=n); cnt[0] = 0
        if n < 2 or cnt.max() < 0.6 * fs.sum():
            continue
        ins = lab == int(cnt.argmax())
        if ins[0].any() or ins[-1].any() or ins[:, 0].any() or ins[:, -1].any():      # open on one side (hair or a hand lies across the frame): keep to the tag's own outline there
            _hc, _ = cv2.findContours(fs.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            _hm = np.zeros(fs.shape, np.uint8); cv2.fillPoly(_hm, [cv2.convexHull(max(_hc, key=cv2.contourArea))], 1)
            n, lab = cv2.connectedComponents((~bar & (_hm > 0)).astype(np.uint8), connectivity=4)
            cnt = np.bincount(lab[fs], minlength=n); cnt[0] = 0
            if n < 2 or cnt.max() < 0.6 * fs.sum():
                continue
            ins = lab == int(cnt.argmax())
        iy, ix = np.nonzero(ins)
        iw, ih = ix.max() - ix.min() + 1, iy.max() - iy.min() + 1
        cn, _ = cv2.findContours(ins.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(max(cn, key=cv2.contourArea)))
        if ins.sum() < 0.72 * hull or ins.sum() > 2.2 * ar:
            continue
        rim = (cv2.dilate(ins.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(ins.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        lnd = cv2.dilate(ln, np.ones((7, 7), np.uint8)) > 0
        frame = float(lnd[rim].mean()) if rim.any() else 0.0
        if os.environ.get("LT_CLIP"):
            print("TAGTRY", os.environ.get("LT_PAGE"), x, y, w, h, "frame", round(frame, 2), "rect", round(float(ins.sum()) / (iw * ih), 2))
        if frame < 0.62 or ins.sum() < 0.8 * iw * ih or iw > 170 or ih > 100:           # a name plate has a straight ruled frame; a speech bubble has not
            continue
        paper = mn >= 225
        ndk, ldk, sdk, _ = cv2.connectedComponentsWithStats((dark > 0).astype(np.uint8) & ins.astype(np.uint8), connectivity=8)
        deep = cv2.erode(np.pad(ins.astype(np.uint8), 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0
        hw = sum(1 for i in range(1, ndk) if sdk[i, 4] >= 10 and deep[ldk == i].mean() > 0.6)          # handwriting well inside the tag (an emptied bubble has none)
        if hw < 4 or float(paper[ins].mean()) < 0.5 or float((paper | (cv2.dilate(dark, np.ones((5, 5), np.uint8)) > 0))[ins].mean()) < 0.93:
            continue
        # is old handwriting still standing there?
        o = out[sl].astype(np.int16)
        same = (np.abs(o - c).max(axis=2) <= 40) & (dark > 0) & ins & ~(cv2.dilate((text_layer[sl] > 0.25).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if int(same.sum()) < 40:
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
        m = cv2.dilate(np.isin(lab_ink[es], let).astype(np.uint8), np.ones((3, 3), np.uint8))
        al = (alpha[es] * m).astype(np.float32)
        room = cv2.erode(np.pad(ins.astype(np.uint8), 1), np.ones((5, 5), np.uint8))[1:-1, 1:-1]
        best = None
        for sc in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6):
            a2 = al if sc == 1.0 else cv2.resize(al, (max(1, int(al.shape[1] * sc)), max(1, int(al.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            ah, aw = a2.shape
            if ah > room.shape[0] or aw > room.shape[1]:
                continue
            bad = cv2.matchTemplate((1 - room).astype(np.float32), (a2 > 0.3).astype(np.float32), cv2.TM_CCORR)
            ok = bad < 0.5
            if ok.any():
                yy, xx = np.nonzero(ok)
                cx, cy = float(ix.mean()) - aw / 2.0, float(iy.mean()) - ah / 2.0
                j = int(np.argmin((xx - cx) ** 2 + (yy - cy) ** 2))
                best = (a2, int(yy[j]), int(xx[j]), sc)
                break
        if best is None:
            continue
        a2, py, px, sc = best
        lay = np.zeros(ins.shape, np.float32)
        lay[py:py + a2.shape[0], px:px + a2.shape[1]] = a2
        fillm = (cv2.dilate(ins.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~(cv2.dilate(ln, np.ones((1, 1), np.uint8)) > 0) & (ins | ((mx - mn) < 28)) & ((mn > 60) | ins)
        paper_c = np.median(C_in[sl][ins & paper], axis=0)
        out[sl][fillm] = (paper_c[None, :] * (1.0 - lay[fillm][:, None])).astype(np.uint8)
        text_layer[sl][fillm] = lay[fillm]
        nd2, ld2, sd2, _ = cv2.connectedComponentsWithStats(((dark > 0) & (cv2.dilate(ln, np.ones((3, 3), np.uint8)) == 0)).astype(np.uint8), connectivity=8)
        nin = cv2.dilate(ins.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        for i in range(1, nd2):                                  # the ends of strokes that run into the frame
            if sd2[i, 4] <= 250 and max(sd2[i, 2], sd2[i, 3]) <= 40:
                q_ = ld2 == i
                if nin[q_].any() and not col[cv2.dilate(q_.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0].any():
                    r_ = (cv2.dilate(q_.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (ln == 0) & (lay < 0.02)
                    out[sl][r_] = paper_c.astype(np.uint8)
        seen[sl] |= ins
        done += 1
        if os.environ.get("LT_CLIP"):
            print("TAG", os.environ.get("LT_PAGE"), int(X0), int(Y0), int(iw), int(ih), "letters", len(let), "scale", sc)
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
            yy, xx = np.nonzero(ok)
            j = int(np.argmin((xx + aw / 2.0 - want[0]) ** 2 + (yy + ah / 2.0 - want[1]) ** 2))
            return a2, int(yy[j]), int(xx[j]), sc
    return None


def divided_signs(out: np.ndarray, C_in: np.ndarray, cands: list, alpha: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, text_layer: np.ndarray) -> int:
    """A small white sign whose inside is ruled into cells (a name on top, two names below). The lines inside the frame are dividers and stay; each cell is wiped white and gets
    its own English word. Used only where the Japanese is still standing and every cell with Japanese in it has an English word to go there."""
    import itertools
    log_ = os.environ.get('LT_CLIP')
    H, W = out.shape[:2]
    done = 0
    seen = np.zeros((H, W), bool)
    for full in cands:
        x, y, w, h = cv2.boundingRect(full)
        ar = int((full > 0).sum())
        if not (600 <= ar <= 20000 and 50 <= w <= 260 and 16 <= h <= 160):
            continue
        P = 34
        sl = (slice(max(0, y - P), min(H, y + h + P)), slice(max(0, x - P), min(W, x + w + P)))
        fs = full[sl] > 0
        if seen[sl][fs].mean() > 0.3:
            continue
        c = C_in[sl].astype(np.int16)
        mn, mx = c.min(axis=2), c.max(axis=2)
        dark = ((mx < 170) & (mx - mn < 60)).astype(np.uint8)
        ln = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, 31), np.uint8)) | cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((13, 1), np.uint8))
        for sh in (-1, 1):
            for L, vert in ((31, False), (13, True)):
                k = np.zeros((3, L) if not vert else (L, 3), np.uint8)
                for t in range(L):
                    r = int(round(1 + sh * (t / (L - 1) * 2 - 1)))
                    k[(t, r) if vert else (r, t)] = 1
                ln |= cv2.morphologyEx(dark, cv2.MORPH_OPEN, k)
        bar = cv2.dilate(ln, np.ones((3, 3), np.uint8)) > 0
        # dividers usually stop a little short of the frame: carry them on (for the split only) so that every cell is closed
        n, lab, st, _ = cv2.connectedComponentsWithStats((~bar).astype(np.uint8), connectivity=4)
        for i in range(1, n):
            cx, cy, cw, ch, ca = (int(v) for v in st[i])
            if ca < 700 or cw < 50 or ch < 24 or cx <= 0 or cy <= 0 or cx + cw >= lab.shape[1] or cy + ch >= lab.shape[0] or ca < 0.7 * cw * ch or cw > 260 or ch > 160:
                continue
            box_ = np.zeros(bar.shape, np.uint8); box_[cy + 3:cy + ch - 3, cx + 3:cx + cw - 3] = 1
            nl_, ll_, sl_, _ = cv2.connectedComponentsWithStats((bar & (box_ > 0)).astype(np.uint8), connectivity=8)
            for j in range(1, nl_):                                # a cross / T of lines is one piece: take its long rows and columns
                m_ = ll_ == j
                rows, cols = m_[:, cx:cx + cw].sum(axis=1), m_[cy:cy + ch].sum(axis=0)
                for r_ in np.nonzero(rows >= 0.5 * cw)[0]:
                    bar[r_, cx:cx + cw] = True
                hy = np.nonzero(rows >= 0.5 * cw)[0]
                for c_ in np.nonzero(cols >= max(10, 0.28 * ch))[0]:
                    ys_ = np.nonzero(m_[cy:cy + ch, c_])[0] + cy
                    if cols[c_] < 0.8 * (np.ptp(ys_) + 1):
                        continue
                    up = cy if not len(hy) or ys_.min() < hy.min() - 3 else int(hy.max())
                    dn = cy + ch if not len(hy) or ys_.max() > hy.max() + 3 else int(hy.min())
                    if len(hy) or cols[c_] >= 0.6 * ch:
                        bar[up:dn, c_] = True
        n, lab, st, _ = cv2.connectedComponentsWithStats((~bar).astype(np.uint8), connectivity=4)
        cells = []
        for i in range(1, n):
            cx, cy, cw, ch, ca = (int(v) for v in st[i])
            if ca < 200 or cw < 16 or ch < 9 or cx <= 0 or cy <= 0 or cx + cw >= lab.shape[1] or cy + ch >= lab.shape[0]:
                continue
            m = lab == i
            if float((mn[m] >= 215).mean()) < 0.4 or ca < 0.7 * cw * ch:
                continue
            cells.append((i, ca))
        cells = sorted(cells, key=lambda t: -t[1])[:7]
        best = None
        for r in range(2, len(cells) + 1):
            for sub in itertools.combinations(cells, r):
                u = np.isin(lab, [i for i, _ in sub]).astype(np.uint8)
                uy, ux = np.nonzero(u)
                bw_, bh_ = int(np.ptp(ux)) + 1, int(np.ptp(uy)) + 1
                v = cv2.morphologyEx(np.pad(u, 12), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))[12:-12, 12:-12]
                if float(v.sum()) >= 0.93 * bw_ * bh_ and u.sum() >= 0.6 * bw_ * bh_ and (best is None or v.sum() > best[1].sum()) and bw_ <= 260 and bh_ <= 160 and (u.astype(bool) & fs).any():
                    best = (sub, v)
        if log_ and len(cells) > 1:
            print('CELLTRY', os.environ.get('LT_PAGE'), x, y, w, h, [st[i].tolist() for i, _ in cells], best is not None)
        if best is None:
            continue
        sub, v = best
        if log_:
            print('   best', len(sub), int(v.sum()))
        rim = (cv2.dilate(np.pad(v, 8), np.ones((9, 9), np.uint8))[8:-8, 8:-8] > 0) & (cv2.dilate(v, np.ones((3, 3), np.uint8)) == 0)
        if log_:
            print('   rim', round(float((cv2.dilate(ln, np.ones((7, 7), np.uint8)) > 0)[rim].mean()), 2))
        if float((cv2.dilate(ln, np.ones((7, 7), np.uint8)) > 0)[rim].mean()) < 0.8:
            continue
        vy, vx = np.nonzero(v)
        X0, Y0, X1, Y1 = sl[1].start + vx.min(), sl[0].start + vy.min(), sl[1].start + vx.max() + 1, sl[0].start + vy.max() + 1
        o = out[sl].astype(np.int16)
        ids = np.unique(lab_ink[max(0, Y0 - 12):Y1 + 12, max(0, X0 - 12):X1 + 12]); ids = ids[ids > 0]
        let = [int(i) for i in ids if 7 <= st_ink[i, 3] <= 48 and 2 <= st_ink[i, 2] <= 120 and st_ink[i, 4] >= 12 and X0 - 12 <= st_ink[i, 0] + st_ink[i, 2] / 2 <= X1 + 12 and Y0 - 12 <= st_ink[i, 1] + st_ink[i, 3] / 2 <= Y1 + 12]
        if len(let) < 4:
            continue
        mh = float(np.median([st_ink[i, 3] for i in let]))
        let = [i for i in let if 0.5 * mh <= st_ink[i, 3] <= 1.7 * mh and st_ink[i, 2] <= 6 * mh and (st_ink[i, 2] <= 1.3 * mh or st_ink[i, 4] >= 0.33 * st_ink[i, 2] * st_ink[i, 3])]      # (small bold letters often run together into one piece)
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
            still += int((jp & (np.abs(o - c).max(axis=2) <= 40)).sum())
            if int(jp.sum()) < 15 and not own[i]:
                continue
            if len(own[i]) < 2 and not (own[i] and st_ink[own[i][0], 2] >= 1.8 * mh):
                ok_all = False
                break
            es = (slice(max(0, min(st_ink[q, 1] for q in own[i]) - 2), min(H, max(st_ink[q, 1] + st_ink[q, 3] for q in own[i]) + 2)),
                  slice(max(0, min(st_ink[q, 0] for q in own[i]) - 2), min(W, max(st_ink[q, 0] + st_ink[q, 2] for q in own[i]) + 2)))
            al = (alpha[es] * cv2.dilate(np.isin(lab_ink[es], own[i]).astype(np.uint8), np.ones((3, 3), np.uint8))).astype(np.float32)
            my, mx_ = np.nonzero(m)
            fit = _fit_words(al, m.astype(np.uint8), ((mx_.min() + mx_.max() + 1) / 2.0, (my.min() + my.max() + 1) / 2.0))
            if fit is None:
                ok_all = False
                break
            jobs.append((m, jp, fit))
        if log_:
            print('   sign letters', len(let), 'own', [len(q) for q in own.values()], 'ok', ok_all, 'jobs', len(jobs), 'still', still)
        if not ok_all or not jobs or still < 40:
            continue
        for m, jp, (a2, py, px, sc) in jobs:
            lay = np.zeros(m.shape, np.float32)
            lay[py:py + a2.shape[0], px:px + a2.shape[1]] = a2
            wipe = (cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (ln == 0)
            pc = np.median(C_in[sl][m & (mn >= 225)], axis=0)
            out[sl][wipe] = (pc[None, :] * (1.0 - lay[wipe][:, None])).astype(np.uint8)
            text_layer[sl][wipe] = lay[wipe]
        seen[sl] |= v > 0
        done += 1
        if os.environ.get("LT_CLIP"):
            print("CELLS", os.environ.get("LT_PAGE"), int(X0), int(Y0), int(X1 - X0), int(Y1 - Y0), "cells", len(jobs), "scales", [j[2][3] for j in jobs])
    return done


def second_look(out: np.ndarray, C_in: np.ndarray, hits: list, alpha: np.ndarray, ge: np.ndarray, st_ink: np.ndarray, lab_ink: np.ndarray, text_layer: np.ndarray, used: set) -> tuple:
    """Second look at a finished page: `hits` are the places where the look-only text finder sees lettering on the colour page. Where the Japanese is still standing AND it lies wholly
    on one white patch, or on one flat colour, it is wiped with that colour and the English words from the same place are laid down whole. Everything else (sound effects on the
    drawing, words over artwork or a mixed background) is not touched. Returns (number done, list of boxes of ordinary text left for the user)."""
    H, W = out.shape[:2]
    log = os.environ.get("LT_CLIP")
    boxes = []
    for n, p, x, y, w, h in sorted(hits, key=lambda t: -t[1]):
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
        mn, mx = c.min(axis=2), c.max(axis=2)
        white = mn >= 232
        nonw = bx & ~white
        if int(nonw.sum()) < 30 or float((np.abs(o - c).max(axis=2) <= 30)[nonw].mean()) < 0.9:
            continue                                              # nothing there, or already dealt with
        # the colour page already has the same marks as the English page there (an exclamation mark, a number, drops of water): nothing to put in
        nk_, lk_, sk_, _ = cv2.connectedComponentsWithStats((mx < 130).astype(np.uint8), connectivity=8)
        bk_ = np.bincount(lk_[bx], minlength=nk_)
        ink_c = (np.isin(lk_, [i for i in range(1, nk_) if bk_[i] >= 0.95 * sk_[i, 4]]) & bx).astype(np.float32)      # whole marks inside the box, never the black round a bubble
        if ink_c.sum() < 0.5 * float((bx & (mn < 200) & (np.isin(lk_, [i for i in range(1, nk_) if bk_[i] < 0.95 * sk_[i, 4]]) == 0)).sum()):
            ink_c[:] = 0                                          # coloured lettering: Japanese
        ink_e = (ge[max(0, oy - 16):sl[0].stop + 16, max(0, ox - 16):sl[1].stop + 16] < 130).astype(np.uint8)
        if ink_c.sum() >= 20 and min(y1 - y0, x1 - x0) >= 8:
            tp_ = ink_c[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
            py_, px_ = min(oy, 16), min(ox, 16)
            sr_ = ink_e[max(0, y0 - oy + py_ - 14):y1 - oy + py_ + 14, max(0, x0 - ox + px_ - 14):x1 - ox + px_ + 14]
            if sr_.shape[0] >= tp_.shape[0] and sr_.shape[1] >= tp_.shape[1]:
                r1 = cv2.matchTemplate(cv2.dilate(sr_, np.ones((3, 3), np.uint8)).astype(np.float32), tp_, cv2.TM_CCORR).max() / tp_.sum()
                sm_ = cv2.matchTemplate(sr_.astype(np.float32), cv2.dilate(tp_.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), cv2.TM_CCORR).max() / max(1.0, float(ink_e[y0 - oy + py_:y1 - oy + py_, x0 - ox + px_:x1 - ox + px_].sum()))
                if log:
                    print("SAME?", os.environ.get("LT_PAGE"), (x0, y0, x1 - x0, y1 - y0), round(float(r1), 2), round(float(sm_), 2))
                if r1 >= 0.8 and sm_ >= 0.7:
                    continue
        bub = any(q[0] == "bubble" and q[1] >= 0.3 and max(0, min(x1, q[2] + q[4]) - max(x0, q[2])) * max(0, min(y1, q[3] + q[5]) - max(y0, q[3])) >= 0.75 * (x1 - x0) * (y1 - y0) and q[4] * q[5] <= 12 * (x1 - x0) * (y1 - y0) for q in hits)
        n, lab = cv2.connectedComponents(cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
        cnt = np.bincount(lab[bx], minlength=n); cnt[0] = 0
        S = None
        if n > 1 and cnt.max() >= 0.12 * bx.sum():
            W1 = (lab == int(cnt.argmax())).astype(np.uint8)
            for i in np.nonzero(cnt >= 40)[0]:                    # the counters of the letters
                W1 |= (lab == i).astype(np.uint8)
            W1 = cv2.morphologyEx(np.pad(W1, 12), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))[12:-12, 12:-12]
            cn, _ = cv2.findContours(W1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            S = np.zeros(W1.shape, np.uint8)
            cv2.drawContours(S, [max(cn, key=lambda q: cv2.boundingRect(q)[2] * cv2.boundingRect(q)[3])], -1, 1, -1)
        mode = None
        if S is not None:
            Sb = S > 0
            gl = Sb & ~white
            gl_in = gl & (cv2.erode(np.pad(S, 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0)
            ng, lg, sg, _ = cv2.connectedComponentsWithStats(gl_in.astype(np.uint8), connectivity=8)
            G = np.isin(lg, [i for i in range(1, ng) if sg[i, 4] >= 12 and bx[lg == i].mean() > 0.3])
            rimw = Sb & ~(cv2.erode(np.pad(S, 1), np.ones((7, 7), np.uint8))[1:-1, 1:-1] > 0)
            nbx = cv2.dilate(bx.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
            G2 = G | np.isin(lg, [i for i in range(1, ng) if 4 <= sg[i, 4] <= 2000 and nbx[lg == i].all() and not rimw[lg == i].any()])       # small characters standing beside the ones that were found
            touches = Sb[0].any() or Sb[-1].any() or Sb[:, 0].any() or Sb[:, -1].any()
            rim = Sb & ~(cv2.erode(np.pad(S, 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0)
            dG = cv2.distanceTransform((~G).astype(np.uint8), cv2.DIST_L2, 5) if G.any() else np.full(S.shape, 99.0)
            near = float((dG[rim] <= 9).mean()) if rim.any() else 1.0            # how closely the white follows the letters: a halo does all the way round, a bubble does not
            inb = float(Sb[bx].mean())
            r90, r50 = (float(np.percentile(dG[rim], 90)), float(np.percentile(dG[rim], 50))) if rim.any() else (0.0, 0.0)      # a halo keeps the same small distance everywhere
            if log:
                print("LOOK", os.environ.get("LT_PAGE"), (x0, y0, x1 - x0, y1 - y0), "text" if istext else "sfx", "S", int(Sb.sum()), "touch", bool(touches), "bub", bub, "near", round(near, 2), "r50", round(r50, 1), "r90", round(r90, 1), "inbox", round(inb, 2), "G", int(G.sum()))
            if not touches and G.sum() >= 30 and Sb.sum() <= 60000 and inb >= 0.8 and ((bub and near <= 0.6 and r90 >= 13) or (istext and near <= 0.3 and r50 >= 12)):
                mode, room, col = "white", cv2.erode(np.pad(S, 1), np.ones((5, 5), np.uint8))[1:-1, 1:-1], None
                wipe = (cv2.dilate(G2.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & Sb
                zone = S
        if mode is None and istext:                               # one flat colour all round the letters (with or without a white edge of their own)?
            mg_ = (cv2.dilate(bx.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)
            q8 = (c[mg_] >> 3).astype(np.int32)
            ky, kn = np.unique(q8[:, 0] * 1024 + q8[:, 1] * 32 + q8[:, 2], return_counts=True)
            km = ky[int(np.argmax(np.where(np.isin(ky, [31 * 1024 + 31 * 32 + 31, 0]), 0, kn)))]
            col = np.median(c[mg_][(q8[:, 0] * 1024 + q8[:, 1] * 32 + q8[:, 2]) == km], axis=0)
            flat = np.abs(c - col[None, None]).max(axis=2) <= 18
            nn, ln_, sn, _ = cv2.connectedComponentsWithStats((~flat).astype(np.uint8), connectivity=8)
            ids_ = np.unique(ln_[bx]); ids_ = [int(i) for i in ids_ if i > 0]
            core = (cv2.dilate(bx.astype(np.uint8), np.ones((29, 29), np.uint8)) > 0)
            inside_ = [i for i in ids_ if core[ln_ == i].all()]
            out_ = [i for i in ids_ if i not in inside_]
            S = cv2.morphologyEx(np.isin(ln_, inside_).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) if inside_ else np.zeros(bx.shape, np.uint8)
            sbx = np.zeros(bx.shape, bool)
            if S.any():
                sy_, sx_ = np.nonzero(S)
                sbx[sy_.min():sy_.max() + 1, sx_.min():sx_.max() + 1] = True
            nh_, lh_, sh_, _ = cv2.connectedComponentsWithStats((mn >= 190).astype(np.uint8), connectivity=8)
            bh_ = np.bincount(lh_[bx], minlength=nh_)
            hw = cv2.morphologyEx(np.isin(lh_, [i for i in range(1, nh_) if bh_[i] >= 0.6 * sh_[i, 4]]).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))      # letters with a white edge of their own: the edge shows how far the lettering goes, even where it touches a line of the drawing
            cn_, _ = cv2.findContours(hw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            Sh = np.zeros(bx.shape, np.uint8)
            for q_ in cn_:
                t_ = np.zeros(bx.shape, np.uint8); cv2.drawContours(t_, [q_], -1, 1, -1)
                if t_.sum() >= 60 and (t_ > 0)[bx].sum() >= 0.6 * t_.sum():
                    Sh |= t_
            haloed = int(Sh.sum()) >= 0.35 * bx.sum() and int(Sh.sum()) > 1.1 * int(S.sum())
            if haloed:
                S = Sh; out_ = []
            stray = sum(int((sbx & (ln_ == i)).sum()) for i in out_)
            ring = (cv2.dilate(S, np.ones((9, 9), np.uint8)) > 0) & ~(cv2.dilate(S, np.ones((5, 5), np.uint8)) > 0)
            fr = float(flat[ring].mean()) if ring.any() else 0.0
            if haloed and fr >= 0.75:
                fr = float((flat | (mx < 110))[ring].mean())       # (the black line it touches counts as clean ground)
            if log:
                print("FLAT", os.environ.get("LT_PAGE"), (x0, y0, x1 - x0, y1 - y0), col.tolist(), "ring", round(fr, 3), "in", len(inside_), "out", len(out_), "stray", stray, "S", int(S.sum()))
            if int(S.sum()) >= max(60, 0.25 * bx.sum()) and fr >= 0.96 and stray <= 0.03 * bx.sum() and col.min() < 232:
                mode = "flat"
                Sd = (cv2.dilate(S, np.ones((5, 5), np.uint8)) > 0) & ((S > 0) | (mx >= 110))
                room = cv2.erode((flat | Sd).astype(np.uint8), np.ones((3, 3), np.uint8))
                wipe = Sd
                zone = S
        if mode is None:
            if istext:
                left.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), "not on one flat colour"))
            continue
        zy, zx = np.nonzero(zone)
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
            q = (slice(max(0, ly - 6), ly + lh + 6), slice(max(0, lx - 6), lx + lw + 6))
            cm = (lab_ink[q] == i).astype(np.uint8)
            rg = (cv2.dilate(cm, np.ones((7, 7), np.uint8)) > 0) & (cv2.dilate(cm, np.ones((3, 3), np.uint8)) == 0) & (lab_ink[q] == 0)
            if rg.any() and float((ge[q][rg] >= 190).mean()) >= 0.75 and float(cv2.distanceTransform(np.pad(cm, 1), cv2.DIST_L2, 3).max()) >= 1.3:
                let.append(int(i))
        big = [i for i in let if st_ink[i, 3] >= 11 and st_ink[i, 4] >= 45]
        if len(big) >= 2:
            mh = float(np.median([st_ink[i, 3] for i in big]))
            let = [i for i in let if st_ink[i, 3] <= 2.2 * mh and st_ink[i, 2] <= 2.6 * mh]
            big = [i for i in let if st_ink[i, 3] >= 0.45 * mh and st_ink[i, 4] >= 45]
        if len(big) >= 2:                                         # the thin last strokes (an exclamation mark, a full stop) right beside the letters
            mdt = float(np.median([cv2.distanceTransform(np.pad((lab_ink[st_ink[j, 1]:st_ink[j, 1] + st_ink[j, 3], st_ink[j, 0]:st_ink[j, 0] + st_ink[j, 2]] == j).astype(np.uint8), 1), cv2.DIST_L2, 3).max() for j in big]))
            thk = lambda j: float(cv2.distanceTransform(np.pad((lab_ink[st_ink[j, 1]:st_ink[j, 1] + st_ink[j, 3], st_ink[j, 0]:st_ink[j, 0] + st_ink[j, 2]] == j).astype(np.uint8), 1), cv2.DIST_L2, 3).max())
            if log:
                print("   big", mh, round(mdt, 1), [(st_ink[j][:5].tolist(), round(thk(j), 1)) for j in big])
            big = [j for j in big if thk(j) >= 0.6 * mdt]
            gap = lambda a_, b_: float(np.hypot(max(0, st_ink[a_, 0] - st_ink[b_, 0] - st_ink[b_, 2], st_ink[b_, 0] - st_ink[a_, 0] - st_ink[a_, 2]), max(0, st_ink[a_, 1] - st_ink[b_, 1] - st_ink[b_, 3], st_ink[b_, 1] - st_ink[a_, 1] - st_ink[a_, 3])))
            if len(big) >= 4:                                     # a tuft of hatching that stands well apart from the evenly set letters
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
                rg = (cv2.dilate(cm, np.ones((7, 7), np.uint8)) > 0) & (cv2.dilate(cm, np.ones((3, 3), np.uint8)) == 0)
                if log:
                    print("   extra?", (lx, ly, lw, lh, la), round(float((ge[q][rg] >= 190).mean()), 2) if rg.any() else None)
                if rg.any() and la >= max(12, 0.04 * mh * mh) and float((ge[q][rg] >= 190).mean()) >= 0.7 and float(cv2.distanceTransform(np.pad(cm, 1), cv2.DIST_L2, 3).max()) >= 0.75 * mdt:
                    let.append(int(i))
            for i in ids:                                         # the point under an exclamation mark
                lx, ly, lw, lh, la = (int(v) for v in st_ink[i][:5])
                if int(i) not in let and int(i) not in used and 5 <= la <= 0.12 * mh * mh and max(lw, lh) <= 1.7 * min(lw, lh) and any(0 <= ly - st_ink[j, 1] - st_ink[j, 3] + 1 <= 0.4 * mh and abs(lx + lw / 2 - st_ink[j, 0] - st_ink[j, 2] / 2) <= 0.5 * mh and st_ink[j, 3] >= 1.3 * st_ink[j, 2] and j not in big for j in let):
                    let.append(int(i))
        if len(big) < 2:
            if log:
                print("  no English words here", len(let), [st_ink[i][:5].tolist() for i in ids if st_ink[i, 4] > 100][:14])
            left.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), "no clear English words at this place"))
            continue
        # the English line runs on beyond this place (part of a longer sentence): half of it would be worse than none
        more = []
        for i in np.unique(lab_ink[max(0, min(st_ink[j, 1] for j in let)):max(st_ink[j, 1] + st_ink[j, 3] for j in let), max(0, min(st_ink[j, 0] for j in let) - int(1.2 * mh)):max(st_ink[j, 0] + st_ink[j, 2] for j in let) + int(1.2 * mh)]):
            if i == 0 or int(i) in let or not (0.6 * mh <= st_ink[i, 3] <= 1.5 * mh and st_ink[i, 2] <= 2.2 * mh and st_ink[i, 4] >= 0.1 * mh * mh and st_ink[i, 4] >= 0.2 * st_ink[i, 2] * st_ink[i, 3]):
                continue
            if any(abs(int(st_ink[i, 1]) - int(st_ink[j, 1])) <= 0.35 * mh and max(st_ink[i, 0] - st_ink[j, 0] - st_ink[j, 2], st_ink[j, 0] - st_ink[i, 0] - st_ink[i, 2]) <= 0.9 * mh for j in big):
                q = (slice(max(0, st_ink[i, 1] - 5), st_ink[i, 1] + st_ink[i, 3] + 5), slice(max(0, st_ink[i, 0] - 5), st_ink[i, 0] + st_ink[i, 2] + 5))
                cm = (lab_ink[q] == i).astype(np.uint8)
                rg = (cv2.dilate(cm, np.ones((7, 7), np.uint8)) > 0) & (cv2.dilate(cm, np.ones((3, 3), np.uint8)) == 0) & (lab_ink[q] == 0)
                if rg.any() and float((ge[q][rg] >= 190).mean()) >= 0.7:
                    more.append(int(i))
        for i in big:                                             # a letter that runs into the English bubble's own outline comes away in pieces: not whole, so not used
            q = (slice(max(0, st_ink[i, 1] - 4), st_ink[i, 1] + st_ink[i, 3] + 4), slice(max(0, st_ink[i, 0] - 4), st_ink[i, 0] + st_ink[i, 2] + 4))
            cm = (lab_ink[q] == i).astype(np.uint8)
            rg = (cv2.dilate(cm, np.ones((5, 5), np.uint8)) > 0) & (cm == 0)
            oth = rg & (lab_ink[q] > 0) & ~np.isin(lab_ink[q], let)
            if log and oth.any():
                print("   beside", st_ink[i][:5].tolist(), round(float(oth.sum()) / max(1, int(rg.sum())), 3))
            if float(oth.sum()) > 0.025 * float(rg.sum()):
                more.append(int(i))
        if more or (mode == "flat" and mh < 14):
            if log:
                print("  line runs on", len(more), "mh", mh)
            left.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), "the English line is longer than this place"))
            continue
        es = (slice(max(0, min(st_ink[i, 1] for i in let) - 9), min(H, max(st_ink[i, 1] + st_ink[i, 3] for i in let) + 9)),
              slice(max(0, min(st_ink[i, 0] for i in let) - 9), min(W, max(st_ink[i, 0] + st_ink[i, 2] for i in let) + 9)))
        lm = np.isin(lab_ink[es], let).astype(np.uint8)
        al = (alpha[es] * cv2.dilate(lm, np.ones((3, 3), np.uint8))).astype(np.float32)
        if mode == "white":
            ty, tx = np.nonzero(al > 0.05)
            al = al[ty.min():ty.max() + 1, tx.min():tx.max() + 1]
            fit = _fit_words(al, room, (float(zx.mean()), float(zy.mean())))
        else:
            hal = cv2.GaussianBlur(cv2.dilate(lm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32), (3, 3), 0)
            fit = _fit_words(np.maximum(al, hal), room, ((zx.min() + zx.max() + 1) / 2.0, (zy.min() + zy.max() + 1) / 2.0))
        if fit is None:
            if log:
                print("  English does not fit")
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
            print("SECOND", os.environ.get("LT_PAGE"), mode, (x0, y0, x1 - x0, y1 - y0), "letters", len(let), "scale", sc)
    return done, left


def empty_panel_text(out: np.ndarray, C_in: np.ndarray, Ew: np.ndarray) -> int:
    """White lettering on a flat dark panel that the colour page has emptied (a caption box, a title bar): nothing of the colour page's is in it
    any more, so whatever bright strokes the English page has inside the panel are the English lettering. The panel's inside is lifted to the
    English page's brightness (never darkened), so the colour panel, its edge and everything outside it stay exactly as they are."""
    H, W = out.shape[:2]
    mx = C_in.max(axis=2)
    mn = C_in.min(axis=2)
    k = np.ones((7, 7), np.uint8)
    flat = ((mx < 60) & ((cv2.dilate(mx, k).astype(np.int16) - cv2.erode(mx, k).astype(np.int16)) <= 14)).astype(np.uint8)
    flat = cv2.morphologyEx(flat, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=8)
    ge = cv2.cvtColor(Ew, cv2.COLOR_BGR2GRAY)
    done = 0
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 15000 or min(w, h) < 60 or a < 0.88 * w * h:       # a caption box / title bar is a solid rectangle; a black shape of the artwork (a leg, a mouth, a night sky) is not
            continue
        if int(np.percentile(mx[lab == i], 99)) > 40:
            continue
        pm = (lab == i).astype(np.uint8)
        inner = cv2.erode(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
        if int(inner.sum()) < 10000:
            continue
        br = (ge >= 110) & inner
        fr = float(br.sum()) / float(inner.sum())
        if fr < 0.003 or fr > 0.5:                      # nothing to lay, or the English page has artwork (not lettering) here
            continue
        # the lettering's own halo / antialiasing: everything of the English page that is brighter than the panel, near a bright stroke
        near = cv2.dilate(br.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        m = near & inner
        out[inner] = C_in[inner]                         # whatever an earlier pass left inside the empty panel (white patches, half letters) goes first
        up = np.maximum(out[m], Ew[m])
        out[m] = up
        done += int(m.sum())
    return done

def halo_labels(out: np.ndarray, C_in: np.ndarray, Ew: np.ndarray, protect: np.ndarray) -> int:
    """Labels on a flat dark panel (a diagram on navy, say): the colour page has Japanese lettering with a white halo, the English page the same label in
    English with a white halo. Cover the whole Japanese label with the flat panel colour measured around it, then lay the English label (halo and all) on top.
    Only flat dark panels qualify: text that sits partly on artwork, and every real bubble / box, is left to the other passes."""
    H, W = out.shape[:2]
    gcc = cv2.cvtColor(C_in, cv2.COLOR_BGR2GRAY)
    ge_ = cv2.cvtColor(Ew, cv2.COLOR_BGR2GRAY)
    white = (C_in.min(axis=2) >= 232).astype(np.uint8)
    wclose = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    hsv_ = cv2.cvtColor(C_in, cv2.COLOR_BGR2HSV)
    _grn = (hsv_[..., 0] >= 35) & (hsv_[..., 0] <= 90) & (hsv_[..., 1] > 50)                     # green pointer lines and their dots are artwork, not lettering
    strokes = (((gcc < 150) | (hsv_[..., 1] > 110)) & (wclose == 0) & ~_grn).astype(np.uint8)       # Japanese glyph strokes: dark or coloured, not part of the white halo itself
    # a glyph stroke has white all round it; the dark panel itself is one huge component and is dropped by size
    n, lab, st, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 6 or a > 3000 or max(w, h) > 110:
            continue
        sl = (slice(max(0, y - 10), y + h + 10), slice(max(0, x - 10), x + w + 10))
        mm = (lab[sl] == i).astype(np.uint8)
        ring = (cv2.dilate(mm, np.ones((13, 13), np.uint8)) > 0) & (mm == 0)
        if ring.sum() and float(white[sl][ring].mean()) >= 0.45:
            keep[i] = True
    S = keep[lab]
    if not S.any():
        S[0, 0] = True          # nothing Japanese here: only English-only labels (below) can apply; the group-size test drops this dummy
    Sd = cv2.dilate(S.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71))) > 0
    zone = ((white > 0) & Sd) | (cv2.dilate(S.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    zone = cv2.morphologyEx(zone.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # the white halo continues past the glyphs that were recognised (ruby, joined strokes): follow it a little further
    _wz = (white > 0).astype(np.uint8)
    _thick = cv2.distanceTransform((gcc >= 170).astype(np.uint8), cv2.DIST_L2, 5) > 15            # a big white area is artwork (fin, legs), never halo
    _artm = cv2.dilate(_thick.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    _wz[_artm] = 0
    for _ in range(3):
        zone = (cv2.dilate(zone, np.ones((21, 21), np.uint8)) & _wz) | zone
    zone = cv2.dilate(zone, np.ones((5, 5), np.uint8))
    grp = cv2.dilate(zone, np.ones((25, 25), np.uint8))
    ng, lg, sg, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
    blobs = []
    left = []; _force = False
    zm_full = lambda sl, zm: (sl, zm)
    for i in range(1, ng):
        x, y, w, h, a = (int(v) for v in sg[i])
        if a < 1200:
            continue
        sl = (slice(max(0, y - 24), min(H, y + h + 24)), slice(max(0, x - 24), min(W, x + w + 24)))
        zm = ((lg[sl] == i) & (zone[sl] > 0)).astype(np.uint8)
        if int(zm.sum()) < 600:
            continue
        if float(protect[sl][zm > 0].mean()) > 0.05:
            continue
        ring = (cv2.dilate(zm, np.ones((21, 21), np.uint8)) > 0) & (cv2.dilate(zm, np.ones((5, 5), np.uint8)) == 0)
        if ring.sum() < 200:
            continue
        _blue = (hsv_[..., 0] >= 100) & (hsv_[..., 0] <= 135) & (hsv_[..., 1] > 120) & (hsv_[..., 2] > 80)
        _sz = (S[sl] & (zm > 0))
        if int(_sz.sum()) and float(_blue[sl][_sz].mean()) >= 0.35:        # a blue title lettering is not a halo label
            continue
        if int(_thick[sl][cv2.dilate(zm, np.ones((81, 81), np.uint8)) > 0].sum()) > 50:                              # sits against big white artwork (a different colour behind it): not transplanted, left exactly as the colour page has it
            left.append(zm_full(sl, zm))
            continue
        _wf = float((white[sl][ring] > 0).mean())
        _nw = ring & (white[sl] == 0)
        if os.environ.get("LT_CLIP"):
            print("HALOL", os.environ.get("LT_PAGE"), x, y, w, h, "white", round(_wf, 2), "dark", round(float((gcc[sl][_nw] < 100).mean()), 3) if _nw.any() else None)
        if _wf > 0.3 or _nw.sum() < 150 or float((gcc[sl][_nw] < 100).mean()) < 0.96:        # not a flat dark panel all round (partly on the monster / artwork: left for you)
            if _wf <= 0.3 and _nw.sum() >= 150 and float((gcc[sl][_nw] < 100).mean()) >= 0.9 and int(zm.sum()) >= 15000:      # nearly: its last lines run over a figure. Left whole in Japanese, with nothing English laid over it
                left.append(zm_full(sl, zm)); _force = True
            continue
        pix = C_in[sl][_nw & (gcc[sl] < 100)].astype(np.int16)
        _md = np.median(pix, axis=0)
        if float((np.abs(pix - _md).max(axis=1) <= 22).mean()) < 0.8:        # one flat colour all round (a thin pointer line or antialiasing may differ)
            continue
        pix = pix[np.abs(pix - _md).max(axis=1) <= 22]
        # the panel is a large area of that colour; a single thick coloured letter of a sound effect (with a white hole in it) is not a panel
        _pc0 = np.median(pix, axis=0)
        _pw = (slice(max(0, y - 700), min(H, y + h + 700)), slice(max(0, x - 700), min(W, x + w + 700)))
        _pf = (np.abs(C_in[_pw].astype(np.int16) - _pc0).max(axis=2) <= 22).astype(np.uint8)
        _pn, _pl, _ps, _ = cv2.connectedComponentsWithStats(_pf, connectivity=4)
        _ids = np.unique(_pl[sl[0].start - _pw[0].start:sl[0].stop - _pw[0].start, sl[1].start - _pw[1].start:sl[1].stop - _pw[1].start][ring & _nw])
        _ids = _ids[_ids > 0]
        _pa = int(_ps[_ids, cv2.CC_STAT_AREA].max()) if len(_ids) else 0
        if os.environ.get("LT_CLIP"):
            print("PANEL", os.environ.get("LT_PAGE"), x, y, w, h, "area", _pa, _pc0.tolist())
        if _pa < 90000 and (_pa < 45000 or int(_pc0.max() - _pc0.min()) >= 60):
            continue
        blobs.append((i, sl, _pc0, zm))
    # a label whose row carries more Japanese lettering that no flat-panel label covers (a menu whose values lie over the artwork): the row is not a clean panel label, left as the colour page has it
    _zall = np.zeros((H, W), np.uint8)
    for i, sl, col, zm in blobs:
        _zall[sl] |= zm
    _orph = S & ~(cv2.dilate(_zall, np.ones((15, 15), np.uint8)) > 0)
    _bigorph = False
    for b in blobs:
        i, sl, col, zm = b
        _zf = np.zeros((H, W), np.uint8)
        _zf[sl] = zm
        _band = cv2.dilate(_zf, cv2.getStructuringElement(cv2.MORPH_RECT, (701, 31))) > 0
        if int((_orph & _band).sum()) >= 1000:
            _bigorph = True
    if _bigorph:                                          # the whole menu / table is left to you rather than half-done
        for i, sl, col, zm in blobs:
            left.append(zm_full(sl, zm))
        blobs = []
    leftm = np.zeros((H, W), np.uint8)
    for sl, zm in left:
        leftm[sl] |= zm
    leftd = cv2.dilate(leftm, np.ones((101, 101), np.uint8)) > 0
    allb = np.zeros((H, W), np.uint8)
    for i, sl, col, zm in blobs:
        allb[sl] |= zm
    allb_d = cv2.dilate(allb, np.ones((9, 9), np.uint8)) > 0
    # English labels: the same stroke test on the English page (black letters with white all round them, on black)
    ew = (ge_ >= 200).astype(np.uint8)
    ewc = cv2.morphologyEx(ew, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    es = ((ge_ < 110) & (ewc == 0)).astype(np.uint8)
    ne, le, se_, _ = cv2.connectedComponentsWithStats(es, connectivity=8)
    kp = np.zeros(ne, bool)
    for i in range(1, ne):
        x, y, w, h, a = (int(v) for v in se_[i])
        if a < 4 or a > 3000 or max(w, h) > 110:
            continue
        sl = (slice(max(0, y - 10), y + h + 10), slice(max(0, x - 10), x + w + 10))
        mm = (le[sl] == i).astype(np.uint8)
        ring = (cv2.dilate(mm, np.ones((13, 13), np.uint8)) > 0) & (mm == 0)
        if ring.sum() and float(ew[sl][ring].mean()) >= 0.45:
            kp[i] = True
    Se = kp[le]
    Sed = cv2.dilate(Se.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 43))) > 0
    ez = ((ewc > 0) & Sed) | (cv2.dilate(Se.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    ez = cv2.morphologyEx(ez.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _ewz = ewc.copy()
    _ewz[cv2.dilate((cv2.distanceTransform(ewc, cv2.DIST_L2, 5) > 30).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0] = 0     # big white areas (boxes) are not label halo
    for _ in range(3):
        ez = ((cv2.dilate(ez, np.ones((21, 21), np.uint8)) & _ewz) | ez).astype(np.uint8)
    near = cv2.dilate(allb, np.ones((61, 61), np.uint8)) > 0
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(ez, connectivity=8)
    hit = np.unique(lab2[near & (ez > 0)])
    hit = hit[hit > 0]
    # flat-fill the Japanese labels
    res = out.copy()
    _rw = (cv2.dilate(allb, np.ones((81, 81), np.uint8)) > 0) & ~protect
    res[_rw] = C_in[_rw]                                    # drop whatever earlier passes put here: this label is redone from scratch
    for sl, zm in left:
        _lz = (cv2.dilate(zm, np.ones((61, 61), np.uint8)) > 0) & ~protect[sl]
        res[sl][_lz] = C_in[sl][_lz]
    for j in range(1, n2):                                 # and the English label that belongs to it: nothing of it is laid down
        x, y, w, h, a = (int(v) for v in st2[j])
        _bb = (slice(max(0, y - 10), min(H, y + h + 10)), slice(max(0, x - 10), min(W, x + w + 10)))
        if a >= 250 and float(leftd[_bb].mean()) > 0.2 and w * h < 400000:
            _rr = ~protect[_bb]
            res[_bb][_rr] = C_in[_bb][_rr]
    for i, sl, col, zm in blobs:
        m = cv2.dilate(zm, np.ones((7, 7), np.uint8)) > 0
        m &= ~_artm[sl]                                      # next to a leg / fin the halo is left alone, never painted over the art
        res[sl][m] = col.astype(np.uint8)
    _g0 = (_grn & (gcc < 170)).astype(np.uint8)
    _gd = cv2.dilate(_g0, np.ones((7, 7), np.uint8))
    _gk = np.array([False, True])
    _lg = (_gd > 0).astype(np.intp)
    _ng2, _lg2, _sg2, _ = cv2.connectedComponentsWithStats(_gd, connectivity=8)
    _gk2 = np.zeros(_ng2, bool)
    _gk2[1:] = np.maximum(_sg2[1:, cv2.CC_STAT_WIDTH], _sg2[1:, cv2.CC_STAT_HEIGHT]) >= 40          # long things only: a pointer line, not a fleck of colour
    _longl = _gk2[_lg2]
    # bits of Japanese halo / glyph the zone missed, lying on the same flat panel: small isolated pieces whose surroundings are all panel colour
    for i, sl, col, zm in blobs:
        _zf = np.zeros((H, W), np.uint8)
        _zf[sl] = zm
        _ys, _xs = np.nonzero(_zf)
        _bx = (slice(max(0, _ys.min() - 90), min(H, _ys.max() + 90)), slice(max(0, _xs.min() - 90), min(W, _xs.max() + 90)))
        _zc = _zf[_bx]
        _R = (cv2.dilate(_zc, np.ones((141, 141), np.uint8)) > 0) & ~protect[_bx]
        _pc = np.abs(res[_bx].astype(np.int16) - col.astype(np.int16)).max(axis=2) <= 40
        _ex = cv2.dilate(_longl[_bx].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0                # the pointer line with its white edge
        _np = (_R & ~_pc & ~_ex).astype(np.uint8)          # pointer lines are artwork, never 'leftovers'
        _nn, _ln, _sn, _ = cv2.connectedComponentsWithStats(_np, connectivity=8)
        for _k in range(1, _nn):
            _x, _y, _w, _h, _a = (int(v) for v in _sn[_k])
            if _a > 8000 or max(_w, _h) > 130:
                continue
            _s2 = (slice(max(0, _y - 16), _y + _h + 16), slice(max(0, _x - 16), _x + _w + 16))
            _mk = (_ln[_s2] == _k).astype(np.uint8)
            _rg = (cv2.dilate(_mk, np.ones((21, 21), np.uint8)) > 0) & (cv2.dilate(_mk, np.ones((9, 9), np.uint8)) == 0)
            if _rg.sum() and float(_pc[_s2][_rg].mean()) >= 0.5:
                _md2 = (cv2.dilate(_mk, np.ones((7, 7), np.uint8)) > 0) & ~_ex[_s2]
                res[_bx][_s2][_md2] = col.astype(np.uint8)
    # the green pointer lines (with their white edge and end dot) are artwork: put them back exactly as the colour page has them
    _lm = _longl & (cv2.dilate(allb, np.ones((81, 81), np.uint8)) > 0) & ~protect
    res[_lm] = C_in[_lm]
    painted = 0
    _pmask = np.zeros((H, W), np.uint8)
    for j in hit:
        x, y, w, h, a = (int(v) for v in st2[j])
        if a < 250 or a > 90000:
            continue
        sl = (slice(y, y + h), slice(x, x + w))
        if float(leftd[sl].mean()) > 0.2:
            continue
        cm = (lab2[sl] == j).astype(np.uint8)
        cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fm = np.zeros_like(cm)
        cv2.drawContours(fm, cs, -1, 1, -1)
        if float(protect[sl][fm > 0].mean()) > 0.3:
            continue                                         # lies on lettering that is left alone on purpose
        # it may only land on the label's own flat panel: Japanese halo already flattened above, or dark flat panel
        under = (gcc[sl] < 100) | allb_d[sl] | (white[sl] > 0)
        if float(under[fm > 0].mean()) < 0.88:
            continue
        al = cv2.GaussianBlur(fm.astype(np.float32), (3, 3), 0)[..., None]
        eng = Ew[sl].astype(np.float32)
        res[sl] = (res[sl].astype(np.float32) * (1 - al) + eng * al).astype(np.uint8)
        _pmask[sl] |= fm
        painted += 1
    # English-only labels (the colour page has nothing there, flat dark panel): lay the English label exactly as the English page has it, so the letters'
    # enclosed counters stay white like the outline instead of showing the panel colour through them
    hitset = set(int(j) for j in hit)
    _eo = []; _late = []
    for j in range(1, n2):
        if j in hitset:
            continue
        x, y, w, h, a = (int(v) for v in st2[j])
        if a < 250 or a > 90000:
            continue
        sl = (slice(y, y + h), slice(x, x + w))
        if float(leftd[sl].mean()) > 0.2:
            continue
        cm = (lab2[sl] == j).astype(np.uint8)
        cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fm = np.zeros_like(cm)
        cv2.drawContours(fm, cs, -1, 1, -1)
        fd = cv2.dilate(fm, np.ones((9, 9), np.uint8)) > 0
        if float(protect[sl][fd].mean()) > 0.02:
            continue
        pad = (slice(max(0, y - 6), min(H, y + h + 6)), slice(max(0, x - 6), min(W, x + w + 6)))
        if float((gcc[pad] < 100).mean()) < 0.9 or float((white[pad] > 0).mean()) > 0.01:
            _late.append((sl, fd, fm))
            continue
        _pd = C_in[pad].reshape(-1, 3).astype(np.int16)
        pix = _pd[(gcc[pad].reshape(-1) < 100)]
        if float(pix.std(axis=0).max()) > 14:
            continue
        _eo.append((sl, fd, fm))
    if _eo:                                                   # plain white letters without an enclosed hole (H, I, !) are not caught by the label test above
        _nw3, _lw3, _sw3, _ = cv2.connectedComponentsWithStats(ew, connectivity=8)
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
            rg = (cv2.dilate(cp, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(cp, np.ones((5, 5), np.uint8)) == 0)
            if not rg.any() or float((ge_[pad][rg] < 90).mean()) < 0.93 or float((np.abs(out[sl][cm > 0].astype(np.int16) - C_in[sl][cm > 0]).max(axis=1) > 12).mean()) > 0.02:
                continue
            fm = cv2.dilate(cm, np.ones((3, 3), np.uint8))
            _late.append((sl, cv2.dilate(cm, np.ones((9, 9), np.uint8)) > 0, fm))
    def _flat_at(it, col_, dx_=0, dy_=0):
        (sy, sx), fm = it[0], it[2]
        y0_, x0_ = sy.start + dy_, sx.start + dx_
        if y0_ < 0 or x0_ < 0 or y0_ + fm.shape[0] > H or x0_ + fm.shape[1] > W:
            return 0.0
        q_ = C_in[y0_:y0_ + fm.shape[0], x0_:x0_ + fm.shape[1]][cv2.dilate(fm, np.ones((5, 5), np.uint8)) > 0].astype(np.int16)
        return float((np.abs(q_ - col_).max(axis=1) <= 22).mean()) if len(q_) else 0.0
    _blocked = []; _eo0 = len(_eo)
    for _rnd in range(6 if _eo else 0):                       # letters that stand in line with letters already taken, on the same flat panel, belong to the same word
        _new = []
        for it in _late:
            (sy, sx) = it[0]
            hh_, ww_ = sy.stop - sy.start, sx.stop - sx.start
            for (ty, tx), _fd, _fm in _eo + _blocked:
                th_, tw_ = ty.stop - ty.start, tx.stop - tx.start
                gy_ = max(ty.start - sy.stop, sy.start - ty.stop); gx_ = max(tx.start - sx.stop, sx.start - tx.stop)
                _dot = th_ >= 30 and max(hh_, ww_) <= 0.7 * th_ and 0 <= sy.start - ty.stop + 3 <= 0.5 * th_ and gx_ < 0 and tw_ <= 1.2 * th_      # the point of an exclamation mark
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
                if os.environ.get('LT_CLIP'):
                    print('PLAINL', os.environ.get('LT_PAGE'), sx.start, sy.start, ww_, hh_, round(_fl, 2))
                break
        if not _new:
            break
        _late = [t for t in _late if not any(t is u for u in _new)]
    if _blocked and len(_blocked) <= 2 and len(_eo) >= 3:     # one letter runs into the artwork beside the panel: the whole word moves over a little so that every letter stands on the panel
        _cx = [(t[0][1].start + t[0][1].stop) / 2 for t in _eo + _blocked]; _cy = [(t[0][0].start + t[0][0].stop) / 2 for t in _eo + _blocked]
        _mw = max(t[0][1].stop - t[0][1].start for t in _eo); _mh = max(t[0][0].stop - t[0][0].start for t in _eo)
        if max(_cx) - min(_cx) <= 1.2 * _mw or max(_cy) - min(_cy) <= 1.2 * _mh:            # they really are one word
            pt_ = np.median(C_in[_eo[0][0]].reshape(-1, 3), axis=0)
            for _dd, _dx9, _dy9 in sorted((abs(dx_) + abs(dy_), dx_, dy_) for dx_ in range(-24, 25, 4) for dy_ in range(-64, 65, 4)):
                if all(_flat_at(t, pt_, _dx9, _dy9) >= 0.98 for t in _eo + _blocked):
                    Ew = cv2.warpAffine(Ew, np.float32([[1, 0, _dx9], [0, 1, _dy9]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
                    _eo = [((slice(t[0][0].start + _dy9, t[0][0].stop + _dy9), slice(t[0][1].start + _dx9, t[0][1].stop + _dx9)), t[1], t[2]) for t in _eo + _blocked]
                    break
    for sl, fd, fm in _eo:                                    # reset every label's footprint first, so one label's reset never wipes another's English
        res[sl][fd] = C_in[sl][fd]
    if _eo:
        for sl, fd, fm in _eo:
            _pmask[sl] |= fm
        _ua = np.zeros((H, W), np.float32)                    # one union alpha: two touching labels never leave a half-blended seam between them
        for sl, fd, fm in _eo:
            _ua[sl] = np.maximum(_ua[sl], fm.astype(np.float32))
            painted += 1
        _ya, _xa = np.nonzero(_ua)
        _bb = (slice(max(0, _ya.min() - 3), _ya.max() + 4), slice(max(0, _xa.min() - 3), _xa.max() + 4))
        _al = cv2.GaussianBlur(_ua[_bb], (3, 3), 0)[..., None]
        res[_bb] = (res[_bb].astype(np.float32) * (1 - _al) + Ew[_bb].astype(np.float32) * _al).astype(np.uint8)
    if _eo:                                                   # English halo / counter pixels the zone missed next to a pasted label: take them from the English page too
        _um = np.zeros((H, W), np.uint8)
        for sl, fd, fm in _eo:
            _um[sl] |= fm
        _ud = cv2.dilate(_um, np.ones((31, 31), np.uint8)) > 0
        _gap = _ud & (Ew.min(axis=2) >= 200) & (res.max(axis=2) < 90) & ~protect & (cv2.dilate(_um, np.ones((3, 3), np.uint8)) > 0) if False else (_ud & (Ew.min(axis=2) >= 200) & (res.max(axis=2) < 90) & ~protect)
        _gap = cv2.morphologyEx(_gap.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        res[_gap] = Ew[_gap]
        _cl = cv2.morphologyEx(_um, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0       # slivers enclosed between pasted pieces of one label
        _cl &= (_um == 0) & ~protect
        res[_cl] = Ew[_cl]
    res[_lm] = C_in[_lm]                                       # the colour page's own pointer lines win over anything the English label brought with it
    if painted or _force:
        out[:] = res
    return painted

# ---------------------------------------------------------------------------------------------------------------------------------
# Bubble outlines from a small segmentation model (optional). It only adds shape information (where two touching bubbles divide, which part of a
# white area is one bubble); the program's own detection stays the main bubble finder. The model is a YOLO11s-seg manga model (MIT licence, chiqui7/yolo11-manga-seg)
# stored at the very end of this file; a better model.onnx (JustANormalTinkerer/hayai-yolo26m-segmentation-better) is used instead when one sits next to the program,
# in the Downloads folder, or at the path in LT_BUBBLE_MODEL. Needs the onnxruntime package; without it, or with --no-model, everything runs as before.
# ---------------------------------------------------------------------------------------------------------------------------------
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
        print("[note] bubble-shape model not used: install onnxruntime (pip install onnxruntime) to turn it on", file=sys.stderr)
        return False
    here = Path(__file__).resolve().parent
    cands = []
    if os.environ.get("LT_BUBBLE_MODEL"):
        cands.append(Path(os.environ["LT_BUBBLE_MODEL"]))
    mdir = _models_dir()
    cands += sorted(mdir.glob("*.onnx"), key=lambda p: (p.name != "model.onnx", p.name))       # the one-time-download folder first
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
            continue
    return False


# ---------------------------------------------------------------- text finder (look-only): KoharuLayout RF-DETR, rfdetr-seg-2xlarge.onnx
# Points at lettering that is still Japanese, so the second look knows where to check. It never touches a pixel. The answers are cached per page, so a page is looked at once.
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
            _TF["why"] = f"the text-finder model could not be started ({type(e).__name__})"
    return False


def _tf_cache(img: np.ndarray) -> Path:
    import hashlib
    d = _appdata_file("text_cache").parent / "text_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha1(np.ascontiguousarray(img).tobytes() + b"rfdetr-768-t1100-v1").hexdigest() + ".json")


def text_hits_cached(img: np.ndarray) -> list | None:
    """What the text finder said about this page earlier, or None. Never runs the model."""
    try:
        f = _tf_cache(img)
        return [tuple(h) for h in json.loads(f.read_text(encoding="utf-8"))] if f.is_file() else None
    except Exception:  # noqa: BLE001
        return None


def text_hits(img: np.ndarray) -> list:
    """[(kind, score, x, y, w, h)] of the lettering on a page (kind: text / sfx / bubble). The page is looked at in overlapping pieces, because shrunk whole its small signs are lost."""
    got = text_hits_cached(img)
    if got is not None:
        return got
    if not _tf_load():
        return []
    ss, S = _TF["sess"], _TF["size"]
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
    try:
        _tf_cache(img).write_text(json.dumps(res), encoding="utf-8")
    except OSError:
        pass
    return res


def run_text_finder(paths: list) -> None:
    """Looks at every page once before the pages are made (in this process, so the workers do not each need the model in memory)."""
    todo = []
    if len(paths) > 50:
        print(f"checking which of {len(paths)} pages were already searched for Japanese (takes a few minutes) ...", flush=True)
    for _i, p in enumerate(paths, 1):
        if _i % 200 == 0:
            print(f"  checked {_i}/{len(paths)}", flush=True)
        im = imread(Path(p))
        if im is not None and text_hits_cached(im) is None:
            todo.append(p)
        del im
    if not todo:
        if paths:
            print("text finder: every page was looked at before - using the saved answers", flush=True)
        return
    if not _tf_load():
        print(f"[note] second look for missed Japanese is off: {_TF['why']}", flush=True)
        return
    print(f"text finder ({_TF['src']}): looking for Japanese on {len(todo)} page(s) - it only looks, it never changes a pixel", flush=True)
    t0 = time.time()
    for i, p in enumerate(todo, 1):
        try:
            text_hits(imread(Path(p)))
        except Exception as e:  # noqa: BLE001
            print(f"  ({Path(p).name}: not looked at, {type(e).__name__})", flush=True)
        if i % 10 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
    _TF.update(sess=None, tried=False)                          # free its memory before the workers start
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
            if m.sum() > 400:
                out.append(m)
        return out
    except Exception:  # noqa: BLE001
        return []


def _split_by_shapes(comp: np.ndarray, shapes: list) -> tuple:
    """Where one white area holds two or more bubbles the model outlines separately, give each bubble its own label.
    Returns (labels, set of the new labels made by splitting)."""
    comp = comp.copy()
    nxt = int(comp.max()) + 1
    confirmed = set()                  # labels made by splitting one white area into the bubbles the outlines show
    for cid in range(1, int(comp.max()) + 1):
        cm = comp == cid
        area = int(cm.sum())
        if area < 1500:
            continue
        rel = [m for m in shapes if int((m & cm).sum()) >= 0.18 * area and int((m & cm).sum()) >= 0.3 * min(area, int(m.sum()))]
        if len(rel) >= 2:
            seeds = np.zeros(comp.shape, np.int32)
            for j, m in enumerate(rel):
                seeds[m & cm & (seeds == 0)] = j + 1
            seeded = seeds > 0
            if seeded.sum() < 0.5 * area:
                continue
            # every pixel of the white area goes to the nearest outlined bubble
            dists = np.stack([cv2.distanceTransform((seeds != j).astype(np.uint8), cv2.DIST_L2, 3) for j in range(1, len(rel) + 1)])
            inst = dists.argmin(0) + 1
            for j in range(1, len(rel) + 1):
                part = cm & (inst == j)
                if part.sum() > 0:
                    comp[part] = nxt
                    confirmed.add(nxt)
                    nxt += 1
    return comp, confirmed


# ---------------------------------------------------------------- bubble outlines from Gemini (look-only, opt-in: --ai-bubbles)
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
                    m = np.array(Image.open(io.BytesIO(base64.b64decode(png))).convert("L"))           # PIL, so a damaged picture is skipped quietly (no library warning in the log)
                except Exception:  # noqa: BLE001
                    m = None
            if m is not None:
                m = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > 127
            else:
                m = np.ones((y1 - y0, x1 - x0), bool)          # some Gemini models give only the box: the box then stands in for the outline
            full = np.zeros((H, W), bool)
            full[y0:y1, x0:x1] = m
            if int(full.sum()) > 400:
                out.append(full)
        except Exception:  # noqa: BLE001
            continue
    return out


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
        pass
    try:
        from google.genai import types
        if _GB["be"] is None:
            import logging
            import warnings
            logging.getLogger("google_genai").setLevel(logging.ERROR)          # its long "automatic function calling" notice on every page only hides the real messages
            logging.getLogger("google_genai.models").setLevel(logging.ERROR)
            warnings.filterwarnings("ignore", message=".*automatic function calling.*")
            k = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            _GB["be"] = GeminiBackend(k, mname, rps=0.2)
            _GB["models"] = _gb_rank(_GB["be"], mname)
        be = _GB["be"]
        text, used = None, None
        now = time.time()
        for model in _GB["models"]:
            pf = cdir / ("_pause_" + re.sub(r"[^A-Za-z0-9._-]", "_", model) + ".json")      # shared by all workers: a model whose quota is used up is skipped for a while
            try:
                if pf.exists() and now < float(json.loads(pf.read_text(encoding="utf-8")).get("until", 0)):
                    continue
            except Exception:  # noqa: BLE001
                pass
            for attempt in range(4):
                try:
                    cfg_kw = {"response_mime_type": "application/json"}
                    part = types.Part.from_bytes(data=jpg.tobytes(), mime_type="image/jpeg")
                    try:
                        cfg = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_budget=0), **cfg_kw)
                        r = be.client.models.generate_content(model=model, contents=[part, _GB_PROMPT], config=cfg)
                    except Exception as e1:  # noqa: BLE001
                        if "thinking" not in str(e1).lower():
                            raise
                        r = be.client.models.generate_content(model=model, contents=[part, _GB_PROMPT], config=types.GenerateContentConfig(**cfg_kw))
                    text, used = r.text or "", model
                    break
                except Exception as e:  # noqa: BLE001
                    msg = str(e)
                    low = msg.lower()
                    if "resource_exhausted" in low or "429" in msg:
                        daily = "per day" in low or "perday" in low
                        if attempt < 1 and not daily:
                            time.sleep(12)
                            continue
                        try:
                            cdir.mkdir(parents=True, exist_ok=True)
                            pf.write_text(json.dumps({"until": time.time() + (3 * 3600 if daily else 180)}), encoding="utf-8")
                        except OSError:
                            pass
                        if not _GB.get("moved_" + model):
                            _GB["moved_" + model] = True
                            print(f"Gemini model {model}: quota used up - moving to the next model.", flush=True)
                        break                                            # next model
                    if any(c in msg for c in ("500", "503", "504", "UNAVAILABLE", "timed out")) and attempt < 3:
                        time.sleep(min(30, 3 * 2 ** attempt))
                        continue
                    if any(c in msg for c in ("404", "NOT_FOUND", "400", "INVALID_ARGUMENT")):
                        break                                            # this model cannot do it: next model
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
            cfile.write_text(json.dumps({"model": used, "text": text}), encoding="utf-8")        # the answer only; never the key
        except OSError:
            pass
        return _gb_parse(text, H, W)
    except SystemExit as e:
        if not _GB["warned"]:
            _GB["warned"] = True
            print(f"AI bubble outlines unavailable: {e}", flush=True)
        return []
    except Exception as e:  # noqa: BLE001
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
        pass
    out = [n for _, n in sorted(ranked, reverse=True)]
    if want and want != "auto":
        out = [want] + [n for n in out if n != want]
    if not out:
        raise SystemExit("Could not find a Gemini model for your key. Pass --gemini-model NAME.")
    return out


def get_shapes(img: np.ndarray) -> list:
    """Bubble outlines from Gemini when --ai-bubbles is on, otherwise (or when that gives nothing) from the local model if one is set up."""
    sh = []
    try:
        if os.environ.get("LT_GEMINI_BUBBLES"):
            sh = gemini_bubble_shapes(img)
        return sh or bubble_shapes(img)
    except Exception:  # noqa: BLE001
        return sh               # outlines are only a help; whatever goes wrong here, the page is made without them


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
    ncomp, comp = cv2.connectedComponents(covered.astype(np.uint8), connectivity=4)
    # drawn lines that end inside the white (the open end of an outline between two bubbles): lettering must not run into them
    _lines = None
    if page is not None:
        _nl, _ll, _sl, _ = cv2.connectedComponentsWithStats(((page.max(2) < 120) & (layer <= 0.005)).astype(np.uint8), connectivity=8)
        _lines = (np.maximum(_sl[:, 2], _sl[:, 3]) >= 45)
        _lines[0] = False
        _lines = cv2.dilate(_lines[_ll].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0      # the same margin the painted interior keeps from its outline
    _mcids: set = set()
    _solid_cache: dict = {}
    if shapes:
        comp, _mcids = _split_by_shapes(comp, shapes)
    per = {}
    for b in blocks:
        ys, xs = np.nonzero((lab_b == b["id"]) & txt)
        ids, cnt = np.unique(comp[ys, xs], return_counts=True)
        cid = int(ids[np.argmax(cnt)])
        b["_ys"], b["_xs"], b["_cid"] = ys, xs, cid
        per.setdefault(cid, []).append(b)
    # one block whose lines stand in two separate lobes of the white shape (a dark spike of artwork between them) is two pieces of
    # lettering: each is centred in its own lobe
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
                if (~covered[ya:yb + 1, ga:gb + 1]).mean() >= 0.15 and (xs_ < ga).sum() >= 80 and (xs_ > gb).sum() >= 80:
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
            z_ = np.nonzero(comp[y_, :cx_] != cid)[0]
            ls_.append(int(z_[-1]) + 1 if len(z_) else 0)
            z_ = np.nonzero(comp[y_, cx_:] != cid)[0]
            rs_.append(cx_ + int(z_[0]) - 1 if len(z_) else W_ - 1)
        for x_ in range(int(b["_xs"].min()) + sdx, int(b["_xs"].max()) + sdx + 1, 2):
            if not 0 <= x_ < W_ or comp[cy_, x_] != cid:
                continue
            z_ = np.nonzero(comp[:cy_, x_] != cid)[0]
            ts_.append(int(z_[-1]) + 1 if len(z_) else 0)
            z_ = np.nonzero(comp[cy_:, x_] != cid)[0]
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
            # a page number standing in the margin under the panels is not speech
            if b["cy"] > 0.92 * comp.shape[0] and b["h"] < 64 and b["w"] < 115 and ((comp[-1, max(0, b["cx"] - 20):b["cx"] + 20] == cid).any() or page is not None and bool((page[b["cy"] + b["h"]:, max(0, b["cx"] - 10):b["cx"] + 10] > 230).all())):
                continue
            _alone = None
            if os.environ.get("LT_CLIP"):
                print("CBLK", os.environ.get("LT_PAGE"), b["cx"], b["cy"], b["w"], b["h"], "cid", cid, "of", len(bl), "split", bool(b.get("_split")), "own", [round(v) for v in (_own_mid(b, cid, b["cx"], b["cy"]) or ())])
            if len(bl) > 1 and not b.get("_split"):
                # several blocks on one white shape (bubbles joined through a gap): a block with nothing else in the white space round it is judged like a bubble of its own
                _om = _own_mid(b, cid, (b["_xs"].min() + b["_xs"].max()) / 2.0, (b["_ys"].min() + b["_ys"].max()) / 2.0)
                if _om is not None and _om[4] - _om[2] >= 50 and _om[5] - _om[3] >= 50 \
                        and _om[4] - _om[2] <= 3.0 * (b["_xs"].max() - b["_xs"].min()) + 40 and _om[5] - _om[3] <= 6.0 * (b["_ys"].max() - b["_ys"].min()) + 40 \
                        and not any(o is not b and o["_xs"].max() > _om[2] and o["_xs"].min() < _om[4] and o["_ys"].max() > _om[3] and o["_ys"].min() < _om[5] for o in bl):
                    _alone = _om
            # a block the fitting step already placed gets only a small final correction (never a long move)
            _fitted = skip is not None and bool(skip[min(max(b["cy"], 0), skip.shape[0] - 1), min(max(b["cx"], 0), skip.shape[1] - 1)])
            _tall_only = bool(_fitted and not b.get("_split")) and not os.environ.get("LT_UNGATE")
            _clean = False
            _jag = False
            _big = False
            if _tall_only and cid not in _mcids:
                # lettering the fitting step placed stays where it put it, unless the bubble-outline model confirms the bubble it sits in,
                # or the bubble is a plain box / oval holding only this block (no spikes to confuse the middle): then only a clear miss is fixed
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
                        _solid_cache[cid] = 0.0
                if _solid_cache[cid] < 0.955:
                    if not os.environ.get("LT_NOBIG"):
                        _big = True          # an irregular bubble: only a clear miss (a long way off the middle) is corrected, never a small nudge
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
            # extent of the real letters: specks of a few pixels (scan dust) must not drag the centre sideways
            _m = np.zeros((int(b["_ys"].max()) - int(b["_ys"].min()) + 1, int(b["_xs"].max()) - int(b["_xs"].min()) + 1), np.uint8)
            _m[b["_ys"] - int(b["_ys"].min()), b["_xs"] - int(b["_xs"].min())] = 1
            _n, _l, _st, _ = cv2.connectedComponentsWithStats(cv2.dilate(_m, np.ones((3, 3), np.uint8)), connectivity=8)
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
            ys, xs = np.nonzero(comp == cid)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            m = (comp[y0:y1, x0:x1] == cid).astype(np.uint8)
            if _alone is not None:
                ccx, ccy = _alone[0], _alone[1]
            elif len(bl) == 1 or b.get("_split"):
                # one block in the bubble: middle of the roomiest part of the visible bubble
                m = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)      # the page edge counts as a wall too
                dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)[1:-1, 1:-1]
                if dt.max() < 26:        # thin strips (table cells, label pills) are not speech bubbles
                    continue
                ty, tx = np.nonzero(dt >= 0.6 * dt.max())
                ccx, ccy = tx.mean() + x0, ty.mean() + y0
                try:
                    # what the eye judges: the midpoint between the bubble's left and right edges along the text's own lines, and between its top and bottom edges along the text's own columns
                    _m0 = m[1:-1, 1:-1] > 0
                    _hh, _ww = _m0.shape
                    _cxl, _cyl = int(round(tcx)) - x0, int(round(tcy)) - y0
                    _mids = []
                    for _yy in np.unique(b["_ys"])[::2]:
                        _r = int(_yy) - y0
                        if not (0 <= _r < _hh and 0 <= _cxl < _ww and _m0[_r, _cxl]):
                            continue
                        _l = _cxl
                        while _l > 0 and _m0[_r, _l - 1]:
                            _l -= 1
                        _rr = _cxl
                        while _rr < _ww - 1 and _m0[_r, _rr + 1]:
                            _rr += 1
                        if _rr - _l >= 40:
                            _mids.append((_l + _rr) / 2.0)
                    _midv = []
                    for _xx in np.unique(b["_xs"])[::2]:
                        _c = int(_xx) - x0
                        if not (0 <= _c < _ww and 0 <= _cyl < _hh and _m0[_cyl, _c]):
                            continue
                        _t = _cyl
                        while _t > 0 and _m0[_t - 1, _c]:
                            _t -= 1
                        _bb = _cyl
                        while _bb < _hh - 1 and _m0[_bb + 1, _c]:
                            _bb += 1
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
                    pass
            else:
                # bubbles that touch each other in the colour page form one white shape holding several blocks:
                # centre sideways only, between the bubble's two sides at the height of this block's lines
                lefts, rights = [], []
                cx_i = int(round(tcx))
                # a white shape made of several bubbles (or a bubble plus an empty neighbour) is cut into its round lobes first, so the
                # empty neighbour on the far side never drags this block's middle towards it
                _basin = None
                try:
                    _mp = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                    _dt = cv2.distanceTransform(_mp, cv2.DIST_L2, 3)
                    _dts = cv2.GaussianBlur(_dt, (0, 0), 3)
                    _pk = ((_dts >= cv2.dilate(_dts, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) - 1e-3) & (_dts >= 28)).astype(np.uint8)
                    _mk = cv2.dilate(_pk, np.ones((5, 5), np.uint8))
                    _nm, _lm = cv2.connectedComponents(_mk, connectivity=8)
                    if _nm > 2:
                        _img3 = cv2.cvtColor((255 - _dt / max(1e-6, _dt.max()) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                        _mk32 = np.zeros(_mp.shape, np.int32)
                        _mk32[_mp == 0] = 1                          # outside the white shape is a wall (label 1); the lobes' cores are the seeds (2, 3, ...)
                        _mk32[_lm > 0] = _lm[_lm > 0] + 1
                        cv2.watershed(_img3, _mk32)
                        _wsl = _mk32[1:-1, 1:-1]
                        _inb = (b["_ys"] - y0 >= 0) & (b["_ys"] - y0 < _wsl.shape[0]) & (b["_xs"] - x0 >= 0) & (b["_xs"] - x0 < _wsl.shape[1])
                        _vals = _wsl[(b["_ys"] - y0)[_inb], (b["_xs"] - x0)[_inb]]
                        _vals = _vals[_vals > 1]
                        if len(_vals):
                            _basin = (_wsl == int(np.bincount(_vals).argmax()))
                except Exception:  # noqa: BLE001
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
                    # a neighbouring block at the same height shares this white shape: this block's share ends halfway between them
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
                # only when the round-lobe reading puts the middle clearly elsewhere (an empty neighbouring lobe was pulling the text) does it replace the old one
                if True in _res and abs(_res[True] - _res[False]) >= 25 and abs(_res[True] - tcx) + 20 <= abs(_res[False] - tcx):
                    ccx = _res[True]
            if b.get("_split"):
                # the middle of this lobe: between the white shape's outer edge and the dark spike (the gap between the two halves), along this piece's own lines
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
                    # balance the two nearest walls (the narrowest point on each side), so a slanted spike edge does not leave one line hugging it
                    ccx = (float(np.percentile(_ls, 90)) + float(np.percentile(_rs, 10))) / 2.0
                else:
                    ccx = tcx
                # and the middle of the lobe's height, along this piece's own columns (the white shape can run on well below the lettering)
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
                # hatching, motion marks, drops and sparkles beside a figure are artwork, not lettering: they are never moved
                _dts, _lts, _all7, _solid7 = 0, 0, 0, 0
                _m7 = np.zeros_like(_m)                              # the solid part of the letters: their soft edges can run together
                _sd7 = layer[b["_ys"], b["_xs"]] > 0.55
                _m7[b["_ys"][_sd7] - int(b["_ys"].min()), b["_xs"][_sd7] - int(b["_xs"].min())] = 1
                _n7, _l7, _s7, _ = cv2.connectedComponentsWithStats(_m7, connectivity=8)

                def _slim7(q):                                    # length to width along its own direction: a hatching stroke is a slim slanted bar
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
                    if os.environ.get("LT_CLIP"):
                        print("NOTLET", os.environ.get("LT_PAGE"), b["cx"], b["cy"], _lts, _dts, _all7, dx, dy)
                    continue
                # words standing free on a tinted panel (no bubble round them) keep their place beside the figure
                _open = False
                if page is not None:
                    _cm8 = (comp[y0:y1, x0:x1] == cid).astype(np.uint8)
                    _dk8 = cv2.dilate((page[y0:y1, x0:x1].max(2) < 130).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
                    _rim8 = (_cm8 > 0) & (cv2.erode(cv2.copyMakeBorder(_cm8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), np.ones((3, 3), np.uint8))[1:-1, 1:-1] == 0)
                    _open = bool(_rim8.any()) and float(_dk8[_rim8].mean()) < 0.6           # no drawn outline round it
                if page is not None and (_open or b.get("_split") or (comp == cid).sum() > 5.0 * b["w"] * b["h"] or _solid7 < max(4, 0.5 * _all7)):
                    _pg = page[max(0, b["cy"] - b["h"] // 2):b["cy"] + b["h"] // 2, max(0, b["cx"] - b["w"] // 2):b["cx"] + b["w"] // 2]
                    if _pg.size and np.percentile(_pg.min(2), 70) < 252:
                        if os.environ.get("LT_CLIP"):
                            print("TINT", os.environ.get("LT_PAGE"), b["cx"], b["cy"], "area %.1f" % ((comp == cid).sum() / (b["w"] * b["h"])), _solid7, _all7)
                        continue
            if _tall_only:
                # placed by the fitting step: only a clear miss (a long way off the middle of the confirmed bubble) is corrected
                _th = (30 if _jag else 12) if _clean else 8
                if _big:
                    _th = int(os.environ.get("LT_BIGTH", "14"))
            if _big or (_alone is not None and not _clean):
                    if len(_keep) < 2:            # lettering is several separate letters; a lone stroke or a smear is not
                        continue
                    _nlt = 0; _ndt = 0
                    for _i6 in _keep:             # real letters have height and body; motion marks, scratches and dust drawn beside a figure do not
                        _w6, _h6, _a6 = int(_st[_i6][2]), int(_st[_i6][3]), int(_st[_i6][4])
                        _d6 = float(cv2.distanceTransform(np.pad((_lk6[_st[_i6][1]:_st[_i6][1] + _h6, _st[_i6][0]:_st[_i6][0] + _w6] == _i6).astype(np.uint8), 1), cv2.DIST_L2, 3).max())
                        if _h6 >= 16 and _w6 >= 7 and _a6 >= 110 and _d6 >= 2.9:
                            _nlt += 1
                        elif max(_w6, _h6) <= 1.5 * min(_w6, _h6) and _a6 >= 0.65 * _w6 * _h6 and _d6 >= 3.5:
                            _ndt += 1
                    if os.environ.get("LT_CLIP"):
                        print("BIGMV", os.environ.get("LT_PAGE"), b["cx"], b["cy"], "letters", _nlt, "dots", _ndt, "of", len(_keep), dx, dy)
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
                # the fitting step already gave this lettering its room: only accept a correction that leaves it as far from the outline as it was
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
                        # one letter touching a line is a miss even when the rest of the block stands free
                        _touch[(ddx, ddy)] = float(np.percentile(_v, 0.15))
                        return float(np.percentile(_v, 1))
                    _c0 = _clr(0, 0)
                    _room = float(os.environ.get("LT_ROOM", "10"))
                    # As close to the middle as it gets while the lettering stays as far from the outline as before, or still has a comfortable gap to it (spikes at one end
                    # of a bubble leave the most room there, which is not where the eye expects the lettering). A bubble leans: at every height the sideways middle is looked up afresh.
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
                    if os.environ.get("LT_CLIP"):
                        print("CLRMV", os.environ.get("LT_PAGE"), b["cx"], b["cy"], "want", dx, dy, "got", _tdx, _tdy, "c0 %.0f full %.0f" % (_c0, _clr(dx, dy)))
                    dx, dy = _tdx, _tdy
                except Exception:  # noqa: BLE001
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
    diff = np.abs(flat - final.astype(np.float32)).max(axis=2)
    del flat
    seed = (diff > 24).astype(np.uint8)
    if not seed.any():
        return base, lay
    zone = (cv2.dilate(seed, np.ones((5, 5), np.uint8)) > 0) & (diff > 3)
    f = final.astype(np.int16)
    grey = (f.max(axis=2) - f.min(axis=2)) <= 12
    white = base.min(axis=2) >= 250
    ink = zone & grey & white                                      # new black lettering on white paper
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
    rgba = np.zeros((H, W, 4), np.uint8)                        # all the English lettering on ONE layer (black, see-through everywhere else)
    rgba[..., 3] = (np.clip(layer, 0, 1) * 255 + 0.5).astype(np.uint8)
    psd.append(PixelLayer.frompil(Image.fromarray(rgba, "RGBA"), psd, "English text", 0, 0, compression=comp))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # the finished picture that every viewer shows (and "Flatten" reads): written here, because psd-tools leaves it plain white when its optional extras are not installed
    if not moves:
        flat = (base_bgr.astype(np.float32) * (1.0 - np.clip(layer, 0, 1)[..., None]) + 0.5).astype(np.uint8)
        try:
            idata, head = psd._record.image_data, psd._record.header
            idata.compression = comp
            idata.set_data([flat[..., c].tobytes() for c in (2, 1, 0)], head)
            psd._updated = False
        except Exception:  # noqa: BLE001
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
    got = _flatten_layers(psd)                                   # no finished picture inside (or a blank one): build it from the layers
    if got is None:
        try:
            got = cv2.cvtColor(np.asarray(psd.composite(force=True).convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception:  # noqa: BLE001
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
            shutil.copyfile(src, tmp)                            # black-and-white pages and other ready pages: copied as they are
        os.replace(tmp, dst)                                     # an older copy is only replaced once the new one is complete
        return p, ""
    except Exception as e:  # noqa: BLE001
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
    for full, carea, farea in _bubble_candidates(C, white_thr):
        inner = cv2.erode(full, k) > 0
        if inner.sum() < 300:
            continue
        holes = inner & (wm == 0)
        ratio = float(holes.sum() / inner.sum())
        if ratio < min_hole or ratio > max(max_hole, 0.6):
            continue
        ring = (cv2.dilate(full, np.ones((9, 9), np.uint8)) > 0) & (full == 0)
        ring_dark = float((gc[ring] < 120).mean()) if ring.any() else 0.0
        if ring.any() and ring_dark < 0.5:
            continue                                    # no dark outline: a cloud / white artwork, not a bubble
        ys, xs = np.nonzero(full)
        bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        h = ratio <= max_hole
        if h:
            n, lab, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
            areas = st[1:, cv2.CC_STAT_AREA]
            ok = areas >= 4
            if ok.sum() < 3:
                h = False                               # a pupil, a highlight, a lone mark: not clearly lettering
            else:
                areas_ok = areas[ok]
                big = st[1:][int(np.argmax(areas))]
                # Dialogue = many small separate marks. One dominant shape or a long stroke is either a drawing or
                # thick joined-up SFX lettering; accept those only if clearly lettering-like.
                dominant = areas_ok.max() > 0.5 * areas_ok.sum() or max(big[cv2.CC_STAT_WIDTH], big[cv2.CC_STAT_HEIGHT]) > 0.5 * max(bw, bh)
                if dominant:
                    dt = cv2.distanceTransform(holes.astype(np.uint8), cv2.DIST_L2, 3)
                    stroke = float(np.percentile(dt[holes], 90))
                    cnts, _ = cv2.findContours(full.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    solidity = float(full.sum() / max(1.0, cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))))
                    if not (stroke >= 4.5 and ratio >= 0.15 and solidity >= 0.75 and ring_dark >= 0.6):
                        h = False
        yield {"full": full, "inner": inner, "holes": holes, "ratio": ratio, "h": h,
               "bbox": (int(xs.min()), int(ys.min()), bw, bh)}


# --------------------------------------------------------------------------- #
# Look-only AI check: "is there still lettering inside this bubble?"  The AI never edits a pixel.
# --------------------------------------------------------------------------- #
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
        full, holes, inner = it["full"], it["holes"], it["inner"]
        if float(it["ratio"]) >= 0.28:                       # a 'bubble' that is mostly ink with a ragged outline is white outlined lettering lying on artwork, not a bubble: left for you
            _cs, _ = cv2.findContours((full > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if _cs:
                _c0 = max(_cs, key=cv2.contourArea)
                if cv2.contourArea(_c0) / max(1.0, cv2.contourArea(cv2.convexHull(_c0))) < 0.65:
                    continue
        sel = (wm > 0) & (full > 0)
        fill = np.median(C[sel], axis=0) if sel.any() else np.array([255, 255, 255])
        m = (cv2.dilate(holes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & inner
        out[m] = fill.astype(np.uint8)
        x, y, w, h = it["bbox"]
        cleaned.append({"bbox": [x, y, w, h], "ink_ratio": round(it["ratio"], 3), "decided_by": src})
    return out, cleaned


def _retypeset_panel(out, base_out, text_layer, ge, alpha, ink_hard, lab_ink, st_ink, closed, inside, cov_here, covered, pills, c0, rt):
    """Replace the English lettering on a tinted panel by fresh font text (read with the look-only Gemini backend).
    Changes nothing and returns 0 unless every piece of English ink is accounted for."""
    H, W = ge.shape
    font = _font_path(rt.get("font"))
    if not font:
        return 0
    big = cv2.dilate((cov_here & ~(pills | (cv2.dilate(pills.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0      # the big speech box stays as it is
    ink = (alpha > 0.3) & inside & ~big
    ids = np.unique(lab_ink[ink & ink_hard])
    bad = [i for i in ids if i > 0 and st_ink[i, cv2.CC_STAT_AREA] >= 12000]
    if bad:
        ink &= ~np.isin(lab_ink, bad)
    if int(ink.sum()) < 300:
        return 0
    ys, xs = np.nonzero(ink)
    x0, x1, y0, y1 = max(0, xs.min() - 12), min(W, xs.max() + 13), max(0, ys.min() - 12), min(H, ys.max() + 13)
    crop = np.where(ink, ge, 255).astype(np.uint8)[y0:y1, x0:x1]
    lines = retype_read(crop, rt)
    if not lines:
        return 0
    ch, cw = crop.shape
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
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
        for k, bx in enumerate(boxes):                      # the box that holds most of this piece of ink
            ow = min(cx0 + cw_, bx[2]) - max(cx0, bx[0]); oh = min(cy0 + chh, bx[3]) - max(cy0, bx[1])
            if ow > 0 and oh > 0:
                fr = ow * oh / float(max(1, cw_ * chh)) - 1e-9 * (bx[2] - bx[0]) * (bx[3] - bx[1])
                if fr > best:
                    best, bi = fr, k
        if bi < 0 or best < 0.5:
            return 0                                          # some English ink has no text assigned: do not guess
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
            if tgt.sum() > 40:                         # figures / signs are often a different face from the words
                samples["text" if re.search(r"[A-Za-z]", bx[4]) else "num"].append((bx[4], tgt))
        cp = Path(rt["cache_path"])
        for kind, smp in samples.items():
            if not smp:
                continue
            smp.sort(key=lambda t: -t[1].sum())
            fkey = f"font-{kind}:" + hashlib.sha1(("|".join(t[0] for t in smp)).encode() + str(crop.shape).encode()).hexdigest()[:16]
            try:
                fc = json.loads(cp.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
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
        if ff is None:                                         # no good font: keep the scan's own letters for this line
            gm = cv2.dilate(np.isin(lab[gy0:gy1, gx0:gx1], grp).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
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
    wipe = pills | ((cv2.dilate(pills.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & closed & ~big) | (zone & (cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))
    core = cv2.dilate((cov_here & ~(pills | (cv2.dilate(pills.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    wipe |= closed & ~core & (out.min(axis=2) >= 246)            # any white scrap still lying on the panel
    for tgt in (out, base_out):
        if tgt is not None:
            tgt[wipe] = c0.astype(np.uint8)
    text_layer[pills] = 0
    halo = (cv2.dilate((new > 0.3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & zone
    m = (new > 0) | halo
    base = np.where(halo[m][:, None], 255.0, col)
    out[m] = (base * (1.0 - new[m][:, None])).astype(np.uint8)
    text_layer[new > 0] = np.maximum(text_layer[new > 0], new[new > 0])
    return count



def _english_interior(ge_w, full):
    """The English page's own bubble interior around a colour shape: the paper-white regions that overlap the shape, closed and hole-filled, minus a thin edge,
    so the lettering is inside it and the bubble's outline (which lies just outside) is not."""
    wh = (ge_w >= 200).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(wh, connectivity=4)
    core = cv2.erode(full, np.ones((9, 9), np.uint8)) > 0
    keep = np.zeros(wh.shape, np.uint8)
    for i in range(1, n):
        comp = lab == i
        if float((comp & core).sum()) >= 0.25 * max(1, int(core.sum())) and int(st[i, cv2.CC_STAT_AREA]) < 6 * int(full.sum()):
            keep |= comp.astype(np.uint8)
    if not keep.any():
        return cv2.erode(full, np.ones((9, 9), np.uint8)) > 0
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    cs, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(keep)
    cv2.drawContours(filled, cs, -1, 1, -1)
    return cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0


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
        wh = cv2.morphologyEx(wh0, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n, lab, st, cen = cv2.connectedComponentsWithStats(wh, connectivity=4)
    for i in range(1, n):
        _fillc = None
        if _tint:
            _mk, _fillc = tint_list[i - 1]
            _yy, _xx = np.nonzero(_mk)
            x0, y0 = int(_xx.min()), int(_yy.min())
            bw, bh = int(_xx.max()) - x0 + 1, int(_yy.max()) - y0 + 1
            m = _mk[y0:y0 + bh, x0:x0 + bw].astype(np.uint8)
            if (np.abs(out[_mk].astype(np.int16) - C[_mk].astype(np.int16)).max(axis=1) > 12).mean() > 0.02:
                continue                                  # something has already been drawn here
        else:
            bw, bh, ar = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT]), int(st[i, cv2.CC_STAT_AREA])
            if ar < 6000 or ar > 400000 or min(bw, bh) < 70:
                continue
            x0, y0 = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
            if x0 <= 1 or y0 <= 1 or x0 + bw >= W - 1 or y0 + bh >= H - 1:
                continue
            m = (lab[y0:y0 + bh, x0:x0 + bw] == i).astype(np.uint8)
            _cf, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(m, _cf, -1, 1, -1)                       # old lettering still inside the oval leaves holes in its white: the oval is the whole shape
            ar = int(m.sum())
            if ar < 0.62 * bw * bh or ar > 0.84 * bw * bh:           # an ellipse fills pi/4 = 0.785 of its box; a rectangle 1.0
                continue
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnt = max(cs, key=cv2.contourArea)
            if cv2.contourArea(cnt) / max(1.0, cv2.contourArea(cv2.convexHull(cnt))) < 0.93:
                continue
            # the rim of a soft-edged oval is hatching: its raw white outline is very jagged (long spikes), a plain bubble's is smooth
            raw = (wh0[y0:y0 + bh, x0:x0 + bw] & cv2.dilate(m, np.ones((9, 9), np.uint8))).astype(np.uint8)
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
        ring = (cv2.dilate(full, np.ones((25, 25), np.uint8)) > 0) & (cv2.dilate(full, np.ones((5, 5), np.uint8)) == 0)
        g = gc[ya:yb, xa:xb]
        sub = (slice(ya, yb), slice(xa, xb))
        if not _tint:
            ring45 = (cv2.dilate(full, np.ones((61, 61), np.uint8)) > 0) & (cv2.dilate(full, np.ones((5, 5), np.uint8)) == 0)
            dark = max(float((g[ring] < 100).mean()), float((g[ring45] < 100).mean()) * 0.8)       # a long hatched rim is only dark further out
            if dark < 0.08:
                continue
            # the rim must be hatching (many dark/light alternations), not a plain outline or a dark panel
            sp = ring & (g >= 100)
            if float((g[ring] >= 235).mean()) < 0.04:
                continue
            r9 = (cv2.dilate(full, np.ones((9, 9), np.uint8)) > 0) & (full == 0)
            if float((g[r9] < 120).mean()) >= 0.5:          # a crisp dark outline: the ordinary bubble pass owns it
                continue
        if protect is not None and protect[sub][full > 0].any():
            continue
        if only is not None:
            fm = np.zeros(gc.shape, bool); fm[sub] = full > 0
            if not any(float((fm & o_).sum()) >= 0.6 * float(fm.sum()) for o_ in only):
                continue
        r = max(4, int(0.05 * min(bw, bh)))
        core = cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        core_hi = cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r + 1, 4 * r + 1))) > 0
        e_ink = ink_hard[sub]
        if float((ge[sub][core_hi] >= 190).mean()) < 0.55:
            continue
        # lettering = thick ink pieces in and just round the oval (the English hatching is thin spikes at its rim)
        _slim = min(bw, bh) < 90
        clip = cv2.dilate(full, np.ones((2 * r + 1, 2 * r + 1), np.uint8) if not _slim else np.ones((2 * int(0.25 * bh) + 1, 2 * r + 1), np.uint8)) > 0
        _eint = _english_interior(ge[sub], full) if _tint else None
        ink_c = (e_ink & clip).astype(np.uint8) if not _tint else (e_ink & _eint).astype(np.uint8)       # a pale-tint bubble: keep the English page's ink whole, so a piece of its outline (which runs on outside the shape) can be told from a letter
        nn, ll, ss, _ = cv2.connectedComponentsWithStats(ink_c, connectivity=8)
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
            if float(dist_in[min(ccy, full.shape[0] - 1), min(ccx, full.shape[1] - 1)]) < 2.0 * r:       # near the rim: a letter stands free on white paper, a scrap of hatching does not
                _ys4 = slice(max(0, yk - 7), yk + hh + 7); _xs4 = slice(max(0, xk - 7), xk + ww + 7)
                _cm4 = (ll[_ys4, _xs4] == k).astype(np.uint8)
                _rg4 = (cv2.dilate(_cm4, np.ones((11, 11), np.uint8)) > 0) & (cv2.dilate(_cm4, np.ones((5, 5), np.uint8)) == 0) & (ll[_ys4, _xs4] == 0)
                _wf4 = float((ge[sub][_ys4, _xs4][_rg4] >= 200).mean()) if _rg4.any() else 1.0
                if os.environ.get("LT_CLIP"):
                    print("  RIMC", xk + xa, yk + ya, a_, round(_wf4, 2))
                if _wf4 < 0.6 and min(bw, bh) < 90:       # a very narrow oval: the lettering runs over the hatching on its own thin white edge
                    _rg4 = (cv2.dilate(_cm4, np.ones((7, 7), np.uint8)) > 0) & (cv2.dilate(_cm4, np.ones((3, 3), np.uint8)) == 0) & (ll[_ys4, _xs4] == 0)
                    _wf4 = float((ge[sub][_ys4, _xs4][_rg4] >= 170).mean()) if _rg4.any() else 1.0
                if _wf4 < 0.6:
                    continue
            di = float(dist_in[min(ccy, full.shape[0] - 1), min(ccx, full.shape[1] - 1)])
            if di < 0.9 * r and not _tint and not _slim:                # a piece that sits on the rim: only a solid letter-sized one is lettering, a spike is not
                if dtm < 1.9 and (max(hh, ww) >= 2.2 * min(hh, ww) or (a_ < 60 and max(hh, ww) >= 1.5 * min(hh, ww))):
                    continue
                if di < 0.2 * r and dtm < 2.4:
                    continue
            tm[ll == k] = True
            nseed += 1
        if nseed < 2:
            continue
        ys, xs = np.nonzero(tm)
        tb = (xs.min(), ys.min(), xs.max(), ys.max())
        pbx, pby = tb[2] - tb[0] + 1, tb[3] - tb[1] + 1
        if pbx < 0.12 * bw or pby < 0.06 * bh:
            continue
        soft = ((ge[sub] < 175) & (clip if not _tint else _eint)).astype(np.uint8)       # thin strokes (an I, a stop) are only mid-grey on the scan, so they are found with a softer cut
        n2, l2, s2, _ = cv2.connectedComponentsWithStats(soft, connectivity=8)
        grown_t = cv2.dilate(tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        for k in range(1, n2):
            a_ = int(s2[k, cv2.CC_STAT_AREA])
            if a_ < 8 or a_ > 900:
                continue
            wk, hk = int(s2[k, cv2.CC_STAT_WIDTH]), int(s2[k, cv2.CC_STAT_HEIGHT])
            cxk = s2[k, cv2.CC_STAT_LEFT] + wk / 2.0; cyk = s2[k, cv2.CC_STAT_TOP] + hk / 2.0
            _tol = 24 if _tint else 6
            if not _tint and a_ >= 12 and max(wk, hk) <= 1.6 * min(wk, hk) and a_ >= 0.6 * wk * hk and max(wk, hk) <= 16:      # a dot of "..." or a comma's dot on its own line: solid, round, standing free
                _sx5, _sy5 = int(s2[k, cv2.CC_STAT_LEFT]), int(s2[k, cv2.CC_STAT_TOP])
                _bx5 = ge[sub][max(0, _sy5 - 5):_sy5 + hk + 5, max(0, _sx5 - 5):_sx5 + wk + 5]
                if float((_bx5 >= 200).mean()) >= 0.45 and int(ge[sub][_sy5:_sy5 + hk, _sx5:_sx5 + wk].min()) < 90:
                    _tol = 32
            if not (tb[0] - 6 <= cxk <= tb[2] + 6 and tb[1] - _tol <= cyk <= tb[3] + _tol):
                continue
            if hk > 0.45 * bh or a_ < 0.22 * wk * hk:
                continue
            if not _tint and not _slim and float(dist_in[int(min(cyk, full.shape[0] - 1)), int(min(cxk, full.shape[1] - 1))]) < 0.25 * r:
                continue
            tm |= l2 == k
        if not _tint:                                             # the mark that closes a line (! , .) often stands right at the hatching: thin, but free, and set close behind the last letter
            _nt6, _lt6, _st6, _ = cv2.connectedComponentsWithStats(tm.astype(np.uint8), connectivity=8)
            _big6 = [_j for _j in range(1, _nt6) if _st6[_j, 4] >= 45 and _st6[_j, 3] >= 9]
            if len(_big6) >= 4:
                _mh6 = float(np.median([_st6[_j, 3] for _j in _big6]))
                _nh6, _lh6, _sh6, _ = cv2.connectedComponentsWithStats((e_ink & ~(cv2.dilate(tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8), connectivity=8)
                _add6 = []
                for _j in range(1, _nh6):
                    _x6, _y6, _w6, _h6, _a6 = [int(v) for v in _sh6[_j]]
                    if not (max(6, 0.02 * _mh6 * _mh6) <= _a6 <= 0.5 * _mh6 * _mh6) or _h6 > 1.15 * _mh6 or _w6 > 0.75 * _mh6:
                        continue
                    _q6 = (slice(max(0, _y6 - 4), _y6 + _h6 + 4), slice(max(0, _x6 - 4), _x6 + _w6 + 4))
                    _c6 = (_lh6[_q6] == _j).astype(np.uint8)
                    _r6 = (cv2.dilate(_c6, np.ones((7, 7), np.uint8)) > 0) & (cv2.dilate(_c6, np.ones((3, 3), np.uint8)) == 0)
                    if not _r6.any() or float((ge[sub][_q6][_r6] >= 190).mean()) < 0.8 or float(cv2.distanceTransform(np.pad(_c6, 1), cv2.DIST_L2, 3).max()) < 1.3:
                        continue
                    for _k6 in _big6:                             # close behind a letter of the same row that has nothing else behind it
                        _lx6, _ly6, _lw6, _lh = [int(v) for v in _st6[_k6][:4]]
                        if _lh >= 0.7 * _mh6 and -0.15 * _mh6 <= _x6 - _lx6 - _lw6 <= 0.45 * _mh6 and _y6 + _h6 >= _ly6 + 0.5 * _lh and _y6 >= _ly6 - 0.2 * _mh6 and _y6 + _h6 <= _ly6 + 1.35 * _lh \
                                and not any(_st6[_o6, 0] >= _x6 + _w6 / 2 and _st6[_o6, 0] <= _x6 + _w6 + 2.0 * _mh6 and abs(_st6[_o6, 1] - _ly6) < 0.6 * _mh6 for _o6 in _big6 if _o6 != _k6):
                            _add6.append(_j)
                            break
                for _j in list(_add6):                            # the point of the exclamation mark
                    _x6, _y6, _w6, _h6 = [int(v) for v in _sh6[_j][:4]]
                    for _o6 in range(1, _nh6):
                        if _o6 not in _add6 and 5 <= _sh6[_o6, 4] <= 0.12 * _mh6 * _mh6 and 0 <= _sh6[_o6, 1] - _y6 - _h6 + 1 <= 0.4 * _mh6 and abs(_sh6[_o6, 0] + _sh6[_o6, 2] / 2 - _x6 - _w6 / 2) <= 0.5 * _mh6:
                            _add6.append(_o6)
                if _add6:
                    tm |= np.isin(_lh6, _add6)
                    if os.environ.get("LT_CLIP"):
                        print("ENDMARK", os.environ.get("LT_PAGE"), [(int(_sh6[_j, 0]) + xa, int(_sh6[_j, 1]) + ya, *_sh6[_j, 2:5].tolist()) for _j in _add6])
        if not _tint:
            # a letter that touches the hatching is one piece with it in the scan: cut it free along the English oval's own white shape
            try:
                _we = ((ge[sub] >= 200) | (cv2.dilate(tm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)).astype(np.uint8)
                _we = cv2.morphologyEx(_we, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
                _nw, _lw4, _sw, _ = cv2.connectedComponentsWithStats(_we, connectivity=4)
                _iw = int(np.bincount(_lw4[tm], minlength=_nw)[1:].argmax()) + 1 if _nw > 1 else 0
                _cw, _ = cv2.findContours((_lw4 == _iw).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                _hu = np.zeros(full.shape, np.uint8); cv2.fillPoly(_hu, [cv2.convexHull(max(_cw, key=cv2.contourArea))], 1)
                _ntm, _ltm, _stm, _ = cv2.connectedComponentsWithStats(tm.astype(np.uint8), connectivity=8)
                _hs = [int(_stm[_j, 3]) for _j in range(1, _ntm) if _stm[_j, 4] >= 60]
                _mh4 = float(np.median(_hs)) if _hs else 0.0
                _ty, _tx = np.nonzero(tm); _t0, _t1, _u0, _u1 = _ty.min(), _ty.max(), _tx.min(), _tx.max()
                _marg = 1
                if _mh4 > 0:
                    _rem = (e_ink & (cv2.erode(np.pad(_hu, 1), np.ones((2 * _marg + 1,) * 2, np.uint8))[1:-1, 1:-1] > 0) & ~(cv2.dilate(tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8)
                    _nr, _lr, _sr, _ = cv2.connectedComponentsWithStats(_rem, connectivity=8)
                    for _j in range(1, _nr):
                        _rx, _ry, _rw, _rh, _ra = [int(v) for v in _sr[_j]]
                        if _ra >= 25 and _rh < 0.8 * _mh4 and _rw < 1.3 * _mh4 and _ra >= 0.3 * _rw * _rh:      # the other half of a letter cut in two by a pale spot in the scan
                            _hy0, _hy1 = max(0, _ry - int(0.7 * _mh4)), _ry + _rh + int(0.7 * _mh4)
                            _hp = tm[_hy0:_hy1, _rx:_rx + _rw]
                            _nl4, _ll4, _sl4, _ = cv2.connectedComponentsWithStats(tm[max(0, _ry - 40):_ry + _rh + 40, max(0, _rx - 40):_rx + _rw + 40].astype(np.uint8), connectivity=8)
                            _half = False
                            for _h4 in range(1, _nl4):
                                _hx, _hy = int(_sl4[_h4, 0]) + max(0, _rx - 40), int(_sl4[_h4, 1]) + max(0, _ry - 40)
                                _hw, _hh4 = int(_sl4[_h4, 2]), int(_sl4[_h4, 3])
                                if _hh4 < 0.8 * _mh4 and min(_hx + _hw, _rx + _rw) - max(_hx, _rx) >= 0.4 * min(_hw, _rw) and max(_hy + _hh4, _ry + _rh) - min(_hy, _ry) <= 1.35 * _mh4:
                                    _half = True
                            if _half:
                                tm[_ry:_ry + _rh, _rx:_rx + _rw] |= _lr[_ry:_ry + _rh, _rx:_rx + _rw] == _j
                                if os.environ.get("LT_CLIP"):
                                    print("  HALF", os.environ.get("LT_PAGE"), _rx + xa, _ry + ya, _rw, _rh, _ra)
                            continue
                        if _ra < 0.12 * _mh4 * _mh4 or not (0.6 * _mh4 <= _rh <= 1.45 * _mh4) or _rw > 2.2 * _mh4:
                            continue
                        if not (_t0 - 4 <= _ry + _rh / 2.0 <= _t1 + 4) or _rx > _u1 + 1.3 * _mh4 or _rx + _rw < _u0 - 1.3 * _mh4:
                            continue
                        _pc = (_lr[_ry:_ry + _rh, _rx:_rx + _rw] == _j).astype(np.uint8)
                        if float(cv2.distanceTransform(np.pad(_pc, 1), cv2.DIST_L2, 3).max()) < 1.9:
                            continue
                        # its own line of text must reach it: a neighbouring letter within a letter's width on the same row
                        _nbx = tm[max(0, _ry):_ry + _rh, max(0, _rx - int(0.9 * _mh4)):_rx + _rw + int(0.9 * _mh4)]
                        if int(_nbx.sum()) < 0.1 * _mh4 * _mh4:
                            continue
                        tm[_ry:_ry + _rh, _rx:_rx + _rw] |= _pc > 0
                        if os.environ.get("LT_CLIP"):
                            print("  FREED", os.environ.get("LT_PAGE"), _rx + xa, _ry + ya, _rw, _rh, _ra)
            except Exception as _e:  # noqa: BLE001
                if os.environ.get("LT_CLIP"):
                    print("  FREEERR", _e)
        # a scrap of hatching that stands apart from the lettering is not lettering: keep the main group(s) only
        _ng, _lg = cv2.connectedComponents(cv2.dilate(tm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))), connectivity=8)
        if _ng > 2:
            _szg = np.bincount(_lg[tm], minlength=_ng).astype(float); _szg[0] = 0
            for _g in range(1, _ng):
                if _szg[_g] < 0.12 * _szg.max():
                    _gy, _gx = np.nonzero(tm & (_lg == _g))
                    if float(np.median(dist_in[_gy, _gx])) < 3.0 * r:            # ... and it hugs the rim (a "..." in the middle stays)
                        tm[_gy, _gx] = False
        a0 = alpha[sub].astype(np.float32) * (cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        # fit: the colour oval's white is usually a little smaller than the English one (wider hatching), so the lettering is centred in the room there is and shrunk if it must be
        region = cv2.erode(full, np.ones((3, 3), np.uint8)) > 0
        dilw = cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        def _lay(plans_):
            a_out = a0.copy()
            if not plans_:
                return a_out
            for p_ in plans_:
                a_out[(cv2.dilate(p_["m"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & dilw] = 0.0
            for p_ in plans_:
                bd = (cv2.dilate(p_["m"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & dilw
                yy, xx = np.nonzero(bd)
                _put_patch(a_out, (a0 * bd)[yy.min():yy.max() + 1, xx.min():xx.max() + 1], yy.min(), xx.min(), p_["sc"], p_["cx"], p_["cy"], p_["dx"], p_["dy"])
            return a_out
        best = None
        for rr, gp in ((r, 5.0), (r + 4, 8.0), (r + 8, 11.0)):
            inner_fit = cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0
            try:
                pl = fit_blocks(tm, inner_fit, gap=gp, max_shift=min(40, int(0.2 * min(bw, bh))), **({"scales": (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.65, 0.60)} if _tint else {}))
            except Exception:  # noqa: BLE001
                pl = []
            cand = _lay(pl)
            lost = float(cand[~region].sum()) / max(1e-6, float(cand.sum()))
            if best is None or lost < best[0] - 1e-6:
                best = (lost, cand)
            if lost <= 0.004:
                break
        if best[0] > 0.004 and not dry and not _tint:              # letters would still be cut at the hatching: allow less margin and a little smaller, rather than lose any of them
            _nt8, _lt8, _st8, _ = cv2.connectedComponentsWithStats(tm.astype(np.uint8), connectivity=8)
            if os.environ.get("LT_CLIP"):
                print("  PIECES", os.environ.get("LT_PAGE"), [(_st8[_j].tolist(), round(float(np.median(dist_in[_lt8 == _j])), 1)) for _j in range(1, _nt8)][:60])
            _mh8 = float(np.median([_st8[_j, 3] for _j in range(1, _nt8) if _st8[_j, 4] >= 45] or [18]))
            _bad8 = [_j for _j in range(1, _nt8) if _st8[_j, 2] > 3.2 * _mh8 or (float(np.median(dist_in[_lt8 == _j])) < 1.0 and _st8[_j, 3] < 0.6 * _mh8 and not (_st8[_j, 4] <= 24 and max(_st8[_j, 2], _st8[_j, 3]) <= 7))]      # a stretch of outline or a scrap of hatching, not lettering
            if _bad8:
                tm = tm & ~np.isin(_lt8, _bad8)
                a0 = alpha[sub].astype(np.float32) * (cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                dilw = cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                best = None
                for rr, gp in ((r, 5.0), (r + 4, 8.0), (r + 8, 11.0)):
                    inner_fit = cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0
                    try:
                        pl = fit_blocks(tm, inner_fit, gap=gp, max_shift=min(40, int(0.2 * min(bw, bh))))
                    except Exception:  # noqa: BLE001
                        pl = []
                    cand = _lay(pl)
                    lost = float(cand[~region].sum()) / max(1e-6, float(cand.sum()))
                    if best is None or lost < best[0] - 1e-6:
                        best = (lost, cand)
                    if lost <= 0.004:
                        break
        if best[0] > 0.004 and not dry and not _tint:
            _yy8, _xx8 = np.nonzero(tm)
            _s8 = (slice(max(0, _yy8.min() - 2), _yy8.max() + 3), slice(max(0, _xx8.min() - 2), _xx8.max() + 3))
            for rr in (r, max(3, int(0.6 * r)), 3):
                inner_fit = (cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0).astype(np.uint8)
                _iy8, _ix8 = np.nonzero(full)
                _f8 = _fit_words((a0 * dilw)[_s8], inner_fit, (float(_ix8.mean()), float(_iy8.mean())), scales=(1.0, 0.95, 0.9, 0.86, 0.82, 0.78, 0.74, 0.70) + ((0.66, 0.62) if rr == 3 else ()))
                if _f8 is not None:
                    cand = np.zeros_like(a0)
                    cand[_f8[1]:_f8[1] + _f8[0].shape[0], _f8[2]:_f8[2] + _f8[0].shape[1]] = _f8[0]
                    if os.environ.get("LT_CLIP"):
                        print("  OVALFIT", os.environ.get("LT_PAGE"), (x0, y0, bw, bh), "cut before", round(best[0], 3), "margin", rr, "scale", _f8[3])
                    best = (0.0, cand)
                    break
        a = best[1]
        if os.environ.get("LT_DBGB"):
            print("  fit", (x0, y0, bw, bh), "lost", round(best[0], 4), "seeds", nseed, "tm", (tb[0] + xa, tb[1] + ya, pbx, pby))
        # whatever still falls outside the oval's white is not drawn (it would land on the hatching)
        if dry:
            fm = np.zeros(gc.shape, bool); fm[sub] = full > 0
            found.append(fm)
            continue
        a = a * cv2.erode(full, np.ones((3, 3), np.uint8)).astype(np.float32)
        region = cv2.erode(full, np.ones((3, 3), np.uint8)) > 0
        fill = np.asarray(_fillc, np.float32) if _fillc is not None else np.median(C[sub][(full > 0)], axis=0)
        cur = out[sub]
        if _tint:                                              # only the plain inside is repainted; the band next to the outline keeps the page's own pixels
            _core = cv2.erode(full, np.ones((9, 9), np.uint8)) > 0
            _pure = _core & (np.abs(C[sub].astype(np.int16) - fill.astype(np.int16)).max(axis=2) <= 24)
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
    dk0 = cv2.morphologyEx(dk0, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dk0, connectivity=4)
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
        # the English shape (a black bubble): filled, with light letters inside it
        efull = (lab[sub] == i).astype(np.uint8)
        cs2, _ = cv2.findContours(efull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ecn = max(cs2, key=cv2.contourArea)
        if cv2.contourArea(ecn) / max(1.0, cv2.contourArea(cv2.convexHull(ecn))) < 0.8:
            continue
        efull = np.zeros_like(efull); cv2.drawContours(efull, [ecn], -1, 1, -1)
        e_in = cv2.erode(efull, np.ones((9, 9), np.uint8)) > 0
        let = (g > 150) & e_in
        let = cv2.morphologyEx(let.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        nl, ll, sl_, _ = cv2.connectedComponentsWithStats(let.astype(np.uint8), connectivity=8)
        tm = np.zeros(let.shape, bool)
        nlet = 0
        for j in range(1, nl):
            if 12 <= sl_[j, cv2.CC_STAT_AREA] <= 5000 and sl_[j, cv2.CC_STAT_HEIGHT] <= 0.5 * h:
                tm |= ll == j
                nlet += 1
        if nlet < 3 or int(tm.sum()) < 250 or float(let.sum()) > 0.3 * float(e_in.sum()):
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
        _hole_ratio = float(_fill.sum()) / max(1.0, float(let.sum()))
        print('HOLERATIO', (x, y, w, h), round(_hole_ratio, 2)) if os.environ.get('LT_DBGB') else None
        if _hole_ratio > 1.3:
            continue                                                   # light OUTLINES round black lettering (black letters inside white halos): another pass copies those as they are
        print('SOLID', (x, y, w, h), round(_sol, 2)) if os.environ.get('LT_DBGB') else None
        if _sol < 2.4:
            continue                                                   # thin light strokes are the white outline round black lettering, not white lettering
        # the colour page: one flat dark colour over (most of) the same shape
        Cs = C[sub]
        core = cv2.erode(efull, np.ones((25, 25), np.uint8)) > 0
        if core.sum() < 400:
            continue
        med = np.median(Cs[core].reshape(-1, 3), axis=0)
        if 0.114 * med[0] + 0.587 * med[1] + 0.299 * med[2] > 95:
            continue
        near = (np.abs(Cs.astype(np.int16) - med.astype(np.int16)).max(axis=2) <= 16).astype(np.uint8)
        if float(near[core].mean()) < 0.9:
            continue                                                   # not flat: artwork
        near = cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        nn, ln, sn, _ = cv2.connectedComponentsWithStats(near, connectivity=4)
        ids = np.unique(ln[core]); ids = ids[ids > 0]
        if len(ids) == 0:
            continue
        j0 = max(ids, key=lambda q: int((ln[core] == q).sum()))
        fm = (ln == j0).astype(np.uint8)
        fm &= (cv2.dilate(efull, np.ones((41, 41), np.uint8)) > 0).astype(np.uint8)
        cs3, _ = cv2.findContours(fm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cn3 = max(cs3, key=cv2.contourArea)
        full = np.zeros_like(efull); cv2.drawContours(full, [cn3], -1, 1, -1)
        fa = int(full.sum())
        if fa < 0.6 * int(efull.sum()) or fa > 1.6 * int(efull.sum()):
            continue
        _ol = (cv2.dilate(full, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(full, np.ones((3, 3), np.uint8)) > 0)
        _dk_ol = float((gc[sub][_ol] < 60).mean())
        print('OUTLINE', (x, y, w, h), round(_dk_ol, 2)) if os.environ.get('LT_DBGB') else None
        if _dk_ol < 0.45:
            continue                                                   # a speech bubble has a dark outline round it
        _ring = (cv2.dilate(full, np.ones((19, 19), np.uint8)) > 0) & ~(cv2.dilate(full, np.ones((5, 5), np.uint8)) > 0)
        if float((np.abs(Cs[_ring].astype(np.int16) - med.astype(np.int16)).max(axis=1) <= 22).mean()) > 0.3:
            print('PANEL?') if False else None; continue                                                   # the same flat colour carries on outside the shape: a panel background, not a bubble
        _drawn = np.abs(out[sub].astype(np.int16) - Cs.astype(np.int16)).max(axis=2) > 14
        _wide = cv2.dilate(full, np.ones((7, 7), np.uint8)) > 0
        if int((_drawn & ~_wide).sum()) > 30:
            continue                                                   # something else was drawn round here
        _redo = bool((_drawn & _wide).any())
        print('DRAWNFRAC', (x, y, w, h), round(float((_drawn & _wide).sum()) / max(1, int(full.sum())), 4)) if os.environ.get('LT_DBGB') else None
        if skip_mask is not None and float(skip_mask[sub][full > 0].mean()) > 0.05:
            print('DARKSKIP', (x, y, w, h)) if os.environ.get('LT_DBGB') else None
            continue                                                   # another pass owns this shape (a caption box on a dark panel, say)
        ys_, xs_ = np.nonzero(tm)
        if (xs_.max() - xs_.min() + 1) > 0.95 * w or (ys_.max() - ys_.min() + 1) > 0.95 * h:
            continue
        a0 = np.clip((g.astype(np.float32) - 90.0) / 110.0, 0.0, 1.0) * (cv2.dilate(tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        dilw = cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        region = cv2.erode(full, np.ones((3, 3), np.uint8)) > 0
        bw_, bh_ = w, h

        def _lay(plans_):
            a_out = a0.copy()
            if not plans_:
                return a_out
            for p_ in plans_:
                a_out[(cv2.dilate(p_["m"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & dilw] = 0.0
            for p_ in plans_:
                bd = (cv2.dilate(p_["m"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & dilw
                yy, xx = np.nonzero(bd)
                _put_patch(a_out, (a0 * bd)[yy.min():yy.max() + 1, xx.min():xx.max() + 1], yy.min(), xx.min(), p_["sc"], p_["cx"], p_["cy"], p_["dx"], p_["dy"])
            return a_out
        best = None
        for rr, gp in ((7, 6.0), (11, 9.0), (15, 12.0)):
            inner_fit = cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0
            try:
                pl = fit_blocks(tm, inner_fit, gap=gp, max_shift=min(40, int(0.2 * min(bw_, bh_))), scales=(1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.65, 0.60))
            except Exception:  # noqa: BLE001
                pl = []
            cand_a = _lay(pl)
            lost = float(cand_a[~region].sum()) / max(1e-6, float(cand_a.sum()))
            if best is None or lost < best[0] - 1e-6:
                best = (lost, cand_a)
            if lost <= 0.004:
                break
        aa = best[1] * region
        cur = out[sub]
        if _redo:
            cur[region] = Cs[region]                                       # wipe what the normal pass half-lettered in there, then draw it properly
        fillc = med.astype(np.float32)
        cur[region] = (fillc[None, :] * (1.0 - aa[region][:, None]) + 255.0 * aa[region][:, None]).astype(np.uint8)
        out[sub] = cur
        done += 1
        if os.environ.get('LT_DBGB'):
            print('DARK', (x, y, w, h), 'redo', _redo, 'med', med, 'fa/ea', fa, int(efull.sum()), 'nlet', nlet)
    return done


def tint_bubbles(C: np.ndarray, E: np.ndarray, M: np.ndarray):
    """Speech bubbles painted in a flat PALE TINT (lavender / grey, not paper white). The normal pass only
    sees pure-white bubbles, so these were left empty. Finds flat pale regions that are enclosed by a dark
    outline and whose English counterpart is a white bubble with lettering. Returns [(mask, tint_bgr)]."""
    H, W = C.shape[:2]
    gc = cv2.cvtColor(C, cv2.COLOR_BGR2GRAY)
    mn = C.min(axis=2).astype(np.int16); mx = C.max(axis=2).astype(np.int16)
    cand = ((mn >= 205) & (mn < 244) & ((mx - mn) <= 30)).astype(np.uint8)
    blur = cv2.GaussianBlur(gc, (0, 0), 1.2).astype(np.float32)
    lap = cv2.Laplacian(blur, cv2.CV_32F)
    cand &= (np.abs(lap) < 1.6).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=4)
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
        # the bubble = this tint region plus the paper-white rim that often sits between it and the outline
        white = (mn >= 236).astype(np.uint8)
        grown = m | (cv2.dilate(m, np.ones((31, 31), np.uint8)) & white)
        grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts2, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt2 = max(cnts2, key=cv2.contourArea)
        full = np.zeros((H, W), np.uint8); cv2.drawContours(full, [cnt2], -1, 1, -1)
        if cv2.contourArea(cnt2) > 2.5 * cv2.contourArea(cnt):
            continue
        inner = cv2.erode(full, np.ones((9, 9), np.uint8)).astype(bool)
        if inner.sum() < 1200:
            continue
        med = np.median(C[m.astype(bool)].reshape(-1, 3), axis=0)
        mm = m.astype(bool) & cv2.erode(m, np.ones((9, 9), np.uint8)).astype(bool)
        if mm.sum() < 800 or (np.abs(C[mm].astype(np.int16) - med.astype(np.int16)).max(axis=1) <= 9).mean() < 0.93:
            continue
        # outline: the colour page's own, or (when the colour edit left none) the English page's crisp one
        ring = (cv2.dilate(full, np.ones((15, 15), np.uint8)) & (1 - cv2.erode(full, np.ones((3, 3), np.uint8)))).astype(bool)
        dark_c = float((gc[ring] < 120).mean()); dark_e = float((ge[ring] < 120).mean())
        if max(dark_c, dark_e) < 0.12:
            continue
        # English side: a white bubble with lettering, and its ink sits inside the shape
        ei = ge[inner]
        if (ei > 215).mean() < 0.55 or (ei < 110).mean() > 0.2:
            continue
        core = cv2.erode(full, np.ones((25, 25), np.uint8))
        if core.sum() < 600:
            continue
        ink = ((ge < 110) & (core > 0)).astype(np.uint8)
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        nk, _, stk, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        letters = [j for j in range(1, nk) if 15 <= stk[j][4] <= 3000 and stk[j][3] >= 7 and stk[j][2] <= 0.8 * w]
        if len(letters) < 3 or sum(int(stk[j][4]) for j in letters) < 250:
            continue
        out.append((full.astype(bool), med.astype(np.uint8)))
    return out


def composite(C: np.ndarray, E: np.ndarray, M: np.ndarray, **kw):
    """_composite_core plus the pale-tint bubble pass (bubbles painted in a flat pale tint rather than paper white)."""
    E, M = unsqueeze_spread(E, C, M)
    tb = []
    if not os.environ.get("LT_NOTINT"):
        try:
            tb = tint_bubbles(C, E, M)
        except Exception:  # noqa: BLE001
            tb = []
    if "text_hits" not in kw and not os.environ.get("LT_NO_TEXTFINDER"):
        kw["text_hits"] = text_hits_cached(C)
    out, report = _composite_core(C, E, M, tint_list=tb or None, **kw)
    if tb:
        out = out.copy()
        for mask, tint in tb:                              # white patches the colour edition left where it wiped the Japanese: back to the bubble's own tint
            inside = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            patch = inside & (out.min(axis=2) >= 246)
            patch = cv2.dilate(patch.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & inside & (out.min(axis=2) >= 232)
            out[patch] = tint
    if report.get("_psd") is not None:
        report["_psd"]["base"], report["_psd"]["layer"] = psd_match(report["_psd"]["base"], report["_psd"]["layer"], out)
    return out, report


def _composite_core(C: np.ndarray, E: np.ndarray, M: np.ndarray, *, white_thr=244, inset=4,
              margin_text=False, max_hole=0.5, max_iou=0.38, clean_japanese=True, free_text=False, reunite=True, ai=None, eguide=True, nudges=None, report_blocks=False, want_layers=False, auto_centre=False, dark_boxes=True, tint_panels=True, retype=None, tables=True, leftover_bits=True, centre_all=False, use_model=True, tint_list=None, text_hits=None):
    """Return (result_bgr, report_dict). C = colour page, E = English page, M maps E->C."""
    H, W = C.shape[:2]
    C_in = C                                   # the page exactly as it came in (for the optional hidden PSD layer)
    cleaned_pre = []
    if clean_japanese:                       # wipe leftover lettering in the colour bubbles first
        C, cleaned_pre = clean_bubbles(C, white_thr=white_thr, ai=ai)
    Ew = cv2.warpAffine(E, M, (W, H), flags=cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    ge = cv2.cvtColor(Ew, cv2.COLOR_BGR2GRAY)
    gc = cv2.cvtColor(C, cv2.COLOR_BGR2GRAY)

    ink_hard = ge < 110                                   # certain English ink
    c_ink = gc < 150                                      # colour-page ink (art lines, or leftover Japanese text)

    def same_drawing(region: np.ndarray) -> float:
        """Jaccard overlap of English ink and colour ink inside a region. The same artwork on both
        sides overlaps almost perfectly after registration; Japanese vs English lettering does not."""
        e, c = ink_hard & region, c_ink & region
        if e.sum() < 20 or c.sum() < 20:
            return 0.0
        return float((e & c).sum() / (e | c).sum())
    alpha = np.clip((230.0 - ge) / (230.0 - 60.0), 0, 1)  # soft text alpha from the English page

    n_lab, lab_ink, st_ink, _ = cv2.connectedComponentsWithStats(ink_hard.astype(np.uint8), connectivity=8)

    def crossing_ratio(full: np.ndarray, inner: np.ndarray) -> float:
        """Share of the English ink in this region that belongs to strokes continuing OUTSIDE the
        region (SFX lettering or linework crossing a white patch of artwork). Dialogue sits wholly
        inside its bubble, so it scores ~0."""
        ys, xs = np.nonzero(full)
        y0, y1, x0, x1 = max(0, ys.min() - 5), ys.max() + 6, max(0, xs.min() - 5), xs.max() + 6
        fd = cv2.dilate(full[y0:y1, x0:x1], np.ones((7, 7), np.uint8)) > 0
        ids = np.unique(lab_ink[y0:y1, x0:x1][inner[y0:y1, x0:x1] & ink_hard[y0:y1, x0:x1]])
        ids = ids[ids > 0]
        if not len(ids):
            return 0.0
        inside = np.bincount(lab_ink[y0:y1, x0:x1][fd].ravel(), minlength=n_lab)
        total = st_ink[ids, cv2.CC_STAT_AREA].astype(np.int64)
        small = total < 12000          # ignore bubble outlines / art networks glued to big linework
        if not small.any():
            return 0.0
        ids, total = ids[small], total[small]
        return float(np.clip(total - inside[ids], 0, None).sum() / max(1, total.sum()))

    def foreign_ink(full: np.ndarray, inner: np.ndarray) -> np.ndarray:
        """English ink inside the region that belongs to strokes continuing outside it: the English
        bubble's own border (when it is smaller than the colour bubble) or artwork lines. Never text."""
        ys, xs = np.nonzero(full)
        y0, y1, x0, x1 = max(0, ys.min() - 5), ys.max() + 6, max(0, xs.min() - 5), xs.max() + 6
        sl = (slice(y0, y1), slice(x0, x1))
        fd = cv2.dilate(full[sl], np.ones((7, 7), np.uint8)) > 0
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
            bad[sl] = cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0    # also remove the anti-aliased halo
        return bad

    e_cands = _bubble_candidates(Ew, 235, packed=True)               # white interiors on the English page
    e_union = np.zeros((H, W), bool)
    dark_near = cv2.dilate((ge < 80).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    e_good = _Packed(H, W)                               # English regions that really are bubbles / boxes
    e_bubble_union = np.zeros((H, W), bool)
    for _c, _q in zip(e_cands, e_cands._it):
        _m = _c[0]
        e_union |= _m > 0
        bx, by, bw_, bh_ = cv2.boundingRect(_m)
        sub = _m[by:by + bh_, bx:bx + bw_]
        edge = (sub > 0) & ~(cv2.erode(sub, np.ones((3, 3), np.uint8)) > 0)
        if edge.any() and float(dark_near[by:by + bh_, bx:bx + bw_][edge].mean()) >= 0.85:
            e_good._it.append(_q)
            e_bubble_union |= _m > 0

    out = C.copy()
    base_out = out.copy() if want_layers else None      # same page, but never receives lettering (for PSD)
    covered = np.zeros((H, W), bool)
    accepted, skipped, clipped = [], [], []
    accepted_fills, leftover_n = [], 0
    art_text = []                                 # white patches that are artwork with lettering on it: left exactly as the colour page has them
    accepted_text_masks = []                      # colour regions that received English lettering
    text_layer = np.zeros((H, W), np.float32)     # every lettering pixel that was painted (for hand adjustments)
    k = np.ones((2 * inset + 1, 2 * inset + 1), np.uint8)

    # Coloured lettering (a red sound effect in a white spike) cuts the white shape into slivers, so the bubble is never seen as one piece.
    # For detection only, small saturated marks wholly ringed by white count as white; the fill then wipes them like any other lettering.
    C_det = C
    _hsv = cv2.cvtColor(C, cv2.COLOR_BGR2HSV)
    _sat = ((_hsv[..., 1] > 90) & (_hsv[..., 2] > 90)).astype(np.uint8)
    _nn, _ll, _ss, _ = cv2.connectedComponentsWithStats(_sat, connectivity=8)
    _wh = _white(C, white_thr) > 0
    _fix = np.zeros((H, W), bool)
    for _i in range(1, _nn):
        if not (8 <= _ss[_i, cv2.CC_STAT_AREA] <= 2500 and max(_ss[_i, cv2.CC_STAT_WIDTH], _ss[_i, cv2.CC_STAT_HEIGHT]) <= 120):
            continue
        _x, _y, _w, _h = _ss[_i, 0], _ss[_i, 1], _ss[_i, 2], _ss[_i, 3]
        _sl = (slice(max(0, _y - 8), _y + _h + 8), slice(max(0, _x - 8), _x + _w + 8))
        _m = (_ll[_sl] == _i).astype(np.uint8)
        _ring = (cv2.dilate(_m, np.ones((9, 9), np.uint8)) > 0) & (_m == 0)
        if _ring.sum() and float(_wh[_sl][_ring].mean()) >= 0.3:
            _fix[_sl] |= (cv2.dilate(_m, np.ones((5, 5), np.uint8)) > 0)
    if _fix.any():
        C_det = C.copy()
        C_det[_fix] = 255
    _white_C = None
    _near_hard = None
    covered_keep = np.zeros((H, W), bool)
    _e_union_d = None
    fit_zone = np.zeros((H, W), bool)        # bubbles whose lettering was fitted and centred by fit_blocks (the later centring pass leaves those alone)
    slid_old = np.zeros((H, W), bool)        # where lettering stood before it was slid / shrunk to fit its bubble (later passes must not paint the English original there again)
    c_cands = _bubble_candidates(C, white_thr)
    _merged_ids = set()
    if _fix.any():            # use the "lettering counted as white" shapes only where they join two or more slivers of one white shape
        _fixed_c = _bubble_candidates(C_det, white_thr)
        _rawlab = np.zeros((H, W), np.int32)
        for _i, _c in enumerate(c_cands):
            _rawlab[_c[0] > 0] = _i + 1
        _ra = np.bincount(_rawlab.ravel(), minlength=len(c_cands) + 1)
        _keep = [True] * len(c_cands)
        _extra = []
        for _f in _fixed_c:
            _bx, _by, _bw, _bh = cv2.boundingRect(_f[0])
            _crop = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
            _ov = np.bincount(_rawlab[_crop][_f[0][_crop] > 0], minlength=len(c_cands) + 1)
            _idx = [i for i in range(len(c_cands)) if _ra[i + 1] >= 200 and _ov[i + 1] >= 0.5 * _ra[i + 1]]
            if len(_idx) == 1:       # one white shape whose outline coloured lettering runs into: take the shape with the lettering counted as white
                _raw_m = c_cands[_idx[0]][0]
                _ex = (_f[0][_crop] > 0) & ~(_raw_m[_crop] > 0)
                _nex = int(_ex.sum())
                if _nex >= 600 and int((_ex & _fix[_crop]).sum()) >= 0.6 * _nex and _f[2] <= 1.25 * c_cands[_idx[0]][2]:
                    _idx = _idx + [-1]
            if len(_idx) >= 2:
                _idx = [i for i in _idx if i >= 0]
                _extra.append(_f)
                _merged_ids.add(id(_f[0]))
                for i in _idx:
                    _keep[i] = False
        c_cands = [c_ for c_, k_ in zip(c_cands, _keep) if k_] + _extra
        _fixed_c = _rawlab = _raw_m = _f = None               # (not needed again: gives their memory back)
    # A small rectangular sign / caption box whose handwriting touches its border is not one closed white shape: the strokes cut notches into it,
    # so the lettering would stay. Take the box's convex hull instead when the notches are full of ink.
    _solid = []
    _boxed = set()
    for _c in c_cands:
        _m = _c[0]
        _a = int(_c[2])
        if 800 <= _a <= 4000:
            _bx, _by, _bw, _bh = cv2.boundingRect(_m)
            if _bw > 90 or _bh > 60:
                _solid.append(_c)
                continue
            _sl = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
            _cnts, _ = cv2.findContours(_m[_sl], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if _cnts:
                _hull = cv2.convexHull(max(_cnts, key=cv2.contourArea))
                _hm = np.zeros((_bh, _bw), np.uint8)
                cv2.fillPoly(_hm, [_hull], 1)
                _ha = int(_hm.sum())
                if _ha >= 0.7 * _bw * _bh and _a < 0.85 * _ha:
                    _extra = (_hm > 0) & (_m[_sl] == 0)
                    if float((gc[_sl][_extra] < 150).mean()) >= 0.25:
                        _full = np.zeros_like(_m)
                        _full[_sl] = _hm
                        _c = (_full, _c[1], _ha) + tuple(_c[3:])
                        _boxed.add(id(_full))
        _solid.append(_c)
    c_cands = _solid
    # A small round bubble whose lettering touches the outline: the glyph is cut out of the white shape as a notch (not a closed hole), so the fill would leave it.
    # Take the convex hull when what it adds is dark ink (the glyph), a small bit of the shape.
    _nc = []
    for _c in c_cands:
        try:
            _m = _c[0]; _a = int(_c[2])
            if 600 <= _a <= 12000 and id(_m) not in _boxed:
                _bx, _by, _bw, _bh = cv2.boundingRect(_m)
                _sl = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
                _cn, _ = cv2.findContours(_m[_sl], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if _cn:
                    _hm = np.zeros((_bh, _bw), np.uint8)
                    cv2.fillPoly(_hm, [cv2.convexHull(max(_cn, key=cv2.contourArea))], 1)
                    _ha = int(_hm.sum())
                    _ex = (_hm > 0) & (_m[_sl] == 0)
                    _ne = int(_ex.sum())
                    _chx = (C[_sl].max(axis=2).astype(np.int16) - C[_sl].min(axis=2).astype(np.int16))
                    _exin = _ex & (cv2.erode(np.pad(_hm, 4), np.ones((9, 9), np.uint8))[4:-4, 4:-4] > 0)
                    if int(_exin.sum()) >= 0.65 * _ne and 40 <= _ne <= 0.2 * _ha and _ha <= 1.25 * _a and float((gc[_sl][_ex] < 150).mean()) >= 0.4 and float((_chx[_ex] > 40).mean()) < 0.08 and float((gc[_sl][_ex] >= 244).mean()) < 0.35:
                        _fl = np.zeros_like(_m); _fl[_sl] = _hm
                        _c = (_fl, _c[1], _ha) + tuple(_c[3:])
        except Exception:  # noqa: BLE001
            pass
        _nc.append(_c)
    c_cands = _nc
    try:
        _burst_masks = burst_bubbles(out, C, ge, gc, ink_hard, alpha, st_ink, lab_ink, n_lab, dry=True)
    except Exception as exc_:  # noqa: BLE001
        print("  (soft-edged bubbles scan skipped:", exc_, ")")
        _burst_masks = []
    _dents = []
    _nout = []; _leave = []; _nolet = set(); _used_ids = set()            # English letters already placed in a bubble

    def _shp_full(sl_, shp_, H_, W_):
        r_ = np.zeros((H_, W_), np.uint8); r_[sl_] = shp_
        return r_
    for full, carea, farea in c_cands:
        if _burst_masks and any(float(((full > 0) & _bm).sum()) >= 0.5 * float((full > 0).sum()) for _bm in _burst_masks):
            continue          # a soft-edged (hatched) oval: handled by its own pass at the end
        try:
            _bx, _by, _bw, _bh = cv2.boundingRect(full)
            if 1500 < farea < 90000 and id(full) not in _boxed and not (_bw >= 380 and 50 <= _bh <= 100):
                _small_sign = _bw <= 260 and _bh <= 160 and farea < 30000
                _sl = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
                _fs = (full[_sl] > 0).astype(np.uint8)
                _cn, _ = cv2.findContours(_fs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                _hl = np.zeros(_fs.shape, np.uint8); cv2.fillPoly(_hl, [cv2.convexHull(max(_cn, key=cv2.contourArea))], 1)
                _ha7 = int(_hl.sum()); _ad = (_hl > 0) & (_fs == 0)
                if ((_small_sign and _ha7 >= 0.85 * _bw * _bh) or (farea >= 0.8 * _ha7 and farea >= 9000)) and (0.03 if _small_sign else 0.006) * farea < int(_ad.sum()) <= 0.6 * farea:
                    _c7 = C_in[_sl]; _g7 = cv2.cvtColor(_c7, cv2.COLOR_BGR2GRAY); _ch7 = _c7.max(axis=2).astype(np.int16) - _c7.min(axis=2)
                    _dk7 = ((_g7 < 130) & (_ch7 < 60)).astype(np.uint8)
                    _n7, _l7, _s7, _ = cv2.connectedComponentsWithStats(_dk7, connectivity=8)
                    _gl7 = np.zeros(_fs.shape, bool); _k7 = 0
                    for _i in range(1, _n7):
                        if 12 <= _s7[_i, 4] <= 900 and max(_s7[_i, 2], _s7[_i, 3]) <= 60:
                            _gl7 |= _l7 == _i; _k7 += 1
                    _gl7 = cv2.dilate(_gl7.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    if _k7 >= 4 and float((_gl7 | (_g7 >= 225))[_ad].mean()) >= (0.85 if _small_sign and _ha7 >= 0.85 * _bw * _bh else 0.88):
                        full = full.copy(); full[_sl] = _hl
                        farea = _ha7; _sign = True
                        if os.environ.get("LT_CLIP"):
                            print("SIGN", os.environ.get("LT_PAGE"), (_bx, _by, _bw, _bh), _k7)
        except Exception as _e:  # noqa: BLE001
            if os.environ.get("LT_CLIP"):
                print("SIGNERR", _e)
        try:
            # coloured lettering (an orange / red / blue sound effect) that touches the bubble's black outline leaves a dent in the white shape: the dent belongs to the bubble
            if 1200 < farea < 60000 and id(full) not in _boxed:
                _bx, _by, _bw, _bh = cv2.boundingRect(full)
                _P = 30
                _sl = (slice(max(0, _by - _P), min(H, _by + _bh + _P)), slice(max(0, _bx - _P), min(W, _bx + _bw + _P)))
                _fs = (full[_sl] > 0).astype(np.uint8)
                _cs7 = C_in[_sl].astype(np.int16); _mx7 = _cs7.max(axis=2); _cc = _mx7 - _cs7.min(axis=2)
                _satp = (_cc >= 55) & (_mx7 < 252)
                if int((_satp & (cv2.dilate(_fs, np.ones((9, 9), np.uint8)) > 0)).sum()) >= 60:
                    _wall = (_mx7 < 110) & (_cc < 45)                      # the black outline
                    _pas = cv2.morphologyEx((~_wall).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                    _np7, _lp7 = cv2.connectedComponents(_pas, connectivity=4)
                    _cnt7 = np.bincount(_lp7[_fs > 0], minlength=_np7); _cnt7[0] = 0
                    _shp = (_lp7 == int(_cnt7.argmax())).astype(np.uint8)
                    _cn, _ = cv2.findContours(_shp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    _cq = max(_cn, key=cv2.contourArea)
                    _shp[:] = 0; cv2.drawContours(_shp, [_cq], -1, 1, -1)
                    _ar7 = int(_shp.sum())
                    _hul = max(1.0, cv2.contourArea(cv2.convexHull(_cq)))
                    _rg7 = (cv2.dilate(_shp, np.ones((9, 9), np.uint8)) > 0) & (_shp == 0)
                    _new7 = (_shp > 0) & (_fs == 0)
                    _edge7 = _shp[0].any() or _shp[-1].any() or _shp[:, 0].any() or _shp[:, -1].any()
                    _wht7 = _cs7.min(axis=2) >= 225
                    if os.environ.get("LT_CLIP"):
                        print("DENTTRY", os.environ.get("LT_PAGE"), (_bx, _by, _bw, _bh), farea, _ar7, _edge7, round(_ar7 / _hul, 2), round(float((_mx7[_rg7] < 130).mean()), 2), round(float((_wht7 | (cv2.dilate(_satp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))[_new7].mean()), 2) if _new7.any() else None, round(float(_wht7[_shp > 0].mean()), 2))
                    if (not _edge7) and 1.04 * farea < _ar7 <= (4.5 if farea < 4000 else 3.0) * farea and _ar7 / _hul >= 0.72 and not (_bw >= 380 and 50 <= _bh <= 100) and float((_mx7[_rg7] < 130).mean()) >= 0.6 \
                            and float((_wht7 | (cv2.dilate(((_cc >= 35) & (_mx7 < 252)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))[_new7].mean()) >= 0.8 and float(_wht7[_shp > 0].mean()) >= 0.5:
                        _e8 = (ink_hard[_sl] & (cv2.dilate(_shp, np.ones((15, 15), np.uint8)) > 0)).astype(np.uint8)
                        _n8, _l8, _s8, _ = cv2.connectedComponentsWithStats(_e8, connectivity=8)
                        _nl8 = 0
                        for _j8 in range(1, _n8):
                            _w8, _h8, _a8 = int(_s8[_j8, 2]), int(_s8[_j8, 3]), int(_s8[_j8, 4])
                            if 1200 <= _a8 <= 14000 and _a8 >= 0.15 * _w8 * _h8:      # joined-up heavy lettering is one big piece
                                _c8 = (_l8[_s8[_j8, 1]:_s8[_j8, 1] + _h8, _s8[_j8, 0]:_s8[_j8, 0] + _w8] == _j8).astype(np.uint8)
                                if float(cv2.distanceTransform(np.pad(_c8, 1), cv2.DIST_L2, 3).max()) >= 4.0:
                                    _nl8 += 2
                                    continue
                            if _h8 >= 14 and _w8 >= 6 and 60 <= _a8 <= 6000 and max(_w8, _h8) <= 130 and _a8 >= 0.15 * _w8 * _h8:
                                _c8 = (_l8[_s8[_j8, 1]:_s8[_j8, 1] + _h8, _s8[_j8, 0]:_s8[_j8, 0] + _w8] == _j8).astype(np.uint8)
                                if float(cv2.distanceTransform(np.pad(_c8, 1), cv2.DIST_L2, 3).max()) >= 1.9:
                                    _nl8 += 1
                        _rim8 = (_shp > 0) & ~(cv2.erode(np.pad(_shp, 1), np.ones((7, 7), np.uint8))[1:-1, 1:-1] > 0)
                        if _rim8.any() and float((cv2.dilate(_satp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[_rim8].mean()) > 0.38:
                            _nl8 = 0                                  # the colour runs along the edge (a bloodshot eye), it is not lettering in the middle
                        if os.environ.get("LT_CLIP"):
                            print("RIM8", os.environ.get("LT_PAGE"), (_bx, _by, _bw, _bh), round(float((cv2.dilate(_satp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[_rim8].mean()), 2), _nl8)
                        if _nl8 < 2:
                            raise ValueError("no lettering on the English side")
                        _dents.append(_shp_full(_sl, _shp, H, W))
                        full = np.zeros_like(full); full[_sl] = _shp
                        farea = _ar7
                        carea = int(((_shp > 0) & _wht7).sum())
                        if os.environ.get("LT_CLIP"):
                            print("DENT", os.environ.get("LT_PAGE"), (_bx, _by, _bw, _bh), _ar7)
        except Exception as _e:  # noqa: BLE001
            if os.environ.get("LT_CLIP"):
                print("DENTERR", _e)
        ys, xs = np.nonzero(full)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        info = {"bbox": [int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)]}
        hole = 1.0 - carea / farea
        inner = cv2.erode(full, k) > 0
        if inner.sum() < 200:
            continue
        e_ink = ink_hard & inner
        n_ink = int(e_ink.sum())
        e_white = float((ge[inner] >= 190).mean())
        agree = same_drawing(inner)
        info.update(hole=round(hole, 3), e_ink=n_ink, e_white=round(e_white, 2), agree=round(agree, 2))

        if hole > max_hole:
            skipped.append({**info, "why": "too many non-white pixels (art, not a bubble)"})
            continue
        _inside_en = n_ink >= 200 and (ink_hard & inner & e_union).sum() >= 0.8 * n_ink    # English lettered box lies wholly inside this bigger colour box
        if e_white < (0.4 if id(full) in _boxed else 0.55) and not _inside_en:
            skipped.append({**info, "why": "English page has no open bubble here"})
            continue
        if int(full.sum()) > 60000:       # a huge, ragged white region is lettering's white halo spread over artwork (e.g. a menu list over a drawing), not a bubble
            _cs, _ = cv2.findContours(full.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if _cs:
                _cnt = max(_cs, key=cv2.contourArea)
                _sol = float(full.sum()) / max(1.0, cv2.contourArea(cv2.convexHull(_cnt)))
                _rg4 = (cv2.dilate(full, np.ones((9, 9), np.uint8)) > 0) & (full == 0)
                _rd4 = float((gc[_rg4] < 120).mean()) if _rg4.any() else 0.0
                if os.environ.get("LT_CLIP"):
                    print("IRREG", os.environ.get("LT_PAGE"), info["bbox"], "sol", round(_sol, 2), "rd", round(_rd4, 2), "ew", round(e_white, 2), "ink", n_ink, "hole", round(hole, 3), "area", int(full.sum()))
                if _sol < 0.6 and not (_rd4 >= 0.6 and e_white >= (0.8 if _rd4 < 0.75 or _sol < 0.5 else 0.75) and n_ink >= 200 and hole < 0.03):
                    skipped.append({**info, "why": "large irregular white region (lettering halo on artwork, left for you)"})
                    art_text.append(full)
                    continue
        ring4 = (cv2.dilate(full, np.ones((9, 9), np.uint8)) > 0) & (full == 0)
        ring_dark = float((gc[ring4] < 120).mean()) if ring4.any() else 0.0
        info["outline"] = round(ring_dark, 2)
        if ring_dark < 0.35 and hole > 0.3 and int(full.sum()) < 4000 and int(full.sum()) >= 300 and e_white < 0.65 and agree < 0.15:
            skipped.append({**info, "why": "small sign box with handwriting across its border (left for you)"})
            art_text.append(full); continue
        _glow_ok = (id(full) in _merged_ids and hole < 0.1 and 100 <= n_ink < 3500 and e_white >= 0.7 and 600 < int(full.sum()) < 30000 and ring_dark >= 0.12)
        if ring_dark < 0.6 and id(full) in _merged_ids and not _glow_ok:
            # this white shape only exists because coloured lettering was counted as white: a real bubble has a solid dark outline,
            # a gap of sky / cloud with a sound effect on it does not (left for you)
            skipped.append({**info, "why": "white gap in the artwork with coloured lettering on it (left for you)"})
            art_text.append(full)
            continue
        if ring_dark < 0.10:
            skipped.append({**info, "why": "no dark outline around it (cloud / white artwork)"})
            continue
        if hole >= 0.08:                  # Japanese glyphs still inside a small white shape on a dark panel = lettering's halo, not a bubble
            _wide = (cv2.dilate(full, np.ones((31, 31), np.uint8)) > 0) & (cv2.dilate(full, np.ones((13, 13), np.uint8)) == 0)
            if _wide.any() and float((gc[_wide] < 110).mean()) >= 0.7 and int(full.sum()) < 40000:
                skipped.append({**info, "why": "outlined Japanese lettering on a dark panel (left for you)"})
                art_text.append(full)
                continue
        if not _glow_ok and ring_dark < 0.4 and int(full.sum()) > 8000 and (float(((gc[ring4] >= 150) & (gc[ring4] < 244)).mean()) >= 0.5 or 0 < n_ink < 600):
            skipped.append({**info, "why": "big pale area with only a faint outline (sky / gradient panel, not a bubble; left for you)"})
            art_text.append(full)
            continue
        if _inside_en and e_white < 0.65 and ring_dark < 0.6 and hole > 0.0 and int(full.sum()) < 40000 and id(full) not in _boxed:
            skipped.append({**info, "why": "English side is mostly lettering/art and the patch has only a weak outline (text on artwork, left for you)"})
            art_text.append(full)
            continue
        if e_white < 0.62 and ring_dark < 0.6 and not _inside_en and id(full) not in _boxed:
            skipped.append({**info, "why": "English side is mostly lettering/art and the patch has only a weak outline (text on artwork, left for you)"})
            art_text.append(full)
            continue
        # English strokes that continue beyond this white patch mean it is not a lettered bubble
        # (e.g. a white cloud under big SFX lettering, or a white glove crossed by linework).
        cross = crossing_ratio(full, inner) if n_ink >= 20 else 0.0
        info["cross"] = round(cross, 2)
        if cross >= 0.2 and n_ink < 400 and ring_dark < 0.5 and int(full.sum()) < 6000:
            skipped.append({**info, "why": "small pale patch with a weak outline whose English strokes run on outside it (a bit of sound-effect lettering, left for you)"})
            continue
        _bx, _by, _bw, _bh = cv2.boundingRect(full)
        _rect_ok = bool(ring_dark >= 0.7 and e_white >= 0.85 and hole < 0.01 and cross < 0.5 and 200 <= n_ink <= 4000
                        and int(full.sum()) >= 0.93 * _bw * _bh and 3000 < int(full.sum()) < 60000)       # a plain white caption rectangle with a solid outline: its border is what 'crosses'
        _spike_ok = (cross < 0.35 and ring_dark >= 0.6 and e_white >= 0.8 and hole < 0.03 and agree < 0.1 and 300 <= n_ink <= 4500 and 6000 < int(full.sum()) < 120000)       # a spiky speech shape with a firm outline whose English lettering is a little bigger than the colour shape (staggered letters touch its edge): the fit step shrinks / centres it
        if (cross >= 0.25 or (cross >= 0.15 and ring_dark < 0.5)) and not _rect_ok and not _spike_ok:
            skipped.append({**info, "why": "English strokes continue outside this region (SFX lettering / artwork)"})
            continue
        _oval_ok = (agree < 0.5 and e_white >= 0.9 and hole < 0.03 and 150 <= n_ink <= 1500 and 2000 < int(full.sum()) < 25000 and cross < 0.1)       # a small well-formed white oval whose strokes only brush the face / hair linework
        if agree >= max_iou and not _oval_ok:
            skipped.append({**info, "why": "English ink matches colour linework (artwork)"})
            continue
        _blank_en = False
        if n_ink < 20 and hole > 0.002 and not _blank_en:
            skipped.append({**info, "why": "colour bubble has content but English side is empty"})
            continue

        if n_ink >= 1 and not any(_dd is not None and float((_dd > 0)[full > 0].mean()) > 0.95 for _dd in _dents):
            try:
                _bx, _by, _bw, _bh = info["bbox"]
                _slq = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
                _idq = np.unique(lab_ink[_slq][inner[_slq] & ink_hard[_slq]]); _idq = _idq[_idq > 0]
                _lq, _dq, _hq, _tq, _sq9 = 0, 0, 0, 0, 0
                _pd9, _pl9 = [], []
                _cq0, _ = cv2.findContours((full[_slq] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                _neat = ring_dark >= 0.4 and int((full > 0).sum()) < 20000 and float((full > 0).sum()) >= 0.88 * cv2.contourArea(cv2.convexHull(max(_cq0, key=cv2.contourArea)))
                for _q in _idq[np.argsort(-st_ink[_idq, cv2.CC_STAT_AREA])][:400]:
                    _x9, _y9, _w9, _h9, _a9 = [int(v) for v in st_ink[_q][:5]]
                    if _a9 < 18:
                        break
                    if max(_w9, _h9) > 400 or _a9 > 40000:
                        continue
                    if float((inner[_y9:_y9 + _h9, _x9:_x9 + _w9] & (lab_ink[_y9:_y9 + _h9, _x9:_x9 + _w9] == _q)).sum()) < 0.5 * _a9:
                        continue                                      # mostly outside: a neighbour's lettering, a sound effect or linework running through
                    _sq = (slice(max(0, _y9 - 6), _y9 + _h9 + 6), slice(max(0, _x9 - 6), _x9 + _w9 + 6))
                    _cq9 = (lab_ink[_sq] == _q).astype(np.uint8)
                    _d9 = float(cv2.distanceTransform(np.pad(_cq9, 1), cv2.DIST_L2, 3).max())
                    if _d9 >= 5.0 and _a9 >= 900 and _a9 >= 0.12 * _w9 * _h9:
                        _hq += 1                                      # heavy sound-effect lettering
                        break
                    if _neat and _h9 >= 11 and 5 <= _w9 <= 60 and _h9 <= 60 and 25 <= _a9 and _d9 >= 1.2:
                        _tq += 1                                      # thin lettering in a small neat bubble
                    if max(_w9, _h9) > 150 or _d9 < 1.7:
                        continue
                    if _w9 >= 10 and 3 <= _h9 <= 10 and _a9 >= 0.6 * _w9 * _h9:
                        _sq9 += 1                                     # a dash
                        _pd9.append((_x9, _y9, _w9, _h9))
                    _rq9 = (cv2.dilate(_cq9, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(_cq9, np.ones((5, 5), np.uint8)) == 0) & (lab_ink[_sq] == 0)
                    if _rq9.any() and float((ge[_sq][_rq9] >= 190).mean()) < 0.75:
                        continue
                    if _h9 >= 11 and _a9 >= 45 and max(_w9, _h9) <= 7.5 * min(_w9, _h9) and _h9 >= 0.5 * _w9:
                        _lq += 1
                        _pl9.append((_x9, _y9, _w9, _h9))
                    elif max(_w9, _h9) <= 1.7 * min(_w9, _h9) and _d9 >= 2.3:
                        _dq += 1
                    if _lq >= 2:
                        break
                if not _hq and cross >= 0.15 and _lq and not _neat and max([int(st_ink[_q, 4]) for _q in _idq if float((lab_ink[_slq] == _q)[inner[_slq]].sum()) >= 0.5 * st_ink[_q, 4]] or [0]) < 150:
                    _lq = _dq = _tq = 0                       # screentone crumbs inside a big sound effect that runs across
                if not (_hq or _lq >= 2 or (_lq >= 1 and _dq >= 1) or (_lq == 0 and 2 <= _dq <= 6) or _tq >= 2 or any(abs(_d[1] + _d[3] / 2 - _l[1] - _l[3] / 2) <= 0.6 * _l[3] and _d[0] < _l[0] + _l[2] + 1.5 * _l[3] and _l[0] < _d[0] + _d[2] + 1.5 * _l[3] for _d in _pd9 for _l in _pl9)):
                    if os.environ.get("LT_CLIP"):
                        print("NOLETTER", os.environ.get("LT_PAGE"), info["bbox"], n_ink, _lq, _dq)
                    skipped.append({**info, "why": "no lettering on the English side (artwork)"})
                    art_text.append(full); _leave.append(full); _nolet.add(id(full))
                    continue
            except Exception as _e:  # noqa: BLE001
                if os.environ.get("LT_CLIP"):
                    print("NLERR", _e)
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
            # grey screentone / dust from the English ARTWORK that happens to lie inside this (bigger) colour bubble: specks outside every English bubble are not lettering
            if n_ink >= 20 and hole < 0.1:
                _bx0, _by0, _bw0, _bh0 = info["bbox"]
                _sl0 = (slice(max(0, _by0 - 30), min(H, _by0 + _bh0 + 30)), slice(max(0, _bx0 - 30), min(W, _bx0 + _bw0 + 30)))
                if _e_union_d is None:
                    _e_union_d = cv2.dilate(e_union.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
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
                        _noise_mask[_sl0] = cv2.dilate(np.isin(_lab0, _ids0[_nz0]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        except Exception:  # noqa: BLE001
            _noise_mask = None
        try:
            # the colour page's artwork can overlap the edge of this bubble where the English bubble was wider (a spike, a character in front): letters that would run into it are
            # clipped. Slide the bubble's lettering sideways (the smallest move that fits) so every letter stays whole inside the visible bubble.
            _jp_in = 0.1 <= hole < 0.4 and ring_dark >= 0.45 and cross < 0.15 and n_ink >= 100
            if n_ink >= 20 and (hole < 0.1 or _jp_in) and ring_dark >= 0.45:
                _inm = inner & ink_hard
                _ids2 = np.unique(lab_ink[_inm]); _ids2 = _ids2[_ids2 > 0]
                if len(_ids2):
                    _tot2 = st_ink[_ids2, cv2.CC_STAT_AREA].astype(np.float64)
                    _in2 = np.bincount(lab_ink[_inm].ravel(), minlength=n_lab)[_ids2].astype(np.float64)
                    _T = _ids2[(_in2 / np.maximum(_tot2, 1)) >= 0.1]
                    try:    # a letter pushed wholly outside this bubble by the colour page's artwork (the L of a word, say) still belongs to the lettering: it joins the block so the fit pulls it back in
                        _near_in = cv2.dilate(inner.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
                        _eu_d = cv2.dilate(e_union.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                        _ys_n, _xs_n = np.nonzero(_near_in)
                        _wn2 = (slice(_ys_n.min(), _ys_n.max() + 1), slice(_xs_n.min(), _xs_n.max() + 1))
                        _lw = lab_ink[_wn2]
                        _all = np.unique(_lw[(_lw > 0) & _near_in[_wn2]])
                        _all = np.setdiff1d(_all, _T)          # (also one that only just pokes into it)
                        if _all.size:
                            _tt = st_ink[_all, cv2.CC_STAT_AREA].astype(np.float64)
                            _hh2 = st_ink[_all, cv2.CC_STAT_HEIGHT]
                            _ine = np.bincount(_lw[_eu_d[_wn2]].ravel(), minlength=n_lab)[_all].astype(np.float64)
                            _ww2 = st_ink[_all, cv2.CC_STAT_WIDTH]
                            _okx = (_tt >= 80) & (_tt <= 2500) & (_hh2 >= 18) & (_hh2 <= 110) & (_ww2 >= 9) & (_ww2 >= 0.35 * _hh2) & (_tt >= 0.25 * _ww2 * _hh2) & (_ine / np.maximum(_tt, 1) >= 0.9)
                            for _q in np.nonzero(_okx)[0]:       # a letter has thick strokes; scan crumbs and screentone bits are thin and ragged
                                _qx, _qy, _qw, _qh = (int(st_ink[_all[_q], cv2.CC_STAT_LEFT]), int(st_ink[_all[_q], cv2.CC_STAT_TOP]), int(st_ink[_all[_q], cv2.CC_STAT_WIDTH]), int(st_ink[_all[_q], cv2.CC_STAT_HEIGHT]))
                                _qm = (lab_ink[_qy:_qy + _qh, _qx:_qx + _qw] == _all[_q]).astype(np.uint8)
                                if cv2.distanceTransform(np.pad(_qm, 2), cv2.DIST_L2, 3).max() < 4.0:
                                    _okx[_q] = False
                            _hmed = float(np.median(st_ink[_T, cv2.CC_STAT_HEIGHT])) if len(_T) else 0.0
                            if _hmed > 0:
                                _okx &= (_hh2 >= 0.5 * _hmed) & (_hh2 <= 1.6 * _hmed)
                            _T = np.concatenate([_T, _all[_okx]])
                    except Exception:  # noqa: BLE001
                        pass
                    _Tm = np.isin(lab_ink, _T)
                    if _noise_mask is not None:
                        _Tm &= ~_noise_mask
                    if _T.size:                      # marks that sit inside the lettering's own box (an apostrophe, a stop, a dot) travel with it
                        _yb, _xb = np.nonzero(_Tm)
                        _x0b, _x1b, _y0b, _y1b = _xb.min(), _xb.max(), _yb.min(), _yb.max()
                        _ai = np.arange(1, n_lab)
                        _cxs = st_ink[_ai, cv2.CC_STAT_LEFT] + st_ink[_ai, cv2.CC_STAT_WIDTH] / 2.0
                        _cys = st_ink[_ai, cv2.CC_STAT_TOP] + st_ink[_ai, cv2.CC_STAT_HEIGHT] / 2.0
                        _sel = _ai[(_cxs >= _x0b) & (_cxs <= _x1b) & (_cys >= _y0b) & (_cys <= _y1b) & (st_ink[_ai, cv2.CC_STAT_AREA] >= 3) & (st_ink[_ai, cv2.CC_STAT_AREA] <= 600)]
                        if _sel.size:     # a real mark (apostrophe, stop, dot) is a solid blob; ragged screentone crumbs inside the block's box are not lettering
                            _wsel = st_ink[_sel, cv2.CC_STAT_WIDTH].astype(np.float64); _hsel = st_ink[_sel, cv2.CC_STAT_HEIGHT].astype(np.float64)
                            _sel = _sel[st_ink[_sel, cv2.CC_STAT_AREA] >= 0.55 * _wsel * _hsel]
                        _Tm = _Tm | np.isin(lab_ink, _sel)
                        if _noise_mask is not None:
                            _Tm &= ~_noise_mask
                        _ysT, _xsT = np.nonzero(_Tm)
                        _pad = 130        # (room for the letters that join the block from outside)
                        _wy = slice(max(0, _ysT.min() - _pad), min(H, _ysT.max() + _pad + 1)); _wx = slice(max(0, _xsT.min() - _pad), min(W, _xsT.max() + _pad + 1))
                        _plans = fit_blocks(_Tm[_wy, _wx], inner[_wy, _wx]) if not _jp_in else []
                        if _ysT.min() > 0.92 * H and np.ptp(_ysT) < 50 and np.ptp(_xsT) < 115 and bool((C_in[_ysT.max():, (_xsT.min() + _xsT.max()) // 2] > 230).all()):
                            _plans = []                                   # a page number in the bottom margin stays where the English page has it
                        _edge = info["bbox"][0] <= 2 or info["bbox"][1] <= 2 or info["bbox"][0] + info["bbox"][2] >= W - 2 or info["bbox"][1] + info["bbox"][3] >= H - 2
                        if _edge and _plans and os.environ.get("LT_DBG"):
                            print("EDGE", info["bbox"], [(round(_p["sc"], 2), _p["dx"], _p["dy"]) for _p in _plans])
                        if _edge:         # a bubble cut by the page edge keeps the older path (it cleans the Japanese lettering round the outline) unless the text really has to shrink or move a long way
                            _plans = [_p for _p in _plans if _p["sc"] <= 0.94 or max(abs(_p["dx"]), abs(_p["dy"])) >= 30]
                        _refit = False
                        if not os.environ.get("LT_NOREFIT"):
                            if _e_union_d is None:
                                _e_union_d = cv2.dilate(e_union.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                            # real letters of THIS bubble only: letter-sized, solid pieces standing free on white paper (never the English bubble's outline, a neighbour's word or artwork)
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
                                if _dt3 < (1.7 if int(full.sum()) >= 12000 else 1.2) or (_qa3 < 60 and int(full.sum()) >= 12000 and (max(_qw3, _qh3) > 2.2 * min(_qw3, _qh3) or _dt3 < 2.3)):
                                    continue
                                _rg3 = (cv2.dilate(_cm3, np.ones((11, 11), np.uint8)) > 0) & (cv2.dilate(_cm3, np.ones((5, 5), np.uint8)) == 0) & (lab_ink[_sl3] == 0)
                                if _rg3.any() and float((ge[_sl3][_rg3] >= 200).mean()) >= 0.9:
                                    _trust |= _lw3 == _q3
                            if _trust.any():             # thin strokes (an I, an apostrophe, a hyphen) standing among those letters belong to them
                                _gt3 = cv2.dilate(_trust.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
                                _nt3, _, _st3, _ = cv2.connectedComponentsWithStats(_gt3, connectivity=8)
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
                                        _rg3 = (cv2.dilate(_cm3, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(_cm3, np.ones((5, 5), np.uint8)) == 0) & (lab_ink[_sl3] == 0)
                                        if not _rg3.any() or float((ge[_sl3][_rg3] >= 180).mean()) >= 0.6:
                                            _trust |= _lw3 == _q3
                            # a letter of the same line that the colour page's narrower bubble left wholly outside (the T of a word) joins the block
                            _Tm2 = _Tm[_wy, _wx].copy()
                            if _trust.any():
                                _tyy, _txx = np.nonzero(_trust & _Tm2)
                                _hs3 = [int(st_ink[_q3, cv2.CC_STAT_HEIGHT]) for _q3 in np.unique(_lw3[_trust]) if _q3 and st_ink[_q3, cv2.CC_STAT_AREA] >= 60]
                                _mh3 = float(np.median(_hs3)) if _hs3 else 0.0
                                if len(_tyy) and _mh3 >= 12:
                                    _col3 = (_tyy.max() - _tyy.min()) > 3.0 * (_txx.max() - _txx.min())      # lettering set in one column, a letter to a line
                                    _kd3 = np.ones((3, int(1.3 * _mh3) | 1), np.uint8) if not _col3 else np.ones((int(1.6 * _mh3) | 1, 5), np.uint8)
                                    _gd3 = cv2.dilate((_trust & _Tm2).astype(np.uint8), _kd3) > 0
                                    for _rnd3 in range(5):
                                        for _q3 in np.setdiff1d(np.unique(_lw3[_gd3]), np.append(np.unique(_lw3[_Tm2]), 0)):
                                            _qx3, _qy3, _qw3, _qh3, _qa3 = [int(v) for v in st_ink[_q3][:5]]
                                            if not (info["bbox"][0] - (_mh3 if _col3 else 2.4 * _mh3) <= _qx3 + _qw3 / 2.0 <= info["bbox"][0] + info["bbox"][2] + (_mh3 if _col3 else 2.4 * _mh3) and info["bbox"][1] - (2.2 * _mh3 if _col3 else 0) <= _qy3 + _qh3 / 2.0 <= info["bbox"][1] + info["bbox"][3] + (3.2 * _mh3 if _col3 else 0)):
                                                continue
                                            _dot3 = (not _col3 and 0.1 * _mh3 <= _qh3 <= 0.4 * _mh3 and 0.6 * _qh3 <= _qw3 <= 1.7 * _qh3 and _qa3 >= max(10, 0.55 * _qw3 * _qh3)
                                                     and any(abs(int(st_ink[_u3, 1] + st_ink[_u3, 3]) - (_qy3 + _qh3)) <= 0.2 * _mh3 and 0 <= _qx3 - int(st_ink[_u3, 0] + st_ink[_u3, 2]) <= 0.5 * _mh3 and st_ink[_u3, 3] >= 0.6 * _mh3 for _u3 in np.unique(_lw3[_trust]) if _u3))      # the full stop after the last letter
                                            if not _dot3 and not (0.25 * _mh3 <= _qh3 <= 1.4 * _mh3) or _qw3 > 1.8 * _mh3 or (not _dot3 and _qa3 < 0.03 * _mh3 * _mh3) or _qa3 < 0.25 * _qw3 * _qh3:
                                                continue
                                            _sl3 = (slice(max(0, _qy3 - 7), _qy3 + _qh3 + 7), slice(max(0, _qx3 - 7), _qx3 + _qw3 + 7))
                                            _cm3 = (lab_ink[_sl3] == _q3).astype(np.uint8)
                                            _rg3 = (cv2.dilate(_cm3, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(_cm3, np.ones((5, 5), np.uint8)) == 0) & (lab_ink[_sl3] == 0)
                                            if float(cv2.distanceTransform(np.pad(_cm3, 1), cv2.DIST_L2, 3).max()) < (1.1 if _dot3 else 2.3 if not _col3 else 1.2) or not _rg3.any() or float((ge[_sl3][_rg3] >= (200 if not _col3 else 170)).mean()) < (0.6 if _dot3 else 0.92 if not _col3 else 0.7):
                                                continue
                                            _Tm2 |= _lw3 == _q3; _trust |= _lw3 == _q3
                                            if os.environ.get("LT_CLIP"):
                                                print("JOIN", os.environ.get("LT_PAGE"), info["bbox"], (_qx3, _qy3, _qw3, _qh3))
                                        _gd3 = cv2.dilate((_trust & _Tm2).astype(np.uint8), _kd3) > 0
                            _sc7 = (C_in.max(axis=2).astype(np.int16) - C_in.min(axis=2))[_wy, _wx] >= 60
                            _nf7 = (cv2.dilate(full[_wy, _wx].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (full[_wy, _wx] == 0)
                            _colj = not any(_dd is not None and float((_dd > 0)[full > 0].mean()) > 0.95 for _dd in _dents) and int((_sc7 & (full[_wy, _wx] > 0)).sum()) >= 60 and int((_sc7 & _nf7).sum()) >= 60 and int(full.sum()) < 40000
                            if os.environ.get('LT_CLIP'):
                                print('PREFIT', os.environ.get('LT_PAGE'), info['bbox'], 'colj', _colj, 'trust', int(_trust.sum()), 'edge', _edge)
                            if not _colj:
                                _plans, _refit = refit_lossy(_Tm2, inner[_wy, _wx], _plans, _trust, other=(ink_hard & inner)[_wy, _wx], loss_max=0.01 if not (_Tm2 & ~_Tm[_wy, _wx]).any() else 0.002)
                                if _refit:
                                    _Tm[_wy, _wx] = _Tm2
                                elif _plans and (_Tm2 & ~_Tm[_wy, _wx]).any():      # the block was already made smaller and the joined letter / full stop fits with it: take it along
                                    _add3 = _Tm2 & ~_Tm[_wy, _wx]
                                    _dm3 = [cv2.distanceTransform((~(_p["m"] > 0)).astype(np.uint8), cv2.DIST_L2, 3)[_add3].min() for _p in _plans]
                                    _p3 = _plans[int(np.argmin(_dm3))]
                                    if min(_dm3) <= 30:
                                        _ya3, _xa3 = np.nonzero(_add3)
                                        _yb3 = np.rint((_ya3 - _p3["cy"]) * _p3["sc"] + _p3["cy"] + _p3["dy"]).astype(int); _xb3 = np.rint((_xa3 - _p3["cx"]) * _p3["sc"] + _p3["cx"] + _p3["dx"]).astype(int)
                                        _in3 = inner[_wy, _wx]
                                        _ok3 = (_yb3 >= 0) & (_xb3 >= 0) & (_yb3 < _in3.shape[0]) & (_xb3 < _in3.shape[1])
                                        if _ok3.all() and float(_in3[_yb3, _xb3].mean()) >= 0.98:
                                            _p3["m"] = (_p3["m"] > 0) | _add3
                                            _Tm[_wy, _wx] = _Tm2
                        for _p in list(_plans or []):             # a stretch of the English bubble's own outline taken for a block of lettering
                            _yo, _xo = np.nonzero(_p["m"])
                            if not len(_yo):
                                continue
                            _wo, _ho = int(np.ptp(_xo)) + 1, int(np.ptp(_yo)) + 1
                            _oi = np.bincount(lab_ink[_wy, _wx][_p["m"] > 0]); _oi[0] = 0
                            _oj = int(_oi.argmax()) if len(_oi) else 0
                            if os.environ.get("LT_CLIP") and max(_wo, _ho) >= 3 * min(_wo, _ho):
                                print("THINB", os.environ.get("LT_PAGE"), info["bbox"], _wo, _ho, len(_yo), st_ink[_oj].tolist())
                            _lone = False
                            if max(_wo, _ho) >= 25 and max(_wo, _ho) >= 5 * min(_wo, _ho) and min(_wo, _ho) <= 7:      # a thin bar standing well away from every letter: a broken-off piece of the outline, not a dash
                                _rest = (_Tm[_wy, _wx] & ~(cv2.dilate((_p["m"] > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)).astype(np.uint8)
                                _rest[max(0, _yo.min() - 45):_yo.max() + 46, max(0, _xo.min() - 45):_xo.max() + 46] *= 2
                                _lone = bool(_rest.any()) and not bool((_rest == 2).any())
                            if _lone or _oj and max(_wo, _ho) >= 3.5 * min(_wo, _ho) and len(_yo) <= 9 * max(_wo, _ho) and max(int(st_ink[_oj, 2]), int(st_ink[_oj, 3])) >= 2.2 * max(_wo, _ho) and int(st_ink[_oj, 4]) >= 2 * _oi[_oj]:
                                _plans = [q for q in _plans if q is not _p]
                                _Tm[_wy, _wx] &= ~(cv2.dilate((_p["m"] > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                                _nout.append((_wy, _wx, _p["m"] > 0))
                        if ((not _edge) and not _jp_in) or _plans:
                            fit_zone |= full > 0
                        if _plans:
                            _y0w, _x0w = _wy.start, _wx.start
                            _dilw = (cv2.dilate(_Tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)[_wy, _wx]
                            _aw = alpha[_wy, _wx].astype(np.float32)
                            if _refit:                            # the black round an English sign is not lettering: when the words are placed anew it stays behind
                                _bk5 = [i for i in np.unique(lab_ink[_wy, _wx]) if i > 0 and st_ink[i, 4] >= 20000]
                                if _bk5:
                                    _aw = _aw.copy()
                                    _aw[(cv2.dilate(np.isin(lab_ink[_wy, _wx], _bk5).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~(cv2.dilate(_Tm[_wy, _wx].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)] = 0.0
                            _newA = _aw.copy()
                            _oldm = np.zeros(_aw.shape, np.uint8)
                            _newm = np.zeros(_aw.shape, np.uint8)
                            _oldt = np.zeros(_aw.shape, np.uint8)
                            _bds = []
                            for _p in _plans:
                                _bd = (cv2.dilate(_p["m"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & _dilw
                                _bds.append(_bd)
                                _newA[_bd] = 0.0
                                _oldm |= _bd.astype(np.uint8)
                                _oldt |= (cv2.dilate(_p["m"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).astype(np.uint8)
                            for _p, _bd in zip(_plans, _bds):
                                _yy, _xx = np.nonzero(_bd)
                                _ya, _yb2, _xa, _xb2 = _yy.min(), _yy.max() + 1, _xx.min(), _xx.max() + 1
                                _put_patch(_newA, (_aw * _bd)[_ya:_yb2, _xa:_xb2], _ya, _xa, _p["sc"], _p["cx"], _p["cy"], _p["dx"], _p["dy"])
                                _put_patch(_newm, _bd[_ya:_yb2, _xa:_xb2].astype(np.uint8), _ya, _xa, _p["sc"], _p["cx"], _p["cy"], _p["dx"], _p["dy"], nearest=True)
                            _expect = sum(float(_bd.sum()) * _p["sc"] * _p["sc"] for _p, _bd in zip(_plans, _bds))
                            if _expect > 0 and float((_newm > 0).sum()) < 0.7 * _expect:      # part of the lettering would be lost in the move (it fell outside the shape): keep it where it is
                                raise RuntimeError("fit lost lettering")
                            _al = alpha.copy()
                            _al[_wy, _wx] = _newA
                            _big = any(_p["sc"] != 1.0 or max(abs(_p["dx"]), abs(_p["dy"])) >= 10 for _p in _plans)
                            _slide = (_wy, _wx, _newm > 0, _oldt > 0, _big, _oldm > 0)
        except Exception:  # noqa: BLE001
            _al = alpha
        a = _al * inner
        if _noise_mask is not None:
            a[_noise_mask] = 0.0
        if _near_hard is None:
            _near_hard = cv2.dilate(ink_hard.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        a[~_near_hard] = 0.0          # faint grey scan marks (the English page's shading) that sit away from any real lettering are not text
        a[foreign_ink(full, inner)] = 0.0
        if _slide is not None:           # the slid lettering is judged by its new place, not the old one
            _sy, _sx, _sm, _so, _big, _zm = _slide
            slid_old[_sy, _sx] |= _so
            if _refit or _big and not (info["bbox"][0] <= 2 or info["bbox"][1] <= 2 or info["bbox"][0] + info["bbox"][2] >= W - 2 or info["bbox"][1] + info["bbox"][3] >= H - 2):
                slid_old |= cv2.dilate(full.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0     # this bubble is finished: the English-outline passes must not redraw or wipe around it
            a[_sy, _sx] = np.where(_zm, 0.0, a[_sy, _sx])          # only the blocks that were moved are re-laid below; every other block stays exactly where it was
            a[_sy, _sx] = np.where(_sm, (_al * inner)[_sy, _sx], a[_sy, _sx])
        # a small coloured picture inside the bubble (a face icon, say) is artwork: it stays as the colour page has it, and the English page's version of it is not copied
        _keep_art = None
        try:
            _ys_, _xs_ = np.nonzero(inner)
            _sl_ = (slice(_ys_.min(), _ys_.max() + 1), slice(_xs_.min(), _xs_.max() + 1))
            _cs_ = C_in[_sl_].astype(np.int16)
            _ch_ = _cs_.max(axis=2) - _cs_.min(axis=2)
            _bt = (_ch_ >= 25) & (_ch_ <= 90) & (_cs_.mean(axis=2) >= 170) & (_cs_[..., 2] >= _cs_[..., 1]) & (_cs_[..., 1] >= _cs_[..., 0]) & inner[_sl_]      # pale warm colour (skin), not coloured lettering
            if _bt.sum() >= 400:
                _n2, _l2, _s2, _ = cv2.connectedComponentsWithStats(_bt.astype(np.uint8), connectivity=8)
                _kp = np.zeros(_bt.shape, np.uint8)
                for _j in range(1, _n2):
                    if 400 <= _s2[_j, cv2.CC_STAT_AREA] <= 6000 and max(_s2[_j, cv2.CC_STAT_WIDTH], _s2[_j, cv2.CC_STAT_HEIGHT]) <= 130:
                        _bx2, _by2, _bw2, _bh2 = _s2[_j, 0], _s2[_j, 1], _s2[_j, 2], _s2[_j, 3]
                        _drk = (_cs_[max(0, _by2 - 10):_by2 + _bh2 + 10, max(0, _bx2 - 6):_bx2 + _bw2 + 6].mean(axis=2) < 110)
                        _cm_ = (_l2[_by2:_by2 + _bh2, _bx2:_bx2 + _bw2] == _j).astype(np.uint8)
                        if cv2.distanceTransform(np.pad(_cm_, 2), cv2.DIST_L2, 3).max() < 7.0:      # a picture's skin is a solid area; the pale halo round a coloured glyph's strokes is a thin line
                            continue
                        if int(_drk.sum()) < 0.04 * int(_s2[_j, cv2.CC_STAT_AREA]):      # a real little picture has dark hair / mouth / outline round its skin; a faint warm smudge on white paper does not
                            continue     # the whole picture: hair, mouth, outline and the marks round it
                        _kp[max(0, _by2 - 37):_by2 + _bh2 + 14, max(0, _bx2 - 6):_bx2 + _bw2 + 14] = 1
                if _kp.any() and float((_ch_[_kp > 0] >= 130).mean()) >= 0.12:      # strong pure colour all through it: that is coloured sound-effect lettering, not a little picture
                    _kp[:] = 0
                if _kp.any():
                    _kp = _kp > 0
                    _keep_art = np.zeros((H, W), bool)
                    _keep_art[_sl_] = _kp
                    _keep_art &= inner
        except Exception:  # noqa: BLE001
            _keep_art = None
        if _keep_art is not None:
            a[_keep_art] = 0.0
        if n_ink and (ink_hard & inner & e_union).sum() >= 0.6 * n_ink:
            a[~e_union] = 0.0          # colour bubble bigger than the English one: ignore what lies beyond it
            if _slide is not None:                      # lettering that was moved to fit is judged by its new place
                _sy, _sx, _sm = _slide[0], _slide[1], _slide[2]
                _keepm = _sm if _keep_art is None else (_sm & ~_keep_art[_sy, _sx])
                a[_sy, _sx] = np.where(_keepm, (_al * inner)[_sy, _sx], a[_sy, _sx])
        region = inner if _keep_art is None else (inner & ~_keep_art)
        if ring_dark < 0.74 and n_ink >= 60 and not any(_dd is not None and float((_dd > 0)[full > 0].mean()) > 0.95 for _dd in _dents) and not (info["bbox"][2] >= 380 and 50 <= info["bbox"][3] <= 100):
            try:       # Japanese that is only partly inside this patch (a sign, lettering with a white halo on artwork): English on top of half of it would be a mess
                _bx, _by, _bw, _bh = info["bbox"]
                _slj = (slice(max(0, _by - 14), min(H, _by + _bh + 14)), slice(max(0, _bx - 14), min(W, _bx + _bw + 14)))
                _cg = cv2.cvtColor(C_in[_slj], cv2.COLOR_BGR2GRAY)
                _nj, _lj, _sj, _ = cv2.connectedComponentsWithStats((_cg < 120).astype(np.uint8), connectivity=8)
                _fz = full[_slj] > 0
                _fzd = cv2.dilate(_fz.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
                _eid = cv2.dilate(ink_hard[_slj].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                _cj, _aj = 0, 0
                for _q in range(1, _nj):
                    _jx, _jy, _jw, _jh, _ja = [int(v) for v in _sj[_q]]
                    if not (9 <= _jh <= 75 and 5 <= _jw <= 75 and 35 <= _ja <= 1800):
                        continue
                    _jm = _lj[_jy:_jy + _jh, _jx:_jx + _jw] == _q
                    if not _fzd[_jy:_jy + _jh, _jx:_jx + _jw][_jm].any() or float(_fz[_jy:_jy + _jh, _jx:_jx + _jw][_jm].mean()) > (0.6 if ring_dark >= 0.62 else 0.9) or float(_eid[_jy:_jy + _jh, _jx:_jx + _jw][_jm].mean()) > 0.5:
                        continue
                    _jy0, _jy1, _jx0, _jx1 = max(0, _jy - 5), _jy + _jh + 5, max(0, _jx - 5), _jx + _jw + 5
                    _jc = (_lj[_jy0:_jy1, _jx0:_jx1] == _q).astype(np.uint8)
                    _jr = (cv2.dilate(_jc, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(_jc, np.ones((5, 5), np.uint8)) == 0)
                    _wj = float((_cg[_jy0:_jy1, _jx0:_jx1][_jr] >= 200).mean()) if _jr.any() else 0.0
                    _dj = float(cv2.distanceTransform(np.pad(_jc, 1), cv2.DIST_L2, 3).max())
                    if _wj >= 0.6 and _dj >= 1.3:
                        _cj += 1; _aj += _ja
                if (_cj >= 2 and _aj >= 250) or (ring_dark < 0.62 and _cj >= 1 and _aj >= 250 and _by + _bh > 0 and int((full > 0).sum()) > 20000):
                    if os.environ.get("LT_CLIP"):
                        print("JPREST", os.environ.get("LT_PAGE"), info["bbox"], _cj, _aj, info["outline"])
                    skipped.append({**info, "why": "Japanese lettering runs past this patch (sign / lettering on artwork, left for you)"})
                    art_text.append(full); _leave.append(full)
                    continue
            except Exception as _e:  # noqa: BLE001
                if os.environ.get("LT_CLIP"):
                    print("JPERR", _e)
        try:           # crumbs of the English artwork (a hair tip, a screentone dot) far from any lettering, where the colour page has nothing: not text
            _bx, _by, _bw, _bh = info["bbox"]
            _slc = (slice(_by, _by + _bh), slice(_bx, _bx + _bw))
            _nc9, _lc9, _sc9, _ = cv2.connectedComponentsWithStats((a[_slc] > 0.25).astype(np.uint8), connectivity=8)
            for i in range(1, min(_nc9, 3000)):
                _w9o, _h9o, _a9o = int(_sc9[i, 2]), int(_sc9[i, 3]), int(_sc9[i, 4])
                if max(_w9o, _h9o) < 90 or _a9o > 9 * (_w9o + _h9o):
                    continue
                _po = _lc9 == i
                if float(cv2.distanceTransform(np.pad(_po[_sc9[i, 1]:_sc9[i, 1] + _h9o, _sc9[i, 0]:_sc9[i, 0] + _w9o].astype(np.uint8), 1), cv2.DIST_L2, 3).max()) > 5.5:
                    continue
                _rim = (full[_slc] > 0) & ~(cv2.erode(np.pad((full[_slc] > 0).astype(np.uint8), 1), np.ones((91, 91), np.uint8))[1:-1, 1:-1] > 0)
                if float(_rim[_po].mean()) >= 0.85:
                    a[_slc][cv2.dilate(_po.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0.0      # a run of the English bubble's own outline, not lettering
                    if os.environ.get("LT_CLIP"):
                        print("OUTL", os.environ.get("LT_PAGE"), info["bbox"], _w9o, _h9o, _a9o)
            for i in range(1, min(_nc9, 3000)):               # a short stretch of the English bubble's own outline (or panel frame) that fell inside the colour bubble: the ink runs on far beyond it on the English page
                _w9o, _h9o, _a9o = int(_sc9[i, 2]), int(_sc9[i, 3]), int(_sc9[i, 4])
                if not (28 <= max(_w9o, _h9o) < 90) or _a9o > 7 * max(_w9o, _h9o) or max(_w9o, _h9o) < 3.5 * min(_w9o, _h9o):
                    continue
                _po = _lc9 == i
                _oi = np.bincount(lab_ink[_slc][_po]); _oi[0] = 0
                _oj = int(_oi.argmax()) if len(_oi) else 0
                if _oj and _oi[_oj] >= 0.5 * _po.sum() and max(int(st_ink[_oj, 2]), int(st_ink[_oj, 3])) >= 3 * max(_w9o, _h9o) and st_ink[_oj, 4] < 0.25 * st_ink[_oj, 2] * st_ink[_oj, 3]:
                    a[_slc][cv2.dilate(_po.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0.0
                    if os.environ.get("LT_CLIP"):
                        print("OUTL2", os.environ.get("LT_PAGE"), _bx + int(_sc9[i, 0]), _by + int(_sc9[i, 1]), _w9o, _h9o, _a9o)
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
                    _nfat = cv2.dilate(_fat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0
                    _cdk = cv2.dilate((cv2.cvtColor(C_in[_slc], cv2.COLOR_BGR2GRAY) < 150).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0       # (a motion line that the colour page draws too is artwork)
                    _cdk2 = cv2.dilate(_cdk.astype(np.uint8), np.ones((45, 45), np.uint8)) > 0
                    def _tex9(i):                                 # screentone is full of little holes, a drawn line is solid
                        _pq = np.pad((_lc9[_sc9[i, 1]:_sc9[i, 1] + _sc9[i, 3], _sc9[i, 0]:_sc9[i, 0] + _sc9[i, 2]] == i).astype(np.uint8), 6)
                        return float(_pq.sum()) / max(1.0, float(cv2.morphologyEx(_pq, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).sum())) < 0.78
                    _ton = [i for i, d_ in _dtl.items() if d_ < 0.5 * _md9 and d_ < 3.2 and not _nfat[_lc9 == i].any()
                            and (_tex9(i) or (float(_cdk[_lc9 == i].mean()) < 0.35 and not (max(_sc9[i, 2], _sc9[i, 3]) >= 25 and _sc9[i, 4] <= 7 * max(_sc9[i, 2], _sc9[i, 3]) and _cdk2[_lc9 == i].any())))]
                    if _ton:                                      # a scrap of the English page's screentone / hatching away from the lettering, and the crumbs of the same scrap beside it
                        _tz9 = cv2.dilate(np.isin(_lc9, _ton).astype(np.uint8), np.ones((71, 71), np.uint8)) > 0
                        _nf2 = cv2.dilate(_fat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
                        _ton += [i for i in range(1, _nc9) if i not in _ton and _sc9[i, 4] < 400 and max(_sc9[i, 2], _sc9[i, 3]) < 40 and _tz9[_lc9 == i].any() and not _nf2[_lc9 == i].any()
                                 and float(cv2.distanceTransform(np.pad((_lc9[_sc9[i, 1]:_sc9[i, 1] + _sc9[i, 3], _sc9[i, 0]:_sc9[i, 0] + _sc9[i, 2]] == i).astype(np.uint8), 1), cv2.DIST_L2, 3).max()) < 0.5 * _md9]
                        a[_slc][cv2.dilate(np.isin(_lc9, _ton).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 0.0
                        if os.environ.get("LT_CLIP"):
                            print("TONE", os.environ.get("LT_PAGE"), [(_bx + int(_sc9[i, 0]), _by + int(_sc9[i, 1]), int(_sc9[i, 4])) for i in _ton], round(_md9, 1))
                if _small and _bigl.any():
                    _nearl = cv2.dilate(_bigl.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0
                    _cdark = cv2.dilate((cv2.cvtColor(C_in[_slc], cv2.COLOR_BGR2GRAY) < 170).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
                    _dots = [i for i in range(1, _nc9) if 18 <= _sc9[i, 4] <= 400 and max(_sc9[i, 2], _sc9[i, 3]) <= 1.6 * min(_sc9[i, 2], _sc9[i, 3]) and _sc9[i, 4] >= 0.6 * _sc9[i, 2] * _sc9[i, 3]]
                    for i in _small:
                        _px, _py = _sc9[i, 0] + _sc9[i, 2] // 2, _sc9[i, 1] + _sc9[i, 3] // 2
                        if _nearl[_py, _px] or _cdark[_py, _px]:
                            continue
                        if i in _dots and sum(1 for j in _dots if j != i and abs(_sc9[j, 0] - _sc9[i, 0]) <= 45 and abs(_sc9[j, 1] - _sc9[i, 1]) <= 45 and 0.5 <= _sc9[j, 4] / _sc9[i, 4] <= 2.0) >= 1:
                            continue                         # "..." on its own
                        _cmx = cv2.dilate((_lc9 == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        a[_slc][_cmx & ~_bigl] = 0.0
                        if os.environ.get("LT_CLIP"):
                            print("CRUMB", os.environ.get("LT_PAGE"), _bx + int(_px), _by + int(_py), int(_sc9[i, 4]))
        except Exception as _e:  # noqa: BLE001
            if os.environ.get("LT_CLIP"):
                print("CRUMBERR", _e)
        if _Tm is not None and _trust is not None:
            _tl5 = np.zeros((H, W), np.uint8); _tl5[_wy, _wx] = (_Tm[_wy, _wx] & _trust)
            _tl5 = cv2.dilate(_tl5, np.ones((3, 3), np.uint8)) > 0
            _exp5 = float((alpha * _tl5).sum())
            for _p in _plans:
                _exp5 -= float((alpha[_wy, _wx] * ((cv2.dilate(_p["m"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & _tl5[_wy, _wx])).sum()) * (1 - _p["sc"] ** 2)
            _got5 = float(a[region].sum())
            _own5 = int((full > 0).sum())
            _dirty5 = int(((full > 0) & ((cv2.cvtColor(C_in, cv2.COLOR_BGR2GRAY) < 150) | (C_in.max(axis=2).astype(np.int16) - C_in.min(axis=2) >= 80))).sum())
            _used_ids.update(int(v) for v in np.unique(lab_ink[_wy, _wx][_Tm[_wy, _wx] & _trust]))
            if _exp5 > 1500 and _got5 < 0.15 * _exp5 and _own5 >= 12000:      # a white path or sky running through the drawing: the lettering near it belongs to other shapes
                if os.environ.get("LT_CLIP"):
                    print("NOTMINE", os.environ.get("LT_PAGE"), info["bbox"], round(_got5 / _exp5, 2), int(_exp5), _own5, _dirty5)
                skipped.append({**info, "why": "white area of the drawing, the lettering beside it is not in it"})
                art_text.append(full)
                continue
            _jnk5 = float((a * ((cv2.dilate(_Tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~_tl5 & (full > 0))).sum()) if not _plans else float(max(0.0, (_al * inner).sum() - _exp5))
            if 100 < _exp5 < 2500 and _jnk5 > 0.4 * _exp5 and _own5 < 60000:
                if os.environ.get("LT_CLIP"):
                    pass; print("JUNK", os.environ.get("LT_PAGE"), info["bbox"], round(_jnk5 / _exp5, 2), int(_exp5), _own5, _dirty5, info.get("outline"))
                _ti5 = np.unique(lab_ink[_wy, _wx][_Tm[_wy, _wx] & _trust]); _ti5 = _ti5[_ti5 > 0]
                _alld = False
                if len(_ti5) >= 5 and _exp5 < 500:             # nothing but screentone dots of a sound effect: small specks scattered in both directions (a row of full stops lies in one line)
                    _ct5 = np.stack([st_ink[_ti5, 0] + st_ink[_ti5, 2] / 2.0, st_ink[_ti5, 1] + st_ink[_ti5, 3] / 2.0], axis=1)
                    _alld = float((st_ink[_ti5, cv2.CC_STAT_AREA] < 110).mean()) >= 0.7 and int(st_ink[_ti5, cv2.CC_STAT_AREA].max()) < 400 and float(np.sqrt(max(0.0, np.linalg.eigvalsh(np.cov((_ct5 - _ct5.mean(axis=0)).T))[0]))) > 4.0
                if os.environ.get("LT_CLIP"):
                    print("  specks", [int(st_ink[i, 4]) for i in _ti5][:20], _alld)
                _shr = bool(_plans) and min(_p["sc"] for _p in _plans) < 0.9 and _jnk5 > 0.5 * _exp5 and _own5 < 15000 and _dirty5 >= 0.1 * _own5       # words that run on over the black beside the patch
                if _alld or _shr:
                    skipped.append({**info, "why": "the English words are not wholly on this white patch (left for you rather than half-done)"})
                    art_text.append(full); _leave.append(full)
                    continue
            if 150 < _exp5 < 700 and _got5 < 0.3 * _exp5 and _own5 < 60000:
                skipped.append({**info, "why": "only a few specks of the English page would land here"})
                art_text.append(full); _leave.append(full)
                continue
            if _exp5 > 150 and _got5 < 0.7 * _exp5 and _own5 < 60000 and _dirty5 >= max(40, 0.01 * _own5) and not (info["bbox"][2] >= 380 and 50 <= info["bbox"][3] <= 100):
                if os.environ.get("LT_CLIP"):
                    print("INCOMPLETE", os.environ.get("LT_PAGE"), info["bbox"], round(_got5 / _exp5, 2), int(_exp5))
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
            # text only: a thin line that runs the whole width/height of the white area is the English box's own frame, not lettering
            _ry2, _rx2 = np.nonzero(region)
            if len(_ry2) and int(region.sum()) >= 0.9 * (int(_ry2.max()) - int(_ry2.min()) + 1) * (int(_rx2.max()) - int(_rx2.min()) + 1):
                _s2 = (slice(int(_ry2.min()), int(_ry2.max()) + 1), slice(int(_rx2.min()), int(_rx2.max()) + 1))
                _am = ((a[_s2] > 0.02) & region[_s2]).astype(np.uint8)
                _rh, _rw = _am.shape
                _n2, _l2, _st2, _ = cv2.connectedComponentsWithStats(_am, connectivity=8)
                for _q2 in range(1, _n2):
                    _bw2, _bh2, _ar2 = _st2[_q2, cv2.CC_STAT_WIDTH], _st2[_q2, cv2.CC_STAT_HEIGHT], _st2[_q2, cv2.CC_STAT_AREA]
                    _x2, _y2 = _st2[_q2, cv2.CC_STAT_LEFT], _st2[_q2, cv2.CC_STAT_TOP]
                    _edge2 = _x2 <= 3 or _y2 <= 3 or _x2 + _bw2 >= _rw - 3 or _y2 + _bh2 >= _rh - 3
                    if ((_bw2 >= 0.8 * _rw or _bh2 >= 0.8 * _rh) and _ar2 < 0.12 * _bw2 * _bh2 and max(_bw2, _bh2) >= 60) or \
                       (_edge2 and (_bw2 >= 0.4 * _rw or _bh2 >= 0.4 * _rh) and _ar2 < 0.2 * _bw2 * _bh2 and max(_bw2, _bh2) >= 60):
                        _kill = _l2 == _q2
                        a[_s2][_kill] = 0.0
        except Exception:  # noqa: BLE001
            pass
        # the white between the panels, not a bubble (only a page number stands in it): nothing but that spot is touched, so sound effects that cross the gutter stay whole
        if info["bbox"][2] * info["bbox"][3] > 0.05 * H * W and int(full.sum()) < 0.3 * info["bbox"][2] * info["bbox"][3]:
            region = region & (cv2.dilate((a > 0.02).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0)
        out[region] = (fill[None, :] * (1.0 - a[region][:, None])).astype(np.uint8)
        if _slide is not None or fit_zone[full > 0].any():
            # old Japanese lettering that sits in the rim between this bubble's inner area and its outline (a ruby character at a narrow tip, say): small isolated ink bits wholly inside the white shape
            try:
                _ry, _rx = np.nonzero(full)
                _rs = (slice(max(0, _ry.min() - 2), _ry.max() + 3), slice(max(0, _rx.min() - 2), _rx.max() + 3))
                _ik = ((gc[_rs] < 175) & ~inner[_rs]).astype(np.uint8)
                _nr, _lr, _sr, _ = cv2.connectedComponentsWithStats(_ik, connectivity=8)
                _fm = full[_rs] > 0
                _core = cv2.erode(full[_rs], np.ones((5, 5), np.uint8)) > 0
                for _q in range(1, _nr):
                    _qa = _sr[_q, cv2.CC_STAT_AREA]
                    if _qa < 6 or _qa > 500:
                        continue
                    _qm = _lr == _q
                    if float(_core[_qm].mean()) >= 0.98 and float((cv2.dilate(_qm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)[~_fm].sum()) == 0:
                        _qd = cv2.dilate(_qm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        _tgt = np.zeros((H, W), bool); _tgt[_rs] = _qd & _fm
                        _tgt &= ~(a > 0.02)
                        out[_tgt] = fill.astype(np.uint8)
            except Exception:  # noqa: BLE001
                pass
        text_layer[region] = np.maximum(text_layer[region], a[region].astype(np.float32))
        if base_out is not None:
            base_out[region] = fill.astype(np.uint8)
        _loose = ring_dark < 0.45; _capd = False
        if n_ink >= 200 and hole < 0.1 and _slide is None or (n_ink >= 200 and _slide is not None and not _refit and hole < 0.1):
            try:        # the white patch fades into a pale gradient (a caption panel tinted towards the bottom): finish the words over the smooth tint
                _gsm = np.abs(cv2.Laplacian(cv2.GaussianBlur(gc, (0, 0), 1.5).astype(np.float32), cv2.CV_32F))
                _flat = ((gc >= 185) & (cv2.dilate(_gsm, np.ones((5, 5), np.uint8)) < 2.5)) | ((gc >= 222) & (_gsm < 12))
                _seen = _al if _slide is not None else alpha
                _idsg = np.unique(lab_ink[inner & ink_hard]); _idsg = _idsg[_idsg > 0]
                _idsg = _idsg[(st_ink[_idsg, cv2.CC_STAT_AREA] <= 6000) & (np.maximum(st_ink[_idsg, cv2.CC_STAT_HEIGHT], st_ink[_idsg, cv2.CC_STAT_WIDTH]) <= 130)] if len(_idsg) else _idsg
                if len(_idsg) and _slide is None:
                    _hh = float(np.median(st_ink[_idsg, cv2.CC_STAT_HEIGHT]))
                    for _it in range(14):
                        _nbg = cv2.dilate(np.isin(lab_ink, _idsg).astype(np.uint8), np.ones((9, 25), np.uint8)) > 0
                        _mo = np.setdiff1d(np.unique(lab_ink[_nbg & ink_hard]), np.append(_idsg, 0))
                        _mo = _mo[(st_ink[_mo, cv2.CC_STAT_HEIGHT] <= 1.8 * _hh) & (st_ink[_mo, cv2.CC_STAT_AREA] >= 12) & (st_ink[_mo, cv2.CC_STAT_AREA] <= 6000) & (st_ink[_mo, cv2.CC_STAT_WIDTH] <= 130)] if len(_mo) else _mo
                        if not len(_mo):
                            break
                        _idsg = np.union1d(_idsg, _mo)
                    _wx9, _hx9 = st_ink[_idsg, cv2.CC_STAT_WIDTH].astype(np.float64), st_ink[_idsg, cv2.CC_STAT_HEIGHT].astype(np.float64)
                    _idsg = _idsg[~((np.maximum(_wx9, _hx9) > 50) & (st_ink[_idsg, cv2.CC_STAT_AREA] < 4 * (_wx9 + _hx9)))]
                    _cmg = cv2.dilate(np.isin(lab_ink, _idsg).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    _exg = _cmg & ~inner
                    _nx = int(_exg.sum())
                    _okg = False
                    if _nx >= 40 and not covered[_exg].any() and len(_idsg) >= 6 and int((_cmg & inner).sum()) >= 0.35 * int(_cmg.sum()):       # a caption written across pale skin / cloth and the white beside it: the words are finished over the pale colour, never over dark drawing
                        _lit = (gc[_exg] >= 135) & (_gsm[_exg] < 40)
                        if os.environ.get("LT_CLIP"):
                            print("SKIN", os.environ.get("LT_PAGE"), info["bbox"], _nx, round(float((gc[_exg] >= 135).mean()), 3), round(float(_lit.mean()), 3), "dark", round(float((gc[_exg] < 90).mean()), 3), "ring", round(ring_dark, 2), "ids", len(_idsg), "in", round(float((_cmg & inner).sum() / max(1, _cmg.sum())), 2))
                        _okg = ring_dark < 0.45 and float((gc[_exg] >= 135).mean()) >= 0.93 and float((gc[_exg] < 90).mean()) <= 0.05
                    if _okg and _slide is None:                   # move the caption a little to where the most of it stands on the blank patch
                        _cy9, _cx9 = np.nonzero(_cmg)
                        _by9 = (slice(max(0, _cy9.min() - 60), min(H, _cy9.max() + 61)), slice(max(0, _cx9.min() - 60), min(W, _cx9.max() + 61)))
                        _cost = 255.0 - gc[_by9].astype(np.float32) + 160.0 * (gc[_by9] < 110) + 160.0 * covered[_by9]
                        _ms9 = _cmg[_by9].astype(np.float32); _cst = None
                        for _dy9 in range(-30, 31, 3):
                            for _dx9 in range(-48, 49, 3):
                                _mv9 = cv2.warpAffine(_ms9, np.float32([[1, 0, _dx9], [0, 1, _dy9]]), (_ms9.shape[1], _ms9.shape[0]), flags=cv2.INTER_NEAREST)
                                _v9 = float((_mv9 * _cost).sum()) / max(1.0, float(_ms9.sum())) + 0.12 * (abs(_dx9) + abs(_dy9)) + (1e6 if _mv9.sum() < 0.999 * _ms9.sum() else 0)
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
                        covered |= cv2.dilate(_tg9.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                        if os.environ.get("LT_CLIP"):
                            print("CAPTION", os.environ.get("LT_PAGE"), info["bbox"], _dx9, _dy9)
                    elif _okg or _nx >= 40 and float((_flat[_exg] | covered[_exg] | (C[_exg].min(axis=1) >= 244)).mean()) >= 0.99 and not covered[_exg].any():
                        _al2 = alpha * _cmg
                        out[_exg] = (C[_exg].astype(np.float32) * (1.0 - _al2[_exg][:, None])).astype(np.uint8)
                        _ing = _cmg & inner
                        a[_ing] = np.maximum(a[_ing], _al2[_ing])
                        out[_ing] = (np.minimum(out[_ing].astype(np.float32), C[_ing].astype(np.float32) * (1.0 - _al2[_ing][:, None]))).astype(np.uint8)
                        text_layer[_cmg] = np.maximum(text_layer[_cmg], _al2[_cmg].astype(np.float32))
                        if os.environ.get("LT_CLIP"):
                            print("GRAD", os.environ.get("LT_PAGE"), info["bbox"], _nx)
            except Exception as _e:  # noqa: BLE001
                if os.environ.get("LT_CLIP"):
                    print("GRADERR", _e)
        _pt, _pf = (165, 0.6) if _loose else (240, 0.97)       # a real bubble: only finish letters over PURE white paper (a spike edge hidden by artwork), never over art
        if n_ink >= 20 and hole < 0.1 and _slide is None and not _capd:
            # a loose caption that sits on a white cloud / pale patch rather than in a real bubble: the patch is only as big as the cloud, so letters that
            # run over its edge would be cut. Finish those whole letters over the surrounding artwork (never over dark linework or another bubble).
            _ids = np.unique(lab_ink[inner & ink_hard])
            _ids = _ids[_ids > 0]
            if len(_ids):
                _tot = st_ink[_ids, cv2.CC_STAT_AREA].astype(np.float64)
                _ins = np.bincount(lab_ink[inner & ink_hard].ravel(), minlength=n_lab)[_ids].astype(np.float64)
                _ids = _ids[((_ins / np.maximum(_tot, 1)) >= 0.25) & ((_tot > 5000) | (np.maximum(st_ink[_ids, cv2.CC_STAT_WIDTH], st_ink[_ids, cv2.CC_STAT_HEIGHT]) <= 150))]
                if len(_ids):                      # ... and the letters standing right beside them in the same word (a T whose bar only just touches the patch)
                    _nb = cv2.dilate(np.isin(lab_ink, _ids).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
                    _more = np.unique(lab_ink[_nb & ink_hard])
                    _more = _more[_more > 0]
                    _hh = st_ink[_ids, cv2.CC_STAT_HEIGHT].astype(np.float64)
                    _mh = st_ink[_more, cv2.CC_STAT_HEIGHT].astype(np.float64)
                    _okm = (_mh <= 1.8 * _hh.max()) & (_mh >= 0.4 * _hh.min()) & (st_ink[_more, cv2.CC_STAT_AREA] <= 4 * st_ink[_ids, cv2.CC_STAT_AREA].max())
                    _ids = np.union1d(_ids, _more[_okm])
                    _wx9, _hx9 = st_ink[_ids, cv2.CC_STAT_WIDTH].astype(np.float64), st_ink[_ids, cv2.CC_STAT_HEIGHT].astype(np.float64)
                    _ids = _ids[~(((np.maximum(_wx9, _hx9) > 90) & (st_ink[_ids, cv2.CC_STAT_AREA] < 9 * (_wx9 + _hx9))) | ((np.maximum(_wx9, _hx9) > 50) & (st_ink[_ids, cv2.CC_STAT_AREA] < 4 * (_wx9 + _hx9))))]       # a run of the English bubble's outline is not a letter
                if len(_ids):
                    _cm = cv2.dilate(np.isin(lab_ink, _ids).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    _ex = _cm & ~inner & ~covered & (gc >= _pt)
                    _ysx, _xsx = np.nonzero(_cm)
                    _wn = (slice(max(0, _ysx.min() - 20), _ysx.max() + 21), slice(max(0, _xsx.min() - 20), _xsx.max() + 21))
                    _rg = (_cm[_wn] > 0) & ~(inner[_wn])
                    if _ex.any() and _rg.any() and float((gc[_wn][_rg] >= _pt).mean()) >= _pf:       # only over pale sky / paper, never over artwork
                        out[_ex] = (out[_ex].astype(np.float32) * (1.0 - alpha[_ex][:, None])).astype(np.uint8)
                        text_layer[_ex] = np.maximum(text_layer[_ex], alpha[_ex].astype(np.float32))
        covered |= inner
        if os.environ.get("LT_CLIP") and n_ink >= 20:
            try:
                _exp = float((alpha * (cv2.dilate(_Tm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).sum())
                _s0 = 1.0
                if _slide is not None:
                    _exp0 = _exp
                    for _p in _plans:
                        _exp -= float(_p["m"].sum()) * (1 - _p["sc"] ** 2)
                _drw = float(a[region].sum())
                _pre = float((_al * inner).sum())
                print("CLIP", os.environ.get("LT_PAGE"), info["bbox"], "loss", round(1 - _drw / max(1, _exp), 3), "innerloss", round(1 - _pre / max(1, _exp), 3), "ink", int(_exp), "REFIT" if _refit else "", "slide", [(round(_p["sc"], 2), _p["dx"], _p["dy"]) for _p in _plans] if _slide is not None else None, "agree", info["agree"], "outl", info.get("outline"))
            except Exception as _e:
                print("CLIPERR", _e)
        if n_ink >= 20:
            accepted_text_masks.append(full)
        near = (cv2.dilate(full, np.ones((25, 25), np.uint8)) > 0) & (full == 0)
        c_ink_d = cv2.dilate(c_ink.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        spill = int((ink_hard & near & ~c_ink_d).sum())
        if spill >= 150:
            clipped.append({"bbox": info["bbox"], "spill_px": spill})
        accepted.append(info)
        accepted_fills.append((full, fill))

    if _leave:                                                    # patches left alone on purpose: the passes that work from the English page's bubbles leave them alone too
        def _left9(em_):
            em_ = em_ > 0; _ea9 = float(em_.sum())
            for _v in _leave:
                if float((em_ & (_v > 0)).sum()) < 0.35 * min(_ea9, float((_v > 0).sum())):
                    continue
                if id(_v) in _nolet:                              # only a fragment of the bubble was white, so no lettering was found in the fragment: judge the whole bubble instead
                    _yy9, _xx9 = np.nonzero(em_)
                    _sl9 = (slice(_yy9.min(), _yy9.max() + 1), slice(_xx9.min(), _xx9.max() + 1))
                    _nq9, _, _sq9, _ = cv2.connectedComponentsWithStats((ink_hard & (cv2.erode(em_.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))[_sl9].astype(np.uint8), connectivity=8)
                    _nl9 = sum(1 for _q in range(1, _nq9) if _sq9[_q, 3] >= 11 and 45 <= _sq9[_q, 4] <= 2500 and max(_sq9[_q, 2], _sq9[_q, 3]) <= 6 * min(_sq9[_q, 2], _sq9[_q, 3]))
                    _m9 = em_[_sl9]; _cw9 = C_in[_sl9]
                    _wf9 = float((_cw9.min(axis=2)[_m9] >= 225).mean()); _cf9 = float(((_cw9.max(axis=2).astype(np.int16) - _cw9.min(axis=2))[_m9] >= 55).mean())
                    if os.environ.get("LT_CLIP"):
                        print("LEFTEN", os.environ.get("LT_PAGE"), (int(_xx9.min()), int(_yy9.min()), int(np.ptp(_xx9)) + 1, int(np.ptp(_yy9)) + 1), "letters", _nl9, "white", round(_wf9, 2), "col", round(_cf9, 2), int(_ea9))
                    if _nl9 >= 3 and _wf9 >= 0.6 and _cf9 >= 0.03 and _wf9 + _cf9 >= 0.8:
                        continue
                return True
            return False
        e_good = e_good.keep(lambda q_: not _left9(e_good._full(q_)[0]))
    try:
        for _dm in _dents:
            _dy, _dx = np.nonzero(_dm)
            if not covered[_dy, _dx].any():
                continue                                                  # that bubble was left alone in the end
            _sl9 = (slice(max(0, _dy.min() - 14), _dy.max() + 15), slice(max(0, _dx.min() - 14), _dx.max() + 15))
            _w9 = cv2.dilate(_dm[_sl9], np.ones((13, 13), np.uint8)) > 0
            _ch9 = C_in[_sl9].max(axis=2).astype(np.int16) - C_in[_sl9].min(axis=2)
            _n9, _l9, _s9, _ = cv2.connectedComponentsWithStats((_ch9 >= 70).astype(np.uint8), connectivity=8)
            for _j9 in range(1, _n9):
                _c9 = _l9 == _j9
                if _s9[_j9, 4] <= 12000 and _s9[_j9, 4] >= 4 and _w9[_c9].all() and float((_dm[_sl9][_c9] > 0).mean()) >= 0.3:
                    _r9 = (cv2.dilate(_c9.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~covered[_sl9] & ~(cv2.cvtColor(C_in[_sl9], cv2.COLOR_BGR2GRAY) < 40)
                    out[_sl9][_r9] = 255
    except Exception as _e:  # noqa: BLE001
        if os.environ.get("LT_CLIP"):
            print("DENTSWEEP", _e)

    # Coloured lettering (a red sound effect, say) whose strokes run into the bubble's outline sits partly outside the white patch, so the fill leaves bits of it.
    # Such strokes lie on white paper: a dark-red / saturated component whose surroundings are mostly white (or the bubble's dark outline) is lettering, not art.
    try:
        _sat = ((C.max(axis=2).astype(np.int16) - C.min(axis=2)) >= 60) & (gc < 150)
        for full, fill in accepted_fills:
            ys_, xs_ = np.nonzero(full)
            y0_, y1_, x0_, x1_ = max(0, ys_.min() - 6), ys_.max() + 7, max(0, xs_.min() - 6), xs_.max() + 7
            sl = (slice(y0_, y1_), slice(x0_, x1_))
            near_b = (cv2.dilate(full[sl], np.ones((15, 15), np.uint8)) > 0)
            leftover = (_sat[sl] & near_b & ~covered[sl]).astype(np.uint8)
            if int(leftover.sum()) < 8:
                continue
            nn, ll, ss, _ = cv2.connectedComponentsWithStats(leftover, connectivity=8)
            for i in range(1, nn):
                if not (8 <= ss[i, cv2.CC_STAT_AREA] <= 6000):
                    continue
                cm = (ll == i).astype(np.uint8)
                ring_ = (cv2.dilate(cm, np.ones((9, 9), np.uint8)) > 0) & (cm == 0)
                if not ring_.any():
                    continue
                sub_c = C[sl]
                wht = (gc[sl][ring_] >= 235)
                drk = (gc[sl][ring_] < 90) & ((sub_c.max(axis=2).astype(np.int16) - sub_c.min(axis=2))[ring_] < 40)
                if float(wht.mean()) + float(drk.mean()) >= 0.9 and float(wht.mean()) >= 0.45:
                    m_ = (cv2.dilate(cm, np.ones((3, 3), np.uint8)) > 0)
                    mm = np.zeros((H, W), bool)
                    mm[sl] = m_
                    mm &= ~covered
                    out[mm] = fill.astype(np.uint8)
    except Exception as exc_:
        print("  (coloured lettering sweep skipped:", exc_, ")")

    # Whatever dark mark is still inside a lettered white patch where the English page has no lettering is a leftover of the old text (a stroke tip that
    # ran into the outline, say). Small ones only; the picture-keeping rule above already protected real artwork.
    try:
        _near_e = cv2.dilate(ink_hard.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        _gout = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        for full, fill in []:
            ys_, xs_ = np.nonzero(full)
            sl = (slice(max(0, ys_.min() - 2), ys_.max() + 3), slice(max(0, xs_.min() - 2), xs_.max() + 3))
            cand_ = ((full[sl] > 0) & (_gout[sl] < 150) & ~_near_e[sl] & ~text_layer[sl].astype(bool) & ~covered_keep[sl]).astype(np.uint8)
            if not cand_.any():
                continue
            nn, ll, ss, _ = cv2.connectedComponentsWithStats(cand_, connectivity=8)
            for i in range(1, nn):
                if 3 <= ss[i, cv2.CC_STAT_AREA] <= 120 and max(ss[i, cv2.CC_STAT_WIDTH], ss[i, cv2.CC_STAT_HEIGHT]) <= 20:
                    mm = np.zeros((H, W), bool)
                    mm[sl] = ll == i
                    out[cv2.dilate(mm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = fill.astype(np.uint8)
        # tiny dark or red specks that are exactly as the colour page had them, sitting on white paper beside the lettered patch: old lettering tips
        _unch = (np.abs(out.astype(np.int16) - C_in.astype(np.int16)).sum(axis=2) < 30)
        _chr = out.max(axis=2).astype(np.int16) - out.min(axis=2)
        _spk = (((_gout < 110) & (_chr < 60)) | ((_chr >= 90) & (_gout < 170))) & _unch & ~covered_keep & ~(cv2.dilate((text_layer > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        for full, fill in accepted_fills:
            ys_, xs_ = np.nonzero(full)
            sl = (slice(max(0, ys_.min() - 16), ys_.max() + 17), slice(max(0, xs_.min() - 16), xs_.max() + 17))
            zone2 = (cv2.dilate(full[sl], np.ones((31, 31), np.uint8)) > 0)
            zone3 = (cv2.dilate(full[sl], np.ones((23, 23), np.uint8)) > 0)
            _art_here = np.zeros(zone2.shape, bool)
            for _am in art_text:
                _art_here |= (cv2.dilate(_am[sl], np.ones((15, 15), np.uint8)) > 0)
            cand_ = (_spk[sl] & zone2).astype(np.uint8)
            if not cand_.any():
                continue
            nn, ll, ss, _ = cv2.connectedComponentsWithStats(cand_, connectivity=8)
            for i in range(1, nn):
                if 20 <= ss[i, cv2.CC_STAT_AREA] <= 1200 and max(ss[i, cv2.CC_STAT_WIDTH], ss[i, cv2.CC_STAT_HEIGHT]) <= 60:
                    mm = (ll == i).astype(np.uint8)
                    if float(zone3[mm > 0].mean()) < 0.9 or _art_here[mm > 0].any():
                        continue
                    if int(((cv2.dilate(mm, np.ones((7, 7), np.uint8)) > 0) & covered[sl]).sum()) < 8:
                        continue                            # a leftover touches the wiped part of the patch; lettering elsewhere is left alone
                    ring_ = (cv2.dilate(mm, np.ones((9, 9), np.uint8)) > 0) & (mm == 0)
                    if float((_gout[sl][ring_] >= 225).mean()) >= 0.75:
                        m3 = np.zeros((H, W), bool)
                        m3[sl] = cv2.dilate(mm, np.ones((3, 3), np.uint8)) > 0
                        out[m3] = fill.astype(np.uint8)
    except Exception as exc_:
        pass

    for full in art_text:                          # undo the pre-clean there (it may have wiped part of the lettering)
        m_ = cv2.dilate(full, np.ones((3, 3), np.uint8)) > 0
        _am9 = int((full > 0).sum())
        for _fa, _ in accepted_fills:              # ... but never inside a bigger bubble that has been lettered (the loop of a Japanese character is a small white patch of its own)
            if (m_ & (_fa > 0)).any() and int((_fa > 0).sum()) > 1.5 * _am9:
                m_ &= ~(_fa > 0)
        out[m_] = C_in[m_]
        if base_out is not None:
            base_out[m_] = C_in[m_]

    # Japanese strokes cut by a bubble's outline (e.g. the second line of a note, half hidden by the panel border) fall outside
    # the white patch, so the fill above misses them. They are dark, neutral and absent from the English page.
    if leftover_bits:
        c_dark = (C.max(axis=2).astype(np.int16) - C.min(axis=2) < 48) & (gc < 110)
        e_near = cv2.dilate(ink_hard.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        for full, fill in accepted_fills:
            ys_, xs_ = np.nonzero(full)
            y0_, y1_, x0_, x1_ = max(0, ys_.min() - 24), ys_.max() + 25, max(0, xs_.min() - 24), xs_.max() + 25
            sl = (slice(y0_, y1_), slice(x0_, x1_))
            zone_ = (cv2.morphologyEx(full[sl], cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8)) > 0) & (full[sl] == 0) & ~covered[sl]   # notches in the patch only
            zone_ |= (full[sl] > 0) & ~covered[sl]                    # ... and the thin band the wipe keeps back from the outline
            _wide_ = (cv2.dilate(full[sl], np.ones((13, 13), np.uint8)) > 0) & ~covered[sl]
            cand_ = (c_dark[sl] & ~e_near[sl] & zone_).astype(np.uint8)
            if not cand_.any():
                continue
            # tiny specks of old lettering that ride on the bubble's outline: small isolated dark components just outside the white patch
            _sp = (c_dark[sl] & ~e_near[sl] & _wide_ & ~zone_).astype(np.uint8)
            if _sp.any():
                _ns, _ls, _ss, _ = cv2.connectedComponentsWithStats(_sp, connectivity=8)
                for _i in range(1, _ns):
                    if 4 <= _ss[_i, cv2.CC_STAT_AREA] <= 90 and max(_ss[_i, cv2.CC_STAT_WIDTH], _ss[_i, cv2.CC_STAT_HEIGHT]) <= 16:
                        _mm = np.zeros((H, W), bool)
                        _mm[sl] = _ls == _i
                        _ring = (cv2.dilate(_mm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~_mm
                        if float((gc[_ring] >= 200).mean()) >= 0.5:        # sits on white paper, not on artwork
                            out[cv2.dilate(_mm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = fill.astype(np.uint8)
                            leftover_n += 1
            nn, ll, ss, _ = cv2.connectedComponentsWithStats(cand_, connectivity=8)
            for i in range(1, nn):
                if 12 <= ss[i, cv2.CC_STAT_AREA] <= 2500 and max(ss[i, cv2.CC_STAT_WIDTH], ss[i, cv2.CC_STAT_HEIGHT]) <= 70:
                    m_ = np.zeros((H, W), bool)
                    m_[sl] = ll == i
                    m_ = cv2.dilate(m_.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    out[m_ & ~covered] = fill.astype(np.uint8)
                    leftover_n += 1

    # Caption boxes on a flat dark panel (white box on a black panel in the B/W scan, navy in the colour page). The colour
    # page may hold a different, leftover box there. First that old box is filled with the panel's own flat colour (measured
    # right around it), then the English box is placed with its lettering, with a dark outline like the old box had.
    dark_box_px = 0
    for em_full, _ea, _ef in (e_good if dark_boxes else []):
        ex, ey, ew_, eh_ = cv2.boundingRect(em_full)
        if ew_ * eh_ > 0.15 * H * W:
            continue
        pad = 45
        sl = (slice(max(0, ey - pad), min(H, ey + eh_ + pad)), slice(max(0, ex - pad), min(W, ex + ew_ + pad)))
        e_sub = em_full[sl]
        e_in = cv2.erode(e_sub, np.ones((7, 7), np.uint8)) > 0
        if int(e_in.sum()) < 300 or int((ink_hard[sl] & e_in).sum()) < 60:
            continue
        if int((e_in & ~covered[sl]).sum()) < 0.9 * int(e_in.sum()):
            continue
        cn_e, _ = cv2.findContours((e_sub > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cn_e or float((e_sub > 0).sum() / max(1.0, cv2.contourArea(cv2.convexHull(max(cn_e, key=cv2.contourArea))))) < 0.9:
            continue                                      # boxes only (smooth, nearly rectangular), not speech bubbles with tails
        if float((e_sub > 0).sum()) < 0.9 * ew_ * eh_:
            continue                                      # a round or cut-off bubble is not a caption box: it must not become a white rectangle
        ring = (cv2.dilate(e_sub, np.ones((31, 31), np.uint8)) > 0) & ~(cv2.dilate(e_sub, np.ones((9, 9), np.uint8)) > 0)
        cs, gs = C[sl], gc[sl]
        dark = ring & (gs < 110)
        if int(dark.sum()) < 0.3 * int(ring.sum()):
            continue
        q = (cs[dark] >> 4).astype(np.int32)
        keys, cnt = np.unique(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2], return_counts=True)
        kmode = keys[np.argmax(cnt)]
        sel = (q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]) == kmode
        P = np.median(cs[dark][sel], axis=0)
        if 0.114 * P[0] + 0.587 * P[1] + 0.299 * P[2] >= 110:
            continue
        near_all = np.abs(C.astype(np.int16) - P[None, None, :]).max(axis=2) <= 24        # panel colour, whole page
        if float(near_all[sl][ring].mean()) < 0.45:
            continue
        white_all = _white(C, white_thr) > 0
        # leftover old boxes of this panel: white regions with a dark outline, sitting in the panel colour, next to the new box
        near_new = cv2.dilate(em_full, np.ones((61, 61), np.uint8)) > 0
        erase = np.zeros((H, W), bool)
        ow, ocol = [], []
        for cf, _ca, _cfa in c_cands:
            if not (cf > 0)[near_new].any() or (covered & (cf > 0)).any():
                continue
            dil = cv2.dilate(cf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))) > 0
            band = dil & ~(cf > 0)
            ring2 = (cv2.dilate(cf, np.ones((75, 75), np.uint8)) > 0) & ~dil
            if not ring2.any() or float(near_all[ring2].mean()) < 0.85:
                continue
            dark_band = band & (gc < 110) & ~near_all
            erase |= (cf > 0) | (band & ~near_all)         # the old box, its outline and the faint halo round it
            if int(dark_band.sum()) > 0.3 * int(band.sum()):
                cn_o, _ = cv2.findContours((cf > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                per = max(1.0, sum(cv2.arcLength(c, True) for c in cn_o))
                ow.append(float(dark_band.sum()) / per)
                ocol.append(np.median(C[dark_band], axis=0))
        R = e_sub > 0
        ok = near_all[sl] | white_all[sl] | erase[sl] | (gs < 60)
        if float(ok[R].mean()) < 0.95:
            continue                                      # something else lies under the new box: leave it alone
        out[erase] = P.astype(np.uint8)
        if base_out is not None:
            base_out[erase] = P.astype(np.uint8)
        sub_out, sub_alpha = out[sl], alpha[sl]
        # a freshly drawn, straight-edged box (the English box's own edge is ragged): white inside, then the lettering
        rx, ry, rw, rh = cv2.boundingRect(e_sub)
        rect = np.zeros(R.shape, bool)
        rect[ry:ry + rh, rx:rx + rw] = True
        txt_ok = cv2.erode(e_sub, np.ones((5, 5), np.uint8)) > 0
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
            # soft edge: one pixel just outside and one just inside the frame at 50% opacity
            k3 = np.ones((3, 3), np.uint8)
            soft = [(cv2.dilate(outer, k3) > 0) & ~(outer > 0),                  # outside the frame
                    rect & ~(cv2.erode(rect.astype(np.uint8), k3) > 0)]          # inside the frame (the box's outer pixel ring)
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
        dark_box_px += int(R.sum())

    # the old coloured lettering: a small coloured shape standing on white paper. The passes below that put artwork back must never bring it back
    _oldlt = np.zeros((H, W), bool)
    try:
        _ch0 = (C_in.max(axis=2).astype(np.int16) - C_in.min(axis=2)) >= 45
        _n0, _l0, _s0, _ = cv2.connectedComponentsWithStats(_ch0.astype(np.uint8), connectivity=8)
        _wh0 = C_in.min(axis=2) >= 215
        _epap0 = (cv2.blur(ge, (9, 9)) >= 236) & ~(cv2.dilate((ge < 190).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)                  # bare paper on the English page
        for _i in range(1, _n0):
            _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _s0[_i]]
            if not (12 <= _a9 <= 9000) or max(_w9, _h9) > 260 or (max(_w9, _h9) >= 30 and min(_w9, _h9) <= 6):       # (a ruled line is not lettering)
                continue
            _sl = (slice(max(0, _y9 - 6), _y9 + _h9 + 6), slice(max(0, _x9 - 6), _x9 + _w9 + 6))
            _p9 = (_l0[_sl] == _i).astype(np.uint8)
            _r9 = (cv2.dilate(_p9, np.ones((9, 9), np.uint8)) > 0) & ~(cv2.dilate(_p9, np.ones((5, 5), np.uint8)) > 0)
            if not _r9.any() or float(_wh0[_sl][_r9].mean()) < 0.55:
                continue
            # a hair strand or a collar has the page's black contour round it and grey tone on the English page; lettering has neither
            _dr9 = float((gc[_sl][_r9] < 110).mean())
            if _dr9 < 0.06 or (_dr9 < 0.22 and float(_epap0[_sl][_p9 > 0].mean()) >= 0.35 and float(gc[_sl][_p9 > 0].std()) < 14):       # (one flat ink; hair is shaded)
                _oldlt[_sl] |= cv2.dilate(_p9, np.ones((5, 5), np.uint8)) > 0
    except Exception as exc_:  # noqa: BLE001
        print("  (old lettering map skipped:", exc_, ")")
    # Small floating labels on a flat dark panel (diagram pages): in the B/W scan each is a white halo with black lettering on a
    # black panel; in the colour page the matching Japanese label sits on the panel with its own white halo. The old halo is
    # filled with the panel's flat colour (measured on the page), then the English halo + lettering is copied in as it is.
    label_px = 0
    label_zone = np.zeros((H, W), bool)          # labels copied together with their own white patch
    if dark_boxes:
        dk = (gc < 110)
        qd = (C[dk] >> 4).astype(np.int32) if dk.any() else None
        if qd is not None and qd.shape[0] > 0.10 * H * W:
            keys_, cnt_ = np.unique(qd[:, 0] * 256 + qd[:, 1] * 16 + qd[:, 2], return_counts=True)
            km_ = keys_[np.argmax(cnt_)]
            if cnt_.max() >= 0.10 * H * W:
                sel_ = (qd[:, 0] * 256 + qd[:, 1] * 16 + qd[:, 2]) == km_
                Pn = np.median(C[dk][sel_], axis=0)
                near_p = np.abs(C.astype(np.int16) - Pn[None, None, :]).max(axis=2) <= 24
                white_c = (_white(C, white_thr) > 0) | _oldlt        # (coloured lettering inside a label belongs to the label)
                _cs8 = ((C.max(axis=2).astype(np.int16) - C.min(axis=2)) >= 30).astype(np.uint8)
                _n8c, _l8c, _s8c, _ = cv2.connectedComponentsWithStats(_cs8, connectivity=8)
                for _i in range(1, _n8c):
                    _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _s8c[_i]]
                    if 12 <= _a9 <= 1500 and max(_w9, _h9) <= 60:
                        _sl = (slice(max(0, _y9 - 4), _y9 + _h9 + 4), slice(max(0, _x9 - 4), _x9 + _w9 + 4))
                        _p9 = (_l8c[_sl] == _i).astype(np.uint8)
                        _r9 = (cv2.dilate(_p9, np.ones((5, 5), np.uint8)) > 0) & (_p9 == 0)
                        if _r9.any() and float((C[_sl][_r9].min(axis=1) >= 170).mean()) >= 0.6:
                            white_c[_sl] |= cv2.dilate(_p9, np.ones((3, 3), np.uint8)) > 0
                e_br = (ge >= 190).astype(np.uint8)
                nl_, ll_, st_, _ = cv2.connectedComponentsWithStats(e_br, connectivity=8)
                for i_ in range(1, nl_):
                    x_, y_, w_, h_, ar_ = st_[i_]
                    if ar_ < 600 or ar_ > 60000 or w_ > 0.45 * W or h_ > 0.45 * H:
                        continue
                    comp_ = ll_ == i_
                    ink_in = ink_hard & (cv2.dilate(comp_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
                    if int((ink_in & ~comp_).sum()) < 40:
                        continue
                    B = comp_ | (ink_in & (cv2.dilate(comp_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0))
                    B = cv2.morphologyEx(B.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
                    ringE = (cv2.dilate(B.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & ~(cv2.dilate(B.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
                    if not ringE.any() or float((ge[ringE] < 70).mean()) < 0.75:
                        continue                                  # not floating on a dark panel in the English page
                    _lq8 = [i for i in np.unique(lab_ink[ink_in]) if i > 0 and st_ink[i, 3] >= 9 and 20 <= st_ink[i, 4] <= 4000 and max(st_ink[i, 2], st_ink[i, 3]) <= 120]
                    if len(_lq8) < 2:
                        continue                                  # white artwork on black without any lettering in it
                    _mh8 = float(np.median([st_ink[i, 3] for i in _lq8]))
                    _yb8, _xb8 = np.nonzero(B)
                    _bx0, _bx1, _by0, _by1 = _xb8.min(), _xb8.max(), _yb8.min(), _yb8.max()
                    _sl8 = (slice(_by0, _by1 + 1), slice(max(0, _bx0 - int(1.2 * _mh8)), _bx1 + int(1.2 * _mh8) + 1))
                    _more8 = [i for i in np.setdiff1d(np.unique(lab_ink[_sl8]), _lq8) if i > 0 and 0.7 * _mh8 <= st_ink[i, 3] <= 1.35 * _mh8 and 0.15 * _mh8 <= st_ink[i, 2] <= 1.6 * _mh8 and st_ink[i, 1] >= _by0 - 2 and st_ink[i, 1] + st_ink[i, 3] <= _by1 + 3 and st_ink[i, 4] >= 0.25 * st_ink[i, 2] * st_ink[i, 3]
                              and (st_ink[i, 0] >= _bx1 - 0.6 * _mh8 or st_ink[i, 0] + st_ink[i, 2] <= _bx0 + 0.6 * _mh8)]
                    if len(_more8) >= 1:
                        if os.environ.get("LT_CLIP"):
                            print("LABELCUT", os.environ.get("LT_PAGE"), int(x_), int(y_), int(w_), int(h_), len(_more8))
                        continue                                  # the line of words runs on outside this label: half a label is worse than none
                    if any(int((B & (_v > 0)).sum()) > 0.05 * int(B.sum()) for _v in _leave):
                        continue                                  # left alone on purpose
                    if int((B & covered).sum()) > 0.05 * int(B.sum()):
                        continue                                  # already handled as a bubble / box
                    erase_pre = cv2.dilate(white_c.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    ringC = (cv2.dilate(B.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & ~(cv2.dilate(B.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
                    if float(near_p[ringC].mean()) < 0.6:
                        continue                                  # the colour page has no such panel here
                    okp = near_p | white_c | erase_pre
                    if os.environ.get('LT_CLIP'):
                        print('LABEL', os.environ.get('LT_PAGE'), int(x_), int(y_), int(w_), int(h_), round(float(okp[B].mean()), 3))
                    if float(okp[B].mean()) < 0.93:
                        continue                                  # artwork lies under it: leave it alone
                    # the old Japanese label on this spot: white pieces (no lettering left after the pre-clean) that touch it
                    nlc, llc, stc, _ = cv2.connectedComponentsWithStats((white_c & ~covered).astype(np.uint8), connectivity=8)
                    zone = cv2.dilate(B.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
                    erase_ = np.zeros((H, W), bool)
                    for j_ in np.unique(llc[zone & (llc > 0)]):
                        if stc[j_, cv2.CC_STAT_AREA] > 90000:
                            continue
                        mj = llc == j_
                        rj = (cv2.dilate(mj.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & ~mj
                        if float(near_p[rj].mean()) >= 0.85:
                            erase_ |= mj
                    erase_ = (cv2.dilate(erase_.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (near_p | white_c | erase_)
                    out[erase_ & ~covered] = Pn.astype(np.uint8)
                    if base_out is not None:
                        base_out[erase_ & ~covered] = Pn.astype(np.uint8)
                    Bp = B & (okp | erase_) & ~covered            # never over coloured lines / artwork
                    out[Bp] = (255.0 * (1.0 - alpha[Bp][:, None])).astype(np.uint8)
                    label_zone |= Bp
                    text_layer[Bp] = np.maximum(text_layer[Bp], alpha[Bp].astype(np.float32))
                    if base_out is not None:
                        base_out[Bp] = 255
                    covered |= Bp
                    label_px += int(Bp.sum())

    # Big lettering that spans a narrow bubble (and touches the outline on both sides) cuts the colour bubble's
    # white region into separate pieces. The English bubble interior tells us they are one bubble: fill only the
    # GAPS between the pieces, and only inside the English bubble, so nothing outside it is ever painted.
    reunited_px = 0
    for em_full, _ea, _ef in (e_good if reunite else []):
        ex, ey, ew_, eh_ = cv2.boundingRect(em_full)
        sl = (slice(max(0, ey - 5), ey + eh_ + 5), slice(max(0, ex - 5), ex + ew_ + 5))
        e_int = em_full[sl] > 0
        e_in = cv2.erode(em_full[sl], np.ones((5, 5), np.uint8)) > 0
        pieces = []
        for cf, _ca, _cfa in c_cands:
            sub = cf[sl] > 0
            n_c = int(sub.sum())
            if n_c >= 150 and int((sub & e_int).sum()) >= 0.6 * n_c:
                pieces.append(sub)
        if len(pieces) < 2 or len(pieces) > 5:
            continue                                      # only bubbles that really are split into separate pieces
        if float(np.median(gc[sl][e_in])) < 150:
            continue                                      # a dark panel (white halo around lettering on dark art), not a paper bubble
        if not any(int(((am[sl] > 0) & e_int).sum()) >= 0.6 * int((am[sl] > 0).sum()) for am in accepted_text_masks):
            continue                                      # and only around a bubble that already got English text
        union = np.logical_or.reduce(pieces)
        if int(e_int.sum()) > 2.2 * int(union.sum()):
            continue                                      # the English region is far bigger than the pieces: a panel background, not a bubble
        kk = int(np.clip(0.35 * min(ew_, eh_), 15, 61)) | 1
        closed = cv2.morphologyEx(union.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))) > 0
        if int((closed & ~union).sum()) > 0.5 * int(union.sum()):
            continue                                      # that would add far too much: not a simple split bubble
        hsv_s = cv2.cvtColor(C[sl], cv2.COLOR_BGR2HSV)
        letter0 = (gc[sl] < 130) | (hsv_s[..., 1] > 140) | (C[sl].min(axis=2) >= white_thr)   # ink, vivid SFX colour, or white
        gap_px = closed & ~union & e_in
        if REUNITE_DEBUG:
            print('   reunite candidate', (ex, ey, ew_, eh_), 'pieces', len(pieces), 'gap', int(gap_px.sum()), 'mid-tone fraction %.2f' % (int((gap_px & ~letter0).sum()) / max(1, int(gap_px.sum()))))
        if int(gap_px.sum()) < 300 or int((gap_px & ~letter0).sum()) > REUNITE_MAX_MID * int(gap_px.sum()):
            continue                                      # the gap holds mid-tone artwork (a crowd, a face), not just lettering
        letter_d = cv2.dilate(letter0.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0           # + anti-aliased halo
        todo = closed & e_in & ~covered[sl] & letter_d
        todo = todo & ~slid_old[sl]
        if int(todo.sum()) < 40:
            continue
        sub_out, sub_alpha = out[sl], alpha[sl]
        sub_out[todo] = (255.0 * (1.0 - sub_alpha[todo][:, None])).astype(np.uint8)
        _tl = text_layer[sl]
        _tl[todo] = np.maximum(_tl[todo], sub_alpha[todo].astype(np.float32))
        if base_out is not None:
            base_out[sl][todo] = 255
        covered[sl] |= todo
        reunited_px += int(todo.sum())

    # English-guided completion: the English page's bubble has a complete outline, so it says exactly where the bubble
    # is, even when big lettering in the colour bubble splits its white area into pieces. Where the colour page has a
    # dark outline right on the English bubble's boundary (the same bubble, same size), any part of the interior not yet
    # handled is wiped and receives the English lettering. Mid-tone artwork inside it means "not this bubble": skip.
    eguided_px = 0
    for em_full, _ea, _ef in (e_good if eguide else []):
        ex, ey, ew_, eh_ = cv2.boundingRect(em_full)
        sl = (slice(max(0, ey - 8), ey + eh_ + 8), slice(max(0, ex - 8), ex + ew_ + 8))
        e_int = em_full[sl] > 0
        e_in = cv2.erode(em_full[sl], np.ones((7, 7), np.uint8)) > 0
        if int(e_in.sum()) < 300 or int(e_in.sum()) > 0.04 * H * W:
            continue                                      # tiny, or as big as a panel background: not a speech bubble
        _dbg = lambda why, *v: EGUIDE_DEBUG and print('   e-guide', (ex, ey, ew_, eh_), why, *v)
        cn_e, _ = cv2.findContours(e_int.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cn_e:
            continue
        c_big = max(cn_e, key=cv2.contourArea)
        _tint_paper = False
        _med0 = np.median(C[sl][e_in], axis=0)
        if 205 <= float(_med0.min()) < white_thr:
            _tm0 = np.abs(C[sl].astype(np.int16) - _med0[None, None, :]).max(axis=2) <= 10
            _tint_paper = float(_tm0[e_in].mean()) >= 0.5
        if float(e_int.sum() / max(1.0, cv2.contourArea(cv2.convexHull(c_big)))) < (0.7 if _tint_paper else 0.88):      # a pale-tinted bubble can't go through the normal (white-paper) path, so spiky ones are taken here too
            _dbg('skip: not a smooth bubble shape (spiky or full of notches)')
            continue                                      # smooth bubbles only; spiky ones go through the normal path
        band = (cv2.dilate(em_full[sl], np.ones((7, 7), np.uint8)) > 0) & ~e_int      # the 3 px just outside the English bubble
        _ofr = float((gc[sl][band] < 120).mean()) if band.any() else 0.0
        _empty_paper = float((C[sl].min(axis=2)[e_in] >= white_thr).mean()) >= 0.985      # the colour page has nothing at all inside this English bubble: blank white paper exactly where the English bubble is
        if not band.any() or _ofr < (0.35 if _empty_paper else 0.6):
            _dbg('skip: colour outline on boundary only', round(_ofr, 2))
            continue                                      # no matching dark outline in the colour page: not the same bubble
        if int((ink_hard[sl] & e_in).sum()) < 60:
            continue                                      # an English region with no lettering in it is not a speech bubble
        if float(np.median(gc[sl][e_in])) < 150:
            continue                                      # dark panel: its Japanese lettering is outlined art, leave it for the user
        todo = e_in & ~covered[sl]
        n_todo = int(todo.sum())
        if n_todo < 60:
            _dbg('skip: little left to do', n_todo)
            continue
        white_c = C[sl].min(axis=2) >= white_thr
        _bg = None
        _med = np.median(C[sl][e_in], axis=0)
        if 205 <= float(_med.min()) < white_thr:                  # a bubble painted in the panel's pale tint (not pure white): that tint is its paper
            _tm = np.abs(C[sl].astype(np.int16) - _med[None, None, :]).max(axis=2) <= 10
            if float(_tm[e_in].mean()) >= 0.5:
                white_c = white_c | _tm
                _bg = _med
        content = (todo & ~white_c) | (todo & ink_hard[sl])
        if int(content.sum()) < 30:
            _dbg('skip: nothing to wipe/place', int(content.sum()))
            continue                                      # nothing left to wipe or to place
        hsv_s = cv2.cvtColor(C[sl], cv2.COLOR_BGR2HSV)
        # lettering = dark, or strongly coloured AND not light (a pale blue hair strand is artwork, a navy SFX is lettering)
        letter0 = (gc[sl] < 130) | ((hsv_s[..., 1] > 140) & (hsv_s[..., 2] < 190)) | white_c
        _letter_raw = letter0
        letter0 = cv2.dilate(letter0.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0       # + anti-aliased halo around lettering
        _tint_guard = _bg is not None                          # in a tinted bubble the halo is not widened: a screentone / skin dot pattern next to it must stay exactly as it is
        if int((todo & ~letter0).sum()) > min(0.12 * n_todo, 250) or int((todo & white_c).sum()) < 0.4 * n_todo:
            _dbg('skip: mid-tone artwork', round(int((todo & ~letter0).sum()) / n_todo, 2), 'white', round(int((todo & white_c).sum()) / n_todo, 2))
            continue                                      # mid-tone artwork in there: leave it alone
        if _tint_guard:      # in a tinted bubble a screentone / skin dot pattern beside the lettering keeps its dots: many small separate dark dots close together are artwork, never leftover lettering
            _dkb = (gc[sl] < 150).astype(np.uint8)
            _nd, _ld, _sd, _ = cv2.connectedComponentsWithStats(_dkb, connectivity=8)
            _small = np.zeros(_nd, bool); _small[1:] = _sd[1:, cv2.CC_STAT_AREA] <= 40
            _dots = _small[_ld].astype(np.float32)
            _tex = cv2.blur(_dots, (25, 25)) > 0.06
            if _tex.any():
                _texd = cv2.dilate(_tex.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                letter0 = (letter0 & ~_texd) | (_texd & (alpha[sl] > 0.25))        # the English letters themselves still land there, only the white halo is kept off the dots
        todo = todo & letter0                              # only white paper and lettering; leave any artwork pixel alone
        todo = todo & ~slid_old[sl]
        sub_out, sub_alpha = out[sl], alpha[sl]
        _bgv = np.full(3, 255.0) if _bg is None else _bg.astype(np.float32)
        sub_out[todo] = (_bgv[None, :] * (1.0 - sub_alpha[todo][:, None])).astype(np.uint8)
        _tl = text_layer[sl]
        _tl[todo] = np.maximum(_tl[todo], sub_alpha[todo].astype(np.float32))
        if base_out is not None:
            base_out[sl][todo] = 255 if _bg is None else _bg.astype(np.uint8)
        covered[sl] |= todo
        eguided_px += int(todo.sum())
        _dbg('APPLIED', n_todo)

    # Tinted information panels (a table on a slightly yellow panel): the colour edition blanked the table's lettering and
    # left white patches in the panel's tint. Fill the whole panel with its own tint, then place the English lettering on it
    # (with a 1 px white edge). Only panels that contain such white patches AND have English lettering on them are touched.
    panel_px = 0
    if tint_panels:
        Ci = C.astype(np.int16)
        cb, cg, cr_ = Ci[..., 0], Ci[..., 1], Ci[..., 2]
        cream = (cb >= 225) & (cb <= 250) & (cg >= 240) & (cr_ >= 250) & (cr_ - cb >= 8)
        n_cr, lab_cr, st_cr, _ = cv2.connectedComponentsWithStats(cream.astype(np.uint8), connectivity=8)
        keep_ids = [i for i in range(1, n_cr) if st_cr[i, cv2.CC_STAT_AREA] >= 3000]
        if keep_ids and int(st_cr[keep_ids, cv2.CC_STAT_AREA].max()) >= 15000:
            cr_mask = np.isin(lab_cr, keep_ids)
            c0 = np.median(C[cr_mask], axis=0)
            k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (301, 5))
            k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 121))
            # the panel = cream plus what lies between cream (and the speech boxes laid over it): a spot must be
            # enclosed both sideways and up/down, so the white page margin beside the panel is never taken
            n_cv, lab_cv = cv2.connectedComponents(covered.astype(np.uint8), connectivity=8)
            near_cr = cv2.dilate(cr_mask.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
            touch_ids = [i for i in np.unique(lab_cv[near_cr & covered]) if i > 0]          # only the boxes lying on this panel
            cov_here = np.isin(lab_cv, touch_ids)
            cm8 = (cr_mask | (cv2.dilate(cov_here.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)).astype(np.uint8)
            closed = (cv2.morphologyEx(cm8, cv2.MORPH_CLOSE, k_h) > 0) | (cv2.morphologyEx(cm8, cv2.MORPH_CLOSE, k_v) > 0)
            box = np.zeros((H, W), bool)                    # ...but never beyond the cream pieces' own outer bounds
            for i in keep_ids:
                bx_, by_, bw__, bh__ = (int(v) for v in st_cr[i, :4])
                box[max(0, by_ - 6):by_ + bh__ + 6, max(0, bx_ - 6):bx_ + bw__ + 6] = True
            closed &= box
            white_px = C.min(axis=2) >= 250
            patches = closed & white_px & ~covered
            # blanked table cells look like wide, short white pills: need several of them, not just any white area
            n_pl, _, st_pl, _ = cv2.connectedComponentsWithStats(patches.astype(np.uint8), connectivity=8)
            n_pills = sum(1 for i in range(1, n_pl)
                          if st_pl[i, cv2.CC_STAT_WIDTH] >= 50 and 12 <= st_pl[i, cv2.CC_STAT_HEIGHT] <= 90
                          and st_pl[i, cv2.CC_STAT_WIDTH] >= 2.2 * st_pl[i, cv2.CC_STAT_HEIGHT])
            blank_zone = np.zeros((H, W), bool)
            if n_pills >= 4 and int(patches.sum()) >= 0.03 * int(closed.sum()):
                for i in keep_ids:                              # big blanked blocks (a whole paragraph / title) are holes in the cream piece: they belong to the panel too
                    cnts_, _ = cv2.findContours((lab_cr == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    filled_ = np.zeros((H, W), np.uint8)
                    cv2.drawContours(filled_, cnts_, -1, 1, -1)
                    hw_ = (filled_ > 0) & box & (C.min(axis=2) >= 238) & ~cream & ~closed
                    n_h, lab_h, st_h, _ = cv2.connectedComponentsWithStats(hw_.astype(np.uint8), connectivity=8)
                    for j in range(1, n_h):                 # only big blank blocks; the art's small white highlights are left alone
                        if st_h[j, cv2.CC_STAT_AREA] >= 1500:
                            _bz = (cv2.dilate((lab_h == j).astype(np.uint8), np.ones((27, 27), np.uint8)) > 0) & box & (C.min(axis=2) >= 225)
                            closed |= _bz
                            blank_zone |= _bz
                inside = cv2.erode(closed.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0     # keeps clear of the panel outline
                strokes = (alpha > 0.15) & inside & ~covered & (C.min(axis=2) >= 130)      # the colour page's own black outlines are never painted over
                strokes |= (alpha > 0.15) & inside & ~covered & blank_zone                 # ...except inside blanked text blocks, where dark specks are Japanese leftovers
                # English strokes that belong to big linework (panel outline) are not lettering
                ids = np.unique(lab_ink[strokes & ink_hard])
                big_ids = [i for i in ids if i > 0 and st_ink[i, cv2.CC_STAT_AREA] >= 12000]
                if big_ids:
                    strokes &= ~np.isin(lab_ink, big_ids)
                _used_ids.discard(0)
                if _used_ids:                                    # letters that already stand in their bubble (and the frame drawn round them) are not laid on the panel a second time
                    _uc = np.array([(st_ink[i, 0] + st_ink[i, 2] / 2.0, st_ink[i, 1] + st_ink[i, 3] / 2.0) for i in _used_ids])
                    _dup = [i for i in np.unique(lab_ink[strokes & ink_hard]) if i > 0 and (int(i) in _used_ids or (st_ink[i, 2] >= 40 and st_ink[i, 3] >= 40 and int(((_uc[:, 0] > st_ink[i, 0]) & (_uc[:, 0] < st_ink[i, 0] + st_ink[i, 2]) & (_uc[:, 1] > st_ink[i, 1]) & (_uc[:, 1] < st_ink[i, 1] + st_ink[i, 3])).sum()) >= 3))]
                    if _dup:
                        strokes &= ~(cv2.dilate(np.isin(lab_ink, _dup).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                if int((strokes & ink_hard).sum()) >= 300:
                    n_b, lab_b, st_b, _ = cv2.connectedComponentsWithStats(cov_here.astype(np.uint8), connectivity=8)
                    bigcov = np.isin(lab_b, [i for i in range(1, n_b) if st_b[i, cv2.CC_STAT_AREA] >= 70000])
                    bigring = cv2.dilate(bigcov.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0       # a big speech box keeps its own white right up to its outline
                    paintable = closed & ~covered & ~bigring & (white_px | cream | strokes | blank_zone)
                    out[paintable] = c0.astype(np.uint8)
                    # white pill-bubbles already laid over the panel (their lettering is done): tint their paper to the panel colour
                    n_pc, lab_pc, st_pc, _ = cv2.connectedComponentsWithStats(cov_here.astype(np.uint8), connectivity=8)
                    pills = np.isin(lab_pc, [i for i in range(1, n_pc) if st_pc[i, cv2.CC_STAT_AREA] < 70000])
                    pills = cv2.erode(pills.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    mul = (c0 / 255.0).astype(np.float32)[None, :]
                    out[pills] = np.clip(out[pills].astype(np.float32) * mul, 0, 255).astype(np.uint8)
                    if base_out is not None:
                        base_out[paintable] = c0.astype(np.uint8)
                    retyped = 0
                    if retype:
                        try:
                            retyped = _retypeset_panel(out, base_out, text_layer, ge, alpha, ink_hard, lab_ink, st_ink, closed, inside,
                                                       cov_here, covered, pills, c0, retype)
                        except SystemExit:
                            raise
                        except Exception as e:  # noqa: BLE001
                            print(f"    retypeset skipped ({type(e).__name__}: {str(e)[:100]}) - lettering copied instead", flush=True)
                            retyped = 0
                    if retyped:
                        panel_px = int(paintable.sum())
                        strokes = np.zeros_like(strokes)
                    a_t = np.where(strokes, alpha, 0.0).astype(np.float32)
                    halo = (cv2.dilate((a_t > 0.3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & inside & ~covered & (C.min(axis=2) >= 130)
                    base_px = out[halo].astype(np.float32)
                    out[halo] = (base_px + (255.0 - base_px) * 1.0).astype(np.uint8)              # the 1 px white edge
                    out[strokes] = (np.where(halo[strokes][:, None], 255.0, c0[None, :]) * (1.0 - a_t[strokes][:, None])).astype(np.uint8)
                    text_layer[strokes] = np.maximum(text_layer[strokes], a_t[strokes])
                    panel_px = int(paintable.sum())

    margin_px = 0
    if margin_text:
        # Loose dialogue on the white page margin / gutter: English ink where the colour page is
        # solid white for a 5x5 neighbourhood, away from bubbles.
        bright = cv2.erode(_white(C, white_thr), np.ones((5, 5), np.uint8)) > 0
        cand = (ge < 110) & bright & ~covered
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        keep = np.zeros((H, W), bool)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= 30:
                keep |= lab == i
        keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        keep &= cv2.erode(_white(C, white_thr), np.ones((3, 3), np.uint8)) > 0
        keep &= ~covered
        out[keep] = (C[keep] * (1.0 - alpha[keep][:, None])).astype(np.uint8)
        margin_px = int(keep.sum())

    # English bubbles that found no home in the colour page -> flag for review.
    # Only regions that are blank white on the colour side count: that is where a bubble should
    # have been accepted but was not. (Regions with colour artwork in them are just artwork.)
    cwhite = _white(C, white_thr) > 0
    unplaced = []
    unplaced_mask = np.zeros((H, W), bool)
    for full, carea, farea in e_good:
        inner = cv2.erode(full, k) > 0
        e_ink = ink_hard & inner
        if e_ink.sum() < 60 or cwhite[inner].mean() < 0.8 or same_drawing(inner) >= max_iou:
            continue
        if (covered & inner).sum() / max(1, inner.sum()) < 0.5:
            ys, xs = np.nonzero(full)
            unplaced_mask |= full > 0
            unplaced.append({"bbox": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
                             "e_ink": int(e_ink.sum())})

    # Lettering that sits directly on the artwork, outside any bubble (chapter titles, free dialogue, SFX):
    # English-only ink = dark on the English page where the colour page has no linework. Screentone dots and
    # hatching are rejected by size, stroke thickness and hole count, so only solid lettering survives.
    free_px = 0
    if free_text:
        c_near = cv2.dilate((gc < 150).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        skip = cv2.dilate((covered | unplaced_mask | e_bubble_union).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        cand = (ink_hard & ~c_near & ~skip).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n_f, lab_f, st_f, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        comps = []                                       # (bbox, mask) of bold, compact, hole-poor shapes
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
                continue                                  # a big part of this lettering sits on colour linework
            if cv2.distanceTransform(sub, cv2.DIST_L2, 3).max() < 3.0:
                continue                                  # thin strokes: linework, hatching
            (_, _), (rw, rh), _ = cv2.minAreaRect(cv2.findNonZero(sub))
            if max(rw, rh) > 5.0 * max(1.0, min(rw, rh)):
                continue                                  # long thin shape: a line, not a letter
            cn, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier is not None and sum(1 for hh in hier[0] if hh[3] != -1) > 6:
                continue                                  # many holes = a screentone blob
            comps.append((x, y, w, h, sub))
        # lettering comes in words: keep only groups of >= 3 similar-height shapes standing side by side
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
            core = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            halo = (cv2.dilate(keep.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~core & (ge > 235) & ~covered
            out[halo] = 255                               # the white outline the English lettering has
            out[core] = (out[core] * (1.0 - alpha[core][:, None])).astype(np.uint8)
            free_px = int(core.sum())

    blocks_out, nudges_applied, state, psd_data = [], [], None, None
    centre_stats = {}
    _fixed = label_zone if label_zone.any() else None
    if auto_centre:
        centre_stats = {}
        _shapes = get_shapes(C_in) if use_model else []
        centre_stats['model_bubbles'] = len(_shapes)
        _mv = auto_centre_nudges(text_layer, covered, nudges or [], stats=centre_stats, respect_hand=not centre_all, skip=fit_zone, shapes=_shapes, page=out, fixed=_fixed)
        if os.environ.get("LT_MOVES"):
            import json as _j; os.makedirs(os.environ["LT_MOVES"], exist_ok=True); open(os.environ["LT_MOVES"] + "/" + os.environ.get("LT_PAGE", "x") + ".json", "w").write(_j.dumps(_mv))
        centre_stats["moved"] = len(_mv)
        nudges = _mv + ([] if centre_all else list(nudges or []))
    if nudges or report_blocks or want_layers:
        if report_blocks:
            state = {"out": out.copy(), "layer": text_layer, "covered": covered}      # for instant re-nudging in the window
        if want_layers:
            base_final = out.copy()
            tm = text_layer > 0.005
            base_final[tm] = base_out[tm]                                              # the page without any English lettering
            psd_data = {"base": base_final, "layer": text_layer, "original": C_in}
        blocks_out, nudges_applied = apply_nudges(out, text_layer, covered, nudges or [])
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
    # Menu tables (rows of lettered cells with a label column and leader lines); done last so nothing else can disturb them. The colour page still carries its own short
    # Japanese labels, leader lines that start where the Japanese word ends, and Japanese inside the cells. Rebuild the rows:
    # cells are filled white and lettered; in the label column every neutral (black / white / grey) pixel is wiped to white and
    # the English labels, bullets and leader lines are laid in from the English page. Coloured artwork is never touched.
    if tables:
        cands_t = sorted((b["bbox"] for b in accepted if b["bbox"][2] >= 380 and 50 <= b["bbox"][3] <= 100), key=lambda b: b[1])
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
            for b in accepted:                                    # the panel the cells sit in
                bx_, by_, bw_, bh_ = b["bbox"]
                if bx_ <= cx0 - 100 and bx_ + bw_ >= cx1 and by_ <= cy0 and by_ + bh_ >= cy1:
                    px0, pby0 = bx_, by_
                    break
            else:                                                 # the menu's own panel was set aside as one big white region: its left edge bounds the label column
                for sk in skipped:
                    if "large irregular white region" not in str(sk.get("why", "")) or not sk.get("bbox"):
                        continue
                    bx_, by_, bw_, bh_ = sk["bbox"]
                    if bx_ <= cx0 - 100 and bx_ + bw_ >= cx1 and by_ <= cy0 and by_ + bh_ >= cy1:
                        px0, pby0 = bx_, by_
                        break
            elong = (cv2.morphologyEx(ink_hard.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 260), np.uint8)) > 0) | \
                    (cv2.morphologyEx(ink_hard.astype(np.uint8), cv2.MORPH_OPEN, np.ones((90, 1), np.uint8)) > 0)
            elong = cv2.dilate(elong.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            a_all = np.where(elong, 0.0, alpha).astype(np.float32)
            zone = np.zeros((H, W), bool)
            for (bx_, by_, bw_, bh_) in chain:                    # cells
                sl = (slice(by_ + 2, by_ + bh_ - 1), slice(bx_ + 2, bx_ + bw_ - 1))
                out[sl] = (255.0 * (1.0 - a_all[sl])[..., None]).astype(np.uint8)
                zone[sl] = True
                if tbase is not None:
                    tbase[sl] = 255
            ly0, ly1, lx0, lx1 = max(0, cy0 - 8), min(H, cy1 + 2), px0 + 12, cx0 - 2          # label column
            sub = (slice(ly0, ly1), slice(lx0, lx1))
            Cs = C[sub].astype(np.int16)
            _chroma = Cs.max(axis=2) - Cs.min(axis=2)
            _bright = Cs.mean(axis=2)
            # white paper, black / grey lettering and leader lines go; pale tints (a window, sky) and the dark linework touching them are artwork and stay
            _art = ((_chroma >= 16) & (_bright > 120)) | (_chroma >= 48)
            _near_art = cv2.dilate(_art.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            neutral = ((_chroma < 16) & (_bright >= 200)) | ((_chroma < 48) & (_bright < 200) & ~_near_art)
            base = np.where(neutral[..., None], 255.0, C[sub].astype(np.float32))
            out[sub] = (base * (1.0 - a_all[sub])[..., None]).astype(np.uint8)
            zone[sub] = True
            if tbase is not None:
                tbase[sub] = np.where(neutral[..., None], 255, C[sub]).astype(np.uint8)
            # the table's title (coloured Japanese lettering on the white panel, above the first row): wipe it to white and lay in the English title
            ty0 = (pby0 + 12) if pby0 is not None else max(0, cy0 - 150)
            ty1 = ly0 - 4
            tx0, tx1 = px0 + 14, cx1 - 2
            if ty1 - ty0 >= 40 and tx1 - tx0 >= 200:
                tsl = (slice(ty0, ty1), slice(tx0, tx1))
                if int((a_all[tsl] > 0.5).sum()) >= 300:                    # the English page has a title here
                    out[tsl] = (255.0 * (1.0 - a_all[tsl])[..., None]).astype(np.uint8)
                    zone[tsl] = True
                    if tbase is not None:
                        tbase[tsl] = 255
            table_px = int(zone.sum())

    # Small white sign boards (price signs, name plates): a clean rectangle with a dark border on the English page, the same rectangle on the colour page.
    # Handwriting touching their border can leave specks or a whole board untouched above, so do these boards as a whole: interior white, English lettering on top.
    sign_px = 0
    try:
        _done_sign = []
        chroma_c = C.max(axis=2).astype(np.int16) - C.min(axis=2).astype(np.int16)
        _raw_w = (ge >= 200).astype(np.uint8)
        for ew in (_raw_w, cv2.morphologyEx(_raw_w, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))):
            n_s, lab_s, st_s, _ = cv2.connectedComponentsWithStats(ew, connectivity=4)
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
                    return min([float(b_.any(axis=0).mean()) for b_ in band] + [float(b_.any(axis=1).mean()) for b_ in bandv])
                if _sides(ge, 120) < 0.8 or _sides(gc, 130) < 0.6:
                    continue
                ix0, ix1, iy0, iy1 = bx + 2, bx + bw - 2, by + 2, by + bh - 2
                _yb = None
                for _y in range(min(C.shape[0] - 1, by + bh + 8), by + bh - 12, -1):    # the colour board's own bottom border line (it need not sit where the English one does)
                    if float((gc[_y, ix0:ix1] < 130).mean()) > 0.75:
                        _yb = _y
                        break
                if _yb is not None:
                    while _yb > iy0 + 10 and float((gc[_yb - 1, ix0:ix1] < 130).mean()) > 0.5:
                        _yb -= 1
                    iy1 = _yb
                isl = (slice(iy0, iy1), slice(ix0, ix1))
                cin = C[isl]
                ok = (chroma_c[isl] < 28) & (gc[isl] >= 170)
                dark_c = gc[isl] < 120
                if float(ok.mean()) < 0.5 or float((ok | dark_c).mean()) < 0.93:
                    continue                                    # not a plain white board on the colour page (artwork inside)
                if int((alpha[isl] > 0.5).sum()) < 60:
                    continue                                    # the English board is empty
                a_s = alpha[isl].copy()
                for _m_ in (a_s[:1], a_s[-1:], a_s[:, :1], a_s[:, -1:]):   # the English board's own border line never comes across
                    _m_[...] = 0
                out[isl] = (255.0 * (1.0 - a_s)[..., None]).astype(np.uint8)
                sign_px += int(bw * bh)
                _done_sign.append((bx, by))

    except Exception as exc_:
        print("  (sign boards skipped:", exc_, ")")

    # A long black outline (a bubble's edge, a panel border) that borders a white fill must never be whitened: the colour page's own linework is
    # put back wherever it was painted over next to an accepted bubble. (The cleaned colour page holds no Japanese strokes of that size, so only real linework qualifies.)
    outline_px = 0
    try:
        if accepted_fills:
            _dk = ((gc < 100) & (chroma_c < 45)).astype(np.uint8)
            _nl, _ll, _stl, _ = cv2.connectedComponentsWithStats(_dk, connectivity=8)
            _left = np.bincount(_ll[(_dk > 0) & (out.min(axis=2) < 140)].ravel(), minlength=_nl).astype(np.float64)
            # only linework that mostly survived counts (a bubble edge nicked by a fill); a glyph / sound effect that was erased on purpose has nothing left and stays erased
            _bigc = np.zeros(_nl, bool); _bigc[1:] = (_stl[1:, cv2.CC_STAT_AREA] >= 500) & (_left[1:] >= 0.6 * _stl[1:, cv2.CC_STAT_AREA])
            _big = _bigc[_ll]
            _big = (cv2.dilate(_big.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (gc < 215)        # with its soft anti-aliased edge
            _zone = np.zeros((H, W), np.uint8)
            for _f, _fi in accepted_fills:
                _zone |= (_f > 0).astype(np.uint8)
            _zone = (cv2.dilate(_zone, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.erode(_zone, np.ones((9, 9), np.uint8)) > 0)      # only the rim of a fill, where a bubble's edge meets it
            _zin = np.zeros((H, W), np.uint8)
            for _f, _fi in accepted_fills:
                _zin |= (_f > 0).astype(np.uint8)
            _zall = (cv2.dilate(_zin, np.ones((13, 13), np.uint8)) > 0)              # a spike / contour that pokes into the fill (its tip is enclosed by white) is the same linework: put it back too
            _ext_ids = np.unique(_ll[(_dk > 0) & ~(cv2.dilate(_zin, np.ones((31, 31), np.uint8)) > 0)])      # only linework that carries on outside the fill (a contour / spike), never a glyph or outline lying wholly inside it
            _ext = np.isin(_ll, _ext_ids[_ext_ids > 0])
            _lost = _big & (_zone | (_zall & _ext)) & (out.min(axis=2) >= 225) & ~(cv2.dilate((text_layer > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            if _lost.any():
                out[_lost] = C[_lost]
                # ... and the coloured inside of that spike / contour right beside it, so no white seam stays across it
                _seam = (cv2.dilate(_lost.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (out.min(axis=2) >= 225) & (C.min(axis=2) < 225) & ~_oldlt & ~(cv2.dilate((text_layer > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                out[_seam] = C[_seam]
                outline_px = int(_lost.sum())
    except Exception as exc_:  # noqa: BLE001
        print("  (outline restore skipped:", exc_, ")")
    try:
        # a hair tip / collar point that pokes into a bubble is drawn on both pages: keep the colour page's own, whole
        _zf = np.zeros((H, W), np.uint8)
        for _f, _fi in accepted_fills:
            _zf |= (_f > 0).astype(np.uint8)
        if _zf.any():
            _gci = cv2.cvtColor(C_in, cv2.COLOR_BGR2GRAY)
            _nw = C_in.min(axis=2) < 225
            _np9, _lp9, _sp9, _ = cv2.connectedComponentsWithStats((_nw & (_zf > 0)).astype(np.uint8), connectivity=8)
            _out9 = cv2.dilate((_nw & (_zf == 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            # English artwork = ink that runs on outside the bubble; a letter lies wholly inside it and proves nothing
            _ein9 = np.bincount(lab_ink[(_zf > 0) & (lab_ink > 0)], minlength=n_lab).astype(np.float64)
            _art9 = _ein9 < 0.8 * np.maximum(1, st_ink[:, cv2.CC_STAT_AREA]); _art9[0] = False
            _edk9 = cv2.dilate(_art9[lab_ink].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            _epap = (cv2.blur(ge, (9, 9)) >= 236) & ~(cv2.dilate((ge < 190).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)                      # bare paper on the English page
            _chi = C_in.max(axis=2).astype(np.int16) - C_in.min(axis=2)
            for _i in np.unique(_lp9[_out9 & (_lp9 > 0)]):
                _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _sp9[_i]]
                if not (40 <= _a9 <= 6000):
                    continue
                _sl = (slice(max(0, _y9 - 2), _y9 + _h9 + 2), slice(max(0, _x9 - 2), _x9 + _w9 + 2))
                _p9 = _lp9[_sl] == _i
                _d9 = _p9 & (_gci[_sl] < 120)
                _ctr9 = float((_p9 & (_gci[_sl] < 90) & (_chi[_sl] < 45)).sum()) / max(1, _a9)          # its own black contour: a strand of hair has one, a coloured glyph has not
                _own9 = _ctr9 >= 0.08 and float((_chi[_sl][_p9] >= 60).mean()) >= 0.25         # coloured inside with a black contour: hair or cloth, whatever the English page has there
                if int(_d9.sum()) < 12 or (not _own9 and float(_edk9[_sl][_d9].mean()) < 0.7):
                    continue
                _s9c = _p9 & (_chi[_sl] >= 80)
                if float(_oldlt[_sl][_p9].mean()) > 0.3:
                    continue
                if _ctr9 < 0.12 and int(_s9c.sum()) >= 6 and int(_s9c.sum()) >= 0.12 * _a9 and float(_epap[_sl][_s9c].mean()) > 0.35:
                    continue                                          # strong colour where the English page is bare paper: a scrap of the old coloured lettering
                if float((out[_sl][_p9].astype(np.int16) - C_in[_sl][_p9]).__abs__().max(axis=1).mean()) < 6:
                    continue
                _p9 = cv2.dilate(_p9.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                out[_sl][_p9] = C_in[_sl][_p9]
                text_layer[_sl][_p9] = 0
                if os.environ.get("LT_CLIP"):
                    print("TIP", os.environ.get("LT_PAGE"), _x9, _y9, _w9, _h9, _a9)
    except Exception as exc_:  # noqa: BLE001
        print("  (tips skipped:", exc_, ")")

    # dots and strokes that the first cleaning took away right beside lettering that was then left in Japanese: put them back, so that line is whole again
    try:
        if _leave:
            _lv9 = np.zeros((H, W), np.uint8)
            for _v in _leave:
                if id(_v) not in _nolet:
                    _lv9 |= (_v > 0).astype(np.uint8)
            if _lv9.any():
                _lv9 = cv2.dilate(_lv9, np.ones((91, 91), np.uint8)) > 0
                _df9 = (np.abs(C_in.astype(np.int16) - C.astype(np.int16)).max(axis=2) > 12)
                _n9, _l9, _s9, _ = cv2.connectedComponentsWithStats(cv2.dilate((_df9 & _lv9).astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
                for _i in range(1, _n9):
                    _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _s9[_i]]
                    _sl = (slice(_y9, _y9 + _h9), slice(_x9, _x9 + _w9))
                    _p9 = _l9[_sl] == _i
                    if float(covered[_sl][_p9].mean()) > 0.05 or float((text_layer[_sl][_p9] > 0.05).mean()) > 0.02:
                        continue
                    out[_sl][_p9] = C_in[_sl][_p9]
                    if os.environ.get("LT_CLIP"):
                        print("UNCLEAN", os.environ.get("LT_PAGE"), _x9, _y9, _w9, _h9)
    except Exception as exc_:  # noqa: BLE001
        print("  (line restore skipped:", exc_, ")")

    # a coloured glyph of the old lettering that was wiped except for the end that touches a frame line: wipe the rest of it too
    try:
        if accepted_fills:
            _zb = np.zeros((H, W), np.uint8)
            for _f, _fi in accepted_fills:
                if min(_fi) >= 250:
                    _zb |= (_f > 0).astype(np.uint8)
            _zb = cv2.dilate(_zb, np.ones((25, 25), np.uint8)) > 0
            _cc9 = (C_in.max(axis=2).astype(np.int16) - C_in.min(axis=2)) >= 70
            _n9, _l9, _s9, _ = cv2.connectedComponentsWithStats((_cc9 & _zb).astype(np.uint8), connectivity=8)
            _still = _cc9 & (np.abs(out.astype(np.int16) - C_in.astype(np.int16)).max(axis=2) <= 40)          # still shows the old coloured ink
            _still2 = (np.abs(out.astype(np.int16) - C_in.astype(np.int16)).max(axis=2) <= 40) & ((C_in.max(axis=2).astype(np.int16) - C_in.min(axis=2)) >= 25)
            _gone = ~_still
            for _i in range(1, _n9):
                _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _s9[_i]]
                if not (80 <= _a9 <= 6000):
                    continue
                _sl = (slice(max(0, _y9 - 3), _y9 + _h9 + 3), slice(max(0, _x9 - 3), _x9 + _w9 + 3))
                _p9 = _l9[_sl] == _i
                _g9 = float(_gone[_sl][_p9].mean())
                if not (0.6 <= _g9 < 1.0):
                    continue
                _r9 = (cv2.dilate((_p9 & _still[_sl]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & _still2[_sl]
                if int(_r9.sum()) < 4:
                    continue
                out[_sl][_r9] = 255
                if os.environ.get("LT_CLIP"):
                    print("REMNANT", os.environ.get("LT_PAGE"), _x9, _y9, _w9, _h9, _a9, round(_g9, 2))
    except Exception as exc_:  # noqa: BLE001
        print("  (remnants skipped:", exc_, ")")

    # one letter of the old coloured lettering left standing (it runs over the panel's frame, say) while the rest of the word was wiped and the English word stands there: wipe it too
    try:
        if accepted_fills:
            _ch9 = C_in.max(axis=2).astype(np.int16) - C_in.min(axis=2)
            _n9, _l9, _s9, _ = cv2.connectedComponentsWithStats((_ch9 >= 60).astype(np.uint8), connectivity=8)
            _dif9 = np.abs(out.astype(np.int16) - C_in.astype(np.int16)).max(axis=2) > 60
            _wh9 = C_in.min(axis=2) >= 215
            _gl = []
            for _i in range(1, _n9):
                _x9, _y9, _w9, _h9, _a9 = [int(v) for v in _s9[_i]]
                if not (60 <= _a9 <= 9000) or max(_w9, _h9) > 220 or max(_w9, _h9) < 12:
                    continue
                _sl = (slice(max(0, _y9 - 6), _y9 + _h9 + 6), slice(max(0, _x9 - 6), _x9 + _w9 + 6))
                _p9 = (_l9[_sl] == _i).astype(np.uint8)
                _r9 = (cv2.dilate(_p9, np.ones((9, 9), np.uint8)) > 0) & ~(cv2.dilate(_p9, np.ones((5, 5), np.uint8)) > 0)
                _in9 = cv2.erode(_p9, np.ones((3, 3), np.uint8)) > 0
                if not _r9.any() or float(_wh9[_sl][_r9].mean()) < 0.8 or int(_in9.sum()) < 15 or float(cv2.cvtColor(C_in[_sl], cv2.COLOR_BGR2GRAY)[_in9].std()) > 16:
                    continue
                _sw = (slice(max(0, _y9 - 24), _y9 + _h9 + 24), slice(max(0, _x9 - 24), _x9 + _w9 + 24))
                _pw = (_l9[_sw] == _i).astype(np.uint8)
                _rw9 = (cv2.dilate(_pw, np.ones((41, 41), np.uint8)) > 0) & ~(cv2.dilate(_pw, np.ones((17, 17), np.uint8)) > 0) & (_ch9[_sw] < 60)
                _mn9 = C_in[_sw].min(axis=2)
                _tone = float(((_mn9 > 110) & (_mn9 < 238))[_rw9].mean()) if _rw9.any() else 0.0            # paper white (or a black line) all round, not a tinted picture with a white halo round the letter
                _gl.append((_i, _x9, _y9, _w9, _h9, _a9, float(_dif9[_sl][_p9 > 0].mean()), np.median(C_in[_sl][_in9], axis=0), _sl, _p9, _tone))
            for _rn in range(3):
                _hit9 = False
                for _k9, _g in enumerate(_gl):
                    if _g[6] >= 0.6 or _g[10] > 0.12:
                        continue
                    _sib = [q for q in _gl if q[6] >= 0.6 and np.abs(q[7] - _g[7]).max() <= 40 and
                            max(q[1] - _g[1] - _g[3], _g[1] - q[1] - q[3]) <= 0.6 * max(_g[3], _g[4], 40) and max(q[2] - _g[2] - _g[4], _g[2] - q[2] - q[4]) <= 0.6 * max(_g[3], _g[4], 40)]
                    if not _sib or sum(q[5] for q in _sib) < 0.25 * _g[5]:
                        continue
                    _pd = cv2.dilate(_g[9], np.ones((5, 5), np.uint8)) > 0
                    _pd |= (cv2.dilate(_g[9], np.ones((41, 41), np.uint8)) > 0) & (_ch9[_g[8]] >= 40) & ((_l9[_g[8]] == 0) | (_s9[_l9[_g[8]], 4] < 60))
                    _sub = out[_g[8]]; _sc = C_in[_g[8]]
                    _pd &= (_ch9[_g[8]] >= 25) | (_sc.min(axis=2) > 120)
                    _pd &= text_layer[_g[8]] <= 0.02
                    _sub[_pd] = 255
                    # the last crumbs of its soft edge: tiny specks that belonged to that letter, and its faint shadow on the white
                    _bg5 = (slice(max(0, _g[2] - 30), min(H, _g[2] + _g[4] + 30)), slice(max(0, _g[1] - 30), min(W, _g[1] + _g[3] + 30)))
                    _nc5, _lc5 = cv2.connectedComponents((C_in[_bg5].min(axis=2) < 246).astype(np.uint8), connectivity=8)
                    _gm5 = _l9[_bg5] == _g[0]
                    _id5 = np.unique(_lc5[_gm5]); _id5 = _id5[_id5 > 0]
                    _zn5 = cv2.dilate(_gm5.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
                    _o5 = out[_bg5]; _tx5 = cv2.dilate((text_layer[_bg5] > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    _ns5, _ls5, _ss5, _ = cv2.connectedComponentsWithStats((_o5.min(axis=2) < 246).astype(np.uint8), connectivity=8)
                    for _j5 in range(1, _ns5):
                        _m5 = _ls5 == _j5
                        if _ss5[_j5, 4] <= 60 and _zn5[_m5].all() and not _tx5[_m5].any() and (np.isin(_lc5[_m5], _id5).any() or _ss5[_j5, 4] <= 14):
                            _o5[_m5] = 255
                    _zw5 = (cv2.dilate(_gm5.astype(np.uint8), np.ones((57, 57), np.uint8)) > 0) | (cv2.dilate(np.isin(_l9[_bg5], [q[0] for q in _sib]).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)      # (its own small strokes, too)
                    _ns5, _ls5, _ss5, _ = cv2.connectedComponentsWithStats((_o5.min(axis=2) < 222).astype(np.uint8), connectivity=8)
                    for _j5 in range(1, _ns5):                    # and coloured specks a little further off
                        _m5 = _ls5 == _j5
                        if _ss5[_j5, 4] <= 24 and _zw5[_m5].all() and not _tx5[_m5].any() and int((_o5[_m5].max(axis=1).astype(np.int16) - _o5[_m5].min(axis=1)).max()) >= 25:
                            _m5 = (cv2.dilate(_m5.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (_o5.min(axis=2) >= 60) | _m5
                            _o5[_m5 & ~_tx5] = 255
                    _f5 = _zn5 & (_o5.min(axis=2) >= 222) & ~_tx5 & (cv2.erode((_o5.min(axis=2) >= 222).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                    _o5[_f5] = 255
                    # where it covered a black frame line, the line is drawn on straight across, in its own colour
                    _dk9 = (_sc.max(axis=2) < 90) & ~_pd
                    for _ax in (0, 1):
                        _D = _dk9 if _ax == 0 else _dk9.T; _Q = _pd if _ax == 0 else _pd.T
                        for _r in range(_D.shape[0]):
                            _q = np.nonzero(_Q[_r])[0]
                            if not len(_q):
                                continue
                            _d = np.nonzero(_D[_r])[0]
                            _lf, _rt = _d[_d < _q[0]], _d[_d > _q[-1]]
                            if len(_lf) >= 4 and len(_rt) >= 4 and _q[0] - _lf[-1] <= 4 and _rt[0] - _q[-1] <= 4 and len(_q) <= 60:
                                _col = np.median(np.concatenate([(_sc[_r] if _ax == 0 else _sc[:, _r])[_lf[-4:]], (_sc[_r] if _ax == 0 else _sc[:, _r])[_rt[:4]]]), axis=0)
                                if _ax == 0:
                                    _sub[_r, _lf[-1]:_rt[0] + 1] = _col
                                else:
                                    _sub[_lf[-1]:_rt[0] + 1, _r] = _col
                    _gl[_k9] = _g[:6] + (1.0,) + _g[7:]; _hit9 = True
                    if os.environ.get("LT_CLIP"):
                        print("KANA", os.environ.get("LT_PAGE"), _g[1:6], round(_g[6], 2), len(_sib))
                if not _hit9:
                    break
            # the other way round: most of the word stands on the picture and stays Japanese, and only its last letter fell on a white patch: that patch goes back to Japanese too, so the word is whole
            _off = [q for q in _gl if q[6] < 0.3 and q[10] > 0.12]
            if os.environ.get("LT_CLIP"):
                for q in _off:
                    print("KANAOFF", os.environ.get("LT_PAGE"), q[1:6], round(q[10], 2))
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
                    if int(_ff.sum()) < 60000 and float(_ff[_g[8]][_g[9] > 0].mean()) > 0.6 and sum(1 for q in _gl if q[6] >= 0.6 and float(_ff[q[8]][q[9] > 0].mean()) > 0.6) <= 2:
                        _fd = cv2.dilate(_f.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                        out[_fd] = C_in[_fd]; text_layer[_fd] = 0
                        if os.environ.get("LT_CLIP"):
                            print("KANABACK", os.environ.get("LT_PAGE"), _g[1:6], len(_chain))
    except Exception as exc_:  # noqa: BLE001
        print("  (left-over letters skipped:", exc_, ")")

    # stray scraps of the English page's artwork (a few short thin dashes of hair or contour) that came along inside a bubble: thin, tiny and far from any lettering
    try:
        if accepted_fills:
            _tz = np.zeros((H, W), np.uint8)
            for _f, _fi in accepted_fills:
                _tz |= (_f > 0).astype(np.uint8)
            _tl_m = ((text_layer > 0.3) & (_tz > 0)).astype(np.uint8)
            _nt, _lt_, _stt, _ = cv2.connectedComponentsWithStats(_tl_m, connectivity=8)
            _big_t = np.zeros((H, W), np.uint8)
            _bigids = [i for i in range(1, _nt) if _stt[i, cv2.CC_STAT_AREA] >= 150]
            if _bigids:
                _big_t[np.isin(_lt_, _bigids)] = 1
                _near_big = cv2.dilate(_big_t, np.ones((141, 141), np.uint8)) > 0
                for i in range(1, _nt):
                    a_ = int(_stt[i, cv2.CC_STAT_AREA]); w_ = int(_stt[i, cv2.CC_STAT_WIDTH]); h_ = int(_stt[i, cv2.CC_STAT_HEIGHT])
                    if a_ >= 150 or a_ < 6:
                        continue
                    if max(w_, h_) < 2.0 * min(w_, h_) or max(w_, h_) > 60:
                        continue
                    _cm = _lt_ == i
                    # lettering a few px from a block is punctuation; these lie well away from every block of lettering
                    _dd = cv2.dilate(_big_t, np.ones((101, 101), np.uint8)) > 0
                    if _dd[_cm].any():
                        continue
                    _yc9, _xc9 = int(_stt[i, 1]) + h_ // 2, int(_stt[i, 0]) + w_ // 2
                    if any(_f[_yc9, _xc9] > 0 and int((_f > 0).sum()) < 20000 and not (_big_t[_f > 0]).any() for _f, _fi in accepted_fills):
                        continue                          # a small bubble whose own lettering is this thin
                    _m3 = cv2.dilate(_cm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    out[_m3] = C[_m3]
                    text_layer[_m3] = 0
    except Exception as exc_:  # noqa: BLE001
        print("  (stray scraps skipped:", exc_, ")")

    halo_px = 0
    if dark_boxes:
        try:
            _prot = np.zeros((H, W), bool)
            for _f, _fi in accepted_fills:
                _prot |= _f > 0
            for _v in _leave:
                _prot |= cv2.dilate((_v > 0).astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
            halo_px = halo_labels(out, C_in, Ew, _prot)
        except Exception as exc_:  # noqa: BLE001
            print("  (panel labels skipped:", exc_, ")")
        try:
            halo_px += empty_panel_text(out, C_in, Ew)
        except Exception as exc_:  # noqa: BLE001
            print("  (empty panel text skipped:", exc_, ")")

    try:
        small_signs(out, C_in, [_c[0] for _c in c_cands], [_f for _f, _fi in accepted_fills], alpha, st_ink, lab_ink, text_layer)
    except Exception as exc_:  # noqa: BLE001
        print("  (small signs skipped:", exc_, ")")
    try:
        divided_signs(out, C_in, [_c[0] for _c in c_cands], alpha, st_ink, lab_ink, text_layer)
    except Exception as exc_:  # noqa: BLE001
        print("  (ruled signs skipped:", exc_, ")")
    burst_n = 0
    try:
        burst_n = burst_bubbles(out, C, ge, gc, ink_hard, alpha, st_ink, lab_ink, n_lab, protect=None, only=_burst_masks) if _burst_masks else 0
    except Exception as exc_:  # noqa: BLE001
        print("  (soft-edged bubbles skipped:", exc_, ")")
    if tint_list:
        try:
            burst_n += burst_bubbles(out, C, ge, gc, ink_hard, alpha, st_ink, lab_ink, n_lab, protect=None, tint_list=tint_list)
        except Exception as exc_:  # noqa: BLE001
            print("  (pale-tint bubbles skipped:", exc_, ")")
    dark_n = 0
    if dark_boxes:
        try:
            dark_n = dark_bubbles(out, C, ge, gc, skip_mask=covered)
        except Exception as exc_:  # noqa: BLE001
            print("  (dark bubbles skipped:", exc_, ")")
    second_n, second_left = 0, []
    if text_hits:
        try:
            _placed = set()                                       # English letters that really stand on the page (not those of a bubble that was left alone in the end)
            for _i in _used_ids:
                _ly9, _lx9 = int(st_ink[_i, 1] + st_ink[_i, 3] // 2), int(st_ink[_i, 0] + st_ink[_i, 2] // 2)
                if not any((_v[max(0, _ly9 - 14):_ly9 + 15, max(0, _lx9 - 14):_lx9 + 15] > 0).any() for _v in _leave):
                    _placed.add(int(_i))
            second_n, second_left = second_look(out, C_in, text_hits, alpha, ge, st_ink, lab_ink, text_layer, _placed)
        except Exception as exc_:  # noqa: BLE001
            print("  (second look skipped:", exc_, ")")
    report = {"second_look": second_n, "text_left": second_left, "dark_bubbles": dark_n, "burst_bubbles": burst_n, "accepted": len(accepted), "skipped": skipped, "unplaced_english": unplaced, "clipped": clipped, "cleaned_first": len(cleaned_pre),
              "margin_text_px": margin_px, "free_text_px": free_px, "reunited_px": reunited_px, "eguided_px": eguided_px, "dark_box_px": dark_box_px, "label_px": label_px, "panel_px": panel_px, "table_px": table_px, "halo_labels": halo_px, "leftover_bits": leftover_n, "centre": centre_stats, "text_blocks": blocks_out, "nudges_applied": nudges_applied, "_state": state, "_psd": psd_data, "bubbles": accepted}
    return out, report


# --------------------------------------------------------------------------- #
# Thumbnails for page matching
# --------------------------------------------------------------------------- #
def small_ink(path) -> np.ndarray:
    img = imread(path)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t = cv2.resize(g, (64, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (255.0 - cv2.GaussianBlur(t, (0, 0), 1.2)).astype(np.float32), img.shape[1] / img.shape[0]


def _norm(t: np.ndarray) -> np.ndarray:
    t = t - t.mean()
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


# --------------------------------------------------------------------------- #
# match
# --------------------------------------------------------------------------- #
_G: dict = {}


def _verify(job):
    cpath, cands, is_spread = job
    C = imread(cpath)
    fc = sift_feats(cv2.cvtColor(C, cv2.COLOR_BGR2GRAY))
    gc = cv2.cvtColor(C, cv2.COLOR_BGR2GRAY)
    best = None
    for cand in cands:
        imgs = [imread(p) for p in cand]
        E = join_spread(imgs[0], imgs[1]) if len(imgs) == 2 else imgs[0]
        ge = cv2.cvtColor(E, cv2.COLOR_BGR2GRAY)
        r = register(sift_feats(ge), fc)
        blurred = False
        if r is None:
            r = register_gray(ge, gc)
            blurred = r is not None
        if r and (best is None or r[1] > best[1][1]):
            best = (cand, r, blurred)
        if r and r[1] >= 150:  # clearly right, stop early
            break
    if best is None:
        return cpath, None
    cand, (M, n, err), blurred = best
    return cpath, {"english": [str(p) for p in cand], "inliers": n, "err": round(err, 2), "M": M.tolist(), "blurred": blurred}


def _match_ok(r, min_inliers: int) -> bool:
    """A match is trusted with enough agreeing points. The blur fallback finds fewer points by nature, so it is
    trusted at a lower count as long as they agree to within a pixel."""
    if not r:
        return False
    if r["inliers"] >= min_inliers:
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
    mp = Path(a.map) if getattr(a, "map", None) else work_dir(out_dir) / "matches.json"
    try:                                  # same pages, none changed since the last matching: reuse it (saves the slowest start-up step)
        old_rows = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None
        if old_rows and [r["color"] for r in old_rows] == [str(p) for p in cpages] and \
                all(r.get("sig") == _file_sig([r["color"], *r["english"]]) and r.get("sig") for r in old_rows):
            c = {s_: sum(r["status"] == s_ for r in old_rows) for s_ in ("ok", "weak", "none")}
            print(f"matches reused from the last run (no page file changed)   ok={c['ok']} weak={c['weak']} none={c['none']}")
            return old_rows
    except Exception:
        pass
    cache = work_dir(out_dir) / "thumbs_cache.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    ct = load_thumbs(cpages, cache, a.workers)
    et = load_thumbs(epages, cache, a.workers)

    # index: singles + (page i, page i+1) spreads inside one folder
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

    jobs = []
    for ci, cp in enumerate(cpages):
        t, aspect = ct[ci]
        if aspect > 0.95:  # landscape: spread (either two joined English pages, or one already-joined file)
            img = imread(cp)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            tt = 255.0 - cv2.GaussianBlur(cv2.resize(g, (128, 96), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 1.2)
            cands = []
            if len(p_idx):
                sc = p_mat @ _norm(tt)
                cands += [(float(sc[j]), (epages[p_idx[j]], epages[p_idx[j] + 1])) for j in np.argsort(-sc)[: a.shortlist]]
            if len(l_idx):
                sc = l_mat @ _norm(cv2.resize(tt, (64, 96), interpolation=cv2.INTER_AREA))
                cands += [(float(sc[j]), (epages[l_idx[j]],)) for j in np.argsort(-sc)[: a.shortlist]]
            cands.sort(key=lambda x: -x[0])
            jobs.append((cp, [c for _, c in cands[: a.shortlist]], True))
        else:
            sc = s_mat @ _norm(t)
            top = np.argsort(-sc)[: a.shortlist]
            jobs.append((cp, [(epages[j],) for j in top], False))

    print(f"  verifying {len(jobs)} pages with SIFT ...")
    results, t0 = {}, time.time()
    with ProcessPoolExecutor(a.workers, initializer=_worker_init) as ex:
        for n, (cp, res) in enumerate(ex.map(_verify, jobs, chunksize=2), 1):
            results[cp] = res
            if n % 25 == 0 or n == len(jobs):
                print(f"    {n}/{len(jobs)}  ({time.time() - t0:.0f}s)", flush=True)

    # second pass: unresolved pages inherit position from resolved neighbours in the same folder
    epos = {p: i for i, p in enumerate(epages)}
    for f in cfolders:
        fp = pages_in(f)
        ok = [(i, epos[Path(results[p]["english"][0])]) for i, p in enumerate(fp)
              if _match_ok(results.get(p), a.min_inliers) and len(results[p]["english"]) == 1]
        for i, p in enumerate(fp):
            r = results.get(p)
            if _match_ok(r, a.min_inliers):
                continue
            guesses = set()
            for j, e in ok:
                if abs(j - i) <= 3:
                    guesses.add(e + (i - j))
            guesses = [epages[g] for g in sorted(guesses) if 0 <= g < len(epages)]
            if guesses and not _is_spread(p):
                _, rr = _verify((p, [(g,) for g in guesses], False))
                if rr and (not r or rr["inliers"] > r["inliers"]):
                    results[p] = rr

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
        return False


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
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
    for pick in (lambda q: Path(q).name, lambda q: f"{Path(q).parent.name} - {Path(q).name}"):      # two folders with the same name: use longer names for those
        seen: dict = {}
        for q in parents:
            seen.setdefault(short[q].lower(), []).append(q)
        for qs in seen.values():
            if len(qs) > 1:
                for q in qs:
                    short[q] = pick(q)
    seen_n: dict = {}
    for q in parents:                                      # still the same: number them
        k = short[q].lower()
        seen_n[k] = seen_n.get(k, 0) + 1
        if seen_n[k] > 1:
            short[q] = f"{short[q]} ({seen_n[k]})"
    return short


def _process_safe(args):
    """One page failing (for example out of memory) must not stop the whole run: report it and carry on with the next page."""
    try:
        return _process(args)
    except Exception as e:  # noqa: BLE001
        row = args[0]
        print(f"FAILED page, left unmade: {Path(row['color']).name}  ({type(e).__name__}: {str(e)[:120]})", flush=True)
        stub = {"accepted": -1, "unplaced_english": [], "clipped": [], "skipped": [], "margin_text_px": 0, "centre": {}}
        return (row["color"], str(flat_out(args[1], Path(row["color"]), args[3])), stub, False, None, None)


def _process(args):
    row, out_root, opts, dup_names = args
    cpath = Path(row["color"])
    dst = flat_out(out_root, cpath, dup_names)
    C = imread(cpath)
    imgs = [imread(p) for p in row["english"]]
    E = join_spread(imgs[0], imgs[1]) if len(imgs) == 2 else imgs[0]
    M = np.array(row["M"], np.float64)
    o = dict(opts)
    nd = _nudges_for(o.pop("nudge_path", None)).get(cpath.name)
    fmt, keep_orig = o.pop("fmt", "jpg"), o.pop("psd_original", False)
    out, rep = composite(C, E, M, nudges=nd, want_layers=fmt in ("psd", "both"), **o)
    pd = rep.pop("_psd", None)
    if fmt in ("jpg", "both"):
        save_page(dst, out, cpath)
    if pd is not None:
        write_psd(dst.with_suffix(".psd"), pd["base"], pd["layer"], pd["moves"], pd["original"] if keep_orig else None)
    rep["_state"] = None
    flag = bool(rep["unplaced_english"] or rep["clipped"])
    return str(cpath), str(dst), rep, flag, C, out


def cmd_run(a, rows=None):
    rows = rows or json.loads(Path(a.map).read_text(encoding="utf-8"))
    todo = [r for r in rows if r["status"] == "ok" or (a.include_weak and r["status"] == "weak")]
    skipped = len(rows) - len(todo)
    out_root = Path(a.out)
    dup_names = out_folders([r["color"] for r in rows])         # decided from every page of the run, so it does not change when some are already made
    if dup_names:
        print(f"{len(dup_names)} source folders - one sub-folder each in {out_root}:", flush=True)
        for _q in dup_names.values():
            print("   " + _q, flush=True)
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
            if _need and all(x.exists() for x in _need):
                _had += 1
            else:
                _keep.append(r)
        if _had:
            print(f"{_had} page(s) already in the output folder are left exactly as they are (skip existing is on)")
        todo = _keep
    if not getattr(a, "bw_process", False):
        # pages that are black & white in the colour set (cover/credits/ads taken from the official English release) already
        # carry English: they are copied through untouched, never retypeset
        import shutil
        dn = dup_names
        keep_rows, bw = [], 0
        for r in todo:
            cp_ = Path(r["color"])
            try:
                im_ = cv2.resize(imread(cp_), (380, 600), interpolation=cv2.INTER_AREA).astype(int)
                gray_ = float((im_.max(axis=2) - im_.min(axis=2)).mean()) < 3.0
            except Exception:
                gray_ = False
            if gray_:
                dst_ = flat_out(out_root, cp_, dn)
                dst_.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cp_, dst_)
                bw += 1
            else:
                keep_rows.append(r)
        if bw:
            print(f"{bw} black-and-white page(s) taken to be in English already, copied through unchanged (to letter them, turn on \"Also letter black-and-white pages\" / --process-bw)")
        todo = keep_rows
    ai = run_ai_scan(a, [Path(r["color"]) for r in rows], out_root)
    if ai == "dryrun":
        return
    if getattr(a, "no_text_finder", False):
        os.environ["LT_NO_TEXTFINDER"] = "1"
    else:
        run_text_finder([Path(r["color"]) for r in todo])
    npath = getattr(a, "nudges", None) or str(NUDGE_FILE)
    nd_all = load_nudges(npath)
    if nd_all:
        print(f"using hand adjustments for {len(nd_all)} page(s) from {npath}", flush=True)
    opts = dict(white_thr=a.white_thr, inset=a.inset, margin_text=a.margin_text,
                clean_japanese=a.clean_japanese, free_text=a.free_text, ai=ai, nudge_path=npath, auto_centre=getattr(a, "auto_centre", True), centre_all=getattr(a, "centre_all", False), dark_boxes=getattr(a, "dark_boxes", True), tint_panels=getattr(a, "tint_panels", True), tables=getattr(a, "tables", True), retype=_retype_cfg(a, Path(a.out)),
                fmt=getattr(a, "format", "jpg"), psd_original=getattr(a, "psd_original", False))
    print(f"compositing {len(todo)} pages ({skipped} unmatched pages left alone) -> {out_root}")
    if getattr(a, "format", "jpg") in ("jpg", "both") and todo:
        print(f"JPEG quality, taken from each colour page: {jpeg_summary(r['color'] for r in todo)}", flush=True)
    review_dir = work_dir(out_root) / "_review"
    log = []
    left_rows: list = []
    second_total = 0
    t0 = time.time()
    failed_pages: list = []
    # never start more workers than the free memory can carry (13 workers on 0.3 GB free is what killed earlier runs)
    _force = bool(getattr(a, "force_workers", False))
    _want = max(1, int(a.workers))

    def _fit(gb: float) -> int:
        """How many workers to start right now, for pages that need `gb` of memory each."""
        if _force:
            return _want if gb <= GB_PER_WORKER else max(1, (_want + 1) // 2)
        free = hardware_info().get("ram_free_gb")
        return _want if not free else max(1, min(_want, int((free - 1.2) // gb)))

    def _is_double(r) -> bool:
        im = cv2.imdecode(np.fromfile(str(r["color"]), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        return im is not None and im.shape[1] > 1.15 * im.shape[0]
    _doubles = {r["color"] for r in todo if _is_double(r)}
    if _force:
        _fr = hardware_info().get("ram_free_gb")
        print(f"using {_want} worker(s), as you asked (double pages: {_fit(2 * GB_PER_WORKER)})", flush=True)
        if _fr and _fr < _want * GB_PER_WORKER + 1.0:
            print(f"  note: that needs about {_want * GB_PER_WORKER + 1.0:.0f} GB of free memory and {_fr:.1f} GB is free - the PC may crawl. Close other programs or choose fewer workers", flush=True)
    _last_nw = 0
    from concurrent.futures.process import BrokenProcessPool
    _pending = [r for r in todo if r["color"] not in _doubles] + [r for r in todo if r["color"] in _doubles]       # double pages need twice the memory: last, with fewer workers
    _done_n = 0
    _limit = 10 ** 6
    while _pending:
        _dbl = _pending[0]["color"] in _doubles
        _same = [r for r in _pending if (r["color"] in _doubles) == _dbl]
        _nw = min(_limit, _fit(2 * GB_PER_WORKER if _dbl else GB_PER_WORKER), len(_same))
        _batch = _same if _force or _nw >= _want else _same[:max(16, 5 * _nw)]           # short of memory: look again after a few pages, and add workers when some has come free
        if not _force and _nw != _last_nw:
            print(f"  {_nw} worker(s)" + (" (double pages)" if _dbl else "") + (f" - more do not fit in the free memory right now" if _nw < min(_want, len(_same)) else ""), flush=True)
            _last_nw = _nw
        _got: set = set()
        try:
            with ProcessPoolExecutor(_nw, initializer=_worker_init) as ex:
                for (cp, dst, rep, flag, C, out) in ex.map(_process_safe, [(r, out_root, opts, dup_names) for r in _batch], chunksize=1):
                    _got.add(cp)
                    _done_n += 1
                    n = _done_n
                    log.append({"color": cp, "output": dst, "bubbles": rep["accepted"], "unplaced_english": len(rep["unplaced_english"]), "clipped": len(rep["clipped"]),
                                "skipped": len(rep["skipped"]), "margin_px": rep["margin_text_px"],
                                "centre_hand_kept": rep.get("centre", {}).get("hand", 0)})
                    if rep["accepted"] == -1:
                        failed_pages.append(Path(cp).name)
                        continue
                    second_total += rep.get("second_look", 0)
                    left_rows += [(Path(cp).name, *q) for q in rep.get("text_left", [])]
                    if flag or rep["accepted"] == 0:
                        h = 1100 / C.shape[0]
                        both = np.hstack([cv2.resize(C, None, fx=h, fy=h), cv2.resize(out, None, fx=h, fy=h)])
                        try:
                            imwrite(review_dir / (Path(cp).parent.name + "__" + Path(dst).stem + ".jpg"), both, 85)
                        except Exception as e:  # noqa: BLE001
                            print(f"  (side-by-side picture for {Path(dst).name} not saved: {e})", flush=True)
                    if n % 10 == 0 or n == len(todo):
                        print(f"  {n}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
            _pending = [r for r in _pending if r["color"] not in _got]
        except (BrokenProcessPool, MemoryError) as e:  # noqa: BLE001
            _pending = [r for r in _pending if r["color"] not in _got]
            if _nw > 1:
                _nw = _limit = max(1, _nw // 2)
                print(f"a worker ran out of memory ({type(e).__name__}) - carrying on with {_nw} worker(s) for the {len(_pending)} remaining page(s)", flush=True)
            else:
                print(f"out of memory even with one worker - {len(_pending)} page(s) left unmade; close other programs and run again (finished pages are kept)", flush=True)
                for r in _pending:
                    failed_pages.append(Path(r["color"]).name)
                _pending = []
    # pages that failed inside a worker (memory) are tried again, one at a time, once the other workers are gone
    _retry = [r for r in todo if Path(r["color"]).name in set(failed_pages)]
    for _round in range(2):
        if not _retry:
            break
        import gc as _gc
        _gc.collect()
        print(f"trying the {len(_retry)} page(s) that ran out of memory again, one at a time (round {_round + 1})", flush=True)
        _still = []
        try:
            with ProcessPoolExecutor(1, initializer=_worker_init) as ex1:
                for (cp, dst, rep, flag, C, out) in ex1.map(_process_safe, [(r, out_root, opts, dup_names) for r in _retry], chunksize=1):
                    if rep["accepted"] == -1:
                        _still.append(next(r for r in _retry if r["color"] == cp))
                        continue
                    second_total += rep.get("second_look", 0)
                    left_rows += [(Path(cp).name, *q) for q in rep.get("text_left", [])]
                    failed_pages[:] = [nm for nm in failed_pages if nm != Path(cp).name]
                    log[:] = [l0 for l0 in log if l0["color"] != cp]
                    log.append({"color": cp, "output": dst, "bubbles": rep["accepted"], "unplaced_english": len(rep["unplaced_english"]), "clipped": len(rep["clipped"]),
                                "skipped": len(rep["skipped"]), "margin_px": rep["margin_text_px"],
                                "centre_hand_kept": rep.get("centre", {}).get("hand", 0)})
                    print(f"  made: {Path(dst).name}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  retry stopped: {type(e).__name__}", flush=True)
            break
        _retry = _still
        if _still:
            time.sleep(10)
    if failed_pages:
        print(f"{len(failed_pages)} page(s) could not be made (most likely out of memory - use fewer workers). Run again and only these are redone:", flush=True)
        for nm in failed_pages:
            print("   " + nm, flush=True)
    _rows_out = list(log)
    if getattr(a, "skip_existing", False) and log and (work_dir(out_root) / "report.csv").exists():
        try:                                                  # keep the earlier report rows of the pages that were left alone
            with open(work_dir(out_root) / "report.csv", newline="", encoding="utf-8-sig") as f0:
                _old = [r0 for r0 in csv.DictReader(f0)]
            _now = {r0["color"] for r0 in log}
            _rows_out = [r0 for r0 in _old if r0.get("color") not in _now and set(r0.keys()) == set(log[0].keys())] + list(log)
        except Exception:  # noqa: BLE001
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
        print(f"  (list of left-over Japanese not saved: {e})", flush=True)
    flagged = sum(1 for r in log if r["unplaced_english"] or r["clipped"] or r["bubbles"] == 0)
    kept = sum(r.get("centre_hand_kept", 0) for r in log)
    if kept:
        print(f"note: {kept} block(s) on {sum(1 for r in log if r.get('centre_hand_kept'))} page(s) were NOT centred because you moved them by hand "
              f"(see report.csv, column centre_hand_kept; run with --centre-all to centre them too)")
    print(f"done. {flagged} pages flagged - side-by-sides in {review_dir}, full log in report.csv")
    if getattr(a, "clean_unmatched", False):
        left = [Path(r["color"]) for r in rows if r not in todo]
        if left:
            print(f"{len(left)} pages had no English match - cleaning them only")
            cmd_clean(a, pages=left, out_root=out_root)


# --------------------------------------------------------------------------- #
# Look-only AI backends (Gemini API / local manga-ocr) and the scan that feeds the cache
# --------------------------------------------------------------------------- #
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
        m = re.search(r"\[.*\]", t, re.S)
        if not m:
            return out
        try:
            data = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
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
        try:                                           # a request that never answers must not freeze the whole run
            self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90000))
        except Exception:  # noqa: BLE001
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
            score = (not preview, ver, flash and not lite, not lite)   # stable first, then newest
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
        for attempt in range(4):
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
                msg = str(e)
                if re.search(r"API key|API_KEY_INVALID|PERMISSION_DENIED|UNAUTHENTICATED|\b40[13]\b", msg, re.I):
                    raise SystemExit(f"Gemini rejected the request (key or permission problem): {msg[:300]}")
                time.sleep(min(30.0, 2 ** attempt + random.random()))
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
                inter = float((r & tgt).sum())
                tot += 2 * inter / max(1.0, float(r.sum() + tgt.sum()))
            sc = tot / len(samples)
        except Exception:  # noqa: BLE001
            continue
        scored.append((sc, fp))
        if sc > best[1]:
            best = (fp, sc)
    if log and scored:
        top = sorted(scored, reverse=True)[:3]
        print("    font match: " + ", ".join(f"{Path(f).name} {s:.2f}" for s, f in top) + f"  (of {len(scored)} fonts)", flush=True)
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
    ys, xs = np.nonzero(m > 0.05)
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
        nb = batch if n == "gemini" else min(batch, 4)           # small steps so progress shows often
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
            print(f"[{n}] PROBLEM: {type(e).__name__}: {e}", flush=True)
            bad += 1
    print("self-test " + ("passed" if not bad else f"finished with {bad} problem(s)"), flush=True)
    sys.exit(1 if bad else 0)


# --------------------------------------------------------------------------- #
# clean (no English pages needed)
# --------------------------------------------------------------------------- #
def _clean_one(args):
    src, dst, white_thr, ai, out_root = args
    review_name = Path(src).parent.name + "__" + Path(dst).stem + ".jpg"
    src, dst = Path(src), Path(dst)
    C = imread(src)
    out, cl = clean_bubbles(C, white_thr=white_thr, ai=ai)
    if cl:
        save_page(dst, out, src)
        h = 1100 / C.shape[0]
        both = np.hstack([cv2.resize(C, None, fx=h, fy=h), cv2.resize(out, None, fx=h, fy=h)])
        imwrite(work_dir(out_root) / "_review_clean" / review_name, both, 85)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(src, dst)               # untouched pages are copied byte-for-byte
    return str(src), str(dst), cl


def cmd_clean(a, pages: list[Path] | None = None, out_root: Path | None = None):
    out_root = Path(out_root or a.out)
    if pages is None:
        folders = collect_folders(a.color, a.color_glob)
        pages = [p for f in folders for p in pages_in(f)]
    ai = run_ai_scan(a, pages, out_root)
    if ai == "dryrun":
        return
    dup_names = out_folders(pages)
    jobs = [(p, flat_out(out_root, p, dup_names), a.white_thr, ai, out_root) for p in pages]
    print(f"cleaning {len(jobs)} colour pages -> {out_root}")
    log, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers, initializer=_worker_init) as ex:
        for n, (src, dst, cl) in enumerate(ex.map(_clean_one, jobs, chunksize=2), 1):
            log.append({"page": src, "output": dst, "bubbles_cleaned": len(cl)})
            if n % 25 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}  ({time.time() - t0:.0f}s)", flush=True)
    work_dir(out_root).mkdir(parents=True, exist_ok=True)
    with open(work_dir(out_root) / "clean_report.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["page", "output", "bubbles_cleaned"])
        w.writeheader()
        w.writerows(log)
    changed = sum(1 for r in log if r["bubbles_cleaned"])
    print(f"done. {changed} of {len(log)} pages needed cleaning - before/after images in {work_dir(out_root) / '_review_clean'}")


# --------------------------------------------------------------------------- #
# pair (single page; for tuning)
# --------------------------------------------------------------------------- #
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
                         clean_japanese=a.clean_japanese, free_text=a.free_text, ai=ai, auto_centre=getattr(a, "auto_centre", True), centre_all=getattr(a, "centre_all", False), dark_boxes=getattr(a, "dark_boxes", True), tint_panels=getattr(a, "tint_panels", True), tables=getattr(a, "tables", True), retype=_retype_cfg(a, Path(a.out)),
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


# --------------------------------------------------------------------------- #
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
        p.add_argument("--skip-existing", dest="skip_existing", action="store_true", default=False,
                       help="do NOT overwrite pages that already exist in the output folder: only pages that are missing there are made (re-run a big batch without redoing finished pages)")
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
        p.add_argument("--free-text", action="store_true",
                       help="also move English lettering that sits on the artwork outside any bubble (chapter titles, free dialogue, SFX)")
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
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"               # no library in this run can see the GPU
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


# ====================================================================== the window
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
        crypt32, k32 = ctypes.windll.crypt32, ctypes.windll.kernel32            # type: ignore[attr-defined]
        k32.LocalFree.argtypes = [ctypes.c_void_p]
        if not crypt32.CryptProtectData(ctypes.byref(bin_), "lettering transplant", None, None, None, 0, ctypes.byref(bout)):
            return None
        try:
            return base64.b64encode(ctypes.string_at(bout.pbData, bout.cbData)).decode("ascii")
        finally:
            k32.LocalFree(bout.pbData)
    except Exception:  # noqa: BLE001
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
        crypt32, k32 = ctypes.windll.crypt32, ctypes.windll.kernel32            # type: ignore[attr-defined]
        k32.LocalFree.argtypes = [ctypes.c_void_p]
        if not crypt32.CryptUnprotectData(ctypes.byref(bin_), None, None, None, None, 0, ctypes.byref(bout)):
            return None
        try:
            return ctypes.string_at(bout.pbData, bout.cbData).decode("utf-8")
        finally:
            k32.LocalFree(bout.pbData)
    except Exception:  # noqa: BLE001
        return None
_work = work_dir


AUTOLOG = HERE / "lettering_transplant_last_run.log"
NUDGES = NUDGE_FILE      # hand adjustments (in your app-data folder); the command-line tool reads the same file


def _load_nudges() -> dict:
    try:
        return json.loads(NUDGES.read_text(encoding="utf-8")).get("pages", {})
    except Exception:  # noqa: BLE001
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
            continue
    return ""


class FolderList(_TtkLabelFrame):
    """A small list of folders (Add / Remove) plus a sub-folder name filter."""

    def __init__(self, master, title: str, glob: str, hint: str):
        super().__init__(master, text=title, padding=8)
        self.columnconfigure(0, weight=1)
        self.lb = tk.Listbox(self, height=3, activestyle="none", exportselection=False)
        self.lb.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(self, command=self.lb.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.lb.configure(yscrollcommand=sb.set)
        bt = ttk.Frame(self)
        bt.grid(row=0, column=2, sticky="ns", padx=(8, 0))
        ttk.Button(bt, text="Add folder…", command=self.add).pack(fill="x")
        ttk.Button(bt, text="Remove", command=self.remove).pack(fill="x", pady=(4, 0))
        row = ttk.Frame(self)
        row.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Label(row, text="Only sub-folders named like:").pack(side="left")
        self.glob = tk.StringVar(value=glob)
        ttk.Entry(row, textvariable=self.glob, width=22).pack(side="left", padx=6)
        ttk.Label(row, text=hint, foreground="#666").pack(side="left")
        self.last_dir = ""            # where *this* list's folder dialog was last used
        self.on_pick = None

    def add(self):
        d = filedialog.askdirectory(title="Choose a folder", initialdir=_start_dir(self.last_dir, (self.paths() or [""])[-1]) or None)
        if d:
            self.last_dir = str(Path(d))              # this list reopens beside what was picked here, whatever the other pickers did
            if self.on_pick:
                self.on_pick()
            if d not in self.paths():
                self.lb.insert("end", d)

    def remove(self):
        for i in reversed(self.lb.curselection()):
            self.lb.delete(i)

    def paths(self) -> list[str]:
        return list(self.lb.get(0, "end"))

    def set(self, paths: list[str]):
        self.lb.delete(0, "end")
        for p in paths:
            self.lb.insert("end", p)


class App(_TkRoot):
    def __init__(self):
        super().__init__()
        self.title("Lettering Transplant")
        self.proc: subprocess.Popen | None = None
        self.last_dirs: dict = {}          # each Browse / Add button remembers its own last folder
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
        self.v_bw = tk.BooleanVar(value=False)
        self.v_aibub = tk.BooleanVar(value=False)
        self.v_tf = tk.BooleanVar(value=True)
        self.v_dev = tk.StringVar(value="GPU")
        self.v_force = tk.BooleanVar(value=False)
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
        nb.add(self.t_one, text="  Single page  ")
        nb.add(self.t_set, text="  Settings  ")
        nb.bind("<<NotebookTabChanged>>", lambda e: self.after(80, self.render))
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
        self._autolog_fh = None
        self.bind_all("<Control-s>", lambda e: self.save_log())
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(100, self._poll)

    # ------------------------------------------------------------------ batch tab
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
        ttk.Button(b, text="Open review folder", command=lambda: self._open_out("_review")).pack(side="right")
        ttk.Button(b, text="Copy log", command=self.copy_log).pack(side="right", padx=(0, 6))
        ttk.Button(b, text="Save log…  (Ctrl+S)", command=self.save_log).pack(side="right", padx=(0, 6))

        lg = ttk.Frame(f)
        lg.grid(row=6, column=0, sticky="nsew", pady=(8, 0))
        lg.columnconfigure(0, weight=1)
        lg.rowconfigure(2, weight=1)
        self.pb = ttk.Progressbar(lg, mode="determinate", maximum=100)
        self.pb.grid(row=0, column=0, sticky="ew")
        ttk.Label(lg, textvariable=self.v_status).grid(row=1, column=0, sticky="w", pady=(2, 4))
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
        r5 = ttk.Frame(s)
        r5.pack(fill="x", pady=(6, 0))
        ttk.Label(r5, text="Save pages as").pack(side="left")
        ttk.Combobox(r5, textvariable=self.v_fmt, values=["JPEG", "PSD (layered)", "Both"], width=14, state="readonly").pack(side="left", padx=(4, 12))
        ttk.Checkbutton(r5, text="PSD: also keep the untouched colour page as a hidden layer", variable=self.v_psdorig).pack(side="left")
        ttk.Label(r5, text="" if _has("psd_tools") else "PSD needs:  pip install psd-tools", foreground="#666").pack(side="left", padx=12)
        r4 = ttk.Frame(s)
        r4.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(r4, text="Also move bold lettering that sits on the artwork outside any bubble (chapter titles, big SFX)",
                        variable=self.v_free).pack(side="left")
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

    # ------------------------------------------------------------------ single page tab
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
        self.cv.bind("<MouseWheel>", lambda e: self.cv.yview_scroll(int(-e.delta / 120), "units"))
        self.cv.bind("<Button-1>", self._on_click)
        self.cv.bind("<Button-4>", lambda e: self.cv.yview_scroll(-3, "units"))
        self.cv.bind("<Button-5>", lambda e: self.cv.yview_scroll(3, "units"))
        ttk.Label(f, textvariable=self.v_pstatus, wraplength=900, justify="left").grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))

    # ------------------------------------------------------------------ helpers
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
                self._autolog_fh = None
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _opts(self) -> dict:
        return dict(white_thr=int(self.v_thr.get()), inset=int(self.v_inset.get()), margin_text=bool(self.v_margin.get()),
                    clean_japanese=bool(self.v_cleanjp.get()), free_text=bool(self.v_free.get()),
                    auto_centre=bool(self.v_centre.get()))

    # ------------------------------------------------------------------ batch run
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
            if self.v_skipex.get():
                a.append("--skip-existing")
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
        self.last_cmd = " ".join(f'"{x}"' if " " in x else x for x in a)
        try:
            if self._autolog_fh:
                self._autolog_fh.close()
            self._autolog_fh = open(AUTOLOG, "w", encoding="utf-8")
            self._autolog_fh.write(f"# started {time.strftime('%Y-%m-%d %H:%M:%S')}\n# {self.last_cmd}\n")
        except Exception:  # noqa: BLE001
            self._autolog_fh = None
        self._append(f"\nUsing {cli.name}\n$ " + " ".join(f'"{x}"' if " " in x else x for x in a[3:]) + "\n")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        if self.v_key.get().strip():
            env["GEMINI_API_KEY"] = self.v_key.get().strip()       # handed to the child process only; never written to disk
        kw: dict = {}
        if os.name == "nt":
            kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        else:
            kw["start_new_session"] = True
        try:
            self.proc = subprocess.Popen(a, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                         errors="replace", env=env, cwd=str(HERE), **kw)
        except Exception as e:  # noqa: BLE001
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
                else:  # end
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
                            pass
                        self._autolog_fh = None
                    self.v_status.set("Finished." if ok else f"Stopped (exit code {val}). See the log.")
                    if not ok and not self.cancelled:
                        tail = "\n".join(l for l in self.last_lines if l.strip()) or "(the tool printed nothing)"
                        messagebox.showerror("The run stopped", f"Exit code {val}. Last output:\n\n{tail[-1500:]}")
                    if ok:
                        self.pb.configure(value=self.pb.cget("maximum"))
        except queue.Empty:
            pass
        try:
            while True:
                item = self.ui_q.get_nowait()
                self._ui_event(item)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ------------------------------------------------------------------ single page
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
                out, rep = LT.composite(C, E, M, nudges=saved, report_blocks=True, want_layers=True, **opts)
                rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                self.ui_q.put(("preview", (rgb(C), rgb(E), rgb(out), rep, n, err)))
            except Exception as ex:  # noqa: BLE001
                self.ui_q.put(("error", str(ex)))

        threading.Thread(target=work, daemon=True).start()

    def _ui_event(self, item):
        kind, val = item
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

    # ------------------------------------------------------------------ hand adjustments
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
                messagebox.showerror("Not saved", str(e))
                return
            self.v_pstatus.set(f"Saved {p}")

    # ------------------------------------------------------------------ log export
    def diagnostics_text(self) -> str:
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
                             ("torch", ("torch",))):
            ver = None
            for n in names:
                try:
                    ver = md.version(n)
                    break
                except Exception:  # noqa: BLE001
                    pass
            libs.append(f"{label} {ver or '-'}")
        add("packages: " + ", ".join(libs))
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
            f"clean unmatched {self.v_cleanun.get()}, letter B/W pages {self.v_bw.get()}, free text {self.v_free.get()}")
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
                add(f"(could not read the output folder: {e})")
        add("")
        add("--- full log (everything shown in the window) ---")
        text = self.log.get("1.0", "end").rstrip()
        if len(text) > 400_000:
            text = "[... earlier lines omitted ...]\n" + text[-300_000:]
        add(text or "(the log is empty)")
        body = "\n".join(L) + "\n"
        key = self.v_key.get().strip()
        if key:
            body = body.replace(key, "[hidden key]")
        return body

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

    def copy_log(self):
        body = self.diagnostics_text()
        self.clipboard_clear()
        self.clipboard_append(body)
        self.update()
        self.v_status.set(f"Log copied to the clipboard ({len(body):,} characters). Paste it into the chat.")

    # ------------------------------------------------------------------ settings
    def _load(self):
        try:
            d = json.loads(SETTINGS.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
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
        self.v_profile.set(d.get("profile", "Balanced"))      # older settings files had no profile: start from the balanced setting
        if self.v_profile.get() != "Custom":
            self._apply_profile()
        self.v_margin.set(d.get("margin", False))
        self.v_weak.set(d.get("weak", False))
        self.v_cleanjp.set(d.get("cleanjp", True))
        self.v_free.set(d.get("free", False))
        self.v_skipex.set(d.get("skipex", False))
        self.v_centre.set(d.get("centre_on", True))     # new key: an old saved "off" no longer wins
        self.v_centre_all.set(d.get("centre_all", False))
        self.v_aibub.set(d.get("ai_bubbles", False))
        self.v_tf.set(d.get("second_look", True))
        self.v_dev.set("CPU only" if d.get("device") == "cpu" else "GPU")
        self.v_force.set(d.get("force_workers", False))
        self.v_dry.set(d.get("estimate_only", False))
        self.v_retype.set(d.get("retype", False))
        self.v_ai.set(d.get("ai", "none"))
        self.v_fmt.set(d.get("fmt", "JPEG"))
        self.v_psdorig.set(d.get("psdorig", False))
        self.v_model.set(d.get("model", "auto"))
        self.v_cleanun.set(d.get("cleanun", False))
        self.v_bw.set(d.get("bw", False))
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
        for v in (self.v_workers, self.v_profile, self.v_thr, self.v_inset, self.v_margin, self.v_weak, self.v_cleanjp, self.v_cleanun, self.v_bw, self.v_free, self.v_skipex, self.v_centre, self.v_centre_all,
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
                "cleanjp": self.v_cleanjp.get(), "cleanun": self.v_cleanun.get(), "bw": self.v_bw.get(), "free": self.v_free.get(), "skipex": self.v_skipex.get(), "centre_on": self.v_centre.get(), "retype": self.v_retype.get(),
                "centre_all": self.v_centre_all.get(), "ai_bubbles": self.v_aibub.get(), "second_look": self.v_tf.get(), "device": self._device(), "force_workers": self.v_force.get(), "estimate_only": self.v_dry.get(),
                "last_dirs": self.last_dirs, "ai": self.v_ai.get(), "model": self.v_model.get(), "fmt": self.v_fmt.get(), "psdorig": self.v_psdorig.get(),
                **({"key_enc": _protect(self.v_key.get().strip())} if self.v_remember.get() and self.v_key.get().strip() and _protect("x") else {})},
                ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def _close(self):
        if self.proc and not messagebox.askyesno("Still running", "A run is in progress. Stop it and quit?"):
            return
        if self.proc:
            self.cancel()
        self._write_settings()
        self.destroy()


def gui_main():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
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
