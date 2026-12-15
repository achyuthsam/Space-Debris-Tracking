"""
Debris tracker + laser aim-point predictor, v2.

New in v2
  * Ultralytics YOLO detector (YOLO-seg gives the exact rightmost mask pixel;
    a detect-only model falls back to the right edge of the box).
  * NASA/JPL SBDB Close-Approach Data API (cad.api) picks the objects to simulate.
    Horizons is then used for a trajectory around each close-approach time.
    If Horizons fails, a synthetic path scaled by the event's v_rel is used.
  * Built-in synthetic dataset generator and trainer, so you can get a YOLO model
    without hunting for a "space debris" dataset.

Typical workflow
  pip install ultralytics opencv-python requests numpy
  python debris_tracker_v2.py --make-dataset data/debris --n 600
  python debris_tracker_v2.py --train data/debris --epochs 30
  python debris_tracker_v2.py --cad --detector yolo --weights runs/segment/train/weights/best.pt

  python debris_tracker_v2.py                      # no network, classical CV, synthetic scene
  python debris_tracker_v2.py --cad                # CAD events, classical CV
"""
import argparse
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 640, 480, 30
DT = 1.0 / FPS
LATENCY = 0.25          # seconds: inference + laser firing delay
N_FRAMES = 300

CAD_URL = "https://ssd-api.jpl.nasa.gov/cad.api"
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"


# ============================================================================
# JPL: CAD (what to simulate) and Horizons (how it moves)
# ============================================================================
def fetch_cad(n=3, dist_max="0.05", date_min="now", date_max="+60"):
    """Query SBDB Close-Approach Data. dist-max is in au (0.05 au ~ 7.5M km).
    Returns a list of event dicts sorted by miss distance."""
    import requests
    params = {"dist-max": dist_max, "date-min": date_min, "date-max": date_max,
              "sort": "dist", "limit": n, "fullname": "true", "diameter": "true"}
    r = requests.get(CAD_URL, params=params, timeout=30)
    r.raise_for_status()
    j = r.json()
    fields = j.get("fields", [])
    events = []
    for row in j.get("data", []):
        e = dict(zip(fields, row))
        h = float(e["h"]) if e.get("h") else None
        d_km = float(e["diameter"]) if e.get("diameter") else None
        if d_km is None and h is not None:          # standard H -> diameter, albedo 0.14
            d_km = 1329 / math.sqrt(0.14) * 10 ** (-h / 5)
        events.append(dict(
            des=e["des"], name=(e.get("fullname") or e["des"]).strip(),
            cd=datetime.strptime(e["cd"], "%Y-%b-%d %H:%M"),
            dist_au=float(e["dist"]), v_rel=float(e["v_rel"]),
            h=h, diameter_km=d_km))
    if not events:
        raise RuntimeError("CAD returned no events; widen dist-max or date range")
    return events


def horizons_pixels(des, when, n=N_FRAMES, half_window_h=12, center="500@399"):
    """Geocentric vectors from Horizons for +/- half_window_h around `when`.
    Returns an (n,2) pixel trajectory (X/Y projected, scaled to fit the frame)."""
    import requests
    fmt = "%Y-%m-%d %H:%M"
    params = {
        "format": "json", "COMMAND": f"'DES={des};'", "OBJ_DATA": "'NO'",
        "MAKE_EPHEM": "'YES'", "EPHEM_TYPE": "'VECTORS'", "CENTER": f"'{center}'",
        "START_TIME": f"'{(when - timedelta(hours=half_window_h)).strftime(fmt)}'",
        "STOP_TIME": f"'{(when + timedelta(hours=half_window_h)).strftime(fmt)}'",
        "STEP_SIZE": f"'{n}'", "CSV_FORMAT": "'YES'",
    }
    r = requests.get(HORIZONS_URL, params=params, timeout=30)
    r.raise_for_status()
    body = r.json()["result"].split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    xy = np.array([[float(row.split(",")[2]), float(row.split(",")[3])] for row in body])
    xy -= xy.min(axis=0)
    xy /= xy.max(axis=0) + 1e-9
    xy = np.column_stack([60 + xy[:, 0] * (W - 120), 60 + xy[:, 1] * (H - 120)])
    idx = np.linspace(0, len(xy) - 1, n)
    return np.column_stack([np.interp(idx, np.arange(len(xy)), xy[:, k]) for k in range(2)])


def fallback_path(k, speed_px_s):
    """Synthetic path used when Horizons is unreachable. Speed comes from CAD v_rel."""
    t = np.arange(N_FRAMES) * DT
    ang = math.radians([-8, 14, -22][k % 3])
    start = np.array([30.0, [130.0, 250.0, 360.0][k % 3]])
    x = start[0] + speed_px_s * t * math.cos(ang)
    y = start[1] + speed_px_s * t * math.sin(ang) + 3.0 * (k + 1) * t ** 2
    return np.column_stack([x, y])


def pieces_from_cad(events, use_horizons=True):
    """One piece of debris per close-approach event.
    Size comes from the object's diameter; speed (fallback path) from v_rel."""
    vs = np.array([e["v_rel"] for e in events])
    lo, hi = vs.min(), vs.max()
    pieces = []
    for k, e in enumerate(events):
        d_m = max((e["diameter_km"] or 0.02) * 1000, 1.0)
        size = float(np.clip(8 + 5 * math.log10(d_m), 10, 28))
        frac = 0.5 if hi == lo else (e["v_rel"] - lo) / (hi - lo)
        speed = 40 + 20 * frac                         # px/s, 40..60
        path, src = None, "synthetic(v_rel)"
        if use_horizons:
            try:
                path, src = horizons_pixels(e["des"], e["cd"]), "Horizons"
            except Exception as ex:                    # network / parse problems
                print(f"  Horizons failed for {e['des']} ({type(ex).__name__}); using fallback path")
        if path is None:
            path = fallback_path(k, speed)
        e["path_source"] = src
        pieces.append(dict(path=path, size=size, spin=random.choice([-2, -1.2, 1.0, 1.8]),
                           sides=random.choice([4, 5, 6])))
    return pieces


def default_pieces():
    t = np.arange(N_FRAMES) * DT
    return [
        dict(path=np.column_stack([60 + 150 * t, 120 + 40 * t + 6 * t**2]), size=18, spin=1.5, sides=5),
        dict(path=np.column_stack([40 + 120 * t, 330 + 60 * np.sin(1.2 * t)]), size=14, spin=-2.2, sides=4),
        dict(path=np.column_stack([420 + 25 * t, 220 - 15 * t]), size=22, spin=0.8, sides=6),
    ]


# ============================================================================
# Rendering (also used to generate YOLO training data)
# ============================================================================
def poly_pts(center, size, angle, sides):
    a = angle + np.linspace(0, 2 * np.pi, sides, endpoint=False)
    r = size * (0.8 + 0.4 * np.sin(3 * a + 1))        # irregular outline
    return np.column_stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)])


def render(objs, rng, stars):
    img = np.zeros((H, W, 3), np.uint8)
    img += rng.integers(0, 12, (H, W, 1), dtype=np.uint8)
    for sx, sy in stars:
        img[sy, sx] = (90, 90, 90)
    for o in objs:
        pts = poly_pts(o["center"], o["size"], o["angle"], o["sides"]).astype(np.int32)
        g = o.get("gray", 230)
        cv2.fillPoly(img, [pts], (g, g, g))
    return img


def make_stars(rng, n=40):
    return [(int(rng.integers(0, W)), int(rng.integers(0, H))) for _ in range(n)]


def make_dataset(out_dir, n, seed=0):
    """Synthetic YOLO-seg dataset (class 0 = debris). Labels are exact polygons."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        sp = "val" if i >= int(n * 0.85) else "train"
        objs = []
        for _ in range(int(rng.integers(1, 5))):
            objs.append(dict(center=(rng.uniform(0, W), rng.uniform(0, H)),
                             size=rng.uniform(10, 30), angle=rng.uniform(0, 6.28),
                             sides=int(rng.integers(4, 7)), gray=int(rng.integers(170, 256))))
        img = render(objs, rng, make_stars(rng, int(rng.integers(0, 60))))
        lines = []
        for o in objs:
            pts = poly_pts(o["center"], o["size"], o["angle"], o["sides"])
            pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
            if cv2.contourArea(pts.astype(np.float32)) < 20:
                continue
            lines.append("0 " + " ".join(f"{x / W:.5f} {y / H:.5f}" for x, y in pts))
        cv2.imwrite(str(out / "images" / sp / f"{i:05d}.jpg"), img)
        (out / "labels" / sp / f"{i:05d}.txt").write_text("\n".join(lines))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: debris\n")
    print(f"Dataset written to {out.resolve()} ({n} images)")


def select_yolo_device(requested="auto"):
    """Choose an inference/training device for Ultralytics YOLO.

    On Apple Silicon, auto prefers Apple's MPS backend when available.
    CPU is used as a safe fallback. CUDA is not selected automatically
    because this version is optimized for the user's Apple Silicon Mac.
    """
    if requested == "cpu":
        return "cpu"

    try:
        import torch
    except ImportError:
        if requested == "mps":
            raise RuntimeError(
                "MPS was requested, but PyTorch could not be imported. "
                "Install/update the dependencies with: pip install -U torch ultralytics"
            )
        print("PyTorch device check unavailable; using CPU.")
        return "cpu"

    mps_available = (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and torch.backends.mps.is_built()
    )

    if requested == "mps":
        if not mps_available:
            raise RuntimeError(
                "MPS was requested but is not available in this PyTorch installation. "
                "Update PyTorch and check that you are running on Apple Silicon."
            )
        return "mps"

    # requested == "auto"
    return "mps" if mps_available else "cpu"


def train_yolo(data_dir, epochs=30, base="yolov8n-seg.pt",
               device="auto", imgsz=512):
    from ultralytics import YOLO
    selected_device = select_yolo_device(device)
    print(f"Training YOLO on: {selected_device} (image size: {imgsz})")
    model = YOLO(base)
    model.train(
        data=str(Path(data_dir) / "data.yaml"),
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        device=selected_device
    )
    print("Best weights:", model.trainer.best)


# ============================================================================
# Detectors. Both return: list of dict(centroid, right, contour)
# ============================================================================
class ClassicalDetector:
    def detect(self, frame, min_area=60):
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        _, mask = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        dets = []
        for c in cnts:
            if cv2.contourArea(c) < min_area:
                continue
            pts = c[:, 0, :]
            right = pts[pts[:, 0].argmax()]
            M = cv2.moments(c)
            dets.append(dict(centroid=np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]]),
                             right=right.astype(np.float32), contour=c))
        return dets


class YoloDetector:
    """Ultralytics YOLO wrapper. Segmentation model -> exact rightmost mask pixel.
    Detection-only model -> right edge of the box at its vertical centre."""

    def __init__(self, weights, conf=0.35, imgsz=512, device="auto"):
        from ultralytics import YOLO

        self.device = select_yolo_device(device)
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        print(
            f"YOLO loaded: {weights} | device: {self.device} | "
            f"confidence: {self.conf} | image size: {self.imgsz}"
        )

    def detect(self, frame):
        res = self.model.predict(
            source=frame,
            conf=self.conf,
            device=self.device,
            imgsz=self.imgsz,
            verbose=False
        )[0]
        dets = []
        if res.masks is not None:
            for poly in res.masks.xy:                   # each: (N,2) float pixel coords
                if len(poly) < 3:
                    continue
                right = poly[poly[:, 0].argmax()]
                dets.append(dict(centroid=poly.mean(axis=0), right=np.asarray(right, np.float32),
                                 contour=poly.astype(np.int32).reshape(-1, 1, 2)))
        elif res.boxes is not None:
            for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy():
                box = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.int32).reshape(-1, 1, 2)
                dets.append(dict(centroid=np.array([(x1 + x2) / 2, (y1 + y2) / 2]),
                                 right=np.array([x2, (y1 + y2) / 2], np.float32), contour=box))
        return dets


# ============================================================================
# Tracking (Kalman filter on the rightmost point)
# ============================================================================
class Track:
    _next_id = 0

    def __init__(self, det):
        self.id = Track._next_id
        Track._next_id += 1
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, DT, 0], [0, 1, 0, DT], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 10
        r = det["right"]
        kf.statePost = np.array([[r[0]], [r[1]], [0], [0]], np.float32)
        self.kf, self.centroid, self.missed, self.hits = kf, det["centroid"], 0, 1

    def predict(self):
        self.kf.predict()

    def update(self, det):
        self.kf.correct(det["right"].reshape(2, 1).astype(np.float32))
        self.centroid, self.missed = det["centroid"], 0
        self.hits += 1

    def lead(self, latency):
        x, y, vx, vy = self.kf.statePost[:, 0]
        return np.array([x + vx * latency, y + vy * latency]), (x, y, vx, vy)


def associate(tracks, dets, max_dist=60):
    pairs, used_t, used_d = [], set(), set()
    cand = sorted((np.linalg.norm(t.centroid - d["centroid"]), ti, di)
                  for ti, t in enumerate(tracks) for di, d in enumerate(dets))
    for dist, ti, di in cand:
        if dist > max_dist or ti in used_t or di in used_d:
            continue
        pairs.append((ti, di)); used_t.add(ti); used_d.add(di)
    return pairs, used_t, used_d


# ============================================================================
# Main loop
# ============================================================================
def run(detector, pieces, cad_events, out_path, rng):
    stars = make_stars(rng)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    tracks, pending, track_hist = [], {}, {}
    err_kf, err_naive = [], []
    lag = int(round(LATENCY * FPS))

    for i in range(N_FRAMES):
        objs = []
        for p in pieces:
            x, y = p["path"][i]
            if -50 < x < W + 50 and -50 < y < H + 50:
                objs.append(dict(center=(x, y), size=p["size"], angle=p["spin"] * i * DT, sides=p["sides"]))
        frame = render(objs, rng, stars)
        dets = detector.detect(frame)

        for t in tracks:
            t.predict()
        pairs, used_t, used_d = associate(tracks, dets)
        for ti, di in pairs:
            tracks[ti].update(dets[di])
            track_hist.setdefault(tracks[ti].id, {})[i] = dets[di]["right"].copy()
        for ti, t in enumerate(tracks):
            if ti not in used_t:
                t.missed += 1
        for di, d in enumerate(dets):
            if di not in used_d:
                nt = Track(d)
                tracks.append(nt)
                track_hist.setdefault(nt.id, {})[i] = d["right"].copy()
        tracks = [t for t in tracks if t.missed < 10]

        for d in dets:
            cv2.drawContours(frame, [d["contour"]], -1, (0, 160, 0), 1)
            cv2.circle(frame, tuple(int(v) for v in d["right"]), 3, (0, 255, 255), -1)

        live = [t for t in tracks if t.missed == 0 and t.hits >= 5]
        if live:
            target = max(live, key=lambda t: t.kf.statePost[0, 0])
            aim, (x, y, vx, vy) = target.lead(LATENCY)
            cv2.drawMarker(frame, (int(aim[0]), int(aim[1])), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.line(frame, (int(x), int(y)), (int(aim[0]), int(aim[1])), (0, 0, 255), 1)
            cv2.putText(frame, f"TARGET id={target.id} v=({vx:.0f},{vy:.0f})px/s", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            pending[i + lag] = (target.id, aim.copy(), np.array([x, y]))

        if i in pending:
            tid, aim_prev, pos_prev = pending.pop(i)
            actual = track_hist.get(tid, {}).get(i)
            if actual is not None:
                err_kf.append(np.linalg.norm(aim_prev - actual))
                err_naive.append(np.linalg.norm(pos_prev - actual))

        for k, e in enumerate(cad_events or []):
            cv2.putText(frame, f"{e['des']}  {e['dist_au']:.4f}au  {e['v_rel']:.1f}km/s  [{e['path_source']}]",
                        (10, 40 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 255), 1)
        cv2.putText(frame, f"frame {i}  latency {LATENCY * 1000:.0f}ms", (10, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        vw.write(frame)

    vw.release()
    if err_kf:
        print(f"Scored {len(err_kf)} aim predictions at {LATENCY * 1000:.0f} ms latency")
        print(f"  Aim error WITHOUT lead: {np.mean(err_naive):.1f} px")
        print(f"  Aim error WITH lead:    {np.mean(err_kf):.1f} px")
    else:
        print("No scored predictions (no confirmed tracks). Check detector / weights.")
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=["classical", "yolo"], default="classical")
    ap.add_argument("--weights", default="best.pt", help="YOLO weights (seg model recommended)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument(
        "--device",
        choices=["auto", "mps", "cpu"],
        default="auto",
        help="YOLO device: auto prefers Apple MPS when available; otherwise CPU"
    )
    ap.add_argument(
        "--imgsz",
        type=int,
        default=512,
        help="YOLO inference/training image size (default: 512)"
    )
    ap.add_argument("--cad", action="store_true", help="pick debris from JPL CAD close approaches")
    ap.add_argument("--cad-n", type=int, default=3)
    ap.add_argument("--cad-dist-max", default="0.05", help="au (or e.g. 5LD)")
    ap.add_argument("--no-horizons", action="store_true", help="skip Horizons, use v_rel-scaled paths")
    ap.add_argument("--make-dataset", metavar="DIR")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--train", metavar="DIR")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="debris_out.mp4")
    args = ap.parse_args()

    if args.make_dataset:
        return make_dataset(args.make_dataset, args.n)
    if args.train:
        return train_yolo(
            args.train,
            args.epochs,
            device=args.device,
            imgsz=args.imgsz
        )

    random.seed(0)
    events = None
    if args.cad:
        events = fetch_cad(args.cad_n, args.cad_dist_max)
        print("CAD events:")
        for e in events:
            d = f"{e['diameter_km'] * 1000:.0f} m" if e["diameter_km"] else "?"
            print(f"  {e['name']:<28} {e['cd']:%Y-%m-%d %H:%M}  {e['dist_au']:.4f} au  "
                  f"{e['v_rel']:.1f} km/s  ~{d}")
        pieces = pieces_from_cad(events, use_horizons=not args.no_horizons)
    else:
        pieces = default_pieces()

    detector = (
        YoloDetector(
            args.weights,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device
        )
        if args.detector == "yolo"
        else ClassicalDetector()
    )
    run(detector, pieces, events, args.out, np.random.default_rng(0))


if __name__ == "__main__":
    main()
