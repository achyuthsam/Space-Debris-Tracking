"""
Live webcam demo: detect debris, track it, aim a crosshair where it WILL be.

Put this file in the same folder as debris_tracker_v2.py.

  python live_webcam.py                      # colour detector, tune with sliders
  python live_webcam.py --detector yolo --weights best.pt
  python live_webcam.py --source my_video.mp4  # test on a recorded video

Keys:  q = quit    s = save the current frame to ./captures (for labelling/training)
"""
import argparse
import time
from pathlib import Path
import torch

import cv2
import numpy as np

from debris_tracker_v3_mac import Track, associate, YoloDetector
from neo_data import fetch_neos, sim_delta_v


class ColorDetector:
    """Finds blobs of one colour. Zero training: hold up an orange/green/blue object.
    Sliders in the 'mask' window let you tune the colour live (HSV: hue 0-179)."""

    def __init__(self, low, high, min_area=300, tune=True):
        self.low, self.high, self.min_area, self.tune = list(low), list(high), min_area, tune
        self.names = ["H low", "S low", "V low", "H high", "S high", "V high"]
        if tune:
            cv2.namedWindow("mask")
            for n, v, mx in zip(self.names, self.low + self.high, [179, 255, 255] * 2):
                cv2.createTrackbar(n, "mask", int(v), mx, lambda _: None)

    def detect(self, frame):
        if self.tune:
            vals = [cv2.getTrackbarPos(n, "mask") for n in self.names]
            self.low, self.high = vals[:3], vals[3:]
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(self.low), np.array(self.high))
        k = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        cv2.imshow("mask", mask)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        dets = []
        for c in cnts:
            if cv2.contourArea(c) < self.min_area:
                continue
            pts = c[:, 0, :]
            right = pts[pts[:, 0].argmax()]
            M = cv2.moments(c)
            dets.append(dict(centroid=np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]]),
                             right=right.astype(np.float32), contour=c))
        return dets


def draw_text(img, text, org, scale=0.5, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3)   # outline
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)


def draw_neo_hud(frame, neos, sel, dwell_s, lead_s, power_w, cm):
    """Mission-simulation panel. Purely informational: never changes the laser aim."""
    n = neos[sel]
    h = frame.shape[0]
    d = f"~{n['diameter_m']:.0f} m" if n["diameter_m"] else "size ?"
    dv = sim_delta_v(n, dwell_s, power_w, cm) * 1e6            # m/s -> um/s
    lines = [
        f"[{sel + 1}/{len(neos)}] {n['name']}   close approach {n['cd']}",
        f"{d}   miss {n['dist_km']:,.0f} km   v_rel {n['v_rel']:.1f} km/s",
        f"light delay IN SPACE {n['light_delay_s']:.1f} s   |   TABLETOP lead {lead_s * 1000:.0f} ms",
        f"dwell on target {dwell_s:.1f} s   sim dV {dv:.2f} um/s  (assumed {power_w / 1000:.0f} kW, Cm={cm:g})",
        "keys 1-%d: switch asteroid   s: save frame   q: quit" % len(neos),
    ]
    y0 = h - 10 - 18 * (len(lines) - 1)
    for i, t in enumerate(lines):
        draw_text(frame, t, (10, y0 + 18 * i), 0.5, (180, 220, 255) if i < 4 else (200, 200, 200))


def triple(s):
    return [int(v) for v in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index (0,1,..) or video file path")
    ap.add_argument("--detector", choices=["color", "yolo"], default="color")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--hsv-low", type=triple, default=[5, 120, 120], help="default = orange")
    ap.add_argument("--hsv-high", type=triple, default=[20, 255, 255])
    ap.add_argument("--no-tune", action="store_true", help="hide the colour sliders")
    ap.add_argument("--laser-delay", type=float, default=0.10,
                    help="seconds between 'fire' and the laser actually hitting")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--cad", action="store_true", help="show JPL close-approach asteroids in the HUD")
    ap.add_argument("--cad-n", type=int, default=5)
    ap.add_argument("--cad-dist-max", default="0.05", help="max miss distance in au")
    ap.add_argument("--sim-power-kw", type=float, default=100.0, help="SIMULATED mission laser power")
    ap.add_argument("--cm", type=float, default=5e-5, help="assumed momentum coupling, N*s/J")
    args = ap.parse_args()

    is_cam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_cam else args.source)
    if is_cam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
    
    if not cap.isOpened():
        raise SystemExit("Could not open the camera/video. Try --source 1, or close other apps using the camera.")
    print("Camera width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print("Camera height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("Camera FPS:", cap.get(cv2.CAP_PROP_FPS))
    flip = is_cam and not args.no_flip          # mirror like a selfie so left/right feels natural

    detector = (YoloDetector(args.weights, args.conf, imgsz=320) if args.detector == "yolo"
                else ColorDetector(args.hsv_low, args.hsv_high, tune=not args.no_tune))

    save_dir = Path("captures"); save_dir.mkdir(exist_ok=True)
    tracks, last_t, proc_ms, fps_hist = [], time.perf_counter(), 30.0, []
    n_saved = 0

    neos, sel, dwell = [], 0, []
    if args.cad:
        neos, src = fetch_neos(args.cad_n, args.cad_dist_max)
        dwell = [0.0] * len(neos)
        print(f"Loaded {len(neos)} close approaches ({src})")
    frame_count = 0
    while True:
        frame_count += 1
        read_start = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        if flip:
            frame = cv2.flip(frame, 1)
        raw = frame.copy()                     # clean copy for saving training images
        capture_ms = (time.perf_counter() - read_start) * 1000
        now = time.perf_counter()
        dt = float(np.clip(now - last_t, 0.005, 0.2))   # real time since last frame
        last_t = now

        t0 = time.perf_counter()
        dets = detector.detect(frame)
        if frame_count % 60 == 0:
            if torch.backends.mps.is_available():
                memory = torch.mps.current_allocated_memory() / 1024**2
                print(f"Frame {frame_count} | MPS memory: {memory:.1f} MB", flush=True)
            else:
                print("MPS is not available", flush=True)
        proc = time.perf_counter() - t0
        proc_ms = 0.9 * proc_ms + 0.1 * proc * 1000    # smoothed detector time

        for t in tracks:                         # Kalman with the real dt
            t.kf.transitionMatrix[0, 2] = dt
            t.kf.transitionMatrix[1, 3] = dt
            t.predict()

        pairs, used_t, used_d = associate(tracks, dets, max_dist=90)

        for ti, di in pairs:
            tracks[ti].update(dets[di])

        for ti, t in enumerate(tracks):
            if ti not in used_t:
                t.missed += 1

        tracks += [Track(d) for di, d in enumerate(dets) if di not in used_d]
        tracks = [t for t in tracks if t.missed < 8]

        # Display estimated velocity for confirmed tracks
        live_tracks = [t for t in tracks if t.missed == 0 and t.hits >= 5]

        for i, t in enumerate(live_tracks):
            x, y, vx, vy = t.kf.statePost[:, 0]

            velocity_text = (
                f"ID {t.id} | Vx: {vx:+.1f} px/s | Vy: {vy:+.1f} px/s"
            )

            cv2.putText(
                frame,
                velocity_text,
                (10, 55 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

        for d in dets:
            cv2.drawContours(frame, [d["contour"]], -1, (0, 200, 0), 2)
            cv2.circle(frame, tuple(int(v) for v in d["right"]), 4, (0, 255, 255), -1)

        # total lead = laser delay + how long our own processing takes (+ one frame)
        lead_s = args.laser_delay + proc_ms / 1000 + dt
        live = [t for t in tracks if t.missed == 0 and t.hits >= 5]
        if live:
            target = max(live, key=lambda t: t.kf.statePost[0, 0])
            aim, (x, y, vx, vy) = target.lead(lead_s)
            p0, p1 = (int(x), int(y)), (int(aim[0]), int(aim[1]))
            cv2.line(frame, p0, p1, (0, 0, 255), 2)
            cv2.drawMarker(frame, p1, (0, 0, 255), cv2.MARKER_CROSS, 28, 3)
            cv2.circle(frame, p1, 14, (0, 0, 255), 2)
            cv2.putText(frame, "FIRE HERE", (p1[0] + 16, p1[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        if neos:
            if live:
                dwell[sel] += dt                      # time spent tracking a target
            draw_neo_hud(frame, neos, sel, dwell[sel], lead_s, args.sim_power_kw * 1000, args.cm)

        fps_hist = (fps_hist + [1 / dt])[-30:]
        cv2.putText(frame, f"{np.mean(fps_hist):.0f} FPS | detect {proc_ms:.0f} ms | lead {lead_s * 1000:.0f} ms",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        loop_ms = (time.perf_counter() - now) * 1000

        if frame_count % 60 == 0:
            print(
                f"Capture: {capture_ms:.1f} ms | "
                f"YOLO: {proc * 1000:.1f} ms | "
                f"Total loop: {loop_ms:.1f} ms",
                flush=True
            )
        
        cv2.imshow("debris tracker", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if neos and ord("1") <= key < ord("1") + len(neos):
            sel = key - ord("1")
        if key == ord("s"):
            cv2.imwrite(str(save_dir / f"img_{int(time.time() * 1000)}.jpg"), raw)
            n_saved += 1
            print(f"saved {n_saved} frames to {save_dir}/")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
