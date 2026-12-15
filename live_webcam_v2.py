"""
Live webcam diagnostic for the debris-tracking project.

Measures:
  - camera read time
  - YOLO inference time
  - tracking/association time
  - drawing time
  - display/waitKey time
  - total loop time and end-to-end FPS

This is a tracking/performance diagnostic only. It intentionally contains
no laser, firing, or aim-point prediction functionality.

Keep this file in the same folder as debris_tracker_v3_mac.py and best.pt.
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np

from debris_tracker_v3_mac import Track, associate, YoloDetector


def draw_text(frame, text, y, color=(235, 235, 235)):
    cv2.putText(
        frame, text, (10, y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0",
                        help="Camera index such as 0, or a video path")
    parser.add_argument("--weights", default="best.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--window", default="Webcam performance diagnostic")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video source {args.source!r}. "
            "Try --source 0 or check camera permissions."
        )

    # Request a modest, consistent camera frame size for this baseline test.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    detector = YoloDetector(
        args.weights, conf=args.conf, imgsz=args.imgsz, device=args.device
    )
    print("Diagnostic running. Press Q or ESC in the video window to quit.")
    print("Stage timings are rolling averages over the most recent 60 frames.")

    tracks = []
    next_track_reset = 0
    history = {
        key: deque(maxlen=60)
        for key in ("camera", "yolo", "tracking", "drawing", "display", "total")
    }

    try:
        while True:
            loop_start = time.perf_counter()

            # 1) Camera capture
            t0 = time.perf_counter()
            ok, frame = cap.read()
            camera_ms = (time.perf_counter() - t0) * 1000.0
            if not ok:
                print("Camera/video stream stopped or returned an empty frame.")
                break

            if args.flip:
                frame = cv2.flip(frame, 1)

            # 2) YOLO inference
            t0 = time.perf_counter()
            detections = detector.detect(frame)
            yolo_ms = (time.perf_counter() - t0) * 1000.0

            # 3) Tracking and association (ordinary object tracking only)
            t0 = time.perf_counter()
            for track in tracks:
                track.predict()

            pairs, used_tracks, used_dets = associate(tracks, detections)

            for track_index, detection_index in pairs:
                tracks[track_index].update(detections[detection_index])

            for track_index, track in enumerate(tracks):
                if track_index not in used_tracks:
                    track.missed += 1

            for detection_index, detection in enumerate(detections):
                if detection_index not in used_dets:
                    tracks.append(Track(detection))

            tracks = [track for track in tracks if track.missed < 10]
            tracking_ms = (time.perf_counter() - t0) * 1000.0

            # 4) Draw detections, track IDs, and diagnostic text
            t0 = time.perf_counter()
            for detection in detections:
                contour = detection.get("contour")
                if contour is not None and len(contour) >= 1:
                    cv2.drawContours(frame, [contour], -1, (0, 180, 0), 2)

                cx, cy = detection["centroid"]
                cv2.circle(frame, (int(cx), int(cy)), 4, (0, 220, 255), -1)

            for track in tracks:
                if track.missed == 0:
                    x, y = track.centroid
                    cv2.putText(
                        frame, f"Track {track.id}",
                        (int(x) + 8, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 220, 0), 1, cv2.LINE_AA
                    )

            drawing_ms = (time.perf_counter() - t0) * 1000.0

            # 5) Store stage timings and calculate end-to-end FPS
            # Display time is measured separately below and included in total.
            history["camera"].append(camera_ms)
            history["yolo"].append(yolo_ms)
            history["tracking"].append(tracking_ms)
            history["drawing"].append(drawing_ms)

            pre_display_ms = (time.perf_counter() - loop_start) * 1000.0
            provisional_total = max(pre_display_ms, 0.001)
            provisional_fps = 1000.0 / provisional_total

            def avg_ms(name):
                values = history[name]
                return float(np.mean(values)) if values else 0.0

            lines = [
                f"FPS (loop): {provisional_fps:.1f} | detections: {len(detections)} | tracks: {len(tracks)}",
                f"Camera: {avg_ms('camera'):.1f} ms",
                f"YOLO: {avg_ms('yolo'):.1f} ms",
                f"Tracking: {avg_ms('tracking'):.1f} ms",
                f"Drawing: {avg_ms('drawing'):.1f} ms",
            ]
            for index, line in enumerate(lines):
                draw_text(frame, line, 22 + index * 22,
                          (80, 255, 120) if index == 0 else (235, 235, 235))

            # 6) Display
            t0 = time.perf_counter()
            cv2.imshow(args.window, frame)
            key = cv2.waitKey(1) & 0xFF
            display_ms = (time.perf_counter() - t0) * 1000.0

            total_ms = (time.perf_counter() - loop_start) * 1000.0
            history["display"].append(display_ms)
            history["total"].append(total_ms)

            if key in (ord("q"), 27):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    def report(name):
        vals = history[name]
        return float(np.mean(vals)) if vals else 0.0

    total_avg = report("total")
    overall_fps = 1000.0 / total_avg if total_avg > 0 else 0.0

    print("\n===== PERFORMANCE SUMMARY =====")
    print(f"Average end-to-end FPS: {overall_fps:.1f}")
    print(f"Camera read:            {report('camera'):.1f} ms")
    print(f"YOLO inference:         {report('yolo'):.1f} ms")
    print(f"Tracking/association:   {report('tracking'):.1f} ms")
    print(f"Drawing:                {report('drawing'):.1f} ms")
    print(f"Display + waitKey:      {report('display'):.1f} ms")
    print(f"Total loop:             {total_avg:.1f} ms")
    print("================================")


if __name__ == "__main__":
    main()
