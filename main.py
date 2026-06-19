"""Cricket ball tracker: detect the ball, draw its path, classify delivery length.

Examples:
  python main.py --source clip.mp4 --color red  --calib calibration.json
  python main.py --source 0        --color white --calib calibration.json   # live webcam
  python main.py --source clip.mp4 --color red  --save out.mp4              # write annotated video
"""
import argparse
import json
import os
from collections import deque

import cv2
import numpy as np

from config import (BALL_COLORS, MIN_BALL_AREA, MAX_BALL_AREA, MIN_RADIUS,
                    MIN_TRACK_POINTS, MAX_GAP_FRAMES, TRAIL_BUFFER)
from detector import BallDetector
from trajectory import Delivery


def load_homography(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return np.array(json.load(f)["homography"], dtype=np.float32)
    return None


def load_profile(path):
    """Load HSV ranges saved by tune.py. Returns list of (lower, upper) or None."""
    if path and os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        return [(np.array(lo), np.array(hi)) for lo, hi in data["ranges"]]
    return None


def draw_trail(frame, pts, color=(0, 255, 255)):
    """Draw the trailing path, newest segments thickest (pyimagesearch style)."""
    for i in range(1, len(pts)):
        if pts[i - 1] is None or pts[i] is None:
            continue
        thickness = int(np.sqrt(TRAIL_BUFFER / float(i + 1)) * 2.5)
        cv2.line(frame, pts[i - 1], pts[i], color, max(1, thickness))


def finalize(delivery, H, results):
    res = delivery.classify(H)
    res["frames"] = (delivery.points[0][0], delivery.points[-1][0])
    results.append(res)
    msg = f"[delivery {len(results)}] {res['label']}"
    if res["bounce_dist_m"] is not None:
        msg += f"  (bounce {res['bounce_dist_m']} m from batsman stumps)"
    if res.get("bounce_px") is not None:
        msg += f"  [debug bounce_px={res['bounce_px']} ground_m={res['ground_m']}]"
    print(msg)
    return res


def calibration_sanity(calib_path, H):
    """Project the 4 clicked corners and show where they land in metres.

    Corner 1 (batsman crease) should be near (0, 0); corner 2 (bowler crease)
    near (17.68, 0). If they're swapped/odd, the click order was wrong.
    """
    if H is None or not os.path.exists(calib_path):
        return
    with open(calib_path) as f:
        img_pts = json.load(f).get("image_points")
    if not img_pts:
        return
    pts = np.array([[p] for p in img_pts], dtype=np.float32)
    world = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    names = ["batsman NEAR", "bowler NEAR", "bowler FAR", "batsman FAR"]
    print("[calib check] clicked corners -> metres (expect batsman~0, bowler~17.68):")
    for n, (gx, gy) in zip(names, world):
        print(f"    {n:14} -> X={gx:6.2f}  Y={gy:5.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file path or webcam index (e.g. 0)")
    ap.add_argument("--color", default="red", choices=list(BALL_COLORS))
    ap.add_argument("--profile", default="color_profile.json",
                    help="HSV profile from tune.py; overrides --color if it exists")
    ap.add_argument("--calib", default="calibration.json")
    ap.add_argument("--save", default=None, help="optional annotated output video path")
    args = ap.parse_args()

    H = load_homography(args.calib)
    if H is None:
        print("[warn] no calibration found -> length in metres unavailable "
              "(run calibrate.py first)")
    else:
        calibration_sanity(args.calib, H)

    ranges = load_profile(args.profile)
    if ranges is not None:
        print(f"[info] using tuned colour profile: {args.profile}")
    else:
        ranges = BALL_COLORS[args.color]
        print(f"[info] using built-in '{args.color}' preset "
              f"(run tune.py for your own ball/lighting)")
    detector = BallDetector(ranges, MIN_BALL_AREA, MAX_BALL_AREA, MIN_RADIUS)

    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    writer = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    current = Delivery()
    trail = deque(maxlen=TRAIL_BUFFER)   # recent centroids for the tapering trail
    gap = 0
    last_result = None
    results = []
    frame_idx = 0
    show_mask = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        det, mask = detector.detect(frame)
        if det is not None:
            current.add(frame_idx, det)
            gap = 0
            x, y, r = det
            trail.appendleft((x, y))
            cv2.circle(frame, (x, y), max(r, 4), (0, 0, 255), 2)
        else:
            gap += 1
            trail.appendleft(None)   # break the trail across a miss

        # a delivery ends once the ball has been missing for a while
        if gap >= MAX_GAP_FRAMES and len(current) > 0:
            if len(current) >= MIN_TRACK_POINTS:
                last_result = finalize(current, H, results)
            current = Delivery()
            trail.clear()

        # ---- overlays ----
        draw_trail(frame, list(trail))
        bi = current.bounce_index()
        if bi is not None:
            _, bx, by, _ = current.points[bi]
            cv2.circle(frame, (bx, by), 8, (255, 0, 255), 2)
            cv2.putText(frame, "bounce", (bx + 10, by),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
        if last_result is not None:
            txt = last_result["label"]
            if last_result["bounce_dist_m"] is not None:
                txt += f"  ({last_result['bounce_dist_m']} m)"
            cv2.putText(frame, txt, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        if writer:
            writer.write(frame)
        if show_mask:
            cv2.imshow("mask", mask)
        cv2.imshow("Cricket ball tracker  (q=quit, m=mask)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('m'):
            show_mask = not show_mask
            if not show_mask:
                cv2.destroyWindow("mask")

    # flush a delivery still in progress at end of stream
    if len(current) >= MIN_TRACK_POINTS:
        last_result = finalize(current, H, results)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"\nDone. {len(results)} deliveries classified.")


if __name__ == "__main__":
    main()
