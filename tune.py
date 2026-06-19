"""Live HSV tuner. Dial in the ball colour for YOUR ball + lighting.

- Trackbars set the HSV low/high bounds.
- CLICK on the ball to auto-sample its colour and centre the ranges on it.
- Left view = camera with the detected ball circled. Right = the mask.
- Press 's' to save -> color_profile.json   (main.py --profile color_profile.json)
- Press 'q' to quit.

Usage:
  python tune.py --source 0          # live webcam
  python tune.py --source clip.mp4   # recorded video (loops)
"""
import argparse
import json

import cv2
import numpy as np

from detector import BallDetector
from config import MIN_BALL_AREA, MAX_BALL_AREA, MIN_RADIUS

WIN = "HSV tuner  (click ball | s=save | q=quit)"
sample = {"hsv": None}   # filled on click


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file path or webcam index")
    ap.add_argument("--out", default="color_profile.json")
    args = ap.parse_args()

    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    cv2.namedWindow(WIN)
    # start on a generic orange-ish band; trackbars/click refine it
    init = [(5, "Hlow", 179), (22, "Hhigh", 179),
            (110, "Slow", 255), (255, "Shigh", 255),
            (110, "Vlow", 255), (255, "Vhigh", 255)]
    for val, name, mx in init:
        cv2.createTrackbar(name, WIN, val, mx, lambda _v: None)

    last_frame = {"img": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and last_frame["img"] is not None:
            hsv = cv2.cvtColor(last_frame["img"], cv2.COLOR_BGR2HSV)
            h, s, v = [int(c) for c in hsv[y, x]]
            sample["hsv"] = (h, s, v)
            # centre the bands on the sampled pixel, generous on S/V
            cv2.setTrackbarPos("Hlow", WIN, max(0, h - 12))
            cv2.setTrackbarPos("Hhigh", WIN, min(179, h + 12))
            cv2.setTrackbarPos("Slow", WIN, max(0, s - 70))
            cv2.setTrackbarPos("Shigh", WIN, 255)
            cv2.setTrackbarPos("Vlow", WIN, max(0, v - 70))
            cv2.setTrackbarPos("Vhigh", WIN, 255)
            print(f"sampled HSV at ({x},{y}) = {sample['hsv']}")

    cv2.setMouseCallback(WIN, on_mouse)

    def get(name):
        return cv2.getTrackbarPos(name, WIN)

    while True:
        ok, frame = cap.read()
        if not ok:                       # loop recorded video
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            if not ok:
                break
        last_frame["img"] = frame.copy()

        lo = np.array([get("Hlow"), get("Slow"), get("Vlow")])
        hi = np.array([get("Hhigh"), get("Shigh"), get("Vhigh")])
        det = BallDetector([(lo, hi)], MIN_BALL_AREA, MAX_BALL_AREA, MIN_RADIUS)
        found, mask = det.detect(frame)

        view = frame.copy()
        if found is not None:
            x, y, r = found
            cv2.circle(view, (x, y), max(r, 6), (0, 255, 0), 2)
            cv2.putText(view, "BALL", (x + 8, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)
        else:
            cv2.putText(view, "no ball - click it / adjust sliders", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        combo = np.hstack([view, mask_bgr])
        # scale down if very wide so it fits the screen
        if combo.shape[1] > 1600:
            scale = 1600 / combo.shape[1]
            combo = cv2.resize(combo, None, fx=scale, fy=scale)
        cv2.imshow(WIN, combo)

        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            profile = {"ranges": [[lo.tolist(), hi.tolist()]]}
            with open(args.out, "w") as f:
                json.dump(profile, f, indent=2)
            print(f"saved -> {args.out}   ranges={profile['ranges']}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
