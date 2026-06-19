"""Build a ground-plane homography by clicking the 4 pitch corners.

Click order (must match config.CALIB_WORLD_POINTS):
  1. Batsman-end popping crease, NEAR side
  2. Bowler-end  popping crease, NEAR side
  3. Bowler-end  popping crease, FAR  side
  4. Batsman-end popping crease, FAR  side

Saves the homography to calibration.json for main.py to use.

Usage:
  python calibrate.py --source clip.mp4
  python calibrate.py --source 0          # live webcam
"""
import argparse
import json

import cv2
import numpy as np

from config import CALIB_WORLD_POINTS

clicks = []


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
        clicks.append((x, y))


def grab_frame(source):
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    ok, frame = cap.read()
    # for live cameras, pull a few frames so exposure/white-balance settle
    for _ in range(5):
        ok2, f = cap.read()
        if ok2:
            ok, frame = ok2, f
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read from source: {source}")
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file path or webcam index")
    ap.add_argument("--out", default="calibration.json")
    args = ap.parse_args()

    frame = grab_frame(args.source)
    win = "Calibrate - click 4 pitch corners"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    labels = ["1 batsman crease NEAR", "2 bowler crease NEAR",
              "3 bowler crease FAR", "4 batsman crease FAR"]
    print("Click these points in order:")
    for l in labels:
        print("   ", l)

    while True:
        disp = frame.copy()
        for i, (x, y) in enumerate(clicks):
            cv2.circle(disp, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(disp, str(i + 1), (x + 8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        nxt = labels[len(clicks)] if len(clicks) < 4 else "ENTER=save  r=reset  q=quit"
        cv2.putText(disp, f"Next: {nxt}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, disp)

        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        if key == ord('r'):
            clicks.clear()
        if key in (13, 10) and len(clicks) == 4:
            img_pts = np.array(clicks, dtype=np.float32)
            H = cv2.getPerspectiveTransform(img_pts, CALIB_WORLD_POINTS)
            with open(args.out, "w") as f:
                json.dump({"homography": H.tolist(), "image_points": clicks}, f, indent=2)
            print(f"Saved homography -> {args.out}")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
