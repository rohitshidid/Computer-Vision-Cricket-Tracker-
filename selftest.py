"""Headless self-test: synthesize bouncing balls, run the full pipeline.

No camera or display needed. Validates detection + bounce + length classify.
"""
import cv2
import numpy as np

from config import CALIB_WORLD_POINTS, BALL_COLORS
from detector import BallDetector
from trajectory import Delivery

W, H_IMG = 1280, 400

# Pretend pitch corners in the image (side-on). Maps to CALIB_WORLD_POINTS.
IMG_PTS = np.array([
    [150, 320],   # 1 batsman crease NEAR
    [1150, 320],  # 2 bowler crease NEAR
    [1100, 260],  # 3 bowler crease FAR
    [200, 260],   # 4 batsman crease FAR
], dtype=np.float32)
H = cv2.getPerspectiveTransform(IMG_PTS, CALIB_WORLD_POINTS)


def make_delivery(bounce_x):
    """Ball flies right->left, dips to ground at bounce_x, then kicks up.

    Returns a Delivery built by actually detecting a red ball in rendered frames.
    """
    det = BallDetector(BALL_COLORS["red"])
    delivery = Delivery()
    xs = np.linspace(1100, 200, 24)          # bowler end -> batsman end
    ground_y = 318
    for i, x in enumerate(xs):
        # V-shaped height: high above ground far from the bounce, on the
        # ground (largest image-y) at the bounce point itself.
        dist = abs(x - bounce_x)
        y = ground_y - min(120, dist * 0.6)
        frame = np.zeros((H_IMG, W, 3), np.uint8)
        cv2.circle(frame, (int(x), int(y)), 11, (0, 0, 255), -1)   # red ball (BGR)
        d, _ = det.detect(frame)
        if d is not None:
            delivery.add(i, d)
    return delivery


def main():
    cases = [
        ("near batsman", 250),   # expect Yorker / Full
        ("mid pitch",    650),   # expect Good length / Back of length
        ("near bowler",  980),   # expect Short
    ]
    print(f"{'case':14} {'pts':>4} {'bounce_m':>9}  label")
    ok = True
    for name, bx in cases:
        dlv = make_delivery(bx)
        res = dlv.classify(H)
        dist = res["bounce_dist_m"]
        print(f"{name:14} {len(dlv):>4} {dist if dist is not None else '-':>9}  {res['label']}")
        if len(dlv) < 6 or res["label"] == "Unknown":
            ok = False
    # sanity: bounce nearer the batsman must measure a smaller distance
    d_near = make_delivery(250).classify(H)["bounce_dist_m"]
    d_far = make_delivery(980).classify(H)["bounce_dist_m"]
    assert d_near < d_far, (d_near, d_far)
    print("\nmonotonic distance check:", d_near, "<", d_far, "OK")
    print("SELFTEST", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
