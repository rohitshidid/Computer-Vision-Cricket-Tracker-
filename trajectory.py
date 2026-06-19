"""One delivery's tracked path, plus bounce detection and length classification."""
import cv2
import numpy as np

from config import LENGTH_ZONES, STUMPS_BEHIND_CREASE, PITCH_LENGTH, PITCH_WIDTH


class Delivery:
    """Accumulates the ball's points for a single bowled ball."""

    def __init__(self):
        self.points = []   # list of (frame_idx, x, y, radius)

    def __len__(self):
        return len(self.points)

    def add(self, frame_idx, det):
        x, y, r = det
        self.points.append((frame_idx, x, y, r))

    def image_path(self):
        return [(p[1], p[2]) for p in self.points]

    def bounce_index(self):
        """Index of the bounce = the lowest point in the image (max pixel-y).

        Image y grows downward, so the ball's y rises as it falls and peaks at
        the bounce, then drops again as it kicks up. We smooth lightly to resist
        jitter and require the peak to be interior (ball rises again after it).
        """
        if len(self.points) < 3:
            return None
        ys = np.array([p[2] for p in self.points], dtype=float)
        k = min(5, (len(ys) // 2) * 2 + 1)
        if k >= 3:
            ys = np.convolve(ys, np.ones(k) / k, mode="same")
        idx = int(np.argmax(ys))
        if idx == 0 or idx == len(ys) - 1:
            return None       # peak at an endpoint => no clear bounce seen
        return idx

    def classify(self, H):
        """Classify length. Returns a dict; needs homography H for metres."""
        result = {"label": "Unknown", "bounce_dist_m": None,
                  "bounce_px": None, "ground_m": None}

        bi = self.bounce_index()
        if bi is None:
            result["label"] = "Full toss"   # never clearly bounced before the bat
            return result

        _, bx, by, _ = self.points[bi]
        result["bounce_px"] = (bx, by)
        if H is None:
            return result      # can detect the bounce, but no metres without calibration

        # Project the bounce pixel onto the ground plane (valid because at the
        # bounce the ball is on the ground, where the homography is defined).
        pt = np.array([[[float(bx), float(by)]]], dtype=np.float32)
        gx, gy = cv2.perspectiveTransform(pt, H)[0][0]
        result["ground_m"] = (round(float(gx), 2), round(float(gy), 2))
        dist = float(gx) + STUMPS_BEHIND_CREASE      # distance from batsman's stumps
        result["bounce_dist_m"] = round(dist, 2)

        # Sanity gate: a real bounce lands ON the pitch. If the projected point
        # is well outside the calibrated rectangle, the ball was not on the
        # ground plane (e.g. held in the air) -> don't fake a length label.
        on_pitch = (-2.0 <= gx <= PITCH_LENGTH + 2.0) and (-2.0 <= gy <= PITCH_WIDTH + 2.0)
        if not on_pitch:
            result["label"] = "No valid bounce (off pitch)"
            return result

        for label, max_d in LENGTH_ZONES:
            if dist <= max_d:
                result["label"] = label
                break
        return result
