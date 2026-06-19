"""Colour-based ball detection.

Method follows the pyimagesearch ball-tracking approach:
  blur -> HSV -> colour mask -> clean up -> LARGEST contour ->
  min enclosing circle for radius, image moments for the centroid.
https://pyimagesearch.com/2015/09/14/ball-tracking-with-opencv/
"""
import cv2


class BallDetector:
    def __init__(self, color_ranges, min_area=20, max_area=0.40,
                 min_radius=8, close_kernel=9):
        self.color_ranges = color_ranges      # list of (lower, upper) HSV arrays
        self.min_area = min_area
        self.max_area = max_area               # <=1.0 => fraction of frame area
        self.min_radius = min_radius           # px, reject blobs smaller than this
        self.close_kernel = close_kernel       # merges fragments + fills holes

    def _mask(self, frame):
        # Gaussian blur first (pyimagesearch) to suppress high-frequency speckle.
        blurred = cv2.GaussianBlur(frame, (11, 11), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = None
        for lo, hi in self.color_ranges:
            m = cv2.inRange(hsv, lo, hi)
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        # OPEN: drop small specks (skin/noise). CLOSE: merge nearby fragments of
        # the ball into one blob and fill holes left by glare or an occluding hand.
        small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (self.close_kernel, self.close_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, big)
        return mask

    def detect(self, frame):
        """Return ((cx, cy, radius) or None, mask).

        Takes the LARGEST colour blob as the ball (robust when the ball is the
        dominant coloured object, even partly occluded), then radius + centroid.
        """
        mask = self._mask(frame)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None, mask

        h, w = frame.shape[:2]
        max_area = self.max_area * (h * w) if self.max_area <= 1.0 else self.max_area

        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < self.min_area or area > max_area:
            return None, mask

        (_x, _y), radius = cv2.minEnclosingCircle(c)
        if radius < self.min_radius:
            return None, mask

        M = cv2.moments(c)
        if M["m00"] == 0:
            return None, mask
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return (cx, cy, int(radius)), mask
