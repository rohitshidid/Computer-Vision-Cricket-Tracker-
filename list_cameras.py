"""Probe camera indices to find your iPhone (Continuity Camera) or others.

Run, then use the working index with --source:
  python list_cameras.py
  python tune.py --source 1
"""
import cv2


def main(max_index=4):
    print("Probing camera indices 0..%d ...\n" % max_index)
    found = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            print(f"  index {i}: not available")
            cap.release()
            continue
        ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            print(f"  index {i}: OK  ({w}x{h})")
            found.append(i)
        else:
            print(f"  index {i}: opened but no frame")
        cap.release()

    print()
    if found:
        print(f"Working indices: {found}")
        print(f"Try:  python tune.py --source {found[-1]}   "
              "(iPhone is usually the higher index)")
    else:
        print("No cameras found. Check permissions: System Settings > Privacy & "
              "Security > Camera, and that Continuity Camera is on.")


if __name__ == "__main__":
    main()
