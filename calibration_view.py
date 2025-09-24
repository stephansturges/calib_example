#!/usr/bin/env python3
import argparse
import sys

import cv2
import numpy as np


def load_calibration(path: str):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(f"Cannot open calibration file '{path}'.")

    camera_matrix = fs.getNode("camera_matrix").mat()
    dist_coeff = fs.getNode("dist_coeff").mat()
    fs.release()

    if camera_matrix is None or dist_coeff is None:
        raise ValueError(
            f"Calibration file '{path}' is missing 'camera_matrix' or 'dist_coeff'."
        )

    return camera_matrix, dist_coeff


def parse_args():
    parser = argparse.ArgumentParser(
        description="Display original and undistorted video streams using a calibration file."
    )
    parser.add_argument(
        "--calibration-file",
        default="calibration.yml",
        help="Path to the calibration YAML file (default: calibration.yml).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index to open (default: 0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        camera_matrix, dist_coeff = load_calibration(args.calibration_file)
    except (FileNotFoundError, ValueError) as exc:
        print(exc)
        return 1

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Cannot open camera index {args.camera}.")
        return 1

    print("Press ESC or 'q' to close the viewer.")

    new_camera_matrix = None
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera.")
            break

        if new_camera_matrix is None:
            height, width = frame.shape[:2]
            new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
                camera_matrix,
                dist_coeff,
                (width, height),
                alpha=1,
                newImgSize=(width, height),
            )

        undistorted = cv2.undistort(frame, camera_matrix, dist_coeff, None, new_camera_matrix)
        combined = np.hstack((frame, undistorted))

        window_name = "Calibration Viewer (Left = original, Right = undistorted)"
        cv2.imshow(window_name, combined)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
