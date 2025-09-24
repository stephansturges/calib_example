import sys
import argparse
import cv2
import numpy as np
from PIL import Image  # for embedding DPI in pattern metadata

# A4 paper constants (portrait orientation)
A4_W_MM = 210
A4_H_MM = 297
DPI = 300  # 300 DPI → ~11.811 px per mm
MARGIN_MM = 10.0  # blank margin around the pattern in mm


def mm_to_px(mm: float) -> float:
    """Convert millimeters to pixels at 300 DPI."""
    return mm * (DPI / 25.4)


def generate_symmetric_circle_object_points(rows: int,
                                            cols: int,
                                            spacing_mm: float) -> np.ndarray:
    """
    Create a (rows*cols, 3) array of 3D points for a regular, rectangular grid of dots.
    The layout is:
      x = c * spacing_mm
      y = r * spacing_mm
      z = 0
    """
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    idx = 0
    for r in range(rows):
        for c in range(cols):
            x_mm = c * spacing_mm
            y_mm = r * spacing_mm
            objp[idx] = (x_mm, y_mm, 0.0)
            idx += 1
    return objp


def create_a4_symmetric_pattern_image(rows: int,
                                      cols: int,
                                      spacing_mm: float,
                                      filename="pattern_symmetric.png"):
    """
    Generate a white A4 (210 x 297 mm, 300 DPI) image containing a regular (rows x cols)
    dot pattern, each dot spaced spacing_mm millimeters in x and y. Saves to filename.
    """
    # Build real-world object points
    objp = generate_symmetric_circle_object_points(rows, cols, spacing_mm)

    # Determine bounding box in mm
    min_x = np.min(objp[:, 0])
    max_x = np.max(objp[:, 0])
    min_y = np.min(objp[:, 1])
    max_y = np.max(objp[:, 1])

    pat_w = max_x - min_x
    pat_h = max_y - min_y

    # Check fit on A4 with margins
    if (pat_w + 2 * MARGIN_MM) > A4_W_MM or (pat_h + 2 * MARGIN_MM) > A4_H_MM:
        raise ValueError(
            f"Pattern bounding box {pat_w:.1f}x{pat_h:.1f} mm won't fit on A4 "
            f"with {MARGIN_MM} mm margins."
        )

    # Create a blank A4 white canvas
    a4_w_px = int(round(mm_to_px(A4_W_MM)))
    a4_h_px = int(round(mm_to_px(A4_H_MM)))
    pattern_bgr = np.full((a4_h_px, a4_w_px, 3), 255, dtype=np.uint8)

    # Compute centering offsets in mm (shift so pattern is centered, plus remove min_x/min_y)
    offset_x_mm = (A4_W_MM - pat_w) * 0.5 - min_x
    offset_y_mm = (A4_H_MM - pat_h) * 0.5 - min_y
    offset_x_px = mm_to_px(offset_x_mm)
    offset_y_px = mm_to_px(offset_y_mm)

    # Dot radius: pick e.g. 20% of spacing
    dot_radius_mm = spacing_mm * 0.2
    dot_radius_px = max(1, int(round(mm_to_px(dot_radius_mm))))

    # Draw black circles
    for pt in objp:
        cx_px = int(round(offset_x_px + mm_to_px(pt[0])))
        cy_px = int(round(offset_y_px + mm_to_px(pt[1])))
        cv2.circle(pattern_bgr, (cx_px, cy_px), dot_radius_px, (0, 0, 0), -1)

    # Save (with DPI metadata)
    pattern_rgb = cv2.cvtColor(pattern_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(pattern_rgb)
    pil_img.save(filename, dpi=(DPI, DPI))
    print(f"SAVED: '{filename}' at 300DPI, spacing={spacing_mm}mm, "
          f"rows={rows}, cols={cols} (symmetric grid).")


def create_blob_detector(strictness: int) -> cv2.SimpleBlobDetector:
    """
    Create and return a SimpleBlobDetector with adjustable strictness via 'strictness' (0..11).
    0 => very loose constraints (detect many circles),
    11 => maximum strict (near-perfect circles only).
    """
    blob_params = cv2.SimpleBlobDetector_Params()

    # Threshold range
    if strictness <= 3:
        blob_params.minThreshold = 2
        blob_params.maxThreshold = 255
    elif strictness <= 7:
        blob_params.minThreshold = 8
        blob_params.maxThreshold = 255
    elif strictness <= 10:
        blob_params.minThreshold = 8
        blob_params.maxThreshold = 200
    else:  # 11
        blob_params.minThreshold = 20
        blob_params.maxThreshold = 150

    # Filter by area
    if strictness <= 3:
        blob_params.filterByArea = True
        blob_params.minArea = 10
        blob_params.maxArea = 100000
    elif strictness <= 7:
        blob_params.filterByArea = True
        blob_params.minArea = 20
        blob_params.maxArea = 50000
    elif strictness <= 10:
        blob_params.filterByArea = True
        blob_params.minArea = 64
        blob_params.maxArea = 2500
    else:  # 11
        blob_params.filterByArea = True
        blob_params.minArea = 100
        blob_params.maxArea = 2000

    # Circularity
    if strictness <= 3:
        blob_params.filterByCircularity = False
    elif strictness <= 7:
        blob_params.filterByCircularity = True
        blob_params.minCircularity = 0.01
    elif strictness <= 10:
        blob_params.filterByCircularity = True
        blob_params.minCircularity = 0.1
    else:  # 11
        blob_params.filterByCircularity = True
        blob_params.minCircularity = 0.3

    # Convexity
    if strictness <= 3:
        blob_params.filterByConvexity = False
    elif strictness <= 7:
        blob_params.filterByConvexity = True
        blob_params.minConvexity = 0.5
    elif strictness <= 10:
        blob_params.filterByConvexity = True
        blob_params.minConvexity = 0.87
    else:  # 11
        blob_params.filterByConvexity = True
        blob_params.minConvexity = 0.9

    # Inertia
    if strictness <= 3:
        blob_params.filterByInertia = False
    elif strictness <= 7:
        blob_params.filterByInertia = True
        blob_params.minInertiaRatio = 0.01
    elif strictness <= 10:
        blob_params.filterByInertia = True
        blob_params.minInertiaRatio = 0.01
    else:  # 11
        blob_params.filterByInertia = True
        blob_params.minInertiaRatio = 0.05

    return cv2.SimpleBlobDetector_create(blob_params)


def parse_args():
    parser = argparse.ArgumentParser(description="Symmetric circle grid script for pattern generation and calibration.")
    parser.add_argument("--rows", type=int, default=8, help="Number of rows in the dot grid (default=8).")
    parser.add_argument("--cols", type=int, default=6, help="Number of columns in the dot grid (default=6).")
    parser.add_argument("--spacing", type=float, default=30.0,
                        help="Distance in mm between adjacent circles (default=30 mm).")
    parser.add_argument("--samples", type=int, default=10,
                        help="Number of valid patterns to capture for calibration (default=10).")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default=0).")
    parser.add_argument("--brightness", type=float, default=1.0,
                        help="Scale factor to brighten frames (alpha) (default=1.0).")
    parser.add_argument("--strictness", type=int, default=10,
                        help="Blob detection strictness [0..11], 0=very loose, 11=very strict (default=5).")

    # Optional modes
    parser.add_argument("--generate-pattern", action="store_true",
                        help="Generate a symmetrical circle grid pattern and exit.")
    parser.add_argument("--check-calibration", action="store_true",
                        help="Side-by-side original vs. undistorted using 'calibration.yml' or custom file.")
    parser.add_argument("--calibration-file", type=str, default="calibration.yml",
                        help="Calibration file to load/write (default='calibration.yml').")

    return parser.parse_args()


def main():
    args = parse_args()

    # 1) If generate-pattern mode is requested
    if args.generate_pattern:
        try:
            create_a4_symmetric_pattern_image(
                rows=args.rows,
                cols=args.cols,
                spacing_mm=args.spacing,
                filename="pattern_symmetric.png"
            )
        except ValueError as e:
            print(f"Error: {e}")
        return

    # 2) If check-calibration is requested
    if args.check_calibration:
        fs = cv2.FileStorage(args.calibration_file, cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            print(f"Cannot open calibration file '{args.calibration_file}'.")
            return
        cam_mtx = fs.getNode("camera_matrix").mat()
        dist_coeff = fs.getNode("dist_coeff").mat()
        fs.release()

        if cam_mtx is None or dist_coeff is None:
            print(f"Missing camera_matrix or dist_coeff in '{args.calibration_file}'.")
            return

        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print(f"Cannot open camera index {args.camera}.")
            return

        print("CHECK CALIBRATION MODE (ESC to exit)")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            # Brighten
            bright_frame = cv2.convertScaleAbs(frame, alpha=args.brightness, beta=0)

            h, w = bright_frame.shape[:2]
            new_cam_mtx, _ = cv2.getOptimalNewCameraMatrix(cam_mtx, dist_coeff, (w, h), 1, (w, h))
            undistorted = cv2.undistort(bright_frame, cam_mtx, dist_coeff, None, new_cam_mtx)

            combined = np.hstack([bright_frame, undistorted])
            cv2.imshow("Check Calibration (Left=original, Right=undistorted)", combined)

            key = cv2.waitKey(10) & 0xFF
            if key == 27:  # ESC
                break

        cap.release()
        cv2.destroyAllWindows()
        return

    # 3) Otherwise, do an interactive calibration
    pattern_size = (args.cols, args.rows)  # for CALIB_CB_SYMMETRIC_GRID
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Create the symmetrical grid in "3D"
    objp = generate_symmetric_circle_object_points(args.rows, args.cols, args.spacing)

    # Arrays to store 3D points and 2D corners
    objpoints = []
    imgpoints = []

    # Make a blob detector with user-defined strictness
    blob_detector = create_blob_detector(args.strictness)

    # We'll use SYMMETRIC rather than ASYMMETRIC
    findcircles_flags = cv2.CALIB_CB_SYMMETRIC_GRID

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Cannot open camera index {args.camera}.")
        return

    found_count = 0
    print(f"CALIBRATION MODE: symmetrical circle grid. "
          f"Rows={args.rows}, Cols={args.cols}, Spacing={args.spacing}mm, "
          f"Halalness={args.strictness}, brightness={args.brightness}. "
          f"Press 's' to store a frame, ESC to exit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab camera frame.")
            break

        # Adjust brightness
        bright_frame = cv2.convertScaleAbs(frame, alpha=args.brightness, beta=0)
        gray_frame = cv2.cvtColor(bright_frame, cv2.COLOR_BGR2GRAY)

        # Possibly morphological opening or threshold if very low strictness
        if args.strictness < 5:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            gray_frame = cv2.morphologyEx(gray_frame, cv2.MORPH_OPEN, kernel)
        if args.strictness < 3:
            _, gray_frame = cv2.threshold(gray_frame, 128, 255, cv2.THRESH_BINARY)

        # Detect blobs
        keypoints = blob_detector.detect(gray_frame)
        debug_frame = cv2.drawKeypoints(
            bright_frame,
            keypoints,
            None,
            (0, 255, 0),
            cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )

        # findCirclesGrid with SYMMETRIC layout
        found, corners = cv2.findCirclesGrid(
            debug_frame,
            pattern_size,
            flags=findcircles_flags
        )

        text_status = f"Found {found_count}/{args.samples}. "
        if found:
            # Refine
            corners_sub = cv2.cornerSubPix(
                gray_frame, corners, (11, 11), (-1, -1), criteria
            )
            cv2.drawChessboardCorners(debug_frame, pattern_size, corners_sub, found)
            text_status += "Pattern detected. Press 's' to store."
        else:
            text_status += "No pattern."

        cv2.putText(debug_frame, text_status, (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Calibration - Symmetric Circles", debug_frame)

        key = cv2.waitKey(10) & 0xFF
        if key == 27:  # ESC
            print("User canceled.")
            break
        elif key == ord('s') and found:
            # Save data for calibration
            objpoints.append(objp)
            imgpoints.append(corners_sub)
            found_count += 1
            print(f"Stored frame {found_count}.")
            if found_count >= args.samples:
                print(f"Collected {found_count} samples. Proceeding to calibration.")
                break

    cap.release()
    cv2.destroyAllWindows()

    if found_count < 1:
        print("No valid patterns were captured. Calibration aborted.")
        return

    # Calibrate
    print("\nPerforming camera calibration ...")
    h, w = gray_frame.shape[:2]
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, (w, h), None, None
    )

    if ret:
        print("Calibration successful.")
    else:
        print("Calibration might not have converged well. Inspect results carefully.")

    print("Camera matrix:\n", mtx)
    print("Distortion coefficients:\n", dist)

    fs = cv2.FileStorage(args.calibration_file, cv2.FILE_STORAGE_WRITE)
    fs.write("camera_matrix", mtx)
    fs.write("dist_coeff", dist)
    fs.release()
    print(f"Calibration saved to '{args.calibration_file}'.\n")


if __name__ == "__main__":
    main()
