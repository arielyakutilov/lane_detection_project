import argparse
import time
from pathlib import Path

import cv2
import numpy as np


def region_of_interest(edges):
    height, width = edges.shape
    mask = np.zeros_like(edges)

    polygon = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.42), int(height * 0.58)),
        (int(width * 0.58), int(height * 0.58)),
        (int(width * 0.95), height)
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)


def make_line_points(image, slope, intercept):
    height, width = image.shape[:2]
    y1 = height
    y2 = int(height * 0.58)

    if abs(slope) < 0.001:
        return None

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)

    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width - 1, x2))

    return [x1, y1, x2, y2]


def average_lane_lines(image, lines):
    left_lines = []
    right_lines = []

    if lines is None:
        return {}

    height, width = image.shape[:2]
    left_boundary = width * 0.45
    right_boundary = width * 0.55

    for line in lines:
        x1, y1, x2, y2 = line[0]

        if x2 == x1:
            continue

        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)

        if abs(slope) < 0.5:
            continue

        if slope < 0 and x1 < left_boundary and x2 < left_boundary:
            left_lines.append((slope, intercept))

        elif slope > 0 and x1 > right_boundary and x2 > right_boundary:
            right_lines.append((slope, intercept))

    lane_lines = {}

    if left_lines:
        slope, intercept = np.average(left_lines, axis=0)
        points = make_line_points(image, slope, intercept)
        if points:
            lane_lines["LEFT"] = points

    if right_lines:
        slope, intercept = np.average(right_lines, axis=0)
        points = make_line_points(image, slope, intercept)
        if points:
            lane_lines["RIGHT"] = points

    return lane_lines


def calculate_lane_offset(image, lane_lines):
    if "LEFT" not in lane_lines or "RIGHT" not in lane_lines:
        return None, None, None

    height, width = image.shape[:2]

    left_line = lane_lines["LEFT"]
    right_line = lane_lines["RIGHT"]

    left_x_bottom = left_line[0]
    right_x_bottom = right_line[0]

    lane_center_x = int((left_x_bottom + right_x_bottom) / 2)
    vehicle_center_x = int(width / 2)

    offset_pixels = vehicle_center_x - lane_center_x

    return offset_pixels, lane_center_x, vehicle_center_x


def steering_recommendation(offset_pixels):
    if offset_pixels is None:
        return "Steering: N/A"

    abs_offset = abs(offset_pixels)

    if abs_offset < 25:
        return "Steering: Keep Straight"

    if offset_pixels > 0:
        return "Steering: Turn Left"

    return "Steering: Turn Right"


def vehicle_position(offset_pixels):
    if offset_pixels is None:
        return "Vehicle Position: N/A"

    abs_offset = abs(offset_pixels)

    if abs_offset < 25:
        return "Vehicle Position: Centered"

    if offset_pixels > 0:
        return "Vehicle Position: Right of lane center"

    return "Vehicle Position: Left of lane center"


def draw_lane_lines(image, lane_lines, fps=None):
    output = image.copy()
    overlay = image.copy()
    height, width = output.shape[:2]

    if "LEFT" in lane_lines and "RIGHT" in lane_lines:
        left = lane_lines["LEFT"]
        right = lane_lines["RIGHT"]

        lane_polygon = np.array([[
            (left[0], left[1]),
            (left[2], left[3]),
            (right[2], right[3]),
            (right[0], right[1])
        ]], np.int32)

        cv2.fillPoly(overlay, lane_polygon, (0, 255, 0))
        output = cv2.addWeighted(overlay, 0.25, output, 0.75, 0)

    if "LEFT" in lane_lines:
        x1, y1, x2, y2 = lane_lines["LEFT"]
        cv2.line(output, (x1, y1), (x2, y2), (0, 0, 255), 8)

    if "RIGHT" in lane_lines:
        x1, y1, x2, y2 = lane_lines["RIGHT"]
        cv2.line(output, (x1, y1), (x2, y2), (255, 0, 0), 8)

    offset_pixels, lane_center_x, vehicle_center_x = calculate_lane_offset(output, lane_lines)

    if offset_pixels is not None:
        cv2.line(output, (vehicle_center_x, height),
                 (vehicle_center_x, int(height * 0.65)),
                 (255, 255, 255), 3)

        cv2.line(output, (lane_center_x, height),
                 (lane_center_x, int(height * 0.65)),
                 (0, 255, 0), 3)

        status = "Lane Detected"
        offset_text = f"Offset: {offset_pixels}px"
    else:
        status = "Lane Not Detected"
        offset_text = "Offset: N/A"

    position_text = vehicle_position(offset_pixels)
    steering_text = steering_recommendation(offset_pixels)

    cv2.putText(output, status, (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.putText(output, f"Detected lane sides: {len(lane_lines)}", (25, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.putText(output, offset_text, (25, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.putText(output, position_text, (25, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.putText(output, steering_text, (25, 185),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    if fps is not None:
        cv2.putText(output, f"FPS: {fps:.1f}", (25, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return output


def process_frame(frame, fps=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, 30, 100)
    cropped_edges = region_of_interest(edges)

    lines = cv2.HoughLinesP(
        cropped_edges,
        rho=2,
        theta=np.pi / 180,
        threshold=15,
        minLineLength=20,
        maxLineGap=120
    )

    lane_lines = average_lane_lines(frame, lines)
    result = draw_lane_lines(frame, lane_lines, fps)

    return result


def process_image(input_path, output_path):
    image = cv2.imread(str(input_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    start_time = time.time()
    result = process_frame(image)
    elapsed_time = time.time() - start_time

    fps = 1 / elapsed_time if elapsed_time > 0 else 0
    result = process_frame(image, fps=fps)

    cv2.imwrite(str(output_path), result)
    print(f"Saved output image to: {output_path}")


def process_video(input_path, output_path):
    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    fps_input = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_input,
        (width, height)
    )

    previous_time = time.time()

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        current_time = time.time()
        elapsed_time = current_time - previous_time
        previous_time = current_time

        current_fps = 1 / elapsed_time if elapsed_time > 0 else 0

        result = process_frame(frame, fps=current_fps)
        writer.write(result)

    cap.release()
    writer.release()

    print(f"Saved output video to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Lane Detection using OpenCV")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if input_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
        process_image(input_path, output_path)
    elif input_path.suffix.lower() in [".mp4", ".avi", ".mov"]:
        process_video(input_path, output_path)
    else:
        raise ValueError("Unsupported file type")


if __name__ == "__main__":
    main()