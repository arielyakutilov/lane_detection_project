# Real-Time Lane Detection System Using OpenCV

## Project Topic
This project implements a basic lane detection pipeline for autonomous vehicles using Python and OpenCV.

## Goal
The goal is to detect road lane markings from an image or video and draw the detected lane lines on top of the original frame.

## System Pipeline
1. Load input image/video
2. Convert frame to grayscale
3. Apply Gaussian Blur to reduce noise
4. Detect edges using Canny Edge Detection
5. Select a Region of Interest (ROI)
6. Detect lines using Hough Transform
7. Average detected lines into left and right lane boundaries
8. Overlay detected lanes on the original frame
9. Estimate vehicle offset from lane center in pixels

## Technologies
- Python
- OpenCV
- NumPy

## Installation

```bash
pip install -r requirements.txt
```

## How to Run on an Image

```bash
python src/lane_detection.py --input assets/road.jpg --output outputs/result.jpg
```

## How to Run on a Video

```bash
python src/lane_detection.py --input assets/road_video.mp4 --output outputs/result.mp4
```

Optional live display:

```bash
python src/lane_detection.py --input assets/road_video.mp4 --output outputs/result.mp4 --show
```

Press `q` to stop the live display.

## Expected Output
The output image/video will show the original road scene with green lane lines drawn on top of the detected lane boundaries.

## Limitations
This basic pipeline works best when:
- Lane markings are visible
- Lighting is good
- The road is relatively straight
- The camera is facing forward

It may fail in:
- Sharp turns
- Night scenes
- Heavy shadows
- Missing or unclear lane markings
- Complex intersections

## Possible Improvements
- Add color thresholding for white/yellow lanes
- Add perspective transform / bird's-eye view
- Estimate lane curvature
- Use deep learning-based lane detection
- Integrate with steering control