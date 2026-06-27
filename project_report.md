# Lane Detection Pipeline for Autonomous Vehicles

## 1. Introduction
Autonomous vehicles rely on perception systems to understand the driving environment. One of the most important perception tasks is lane detection, because lane markings help the vehicle estimate its position on the road and support lane keeping.

This project presents a basic lane detection pipeline using Python and OpenCV. The system processes road images or videos, detects lane boundaries, and overlays the detected lanes on the original frame.

## 2. Project Objective
The objective of the project is to build a simple computer vision pipeline that can:
- Detect road lane markings
- Draw lane lines on the original image or video
- Estimate the vehicle's offset from the lane center in pixels

## 3. System Architecture
The system follows these stages:

Input image/video  
→ Grayscale conversion  
→ Gaussian blur  
→ Canny edge detection  
→ Region of Interest filtering  
→ Hough Transform line detection  
→ Lane averaging  
→ Lane overlay output

## 4. Main Algorithms

### 4.1 Grayscale Conversion
The input image is converted from color to grayscale. This simplifies the image and reduces the amount of data that needs to be processed.

### 4.2 Gaussian Blur
Gaussian Blur is applied to reduce noise in the image. This helps improve the accuracy of edge detection.

### 4.3 Canny Edge Detection
Canny Edge Detection identifies strong edges in the image. Lane markings usually create visible edges because there is contrast between the road and the painted lines.

### 4.4 Region of Interest
Only the lower part of the image is processed, because lane markings are usually located in front of the vehicle. This reduces false detections from the sky, cars, buildings, or trees.

### 4.5 Hough Transform
The Hough Transform is used to detect straight line segments from the edge image. These line segments are then grouped into left and right lane lines.

### 4.6 Lane Averaging
Many small line segments may be detected. The system averages them into two main lane boundaries: left lane and right lane.

## 5. Output
The final output is an image or video frame where the detected lane boundaries are drawn in green over the original frame. The system also displays an estimated lane center offset in pixels.

## 6. Limitations
The current implementation is a classical computer vision approach. It works best in clear road conditions and may not perform well in night scenes, sharp turns, heavy shadows, or roads with missing lane markings.

## 7. Future Work
Possible improvements include:
- Adding yellow/white color filtering
- Adding inverse perspective mapping
- Estimating lane curvature
- Using deep learning for more robust lane detection
- Connecting the lane detection output to a steering controller

## 8. Conclusion
This project demonstrates a basic but important perception component in autonomous driving. Although simple, the pipeline shows how image processing techniques can be used to detect lane markings and support lane keeping behavior.