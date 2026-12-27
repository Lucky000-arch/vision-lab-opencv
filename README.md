# Vision Lab — Image Filtering & Enhancement Tool

A desktop image processing application built with Python, OpenCV, NumPy, and Tkinter. Load any image, tune filter parameters with live sliders, preview the before-and-after results side by side, and export the output.

## Features

`vision_lab.py` provides a dark-themed GUI with **11 real-time image operations**:

- **Smoothing & Denoising:** Gaussian Blur, Median Blur, Bilateral Filter
- **Edge Detection:** Sobel Gradient Magnitude, Canny Dual-Threshold Edge Detection
- **Tone & Contrast:** Linear Contrast/Brightness (`alpha * pixel + beta`), CLAHE (LAB lightness channel enhancement)
- **Stylization & Effects:** Cartoon Effect, Pencil Sketch, Gaussian Vignette
- **Object Detection:** Haar Cascade Face & Eye Detection

*(An earlier 7-filter edition is also included in `python project.py`.)*

## Sample Outputs

| Original (`sample.jpeg`) | Canny Edges (`Canny_result.png`) | Cartoon Effect (`Cartoon_Effect_result.png`) | Face Detection (`Face_Detect_result.png`) |
| :---: | :---: | :---: | :---: |
| ![Original](sample.jpeg) | ![Canny](Canny_result.png) | ![Cartoon](Cartoon_Effect_result.png) | ![Face Detect](Face_Detect_result.png) |

## Setup & Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the full 11-operation GUI:
   ```bash
   python vision_lab.py
   ```
   Or run the classic 7-filter version:
   ```bash
   python "python project.py"
   ```

## Tech Stack

- **Python 3** + **Tkinter** (GUI)
- **OpenCV (`opencv-python`)** (filtering, edge detection, Haar cascades)
- **NumPy** & **Pillow** (array math and canvas rendering)
