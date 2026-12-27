# Vision Lab — Image Filtering & Enhancement Tool

A desktop image processing application built with Python, OpenCV, NumPy, and Tkinter. Load any image, tune filter parameters with live sliders, preview before-and-after results side by side, and export the output.

## Repository Structure

```text
vision-lab-opencv/
├── src/
│   ├── vision_lab.py          # Full 11-operation dark-theme GUI
│   └── legacy_filter_app.py   # Classic 7-filter GUI edition
├── assets/
│   ├── samples/               # Sample input images
│   └── results/               # Rendered filter & detection outputs
├── docs/
│   └── Python_Project.pdf     # Project documentation
├── requirements.txt
├── LICENSE
└── README.md
```

## Features

`src/vision_lab.py` provides **11 real-time image operations**:

- **Smoothing & Denoising:** Gaussian Blur, Median Blur, Bilateral Filter
- **Edge Detection:** Sobel Gradient Magnitude, Canny Dual-Threshold Edge Detection
- **Tone & Contrast:** Linear Contrast/Brightness (`alpha * pixel + beta`), CLAHE (LAB lightness channel enhancement)
- **Stylization & Effects:** Cartoon Effect, Pencil Sketch, Gaussian Vignette
- **Object Detection:** Haar Cascade Face & Eye Detection

## Sample Outputs

| Original | Canny Edges | Cartoon Effect | Face Detection |
| :---: | :---: | :---: | :---: |
| ![Original](assets/samples/sample.jpeg) | ![Canny](assets/results/Canny_result.png) | ![Cartoon](assets/results/Cartoon_Effect_result.png) | ![Face Detect](assets/results/Face_Detect_result.png) |

## Setup & Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the full 11-operation GUI:
   ```bash
   python src/vision_lab.py
   ```
   Or run the classic 7-filter edition:
   ```bash
   python src/legacy_filter_app.py
   ```

## Tech Stack

- **Python 3** + **Tkinter** (GUI)
- **OpenCV (`opencv-python`)** (filtering, edge detection, Haar cascades)
- **NumPy** & **Pillow** (array math and canvas rendering)
