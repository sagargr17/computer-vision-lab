# Computer Vision Lab

Low-level computer vision fundamentals and applied image classification and object detection projects built in Python and PyTorch.

> **Note:** This repository combines classical computer vision building blocks with domain-specific applied projects rather than serving as a production vision library.

## Tech Stack

- **Deep Learning & Detection:** PyTorch, Torchvision (Faster R-CNN, ResNet), Ultralytics YOLO
- **Classical Computer Vision & Image Processing:** OpenCV (`cv2`), Pillow (PIL), Selective Search
- **Numerical Computing & Visualization:** NumPy, Matplotlib
- **Language & Environment:** Python 3.10+

## Repository Structure

```text
ComputerVision/
├── README.md
├── Fundamentals/
│   ├── Algorithms/          # Core classical vision algorithms (e.g., selective search, feature detection)
│   ├── ImageFormation/      # Camera geometry, projections, and color space transformations
│   ├── ImageProcessing/     # Filtering, edge detection, morphological ops, and spatial transformations
│   └── SampleImage/         # Lightweight test images used for visual verification
└── projects/
    ├── AcneDetector/        # Skin condition detection and localization pipeline
    ├── NepaliFoodClassifier/# Multi-class image classifier for traditional Nepali cuisine
    └── RCNChickenCounter/   # Faster R-CNN-based poultry detection and automated counting
