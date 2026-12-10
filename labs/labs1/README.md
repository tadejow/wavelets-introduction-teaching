# Lab 1: images as arrays

Scripts from lab 1. Each one loads sample images from `skimage.data` and
shows the results with Matplotlib.

## Contents

| File | What it does |
|------|--------------|
| `main.py` | Loads the grayscale `camera` and the RGB `astronaut` images, displays them and prints their shape, number of dimensions and pixel matrix. |
| `image_operations.py` | Point operations on the `camera` image: multiplication by a constant, translation (adding a constant), gamma correction and clipping to `[0, 255]`, shown in a 3 x 3 grid. |
| `transformations.py` | Converts the `astronaut` image from RGB to YCbCr with a matrix and an offset vector and shows the Y, Cb and Cr channels side by side. |

## Running

From the repository root, with the virtual environment active:

```
python labs/labs1/main.py
python labs/labs1/image_operations.py
python labs/labs1/transformations.py
```
