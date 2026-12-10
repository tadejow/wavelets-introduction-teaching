import numpy as np
import matplotlib.pyplot as plt

from skimage import data

print("Packages loaded")

image_gray = data.camera()

plt.imshow(image_gray, cmap="gray")
plt.show()

print(f"Image shape {image_gray.shape}")
print(f"Image ndim {image_gray.ndim}")
print(f"Image matrix: \n", image_gray)

image_color = data.astronaut()

plt.imshow(image_color)
plt.show()

print(f"Image shape {image_color.shape}")
print(f"Image ndim {image_color.ndim}")
print(f"Image matrix: \n", image_color)

