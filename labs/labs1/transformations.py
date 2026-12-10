import numpy as np
import matplotlib.pyplot as plt
from skimage import data

# Poniższy obrazek jest w RGB
image_astronaut = data.astronaut()
# Zmieniamy go na YCbCr
M = np.array([[0.299, 0.587, 0.114],
	      [-0.169, -0.331, 0.5],
	      [0.5, -0.419, -0.081]])
b = np.array([0, 128, 128])
image_astronaut_ycbcr = image_astronaut @ M.T + b
print("Image ndim:", image_astronaut_ycbcr.ndim)
print("Image shape:", image_astronaut_ycbcr.shape)

fig, axs = plt.subplots(1, 3, figsize=(15,5))

# Plotujemy pierwszy kanał - luminancja

axs[0].imshow(image_astronaut_ycbcr[:, :, 0], cmap="gray")
axs[1].imshow(image_astronaut_ycbcr[:, :, 1], cmap="gray")
axs[2].imshow(image_astronaut_ycbcr[:, :, 2], cmap="gray")

plt.show()
