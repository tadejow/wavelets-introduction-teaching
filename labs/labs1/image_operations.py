import numpy as np
import matplotlib.pyplot as plt
from skimage import data

img_gray = data.camera()

def multiplication(img, m):
	assert m > 0, "your multiplier m needs to be positive"
	return m * img	

def translation(img, t):
	return img + t

def normalization(img):
	return np.clip(img, 0, 255)

def gamma_correction(img, g):
	return img**g

fig, axs = plt.subplots(3, 3)

# Wiersz na mnożenie
axs[0,0].imshow(multiplication(img_gray, 4), cmap="gray")
axs[0,1].imshow(multiplication(img_gray, .1), cmap="gray")
axs[0,2].imshow(
		normalization(
			multiplication(
				img_gray, 2)), cmap="gray")

# Wiersz na translacje

axs[1, 0].imshow(translation(img_gray, 100), cmap="gray")
axs[1, 1].imshow(normalization(translation(img_gray, -10)), cmap="gray")
axs[1, 2].imshow(
		 normalization(
			translation(
				img_gray, 10)), cmap="gray")

# Wiersz na korekcję gamma

axs[2, 0].imshow(gamma_correction(img_gray, 1/2), cmap="gray")
axs[2, 1].imshow(gamma_correction(img_gray, 2), cmap="gray")
axs[2, 2].imshow(
		 normalization(
			gamma_correction(
				img_gray, 2)), cmap="gray")

plt.show()
