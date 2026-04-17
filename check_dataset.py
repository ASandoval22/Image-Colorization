import numpy as np
import os
import cv2
# Load the dataset
dataset = np.load("face-dataset-training.npz")

# Print the shape of the dataset
print("Dataset shape:", dataset['images'].shape)

# pull one image and print its min/max values
image = dataset['images'][3]
# Shape should be (64, 64, 3)
print("First image shape:", image.shape)
print("First image min value:", image[:, :, 0].min())
print("First image max value:", image[:, :, 0].max())
print("First image min value:", image[:, :, 1].min())
print("First image max value:", image[:, :, 1].max())
print("First image min value:", image[:, :, 2].min())
print("First image max value:", image[:, :, 2].max())

# Optionally, visualize the first image using matplotlib
import matplotlib.pyplot as plt

# L in [0, 100], AB in [-128, 127]
# convert from LAB to RGB for visualization
from skimage import color
lab_image = image.astype(np.float32)
rgb_image = color.lab2rgb(lab_image)

plt.imshow(rgb_image)
plt.title("First Image in Dataset")
plt.show()