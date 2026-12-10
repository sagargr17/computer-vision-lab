# A+b=C   , where is the matrix and b is the scalar, C is the result of the operation.

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Load the image (Matrix A)
image = cv2.imread('/home/icave/Documents/AI/AI_Practise/car.jpg') 


image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Convert to RGB for Matplotlib


x = input("Enter the brightness increase value (positive to brighten, negative to darken): ")

# 2. Define your scalar (b)
brightness_increase = int(x)  # Convert input to an integer

# 3. Apply the Math: C = A + b
# We use np.clip to ensure pixel values stay between 0-255
bright_image = np.clip(image.astype(np.int32) + brightness_increase, 0, 255).astype(np.uint8)

# 4. Visualize the result
plt.subplot(1, 2, 1); plt.imshow(image); plt.title("Original (A)")
plt.subplot(1, 2, 2); plt.imshow(bright_image); plt.title("Bright (A + b)")
plt.savefig('my_eigen_plot.png')
print("Image saved to your folder!")




