from PIL import Image
import numpy as np

# Load the image
img = Image.open('/home/icave/Documents/AI/AI_Practise/Maths/LinearAlgebra/car.jpg')

# Convert to NumPy array
img_array = np.asarray(img)

print("Image shape (Height x Width x Channels):", img_array.shape)
