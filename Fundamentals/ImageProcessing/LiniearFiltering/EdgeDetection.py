
# steerable edge detection.

import math
import torch
from PIL import Image
import torchvision.transforms.functional as TF
import torch.nn.functional as F


image = Image.open("ComputerVision/Fundamentals/SampleImage/windpipe.jpg")
image = TF.to_tensor(image).unsqueeze(0)  # Shape: (1, 3, H, W)


Gx_basis = torch.tensor([
    [-1,  0,  1],
    [-2,  0,  2],
    [-1,  0,  1]
], dtype=torch.float32)

Gy_basis = torch.tensor([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=torch.float32)


theta_degrees = 105.0
theta_rad = math.radians(theta_degrees)


kernel_2d = math.cos(theta_rad) * Gx_basis + math.sin(theta_rad) * Gy_basis


kernel_matrix = kernel_2d.unsqueeze(0).unsqueeze(1).repeat(3, 1, 1, 1)


output_image = F.conv2d(image, kernel_matrix, padding=1, groups=3)


output_image = torch.abs(output_image)
output_image = torch.clamp(output_image, 0.0, 1.0)

# 8. Display Image
TF.to_pil_image(output_image.squeeze(0)).show()