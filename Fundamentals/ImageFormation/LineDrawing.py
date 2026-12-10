#these are all jus tthe code tooken from LLM for testing how to transform from objecr or picture to line drawing 

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

def image_to_line_drawing(image_path, output_path="line_drawing.png", thickness=1.0):
    # Load image and convert to grayscale
    img = Image.open(image_path).convert("L")
    print()
    
    to_tensor = transforms.ToTensor()
    x = to_tensor(img).unsqueeze(0)  # shape: [1, 1, H, W]

    # Sobel kernels for edge detection
    sobel_x = torch.tensor([[-1, 0, 1],
                             [-2, 0, 2],
                             [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1],
                             [0,  0,  0],
                             [1,  2,  1]], dtype=torch.float32).view(1, 1, 3, 3)

    grad_x = F.conv2d(x, sobel_x, padding=1000)
    grad_y = F.conv2d(x, sobel_y, padding=1000)

    # Combine gradients to get edge magnitude
    edges = torch.sqrt(grad_x ** 2 + grad_y ** 2)
    edges = edges / edges.max()  # normalize to [0, 1]

    # Invert so lines are dark on white background
    line_drawing = 1.0 - (edges * thickness).clamp(0, 1)

    # Save result
    out_img = transforms.ToPILImage()(line_drawing.squeeze(0))
    out_img.save("/home/icave/Documents/AI/ComputerVision/Scratch/result.png", format="PNG")
    print(f"Saved to /home/icave/Documents/AI/ComputerVision/Scratch")

# Usage
image_to_line_drawing("/home/icave/Documents/AI/ComputerVision/Scratch/input.jpeg", "", thickness=4)



