from rembg import remove
from PIL import Image
import torch
import torchvision.transforms.functional as TF

input_image = Image.open("/home/icave/Documents/AI/ComputerVision/Fundamentals/SampleImage/smritee.jpg")
output_image = remove(input_image)
output_image.save("/home/icave/Documents/AI/ComputerVision/Fundamentals/SampleImage/view1.png")




hist = torch.histc( TF.to_tensor( output_image),bins=256, min=0, max=255)
output_image.show()