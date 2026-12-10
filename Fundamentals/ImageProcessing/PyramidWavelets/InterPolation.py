import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF


load_image = Image.open("/home/icave/Documents/AI/ComputerVision/Fundamentals/SampleImage/car.jpg")
image = TF.to_tensor(load_image)

# image = image.unsqueeze(0)


interpolated = F.interpolate(
    image, 
    size=(3024, 3024),          
    mode='bicubic', 
    align_corners=False     
)


test = F.interpolate(
    image,
    mode= "blur" , 
    size=(3024, 3024),          
    align_corners=False)
 

print("interpolated_image ", interpolated)
TF.to_pil_image(test.squeeze(0)).show()



