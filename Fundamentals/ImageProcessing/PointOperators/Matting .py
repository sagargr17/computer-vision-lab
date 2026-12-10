# Matting is the process of extracting the the parth of the image and compositing is sticking with another image 
# C = (1-alphamate) *B  + alpha *F

import torch
from PIL import Image
import torchvision.transforms.functional as TF

image1 = Image.open("/home/icave/Documents/AI/ComputerVision/Fundamentals/SampleImage/smritee.jpg")
image2 = Image.open("/home/icave/Documents/AI/ComputerVision/Fundamentals/SampleImage/Cube.jpeg")
image2 = image2.resize(image1.size)

to_tensor1 = TF.to_tensor(image1)
to_tensor2 = TF.to_tensor(image2)

print(to_tensor1.shape)



# torch.reshape(to_tensor1,[1,10,10])



# bg_color = torch.tensor([1.0, 1.0, 1.0]).view(3, 1, 1)
# diff_img = torch.abs(to_tensor2 - bg_color).mean(dim=0)
# # here we are subtracting the foreground with the white in order to find out the 
# #how much the tennsor is far from the foregroundn as it considered to be that RGB is far from the white 
# # and in our cube also our foregroundn will be RGB and our background may be white 

# threshold = 0.15
# alpha = torch.clamp((diff_img - threshold) / (1 - threshold), 0, 1)
# alpha = alpha.unsqueeze(0)

# composite = alpha * to_tensor2 + (1 - alpha) * to_tensor1
# composite = torch.clamp(composite, 0, 1)


# # composite =torch.tensor(to_tensor1[0][1]).resize([3,200, 100]) 
# print(composite)


# composite = torch.clamp(torch.tensor([composite[0]]))

# TF.to_pil_image(composite).show()







