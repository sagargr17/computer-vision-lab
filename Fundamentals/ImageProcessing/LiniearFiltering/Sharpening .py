import torch
from PIL import Image
import  torchvision.transforms.functional as TF
import torch.nn.functional as F


image  = Image.open("ComputerVision/Fundamentals/SampleImage/smritee.jpg")
image= TF.to_tensor(image).unsqueeze(0)
image2 = Image.open("ComputerVision/Fundamentals/SampleImage/smritee.jpg")
image2= TF.to_tensor(image).unsqueeze(0)




print("image", image)

# Kernel Matrix
kernel_matrix = torch.tensor([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0], 
], dtype=torch.float32)


kernel_matrix=kernel_matrix.unsqueeze(0).repeat(3, 1, 1)

print("shape ", kernel_matrix.shape)
print("kernel", kernel_matrix.shape)
print("unsqueeze kernel", kernel_matrix.unsqueeze(1).shape)





# Transformed Matrix
ouput_image = F.conv2d(image,kernel_matrix.unsqueeze(1), padding=10, groups=3)



output_image = torch.clamp(ouput_image, 0.0, 2)


TF.to_pil_image(output_image.squeeze(0)).show()








