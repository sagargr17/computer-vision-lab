import torch
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image


#importing and extraction of the image
image = Image.open("/home/icave/Documents/AI/ComputerVision/Fundamentals/SampleImage/HumanView.jpeg")
image_tensor = transforms.ToTensor()
tensored_image = image_tensor(image)

print(tensored_image.shape)
y =  torch.rand(3,539, 569)


result  = tensored_image @ y
print(result.shape)

pil_image = TF.to_pil_image(result)
pil_image.show()




