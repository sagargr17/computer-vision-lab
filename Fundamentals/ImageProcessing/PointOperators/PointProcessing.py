
# Points Transformation is channging the pexels of the image 
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF
import torch


image1 = Image.open("/home/icave/Documents/AI/ComputerVision/Fundamentals/SampleImage/HumanView.jpeg")
transformation = transforms.ToTensor()
to_tensor1 = transformation(image1)
tensor_balacing  = to_tensor1.shape


image2 = Image.open("/home/icave/Documents/AI/ComputerVision/Fundamentals/SampleImage/Cube.jpeg")
transformation = transforms.ToTensor()
to_tensor2 = transformation(image2)
to_tensor2 = TF.resize(to_tensor2, torch.tensor([tensor_balacing[1], tensor_balacing[2]]))

new_image =  to_tensor1+ to_tensor2
pil_image = TF.to_pil_image(new_image) 
print(new_image)


pil_image.show()