from PIL import Image
import torchvision.transforms.functional as TF
from  torchvision import transforms
import torch


image = Image.open("/home/icave/Documents/AI/ComputerVision/Fundamentals/SampleImage/Cube.jpeg")
transformation = transforms.ToTensor()(image)


# new_tensor = torch.clamp(transformation + 0.5, 0.10, 1.0 0.1
new_tensor = transformation + 0.2

new_tensor[0] = torch.clamp(new_tensor[0]+0.3,0.1 , 1.0)
new_tensor[2] = torch.clamp(new_tensor[0]+0.3,0.1 , 1.0)


pil_image = TF.to_pil_image(new_tensor)


pil_image.show()
print(pil_image)



