import torch.nn  as nn
from PIL import Image
import torchvision.transforms.functional as TF



# Max Pooling
load_image = Image.open("/home/icave/Documents/AI/ComputerVision/Fundamentals/SampleImage/car.jpg")
image = TF.to_tensor(load_image)


print("old image shape", image.shape)

max_pooling = nn.MaxPool2d(kernel_size=3, stride=1,)

new_image   = max_pooling(image) 
print("new image shape", new_image.shape)

# result = torch.relu(new_image) 
TF.to_pil_image(new_image).show()


