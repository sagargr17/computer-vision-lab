import torch
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNeXt101_32X8D_Weights
from PIL import Image


# 1. LOAD THE "BRAIN" (The Deep Learning Model)
# We use ResNet50, a classic Convolutional Neural Network with 50 inner layers 
weights = ResNeXt101_32X8D_Weights.IMAGENET1K_V1
model = resnet50(weights=weights)
model.eval() # Put the model in "Prediction Mode"

# 2. PREPARE THE IMAGE
# Deep Learning models need images to be a specific size and format
preprocess = weights.transforms()

img = Image.open("/home/icave/Documents/AI/ComputerVision/Scratch/input.jpeg") # Load your photo
img_transformed = preprocess(img).unsqueeze(0) # Turn image into math (tensors)


print("Original image size:", img_transformed)  # Should print the original size of the image

# print(img_transformed.shape)  # Should print: torch.Size([1, 3, 224, 224]   )

# 3. THE INFERENCE (The "AI" part)
with torch.no_grad():
    prediction = model(img_transformed)

# 4. THE RESULT
# The AI gives us a list of probabilities. We pick the highest one.
class_id = prediction.argmax().item()
category_name = weights.meta["categories"][class_id]


print(f"The AI is confident this is a: {category_name}")




