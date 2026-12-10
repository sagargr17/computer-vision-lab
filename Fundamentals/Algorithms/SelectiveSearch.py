#Demonstration and testing of RCC Net , It is the algorithm used for region purposal 
from torchvision.models import ResNet


import cv2

img = cv2.imread("/home/icave/Documents/AI/ComputerVision/CNN/RCNChickenCounter /GeneralizeImages/farmchicken.jpeg")
ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
ss.setBaseImage(img)
ss.switchToSelectiveSearchFast()
rects = ss.process()
proposals = rects[:2000]


print("Selective search", proposals.shape)