# # Linear Filtering is the process of performing the pexel manipulation to have some opeartion with the hel of k matrix or we could say kernal

#for example: input(x,y) h(i,k) = h(x+i , k +k) * h(i,k)

# Example
# Box filtering , sharpening the image 
import torch 
from PIL import Image
import  torchvision.transforms.functional as TF
import torch.nn.functional as F
import torchvision.ops as ops


# TF.to_pil_image



# image1 = Image.open("ComputerVision/Fundamentals/SampleImage/HumanView.jpeg")
# to_tensor = TF.to_tensor(image1).unsqueeze(0)



# roi_pool = ops.RoIPool((3,3) ,1 )
# result = roi_pool(to_tensor ,roi_pool )

# print("futsal", to_tensor.shape)

# kernel_matrix  = torch.ones([3,5,5], dtype=torch.float32) / 16

# print("Kernnel MAtrix",kernel_matrix.shape)

# #normal tensor image = (batchNnumber , channels , height , width)
# #kernal_matrix_format = (out_channel , inputchannel , height width  )

# # here outputchanel , groups descripe how the ratio is with the input layers basically its group = group / kernels
# # so simply its says when 3 input chanel / 3 kernels then it saying that  each kernal have 1 chunks that is inndepenent to other chanels 

# transformed_MAtrix = F.conv2d(to_tensor, kernel_matrix.unsqueeze(1),padding=2, groups=3)    


# print( "new tensor", transformed_MAtrix.shape)
# print(transformed_MAtrix.shape)

# output = transformed_MAtrix.squeeze(0)
#             #reducing it to 3 dimension

# print("output.shape", output.shape)



# TF.to_pil_image(output).show()


