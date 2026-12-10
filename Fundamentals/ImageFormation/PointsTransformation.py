# Robert lawrence  machine perception to depth
# This is the testing of the matrixes to find back from picture plane to object space 
# Here we follow the Equation of  H = RP where R is the rotation and P is the Perspective projection  where in modern world we say K 
# As we could not see r  , s/f from the robert lawrence paper because we implemented according to the moderns laptop

# This Thesis focous on the depth with  the ground plane  

# PS : all the Camera and Height Details are hypothetical and used for the demonstration only

from  PIL import Image
from torchvision import transforms 
import torch
import torchvision.transforms.functional as TF

torch.set_printoptions(sci_mode=False)

# Camera details 
focal_length_mm = 50.0 
x_camera_sensor_px = 40
y_camera_sensor_px = 35
camera_height = 2

# importing the 2d image 
image = Image.open("/home/icave/Documents/AI/ComputerVision/Scratch/input.jpeg")
image_tensor = transforms.ToTensor()
tensored_image = image_tensor(image)


x = input(" You want to see the imageDetails ? ")

if(x=="y"):
    print(tensored_image)
    print(tensored_image.shape)
    print(tensored_image.min(), tensored_image.max())  # should be ~0.0 to ~1.0


_ , img_height,  img_width = tensored_image = tensored_image.shape

# so to convert the object point to 2d plane by the camera we need a K transformation
# K inverse = 2dPlane -> 3dobject

# converting we are using the focal_length_mm * (x/Y) sensor_px
x_focal_length_px = focal_length_mm * x_camera_sensor_px
y_focal_length_px = focal_length_mm * y_camera_sensor_px


cx = img_width / 2 # to find the center of the image and later add so that our grid shape sensor will be same as python grid 
cy =  img_height /2 


k = torch.tensor([
    [x_camera_sensor_px , 0 , cx ],
    [0, y_camera_sensor_px, cy],
    [0 ,  0, 1]
], dtype=torch.float32)

k_inverse = torch.inverse(k)

# result = k_inverse @ tensored_image #Here this is not possile because we have to multiply with the coordinate system of the 2d pexel image not the whole entire image so 
# so instead of the coordinates we want the location of the  coordinates .


# This is the coordinates of the particular pixels 
u_pixels_cord = img_width *2
# here why we did multiplied by 0.8 is that we want to find the bottom center part of the image 
# as if we take 1(100%) then it is considered to taking the pexel of the ground rather than then base of the objet 
y_pixels_cord = img_height * 0.8


# here 1 is added for the homogeneous coordinates 
pixel_2d_coordinantes = torch.tensor([
    [u_pixels_cord,y_pixels_cord,1] 
], dtype=torch.float32)


# So its the actual direction of the rays back to the camera 
ray_dir = pixel_2d_coordinantes@k_inverse #its just a ray dir we are getting the direction of x y 


# now question is how to find the depth from the image to 3d world space ?
# Depth  = distance between the camera location and object .
# how to detemine depth ? for example if we are projecting then how far the projection is done ?
# it is founded by the location of the camera how far it is ? 
# its comes from the similar traingle of the camera area and outer space 

depth_Z = camera_height / ray_dir[0][1]

# Finally founding the coordinates of the x,y,z in the real world 

x_3d_coordinate = ray_dir[0][0] * depth_Z
y_3d_coordinate = ray_dir [0][1] * depth_Z
z_3d_coordinate = depth_Z


print("3d World cordinates object")
print(x_3d_coordinate, y_3d_coordinate ,z_3d_coordinate)



