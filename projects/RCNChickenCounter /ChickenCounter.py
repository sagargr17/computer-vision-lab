# This is the object Detector using RCNN network 
# RCNN  -> RCNN is a regional neural network  it is a object detecor focouses on Selective search algorithm written on 2000

# we are trying to build a animal counter for upcomig production of animals by farm in nepal country as dashain and tihar is coming and stock rate got increase and 
# farmers have difficulties to count the animal

# it is also a demonstrator of object detector  

#its a Pretrain model

import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights  
from PIL import Image
import torchvision.transforms.functional as TF
import torchinfo
import plotly.express as px


class chickenCounter(torch.nn.Module):
    def __init__(self , weights , model, image):
        super().__init__() #This will inheriteate everything from nn.Module
        self.weights  =  weights
        self.model = model
        self.image = image


    def perform(self):
        self.model.eval() #evaluation mode
        tensor_image = TF.to_tensor(self.image).unsqueeze(0)
        pred = self.model(tensor_image)
        print("predic" , pred[0])
        boxes = pred[0].get("boxes").detach().cpu().numpy()  #the reasonn is that data is in CPU 
        labels = pred[0].get("labels").detach().cpu().numpy()
        scores = pred[0].get("scores").detach().cpu().numpy()

        
        
        fig = px.imshow(self.image)
        print("result", boxes)

        count = 0

        for i,j , k in zip(boxes,labels,scores):
            if k > 0.1:
                fig.add_shape(
                    type="rect",
                    x0=i[0], y0=i[1],  
                    x1=i[2], y1=i[3],  
                    line=dict(color="LimeGreen", width=3),
                )

                fig.add_annotation(
                    text= f"{j}",
                    x = i[0], y = i[1]-10,
                    showarrow=True,
                    bgcolor="red"
                )

                if(j == 16): count += 1 

        fig.add_annotation(
                                    text= f"Total{count}",
                                    x = 0, y = 20,
                                    showarrow=True,
                                    bgcolor="orange",
                                    font=dict(size=20)
                )
                
        fig.show()







weights  = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT 
model = fasterrcnn_resnet50_fpn_v2(weights=weights) 



image  = Image.open("/home/icave/Documents/AI/ComputerVision/CNN/RCNChickenCounter /GeneralizeImages/farmchicken.jpeg")
# image_to_tensor = TF.to_tensor(image).unsqueeze(0)


chickenCounter(weights=weights, model=model, image=image).perform()
