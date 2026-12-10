import keras
from keras.applications.resnet50 import preprocess_input
from  keras.utils import load_img , img_to_array 
import torch 
import numpy as np
from DataLoader import DataLoader


def load_modal ():
   model =  keras.models.load_model("protienclassifier1.keras")
   print ("model...",model )
   
   debugging_model = keras.Model(
      inputs= model.input, 
      outputs= [model.get_layer("global_average_pooling2d").output, 
               model.get_layer("dropout").output,
               model.get_layer("dense").output ]
   )


   return model  , debugging_model



if __name__ == "__main__":

    input_image = "/home/icave/Documents/AI/ComputerVision/CNN/FoodClassifier/GeneralizationImages/pizza.jpeg"
    model  ,intermediate_model  = load_modal()



    print("model summary", model.summary)

    image = load_img(input_image, target_size=(224,224))
    tensored_image = img_to_array(image)
    new_data = np.expand_dims(tensored_image, axis=0) 


    train_ds , val_ds , class_names = DataLoader("/home/icave/.cache/kagglehub/datasets/aaravsubedi/parikar-nepali-food/versions/1/parikar").get_dataset()


    print("class names2", class_names)

    final_input = preprocess_input(new_data)


    result = model.predict(final_input, verbose = 1)
    debugging = intermediate_model.predict(final_input, verbose = 1)
    print("result value", debugging)
    predicted_idx = np.argmax(result[0])

    print("predicted idx", predicted_idx)
    predicted_class = class_names[predicted_idx]
    print(predicted_class)

    confidence = result[0][predicted_idx]
    print(f"\nThe image is: {predicted_class} (confidence: {confidence:.4f})")

    



