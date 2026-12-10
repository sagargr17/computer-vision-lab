from DataLoader import DataLoader
import os
from keras.applications import ResNet50
from keras import layers , models
import keras

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# Model for num 
def Model(num_class,  image_size = (224,224), freeze_base = True):
    base_model = ResNet50(
        weights = "imagenet", 
        include_top = False,
        input_shape = image_size + (3,)
    )   #this is specific base model  

    if  freeze_base: 
        base_model.trainable = False

    input = keras.Input(shape=image_size+(3,) ,)  

    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])  

    x = data_augmentation(input) 

    x  = base_model(x)


    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(rate=0.3)(x)    

    print("num_class", num_class)

    output =output = layers.Dense(num_class, activation="softmax")(x)
    model = models.Model(input ,  output) #this  is our custom linear model 

    return model, base_model




def training(model,base_model, train_ds, val_ds,lr, fineTuned=True ):
        if fineTuned:
            base_model.trainable = True
            for layer in base_model.layers[:30]: #changing this acording to how many layers we dont have to put 
                 layer.trainable = True
            lr = lr
                 
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        history = model.fit(
             train_ds,
              validation_data=val_ds,
             epochs = 10, 
             verbose = 1 , 
        )

        # Result
        print("Train Accuracy",history.history["accuracy"][-1])
        print("Val Accuracy",history.history["val_accuracy"][-1])
        print("Val Accuracy",history.history["loss"][-1])
        print("Val Accuracy",history.history["val_loss"][-1])

        return model , history


if __name__ == "__main__":

    print("result")
    # dara_dir = "/home/icave/.cache/kagglehub/datasets/gillesokhin/nutrition5k-dataset/versions/6"
    dara_dir = "/home/icave/.cache/kagglehub/datasets/aaravsubedi/parikar-nepali-food/versions/1/parikar"
    datasets = DataLoader(f"{dara_dir}")
    training_dir, testing_dir,class_name = datasets.get_dataset()


    model , base_model  = Model(len(class_name) )
    model, history = training(model, base_model, training_dir , testing_dir, 1e-4,False)
    model, history = training(model, base_model, training_dir , testing_dir,1e-4 / 30,True)

    model.save("FoodClassifier.keras")








    


