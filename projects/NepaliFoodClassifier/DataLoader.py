import os 
import keras
from keras.applications.mobilenet_v2 import preprocess_input

class DataLoader:
    def __init__(self, data_dir):
        self.dir = data_dir

    def get_dataset(self):
        training_ds = keras.utils.image_dataset_from_directory(
            self.dir,
            validation_split=0.2,
            subset="training",
            seed=42,
            image_size=(224, 224),
            batch_size=32
        )

        validation_ds = keras.utils.image_dataset_from_directory(
                    self.dir,
                    validation_split=0.2,
                    subset="validation",
                    seed=42,
                    image_size=(224, 224),
                    batch_size=32
        )


        print("training DS 1", training_ds)
        print("validation DS ", validation_ds)

        class_name = training_ds.class_names

        print("Class names", class_name)


        train_ds = training_ds.map(lambda x, y: (preprocess_input(x), y))
        val_ds = validation_ds.map(lambda x, y: (preprocess_input(x), y))

        print("training DS 2", train_ds, val_ds)



        return train_ds , val_ds , class_name
        

