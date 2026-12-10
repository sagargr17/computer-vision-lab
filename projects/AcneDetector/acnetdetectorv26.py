from ultralytics import YOLO
import shutil

DATA  = "/home/icave/Documents/AI/ComputerVision/CNN/AcneDetector/fold_3-2/data.yaml"

def train():
    model = YOLO("yolo26n.pt")
    model.train(data=DATA,
    epochs=25, 
    imgsz=640,                     
    patience=20,       
    weight_decay=0.0005,
    dropout=0.03,        
    fliplr=0.5,         
    degrees=10,         
    hsv_v=0.4,          
    scale=0.5,          
    mosaic=1.0,         
    close_mosaic=10,
    workers = 0
    )
    shutil.copy(model.trainer.best, "acne_detectorv26.pt")


def finetune():
    model = YOLO("acne_detectorv26.pt")
    model.train(
        data=DATA,
        epochs=21,
        imgsz=640,
        patience=30,
        lr0=0.001,        
        lrf=0.01,         
        freeze=10,        
        optimizer="AdamW",
        warmup_epochs=1,
        # fliplr=0.5, degrees=10, hsv_v=0.4, scale=0.5,
        mosaic=1.0, close_mosaic=10,
        workers=0,
        name="finetune", 
    )
    shutil.copy(model.trainer.best, "acne_detectorv26.pt")



def generalize():
    model = YOLO("acne_detectorv26.pt")
    res = model.predict("/home/icave/Documents/AI/ComputerVision/Applications/AcneDetector/TestData/acne2.jpg",
                        conf=0.05, save=True)

    print("Detections:", len(res[0].boxes))
    for box in res[0].boxes:
        print(res[0].names[int(box.cls[0])], round(float(box.conf[0]), 3))
    res[0].show()

    

if __name__ == "__main__":
    # train()
    generalize()
    # finetune()


