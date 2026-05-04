from yolo import YOLO


model  = YOLO(
            num_classes =20,
            score_threshold = 0.25,
            iou_threshold = 0.5,
            #image_path = r"E:\voc2012\yolo\images\val",
            image_path = r"street.jpg",
            label_path = r"E:\pathdetect\yolo\labels\val",
            weight = "runs/train/20260405_210415/epoch_280.pth",
            mode="detect")

model.detect()

















