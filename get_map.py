from yolo import YOLO

model = YOLO(label_path=r"E:\voc2012\yolo\labels\val", image_path=r"E:\voc2012\yolo\images\val", score_threshold=0.001,
             weight="runs/train/20260503_213352/epoch_10.pth", mode="mAP")

result = model.get_map()
