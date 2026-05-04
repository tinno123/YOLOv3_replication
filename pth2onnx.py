from yolo import YOLO


model  = YOLO(weight = "runs/train/20260317_224157/best_model.pth",
              mode="onnx",
              num_classes=8,
              onnx_path="yolov3_path.onnx",
              image_size = [416,416]
              )
model.pth2onnx()