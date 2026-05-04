import os
from pathlib import Path

import torch
from tqdm import tqdm
from models.YOLOv3 import YOLOv3
from utils.train_tools import GetGridCenter, load_weights_by_shape
import numpy as np
import cv2
from utils.train_tools import image2tensor
from torchmetrics.detection.mean_ap import MeanAveragePrecision


class result(object):
    def __init__(self,xywh,xywhn,xyxy,xyxyn,score,class_id):
        self.xywh = xywh
        self.xywhn = xywhn
        self.xyxy = xyxy
        self.xyxyn = xyxyn
        self.score = score
        self.class_id = class_id

    def __repr__(self):
        # 获取所有非私有属性
        attrs = []
        for key, value in self.__dict__.items():
            if not key.startswith('_'):
                attrs.append(f"{key}={value}")
        return f"{self.__class__.__name__}({', '.join(attrs)})"

    def __str__(self):
        lines = [f"{self.__class__.__name__} 对象:"]
        for key, value in self.__dict__.items():
            if not key.startswith('_'):
                lines.append(f"{key}")
        return "\n".join(lines)


class yolo(object):
    def __init__(self,device,
                 num_classes=80,
                 score_threshold=0.1,
                 iou_threshold=0.5,
                 weight_path = None,
                 image_size=[416,416],
                 anchors=None,
                 stride =None,
                 mode = "train"
                 ):
        # 推理设备
        self.device = device

        # nms分数阈值
        self.score_threshold = score_threshold


        # 模型置信度阈值
        self.iou_threshold = iou_threshold

        # 模型
        self.model = YOLOv3(num_classes=num_classes,mode=mode).to(device).eval()
        print(weight_path)
        if weight_path is not None and weight_path != "":
            load_weights_by_shape(self.model , weight_path)

        # 先验框
        self.anchors =  torch.tensor([
        [116, 90] ,
        [156, 198],
        [373, 236],
        [30, 61],
        [62, 45],
        [59, 119],
        [10, 13],
        [16, 30],
        [33, 23]
        ]).to(device) if anchors is None else anchors.to(device)

        # 模型下采样步长
        self.stride =  [32,16,8] if stride is None else stride

        # 推理图片大小
        self.image_size = image_size

        # 每一层的网格数量
        self.num_grid_per_layer = [ self.image_size[0] // s * self.image_size[1] // s for s in self.stride]

        # 初始化所有位置的先验框[xmin,ymin,w,h]
        self.init_anchors()

        # 每一层的hw
        self.shapes_per_layer = [ [image_size[0] //i , image_size[1] //i ]  for i in self.stride]





    def init_anchors(self):
        self.anchors = self.anchors.reshape(3,-1)
        anchors_per_layer = []
        center_per_layer = []
        for i in range(3):
            w, h = self.image_size[0] // self.stride[i], self.image_size[1] // self.stride[i]
            center = GetGridCenter([w,h],3,self.stride[i],"detect").to(self.device)
            anchors = (self.anchors[i].repeat(self.num_grid_per_layer[i])).reshape(-1,2)
            anchors_per_layer.append(torch.cat([center,anchors],dim = -1))
        self.anchors = anchors_per_layer

    def decoder(self,predictions):
        """
        :param predictions: 一个数组 每一个元素的shape [ num_anchors_per_scale,25]
        :return: 返回nms后的bbox(cx,cy,w,h)，score，class_id
        """
        bboxes = []
        class_ids = []
        scores =  []
        for i in range(3):
            prediction = predictions[i].squeeze(0)
            anchors = self.anchors[i]
            # -----------------------------------------------#
            #   先验框的中心位置的调整参数
            # -----------------------------------------------#
            x = torch.sigmoid(prediction[..., 0])
            y = torch.sigmoid(prediction[..., 1])

            # -----------------------------------------------#
            #   先验框的宽高调整参数
            # -----------------------------------------------#
            w = torch.exp(prediction[..., 2])
            h = torch.exp(prediction[..., 3])

            # -----------------------------------------------#
            #   调整先验框并映射到原图尺寸 cx cy w h
            # -----------------------------------------------#
            x = (x + anchors[..., 0]) * self.stride[i]
            y = (y + anchors[..., 1]) * self.stride[i]
            w = w * anchors[..., 2]
            h = h * anchors[..., 3]
            boxes = torch.stack([x, y, w, h], dim=-1)

            # -----------------------------------------------#
            #   获得置信度，是否有物体
            # -----------------------------------------------#
            conf = torch.sigmoid(prediction[...,4])

            # -----------------------------------------------#
            #   种类置信度
            # -----------------------------------------------#
            class_probs, class_id = torch.max(torch.sigmoid(prediction[...,5:]), dim=-1)

            # -----------------------------------------------#
            # 置信度阈值筛选
            # -----------------------------------------------#
            conf = conf * class_probs
            conf_mask = conf >= self.score_threshold
            bboxes.append(boxes[conf_mask])
            class_ids.append(class_id[conf_mask])
            scores.append(conf[conf_mask])


        bboxes = torch.cat(bboxes, dim=0)
        class_ids = torch.cat(class_ids, dim=0)
        scores = torch.cat(scores, dim=0)

        # -----------------------------------------------#
        # nms
        # -----------------------------------------------#
        bboxes_nms = bboxes.clone()
        bboxes_nms[..., 0] = bboxes_nms[..., 0] - bboxes_nms[..., 2] / 2
        bboxes_nms[..., 1] = bboxes_nms[..., 1] - bboxes_nms[..., 3] / 2
        bboxes_nms[...,0] = bboxes_nms[...,0] + class_ids * self.image_size[0] *2
        bboxes_nms[...,1] = bboxes_nms[...,1] + class_ids * self.image_size[0] *2
        keep = cv2.dnn.NMSBoxes(bboxes_nms.cpu().numpy(), scores.cpu().numpy(), self.score_threshold, self.iou_threshold)

        bboxes = bboxes[keep].cpu().numpy()
        class_ids = class_ids[keep].cpu().numpy()
        scores = scores[keep].cpu().numpy()

        return bboxes,scores,class_ids



    def process(self,boxes,score,class_id,orginal_shape):
        original_w , original_h = orginal_shape

        # -----------------------------------------------#
        #  cxcywhn
        # -----------------------------------------------#
        boxes_cxcywhn = boxes.copy()
        boxes_cxcywhn[:, [0, 2]] = boxes_cxcywhn[:, [0, 2]] / self.image_size[0]
        boxes_cxcywhn[:, [1, 3]] = boxes_cxcywhn[:, [1, 3]] / self.image_size[1]

        # -----------------------------------------------#
        #  cxcywh
        # -----------------------------------------------#
        boxes_cxcywh = boxes_cxcywhn.copy()
        boxes_cxcywh[:, [0, 2]] = boxes_cxcywh[:, [0, 2]] * original_w
        boxes_cxcywh[:, [1, 3]] = boxes_cxcywh[:, [1, 3]] * original_h


        # -----------------------------------------------#
        #   xyxyn
        # -----------------------------------------------#
        boxes_xyxyn = boxes.copy()
        boxes_xyxyn[:,0] = (boxes_xyxyn[:,0] - boxes_xyxyn[:,2] / 2)
        boxes_xyxyn[:,1] = boxes_xyxyn[:,1] - boxes_xyxyn[:,3] / 2
        boxes_xyxyn[:,2] = boxes_xyxyn[:,0] + boxes_xyxyn[:,2]
        boxes_xyxyn[:,3] = boxes_xyxyn[:,1] + boxes_xyxyn[:,3]

        boxes_xyxyn[:, [0, 2]] = boxes_xyxyn[:, [0, 2]]  / self.image_size[0]
        boxes_xyxyn[:, [1, 3]] = boxes_xyxyn[:, [1, 3]] / self.image_size[1]

        # -----------------------------------------------#
        #   xyxy
        # -----------------------------------------------#
        boxes_xyxy = boxes_xyxyn.copy()
        boxes_xyxy[:, [0, 2]] = boxes_xyxyn[:, [0, 2]] * original_w
        boxes_xyxy[:, [1, 3]] = boxes_xyxyn[:, [1, 3]] * original_h

        return result(boxes_cxcywh,boxes_cxcywhn,boxes_xyxy,boxes_xyxyn,score,class_id)

    def __call__(self,image: np.ndarray):
        with torch.no_grad():
            #---------------------#
            # 获取原始图像高宽
            #---------------------#
            h,w = image.shape[:2]

            # ---------------------#
            #   图片预处理
            # ---------------------#
            imagetensor = image2tensor(image,self.device)

            # ---------------------#
            #   模型推理
            # ---------------------#
            predictions = self.model(imagetensor)

            # ---------------------#
            #   解码输出
            # ---------------------#
            boxes,score,class_id = self.decoder(predictions)

            # ---------------------#
            #   封装解码输出
            # ---------------------#
            result = self.process(boxes,score,class_id,[w,h])
            return  result


class YOLO(object):
    def __init__(self,**kwargs):
        #-----------------------
        # 判断是否传入相关模式
        #-----------------------
        mode_flag = False
        for k,v in kwargs.items():
            if "mode"  in k and  v in ["detect","mAP","onnx"]:
                mode_flag = True
        if not mode_flag:
            print("请输入相关模式 [detect,mAP,onnx]")

        self._default = {
            "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            "num_classes": 20,
            "score_threshold": 0.2,
            "iou_threshold": 0.5,
            "weight": None,
            "image_size": [416, 416],
            "anchors": None,
            "stride": None,
            "save_path":"runs/detect"
        }

        #-------------------
        #任务模式
        #-------------------
        self.mode = kwargs["mode"]

        # -------------------
        # 初始化对象参数
        # -------------------
        self.setattr_by_mode(kwargs)
        for k ,v in  self._default.items():
            setattr(self, k, v)
        print(self.image_size)
        self.yolo = yolo(
            self.device,
            self.num_classes,
            self.score_threshold,
            self.iou_threshold,
            self.weight,
            self.image_size,
            self.anchors,
            self.stride,
            mode=self.mode
        )

    def setattr_by_mode(self,kwargs):
        mode_kwargs={
            "detect" :["image_path", "save_path"] ,
            "mAP" : ["score_threshold", "image_path", "label_path"],
            "onnx": ["onnx_path"]
        }[self.mode] + list(self._default.keys())


        for k, v in kwargs.items():
            if k in mode_kwargs:
                print(k,v)
                self._default[k] = v


    def detect(self):
        if not os.path.exists(self.image_path):
            print("图片不存在")
            return
        if os.path.isfile(self.image_path):
            image = cv2.imread(self.image_path)
            result = self.yolo(image)
            boxes = result.xyxy
            id = result.class_id
            for i in range(len(boxes)):
                cv2.rectangle(image, (int(boxes[i][0]), int(boxes[i][1])), (int(boxes[i][2]), int(boxes[i][3])),
                              (0, 255, 0), 2)
                cv2.putText(image, str(id[i]), (int(boxes[i][0] - 5), int(boxes[i][1] - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 0, 255), 2)
            cv2.imshow("result", image)
            cv2.waitKey(0)
        elif os.path.isdir(self.image_path):
            print("开始预测文件夹中的图片")
            t = tqdm(total=len(os.listdir(self.image_path)))
            for index, image_name in enumerate(os.listdir(self.image_path)):
                image = cv2.imread(str(Path(self.image_path) / Path(image_name)))
                result = self.yolo(image)
                boxes = result.xyxy
                id = result.class_id
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[i]
                    cv2.rectangle(image, (int(x1), int(boxes[i][1])), (int(boxes[i][2]), int(boxes[i][3])),
                                  (0, 255, 0), 2)
                    cv2.putText(image, str(id[i]), (int(boxes[i][0] - 5), int(boxes[i][1] - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 0, 255), 2)
                cv2.imwrite(str(Path(self.save_path) / (f"{index}" + ".jpg")), image)
                t.update(1)
            t.close()

    def get_map(self,model_path=None):
        """
        评估模型的mAP指标
        :return: mAP计算结果
        """
        if model_path:
            load_weights_by_shape(self.yolo.model, model_path)
        print("正在获取所有图片路径.....")
        images_path = self.image_path
        image_path_list = []
        image_shape_list = []

        for image_name in tqdm(os.listdir(images_path), total=len(os.listdir(images_path))):
            image_path_list.append(str(Path(images_path) / Path(image_name)))
            image_shape_list.append(cv2.imread(str(Path(images_path) / Path(image_name))).shape[:2])

        print("正在解析标注文件.....")
        targets = []
        annotation_lists = os.listdir(self.label_path)

        for i, annotationtxt in tqdm(enumerate(annotation_lists), total=len(annotation_lists)):
            annotation_txt_path = Path(self.label_path) / Path(annotationtxt)

            data = []
            with open(annotation_txt_path, "r") as f:
                lines = f.readlines()
                for line in lines:
                    data.append([float(i) for i in line.strip().split()])

            data = torch.tensor(data, dtype=torch.float, device=self.device)

            if len(data) == 0:
                targets.append(
                    {"boxes": torch.tensor([], device=self.device), "labels": torch.tensor([], device=self.device)})
                continue

            data[:, [1, 3]] = data[:, [1, 3]] * image_shape_list[i][1]
            data[:, [2, 4]] = data[:, [2, 4]] * image_shape_list[i][0]

            data[:, 1] = data[:, 1] - data[:, 3] / 2
            data[:, 2] = data[:, 2] - data[:, 4] / 2
            data[:, 3] = data[:, 3] + data[:, 1]
            data[:, 4] = data[:, 4] + data[:, 2]
            data = data.int()

            targets.append({"boxes": data[:, 1:5], "labels": data[:, 0]})

        print("正在获取所有预测结果.....")
        preds = []

        for i in tqdm(range(len(image_path_list)), total=len(image_path_list)):
            img = cv2.imread(image_path_list[i])
            result = self.yolo(img)

            boxes = torch.tensor(result.xyxy, device=self.device)
            scores = torch.tensor(result.score, device=self.device)
            class_id = torch.tensor(result.class_id, device=self.device)

            preds.append({"boxes": boxes, "labels": class_id, "scores": scores})

        print("正在计算mAP.....")
        metric = MeanAveragePrecision(box_format='xyxy')
        metric.update(preds, targets)
        result = metric.compute()

        print("mAP@0.5:0.95 =", result['map'].item())
        print("mAP@0.5     =", result['map_50'].item())
        print("mAP@0.75    =", result['map_75'].item())


        return result

    def pth2onnx(self):
        input_shape = (1,3,self.image_size[1],self.image_size[0])
        onnx_input = torch.rand(input_shape,device=self.device)
        try:
            torch.onnx.export(
                self.yolo.model,
                onnx_input,  # 示例输入
                self.onnx_path,  # 输出路径
                export_params=True,  # 导出参数
                opset_version=11,  # ONNX算子版本
                do_constant_folding=True,  # 常量折叠优化
                input_names=['input'],
                output_names=['s', 'm', 'l']  # 输出名称
            )
            print(f"onnx 模型导出成功: {self.onnx_path}")
        except Exception as e:
            print(e)






































if __name__ == '__main__':
    model  = YOLO(label_path = r"E:\voc2012\yolo\labels\val",image_path = r"E:\voc2012\yolo\images\val",score_threshold = 0.001, weight = "runs/train/20260331_053139/best_model.pth",mode="mAP")

    result = model.get_map()


