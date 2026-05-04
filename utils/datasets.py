# import os.path
# import torch,torch.utils.data
# from pathlib import Path
# import random
# import numpy as np
# from PIL import Image
#
# from utils.augmentation import image_augmentation
# from utils.labels import build_labels
#
#
#
#
#
#
#
#
#
# class Dataset(torch.utils.data.Dataset):
#     def __init__(self, root_dir : str, label_dir : str ,images_dir: str,anchors,image_size,mode = 'train'):
#
#         #----------------------#
#         # 标签路径
#         #----------------------#
#         self.labelpath =  Path(root_dir) /  Path( label_dir)
#
#         # ----------------------#
#         # 图像路径
#         # ----------------------#
#         self.imagespath = Path(root_dir) /  Path(images_dir)
#
#         # ----------------------#
#         # 模型输入尺寸
#         # ----------------------#
#         self.image_size= image_size
#
#         # ----------------------#
#         # 标签构建所需的Anchors
#         # ----------------------#
#         self.anchors = anchors
#
#         # ----------------------#
#         # 标签构建模式
#         # ----------------------#
#         self.mode = mode
#
#         # ----------------------#
#         # 加载标签
#         # ----------------------#
#         self.samples = []
#         self.load_samples()
#
#         # ----------------------#
#         # 图像增强
#         # ----------------------#
#         self.augmentation = image_augmentation
#
#     def __len__(self):
#         return len(self.samples)
#
#
#     def __getitem__(self, idx):
#         sample = self.samples[idx]
#
#         # -------------------------#
#         # 获取当前batch所需的图像和标签
#         # -------------------------#
#         image = Image.open(sample['image_path']).convert('RGB')
#         bboxes = self.analysis_label(sample['label_path'])
#
#         # -------------------------#
#         # 获取当前batch图像尺寸
#         # -------------------------#
#         w, h = image.size
#
#         # -------------------------#
#         # 进行图像增强
#         # -------------------------#
#         if self.mode == 'train':
#             image, bboxes = image_augmentation(image, bboxes, self.image_size)
#         else:
#             image, bboxes = image_augmentation(image, bboxes, self.image_size,p=False)
#         # -------------------------#
#         # 重新采样
#         # -------------------------#
#         if bboxes.shape[0] < 0:
#             print('no bbox')
#             return self.__getitem__(random.randint(0, len(self.samples) - 1))
#
#         # -------------------------#
#         # ToTensor
#         # -------------------------#
#         image_tensor = self.image2tensor(image)
#         bboxes_tensor = self.bboxes2tensor(bboxes)
#         #self._save_vis(image_tensor, bboxes_tensor, sample['image_path'])
#         # -------------------------#
#         # 标签构建
#         # -------------------------#
#         targets = build_labels(self.image_size, bboxes_tensor, self.anchors)
#
#
#
#
#         return image_tensor , targets
#
#
#
#
#
#
#     def image2tensor(self, image):
#         image_tensor = torch.from_numpy(np.array(image)).float() / 255.0
#         image_tensor = image_tensor.permute(2, 0, 1).contiguous()
#         return image_tensor
#
#     def bboxes2tensor(self, bboxes):
#         bboxes_tensor = torch.tensor(bboxes, dtype=torch.float32) if bboxes.shape[0] > 0 else torch.zeros((0, 5))
#         return bboxes_tensor
#
#
#
#     def load_samples(self):
#         all_files = os.listdir(self.labelpath)
#         for file in all_files:
#             labelpath = Path(self.labelpath / Path(file))
#
#             if os.path.isfile(labelpath) and file.endswith('.txt'):
#                 imagepath = Path( self.imagespath / Path(file.split(".")[0] + ".jpg"))
#                 if os.path.isfile(imagepath):
#                     self.samples.append({
#                             'image_path': imagepath,
#                             'label_path': labelpath
#                     })
#                 else:
#                     print(f"Warning: Image file {imagepath} not found, skipping...")
#
#     def analysis_label(self, label_path):
#         bboxes = []
#         with open(label_path, 'r') as f:
#             for line in f:
#                 parts = line.strip().split()
#                 if len(parts) >= 5:
#                     class_id = int(parts[0])
#                     if 0 <= class_id < 80:
#                         center_x, center_y, width, height = map(float, parts[1:5])
#                         bboxes.append([class_id ,center_x, center_y, width, height])
#         return  np.array(bboxes)
#
#
#
#     def _save_vis(self, img_tensor, bboxes, src_path, tgt_size=416, save_dir='runs/vis'):
#         """
#         把 tensor 画框后存成 jpg，方便肉眼检查坐标是否正确。
#         输入：
#             img_tensor : C×H×W  0-1
#             bboxes     : [[cls,cx,cy,w,h], ...]  归一化
#             src_path   : 原图路径（仅用于命名）
#             tgt_size   : 画布尺寸
#         """
#         import os, cv2
#         os.makedirs(save_dir, exist_ok=True)
#
#         # tensor -> numpy RGB
#         img = (img_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
#         img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
#         if len(bboxes) < 0:
#             print('没有标注信息无法画框')
#
#         # 画框
#         for cls, cx, cy, w, h in bboxes:
#             if cx < 0 or cy < 0 or w >= 1 or h >= 1 or w <= 0 or h <= 0 or cx >= 1 or cy >= 1:
#                 print('标注信息超出范围')
#                 print(cx, cy, w, h)
#             x1 = int((cx - w / 2) * tgt_size)
#             y1 = int((cy - h / 2) * tgt_size)
#             x2 = int((cx + w / 2) * tgt_size)
#             y2 = int((cy + h / 2) * tgt_size)
#
#
#             cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
#             cv2.putText(img, f'{int(cls)}', (x1, y1 - 4),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
#
#         save_name = os.path.basename(src_path).replace('.jpg', '_vis.jpg')
#         from pathlib import Path
#         save_path = Path(save_dir) / save_name
#         cv2.imwrite(str(save_path), img)

import os.path

import cv2
import torch,torch.utils.data
from pathlib import Path
import random
import numpy as np
from PIL import Image

from utils.augmentation import image_augmentation
from utils.labels import build_labels


def rand( a=0, b=1):
    return np.random.rand() * (b - a) + a
def get_random_data(image,box, input_shape, jitter=.3, hue=.1, sat=0.7, val=0.4, random=True):

    # ------------------------------#
    #   读取图像并转换成RGB图像
    # ------------------------------#
    image = image

    # ------------------------------#
    #   获得图像的高宽与目标高宽
    # ------------------------------#
    iw, ih = image.size
    h, w = input_shape
    # ------------------------------#
    #   获得预测框
    # ------------------------------#
    box = box
    if not random:
        scale = min(w / iw, h / ih)
        nw = int(iw * scale)
        nh = int(ih * scale)
        dx = (w - nw) // 2
        dy = (h - nh) // 2

        # ---------------------------------#
        #   将图像多余的部分加上灰条
        # ---------------------------------#
        image = image.resize((nw, nh), Image.BICUBIC)
        new_image = Image.new('RGB', (w, h), (128, 128, 128))
        new_image.paste(image, (dx, dy))
        image_data = np.array(new_image, np.float32)

        # ---------------------------------#
        #   对真实框进行调整
        # ---------------------------------#
        if len(box) > 0:
            np.random.shuffle(box)
            box[:, [0, 2]] = box[:, [0, 2]] * nw / iw + dx
            box[:, [1, 3]] = box[:, [1, 3]] * nh / ih + dy
            box[:, 0:2][box[:, 0:2] < 0] = 0
            box[:, 2][box[:, 2] > w] = w
            box[:, 3][box[:, 3] > h] = h
            box_w = box[:, 2] - box[:, 0]
            box_h = box[:, 3] - box[:, 1]
            box = box[np.logical_and(box_w > 1, box_h > 1)]  # discard invalid box

        return image_data, box

    # ------------------------------------------#
    #   对图像进行缩放并且进行长和宽的扭曲
    # ------------------------------------------#
    new_ar = iw / ih * rand(1 - jitter, 1 + jitter) / rand(1 - jitter, 1 + jitter)
    scale = rand(.25, 2)
    if new_ar < 1:
        nh = int(scale * h)
        nw = int(nh * new_ar)
    else:
        nw = int(scale * w)
        nh = int(nw / new_ar)
    image = image.resize((nw, nh), Image.BICUBIC)

    # ------------------------------------------#
    #   将图像多余的部分加上灰条
    # ------------------------------------------#
    dx = int(rand(0, w - nw))
    dy = int(rand(0, h - nh))
    new_image = Image.new('RGB', (w, h), (128, 128, 128))
    new_image.paste(image, (dx, dy))
    image = new_image

    # ------------------------------------------#
    #   翻转图像
    # ------------------------------------------#
    flip = rand() < .5
    if flip: image = image.transpose(Image.FLIP_LEFT_RIGHT)

    image_data = np.array(image, np.uint8)
    # ---------------------------------#
    #   对图像进行色域变换
    #   计算色域变换的参数
    # ---------------------------------#
    r = np.random.uniform(-1, 1, 3) * [hue, sat, val] + 1
    # ---------------------------------#
    #   将图像转到HSV上
    # ---------------------------------#
    hue, sat, val = cv2.split(cv2.cvtColor(image_data, cv2.COLOR_RGB2HSV))
    dtype = image_data.dtype
    # ---------------------------------#
    #   应用变换
    # ---------------------------------#
    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x * r[0]) % 180).astype(dtype)
    lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
    lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

    image_data = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    image_data = cv2.cvtColor(image_data, cv2.COLOR_HSV2RGB)

    # ---------------------------------#
    #   对真实框进行调整
    # ---------------------------------#
    if len(box) > 0:
        np.random.shuffle(box)
        box[:, [0, 2]] = box[:, [0, 2]] * nw / iw + dx
        box[:, [1, 3]] = box[:, [1, 3]] * nh / ih + dy
        if flip: box[:, [0, 2]] = w - box[:, [2, 0]]
        box[:, 0:2][box[:, 0:2] < 0] = 0
        box[:, 2][box[:, 2] > w] = w
        box[:, 3][box[:, 3] > h] = h
        box_w = box[:, 2] - box[:, 0]
        box_h = box[:, 3] - box[:, 1]
        box = box[np.logical_and(box_w > 1, box_h > 1)]

    return image_data, box






class Dataset(torch.utils.data.Dataset):
    def __init__(self, root_dir : str, label_dir : str ,images_dir: str,anchors,image_size,mode = 'train'):

        #----------------------#
        # 标签路径
        #----------------------#
        self.labelpath =  Path(root_dir) /  Path( label_dir)

        # ----------------------#
        # 图像路径
        # ----------------------#
        self.imagespath = Path(root_dir) /  Path(images_dir)

        # ----------------------#
        # 模型输入尺寸
        # ----------------------#
        self.image_size= image_size

        # ----------------------#
        # 标签构建所需的Anchors
        # ----------------------#
        self.anchors = anchors

        # ----------------------#
        # 标签构建模式
        # ----------------------#
        self.mode = mode

        # ----------------------#
        # 加载标签
        # ----------------------#
        self.samples = []
        self.load_samples()

        # ----------------------#
        # 图像增强
        # ----------------------#
        self.augmentation = image_augmentation

    def __len__(self):
        return len(self.samples)


    def __getitem__(self, idx):
        sample = self.samples[idx]

        # -------------------------#
        # 获取当前batch所需的图像和标签
        # -------------------------#
        image = Image.open(sample['image_path']).convert('RGB')
        bboxes = self.analysis_label(sample['label_path'])

        # -------------------------#
        # 获取当前batch图像尺寸
        # -------------------------#
        w, h = image.size

        # -------------------------#
        # 进行图像增强
        # -------------------------#
        if self.mode == 'train':
            #image, bboxes = image_augmentation(image, bboxes, self.image_size)
            w, h = image.size
            input_shape = self.image_size
            bboxes = bboxes[:, [1, 2, 3, 4, 0]]
            bboxes[:, [0, 2]] = bboxes[:, [0, 2]] * w
            bboxes[:, [1, 3]] = bboxes[:, [1, 3]] * h
            bboxes[:, 0] = bboxes[:, 0] - bboxes[:, 2] // 2
            bboxes[:, 1] = bboxes[:, 1] - bboxes[:, 3] // 2
            bboxes[:, 2] = bboxes[:, 0] + bboxes[:, 2]
            bboxes[:, 3] = bboxes[:, 1] + bboxes[:, 3]
            image, bboxes = get_random_data(image, bboxes, input_shape, random=True)
            bboxes = bboxes[:, [4, 0, 1, 2, 3]]
            bboxes[:, 3] = bboxes[:, 3] - bboxes[:, 1]
            bboxes[:, 4] = bboxes[:, 4] - bboxes[:, 2]
            bboxes[:, 1] = bboxes[:, 1] + bboxes[:, 3] // 2
            bboxes[:, 2] = bboxes[:, 2] + bboxes[:, 4] // 2
            bboxes[:, [1, 3]] = bboxes[:, [1, 3]] / input_shape[0]
            bboxes[:, [2, 4]] = bboxes[:, [2, 4]] / input_shape[1]
        else:
            image, bboxes = image_augmentation(image, bboxes, self.image_size,p=False)
        # -------------------------#
        # 重新采样
        # -------------------------#
        if bboxes.shape[0] < 0:
            print('no bbox')
            return self.__getitem__(random.randint(0, len(self.samples) - 1))

        # -------------------------#
        # ToTensor
        # -------------------------#
        image_tensor = self.image2tensor(image)
        bboxes_tensor = self.bboxes2tensor(bboxes)
        #self._save_vis(image_tensor, bboxes_tensor, sample['image_path'])
        # -------------------------#
        # 标签构建
        # -------------------------#
        targets = build_labels(self.image_size, bboxes_tensor, self.anchors)




        return image_tensor , targets






    def image2tensor(self, image):
        image_tensor = torch.from_numpy(np.array(image)).float() / 255.0
        image_tensor = image_tensor.permute(2, 0, 1).contiguous()
        return image_tensor

    def bboxes2tensor(self, bboxes):
        bboxes_tensor = torch.tensor(bboxes, dtype=torch.float32) if bboxes.shape[0] > 0 else torch.zeros((0, 5))
        return bboxes_tensor



    def load_samples(self):
        all_files = os.listdir(self.labelpath)
        for file in all_files:
            labelpath = Path(self.labelpath / Path(file))

            if os.path.isfile(labelpath) and file.endswith('.txt'):
                imagepath = Path( self.imagespath / Path(file.split(".")[0] + ".jpg"))
                if os.path.isfile(imagepath):
                    self.samples.append({
                            'image_path': imagepath,
                            'label_path': labelpath
                    })
                else:
                    print(f"Warning: Image file {imagepath} not found, skipping...")

    def analysis_label(self, label_path):
        bboxes = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    if 0 <= class_id < 80:
                        center_x, center_y, width, height = map(float, parts[1:5])
                        bboxes.append([class_id ,center_x, center_y, width, height])
        return  np.array(bboxes)



    def _save_vis(self, img_tensor, bboxes, src_path, tgt_size=416, save_dir='runs/vis'):
        """
        把 tensor 画框后存成 jpg，方便肉眼检查坐标是否正确。
        输入：
            img_tensor : C×H×W  0-1
            bboxes     : [[cls,cx,cy,w,h], ...]  归一化
            src_path   : 原图路径（仅用于命名）
            tgt_size   : 画布尺寸
        """
        import os, cv2
        os.makedirs(save_dir, exist_ok=True)

        # tensor -> numpy RGB
        img = (img_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if len(bboxes) < 0:
            print('没有标注信息无法画框')

        # 画框
        for cls, cx, cy, w, h in bboxes:
            if cx < 0 or cy < 0 or w >= 1 or h >= 1 or w <= 0 or h <= 0 or cx >= 1 or cy >= 1:
                print('标注信息超出范围')
                print(cx, cy, w, h)
            x1 = int((cx - w / 2) * tgt_size)
            y1 = int((cy - h / 2) * tgt_size)
            x2 = int((cx + w / 2) * tgt_size)
            y2 = int((cy + h / 2) * tgt_size)


            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f'{int(cls)}', (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        save_name = os.path.basename(src_path).replace('.jpg', '_vis.jpg')
        from pathlib import Path
        save_path = Path(save_dir) / save_name
        cv2.imwrite(str(save_path), img)
