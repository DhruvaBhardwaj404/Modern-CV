from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
import sys
import yaml
import preprocess as pp
from PIL import Image
import torch
import torchvision.transforms as T
from transformers import DeformableDetrForObjectDetection, DeformableDetrConfig
from collections import OrderedDict
import warnings
from transformers import AutoImageProcessor
from ultralytics import YOLO
from torch import optim
import torch
import torch
import torchvision.transforms as T
from transformers import DeformableDetrForObjectDetection, DeformableDetrConfig
from collections import OrderedDict
from tqdm import tqdm
import warnings
from transformers import AutoImageProcessor
from transformers import DetrFeatureExtractor
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageDraw
import numpy as np
import json
import os
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import matplotlib.pyplot as plt
import gc

debug = True

batch_size = 2
device = "cuda" if torch.cuda.is_available() else "cpu"

warnings.filterwarnings("ignore")
required_ids = {1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 6: 'bus', 7: 'train', 8: 'truck', 5: 'rider', 0: 'N/A'}
labels = ['N/A', 'person', 'bicycle', 'car', 'motorcycle', 'rider', 'bus', 'train', 'truck']

class CustomCOCODataset(Dataset):
    def __init__(self, annFile, root):
        self.root = root
        self.coco = COCO(annFile)
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.cat_ids = self.coco.getCatIds(catNms=labels)
        self.category_id_to_contiguous_id = {
            cat_id: i for i, cat_id in enumerate(self.cat_ids)
        }

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        path = os.path.join(self.root, img_info['file_name'])
        img = Image.open(path).convert("RGB")
        target = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id))

        boxes = [obj['bbox'] for obj in target]
        labels = [obj['category_id'] for obj in target]
        labels = [self.coco.cats[label]['id'] for label in labels]

        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        img_id = torch.tensor([img_id], dtype=torch.int64)
        area = torch.as_tensor([obj['area'] for obj in target], dtype=torch.float32)
        iscrowd = torch.as_tensor([obj['iscrowd'] if 'iscrowd' in obj else 0 for obj in target], dtype=torch.int64)

        temp = {"boxes": [], 'class_labels': [], 'area': [], 'iscrowd': []}
        ann = []
        for i, b in enumerate(boxes):
            temp['boxes'].append(b)
            temp['class_labels'].append(torch.tensor(labels[i].item()))
            temp['area'].append(area[i])
            temp['iscrowd'].append(iscrowd[i])

        if len(temp["boxes"]) == 0:
            temp["boxes"] = torch.tensor([[0.0, 0.0, 0.0, 0.0]]).to("cuda")
            temp["class_labels"] = torch.tensor([0]).to("cuda", torch.int64)
            temp['area'] = torch.tensor([0.0]).to("cuda")
            temp['iscrowd'] = torch.tensor([0]).to("cuda", torch.int64)

        else:
            for k in temp:
                if temp[k]:
                    temp[k] = torch.stack(temp[k]).to("cuda")

        target = {
            "image_id": torch.tensor(img_id).to("cuda"),
            "annotations": temp
        }

        gc.collect()
        to_tensor = T.ToTensor()
        img = to_tensor(img).to(dtype=torch.float32)
        return img, target

    def __len__(self):
        return len(self.ids)



model_to_data_id = {1:1,2:7,3:2,4:6,6:8,7:3,8:5,5:4,0:0}
def load_image(path):

    image = Image.open(path)
    transform = T.Compose([
        T.Resize((800, 1333)),
    ])
    size = image.size
    image= transform(image)
    return image,size

def collate_fn(batch):
    pixel_values = torch.stack([item[0] for item in batch])
    targets = [item[1]["annotations"] for item in batch]
    input_ids = [item[1]["image_id"] for item in batch]
    return pixel_values, targets, input_ids


if __name__ == "__main__":
    mode = sys.argv[1]
    try:
        os.makedirs("./trained_checkpoints")
    except:
        pass

    if mode == '1':
        model = YOLO("yolov8n.pt")
        pwd = sys.argv[0]
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)

        pp.preprocess_dataset(sys.argv[2])
        model_save_path = sys.argv[3]
        batch_size = 2

        labels = ['N/A', 'person', 'bicycle', 'car', 'motorcycle', 'rider', 'bus', 'train', 'truck']

        data = {
            "path": "./dataset",
            'train':"images/train",
            'val': "images/val",
            'nc': 9,
            'names': labels
        }

        train_res = model.train(data='./data.yaml', epochs=1, optimizer="AdamW", imgsz=1333)
        torch.save(model.state_dict(), model_save_path)

    else:
        model_path = sys.argv[3]
        output_path = sys.argv[4]
        model = YOLO("yolov8n.pt")

        state_dict = torch.load(model_path)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.load_state_dict(state_dict, strict=False)

        model.to(device)
        img_json = []
        ann_json = []
        dataset_path = sys.argv[2]
        image_dir = os.listdir(dataset_path)

        transform = T.Compose([
            T.Resize((1333, 800)),
            T.ToTensor(),
        ])
        try:
            path = os.makedirs("YOLO_input")
        except:
            pass
        img_id = 0
        box_id = 0
        for f in image_dir:
            images = os.listdir(os.path.join(dataset_path,f))
            # if img_id > 10:
            #     break
            for i in tqdm(images):
                img_id+=1
                img,size = load_image(os.path.join(dataset_path,f,i))
                img.save(os.path.join("YOLO_input",i))
                temp_img = {"id":img_id,"file_name":i}
                img_json.append(temp_img)
                with torch.no_grad():
                    res = model(os.path.join("YOLO_input",i))
                    # print(res[0].boxes)
                with torch.no_grad():
                    p = res[0].boxes
                    pred_dict = []
                    target_dict = []
                    p_temp = {"boxes": [], "scores": [], "labels": []}

                    for ii, _ in enumerate(p.cls):
                        id_ = model_to_data_id.get(int(p.cls[ii].item()))
                        if id_ is None:
                            continue
                        if id_ in required_ids.keys():
                            temp_box = {"id": box_id, "image_id": img_id,
                                        "category_id": id_, "score": float(p.conf[ii].item())}

                            box_id+=1
                            x_min,y_min,x_max,y_max = p.xyxy[ii].cpu().numpy()
                            w = ((x_max - x_min) / 1333) * size[0]
                            h = ((y_max - y_min) / 800) * size[1]
                            x_min = (x_min / 1333) * size[0]
                            y_min = (y_min / 800) * size[1]
                            temp_box["bbox"]= [float(x_min),float(y_min),float(w),float(h)]
                            ann_json.append(temp_box)

        output = {"images":img_json,"annotations":ann_json}
        # print(output)
        # json_string = json.dumps(output, indent=4)
        with open(output_path, "w") as file:
            json.dump(output, file, indent=4)
            print("JSON data saved to val_labels.json")

