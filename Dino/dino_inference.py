from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
import sys
import preprocess as pp
from transformers import AutoTokenizer
from PIL.Image import Image
from transformers import DeformableDetrForObjectDetection, DeformableDetrConfig
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import warnings
from transformers import AutoImageProcessor
from transformers import DetrFeatureExtractor
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageDraw
import json
import os
from pycocotools.coco import COCO
import gc

debug = True

batch_size = 2
device = "cuda" if torch.cuda.is_available() else "cpu"

warnings.filterwarnings("ignore")
required_ids = {1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 6: 'bus', 7: 'train', 8: 'truck', 5: 'rider', 0: 'N/A'}
labels = ['N/A', 'person', 'bicycle', 'car', 'motorcycle', 'rider', 'bus', 'train', 'truck']

def load_image(path):

    image = Image.open(path)
    transform = T.Compose([
        T.Resize((800, 1333)),
        T.ToTensor()
    ])
    image= transform(image)
    return image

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

def load_image(path):

    image = Image.open(path)
    transform = T.Compose([
        T.Resize((800, 1333)),
        T.ToTensor(),
    ])
    image_tensor = transform(image)
    return image_tensor


def collate_fn(batch):
    pixel_values = torch.stack([item[0] for item in batch])
    batch_size, channels, height, width = pixel_values.shape
    pixel_mask = torch.ones((batch_size, height, width), dtype=torch.bool)
    targets = [item[1]["annotations"] for item in batch]
    input_ids_list = []
    attention_mask_list = []

    for _ in range(batch_size):
        prompt = global_prompt
        encoded_inputs = tokenizer(prompt, padding='longest', return_tensors="pt")
        input_ids_list.append(encoded_inputs["input_ids"].squeeze(0))
        attention_mask_list.append(encoded_inputs["attention_mask"].squeeze(0))

    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids_list, batch_first=True)
    attention_mask = torch.nn.utils.rnn.pad_sequence(attention_mask_list, batch_first=True, padding_value=0)

    return {
        "pixel_values": pixel_values,
        "pixel_mask": pixel_mask,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": targets,
    }

if __name__ == "__main__":
    prompt=["person", "car", "train", "rider", "truck", "motorcycle", "bicycle", "bus"]

    zero_shot = sys.argv[1]
    model_id = sys.argv[2]


    if zero_shot == '1':
        dataset_path = sys.argv[3]
        model_output_path = sys.argv[5]
        model_name = sys.argv[4]

        try:
            os.makedirs("./trained_checkpoints")
        except:
            pass

        model_id = "IDEA-Research/grounding-dino-base"
        device = "cuda" if torch.cuda.is_available() else "cpu"

        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

        visualization = False
        debug = False
        predictions = []
        targets = []

        results_train = []
        results_val = []
        epochs = 6

        avg_loss = 0
        n = 0
        all_preds = []
        all_targets = []

        name_to_id = {'person': 1, 'car': 3, 'train': 7, 'truck': 8, 'motorcycle': 4, 'bicycle': 2, 'bus': 6,
                      'rider': 5, 'N/A': 0}

        all_pred_val = []
        all_targets_val = []
        global_prompt = ["person", "car", "train", "rider", "truck", "motorcycle", "bicycle", "bus"]
        name_to_id = {'person': 1, 'car': 3, 'train': 7, 'truck': 8, 'motorcycle': 4, 'bicycle': 2, 'bus': 6,
                      'rider': 5, 'N/A': 0}
        box_id = 0
        img_id = 0
        model.eval()
        ann_json = []
        img_json = []
        image_dir = os.listdir(dataset_path)
        tokenizer = AutoTokenizer.from_pretrained("IDEA-Research/grounding-dino-base")

        for f in image_dir:
            images = os.listdir(os.path.join(dataset_path, f))
            # if img_id > 10:
            #     break
            for i in tqdm(images):
                img_id += 1
                img = load_image(os.path.join(dataset_path, f, i))
                temp_img = {"id": img_id, "file_name": i, "height": img.shape[1], "width": img.shape[2]}
                img_json.append(temp_img)

                with torch.no_grad():
                    inputs = processor(images=img.to(device), text=global_prompt,
                                       return_tensors="pt",do_rescale=False).to(device)


                    outputs = model(**inputs)

                with torch.no_grad():
                    target_size = [img.shape[1:]]

                    pred = processor.post_process_grounded_object_detection(
                        outputs,
                        inputs.input_ids,
                        box_threshold=0.4,
                        text_threshold=0.3,
                        target_sizes=target_size
                    )[0]

                    # print(pred)
                    # input()

                with torch.no_grad():
                    pred_dict = []
                    target_dict = []
                    p_temp = {"boxes": [], "scores": [], "labels": []}

                    for ii, _ in enumerate(pred["boxes"]):
                        box_id+=1
                        temp_box = {"id": box_id, "image_id": img_id,
                                    "category_id": int(pred["labels"][ii].item()), "score": float(pred["scores"][ii].item())}
                        if pred["labels"][ii].item() in required_ids.keys():
                            x_min, y_min, x_max, y_max = pred["boxes"][ii]
                            w = x_max - x_min
                            h = y_max - y_min
                            temp_box["bbox"] = [float(x_min.item()), float(y_min.item()), float(w.item()), float(h.item())]
                            ann_json.append(temp_box)
                del pred
                del inputs, outputs
                torch.cuda.empty_cache()
                gc.collect()

        output = {"images": img_json, "annotations": ann_json}
        print(output)
        # json_string = json.dumps(output, indent=4)
        with open(model_output_path , "w") as file:
            json.dump(output, file, indent=4)
            print("JSON data saved to val_labels.json")
        # metric.update(all_preds, all_targets)
        # # print(all_preds,all_targets)
        # results = metric.compute()
        # torch.save(results, f"mean_recall_precision_val_epoch{e + 1}.pt")
        # # print("Validation:",results)
        # results_val.append(results)


    else:
        print("Not Working")