import os
import json
import torch
import numpy as np
import random
from torch.utils.data import Dataset
from PIL import Image, ImageOps, ImageChops
from torchvision import transforms
import torch.nn.functional as F
import torchvision.transforms.functional as TF

MAX_NUM_PROPOSALS = 25


def rle_to_mask(rle, height, width):
    rows, cols = height, width
    if isinstance(rle, list):
        mask = np.zeros(rows * cols, dtype=np.uint8)
        array = np.asarray(rle, dtype=np.int32)
        starts = array[0::2]
        lengths = array[1::2]
        for start, length in zip(starts, lengths):
            mask[start: start + length] = 1
        return mask.reshape((rows, cols), order='C')
    else:
        from pycocotools import mask as maskUtils
        return maskUtils.decode(rle)


class JsonDataset(Dataset):
    def __init__(self, json_folder, image_root, max_size=(448, 896), mode='train'):
        """
        mode: 'train' for random shuffle & augmentation, 'val' for deterministic behavior
        """
        self.json_files = sorted([os.path.join(json_folder, f) for f in os.listdir(json_folder) if f.endswith('.json')])
        self.image_root = image_root
        self.max_size = max_size
        self.mode = mode

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def preprocess_image_and_mask(self, image, masks, boxes):
        orig_w, orig_h = image.size
        target_h, target_w = self.max_size

        scale = min(target_h / orig_h, target_w / orig_w)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)

        image = image.resize((new_w, new_h), Image.BILINEAR)

        if masks.shape[0] > 0:
            masks = masks.unsqueeze(0)
            masks = F.interpolate(masks, size=(new_h, new_w), mode='nearest')
            masks = masks.squeeze(0)

        pad_top = (target_h - new_h) // 2
        pad_bottom = target_h - new_h - pad_top
        pad_left = (target_w - new_w) // 2
        pad_right = target_w - new_w - pad_left

        image = ImageOps.expand(image, (pad_left, pad_top, pad_right, pad_bottom), fill=(0, 0, 0))

        if masks.shape[0] > 0:
            masks = F.pad(masks, (pad_left, pad_right, pad_top, pad_bottom), value=0)
        else:
            masks = torch.zeros((0, target_h, target_w))

        if boxes.shape[0] > 0:
            boxes[:, 0] = boxes[:, 0] * scale + pad_left
            boxes[:, 1] = boxes[:, 1] * scale + pad_top
            boxes[:, 2] = boxes[:, 2] * scale + pad_left
            boxes[:, 3] = boxes[:, 3] * scale + pad_top

            boxes[:, 0] = boxes[:, 0].clamp(min=0, max=target_w)
            boxes[:, 1] = boxes[:, 1].clamp(min=0, max=target_h)
            boxes[:, 2] = boxes[:, 2].clamp(min=0, max=target_w)
            boxes[:, 3] = boxes[:, 3].clamp(min=0, max=target_h)

        return image, masks, boxes

    def __getitem__(self, idx):
        json_path = self.json_files[idx]
        img_name = os.path.splitext(os.path.basename(json_path))[0]

        img_path = os.path.join(self.image_root, img_name + ".png")
        if not os.path.exists(img_path):
            img_path = os.path.join(self.image_root, img_name + ".jpg")

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return self._empty_item()

        orig_w, orig_h = image.size

        with open(json_path, 'r') as f:
            anns = json.load(f)


        anns = anns[:MAX_NUM_PROPOSALS]

        if self.mode == 'train':
            random.shuffle(anns)
        else:
            random.Random(idx).shuffle(anns)

        proposals = []
        masks_list = []
        ranks = []

        for ann in anns:
            x1, y1, x2, y2 = ann['bbox']
            proposals.append([x1, y1, x2, y2])
            mask_np = rle_to_mask(ann["mask_rle"], orig_h, orig_w)
            masks_list.append(torch.from_numpy(mask_np).float())
            ranks.append(ann['rank'])

        N = len(proposals)
        if N == 0:
            return self._empty_item()

        proposals = torch.tensor(proposals, dtype=torch.float32)
        masks = torch.stack(masks_list, dim=0)
        ranks = torch.tensor(ranks, dtype=torch.float32)

        if self.mode == 'train':

            if random.random() < 0.5:
                image = TF.hflip(image)
                masks = TF.hflip(masks)
                proposals_clone = proposals.clone()
                proposals_clone[:, 0] = orig_w - proposals[:, 2]
                proposals_clone[:, 2] = orig_w - proposals[:, 0]
                proposals = proposals_clone

            if random.random() < 0.5:
                roll_w = random.randint(0, orig_w - 1)

                if roll_w != 0:
                    image = ImageChops.offset(image, roll_w, 0)
                    masks = torch.roll(masks, shifts=roll_w, dims=2)

                    new_x1 = (proposals[:, 0] + roll_w) % orig_w
                    new_x2 = (proposals[:, 2] + roll_w) % orig_w

                    valid_mask = new_x1 < new_x2

                    proposals[:, 0] = new_x1
                    proposals[:, 2] = new_x2

                    proposals = proposals[valid_mask]
                    masks = masks[valid_mask]
                    ranks = ranks[valid_mask]

                    N = len(proposals)
                    if N == 0:
                        return self._empty_item()

        image, masks, proposals = self.preprocess_image_and_mask(image, masks, proposals)
        image = self.transform(image)

        target_h, target_w = self.max_size

        if N < MAX_NUM_PROPOSALS:
            pad_num = MAX_NUM_PROPOSALS - N
            proposals = torch.cat([proposals, torch.full((pad_num, 4), -1.0)], dim=0)
            masks_pad = torch.zeros((pad_num, target_h, target_w), dtype=torch.float32)
            masks = torch.cat([masks, masks_pad], dim=0)
            ranks = torch.cat([ranks, torch.full((pad_num,), -1.0)], dim=0)

        padding_mask = (proposals[:, 0] == -1)

        return image, proposals, ranks, padding_mask, masks

    def _empty_item(self):
        target_h, target_w = self.max_size
        image = torch.zeros((3, target_h, target_w))
        proposals = torch.full((MAX_NUM_PROPOSALS, 4), -1.0)
        ranks = torch.full((MAX_NUM_PROPOSALS,), -1.0)
        padding_mask = torch.ones((MAX_NUM_PROPOSALS,), dtype=torch.bool)
        masks = torch.zeros((MAX_NUM_PROPOSALS, target_h, target_w))
        return image, proposals, ranks, padding_mask, masks

    def __len__(self):
        return len(self.json_files)