import json
import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor

from model.llava import conversation as conversation_lib
from model.segment_anything.utils.transforms import ResizeLongestSide

from .utils import ANSWER_LIST, SHORT_QUESTION_LIST


class OSRSCrackDataset(torch.utils.data.Dataset):
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    img_size = 1024
    ignore_label = 255

    def __init__(
        self,
        base_image_dir,
        tokenizer,
        vision_tower,
        samples_per_epoch=500 * 8 * 2 * 10,
        precision: str = "fp32",
        image_size: int = 224,
        num_classes_per_sample: int = 3,
        exclude_val=False,
        osrs_crack_data="",
    ):
        self.exclude_val = exclude_val
        self.samples_per_epoch = samples_per_epoch
        self.num_classes_per_sample = num_classes_per_sample

        self.base_image_dir = base_image_dir
        self.image_size = image_size
        self.tokenizer = tokenizer
        self.precision = precision
        self.transform = ResizeLongestSide(image_size)
        self.clip_image_processor = CLIPImageProcessor.from_pretrained(vision_tower)

        self.short_question_list = SHORT_QUESTION_LIST
        self.answer_list = ANSWER_LIST

        self.annotation_path = self._resolve_annotation_path(osrs_crack_data)
        with open(self.annotation_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        if not isinstance(items, list):
            raise ValueError(
                "OSRS crack annotation file must be a JSON list of sample objects."
            )

        self.data = [self._normalize_item(item) for item in items]
        if len(self.data) == 0:
            raise ValueError(
                f"No samples found in OSRS crack annotation file: {self.annotation_path}"
            )

        print("osrs_crack annotation path:", self.annotation_path)
        print("number of osrs_crack samples:", len(self.data))

    def _resolve_annotation_path(self, osrs_crack_data: str) -> str:
        candidates = []
        if osrs_crack_data:
            if os.path.isabs(osrs_crack_data):
                candidates.append(osrs_crack_data)
            else:
                candidates.append(os.path.join(self.base_image_dir, osrs_crack_data))
                candidates.append(osrs_crack_data)
        else:
            candidates.extend(
                [
                    os.path.join(self.base_image_dir, "osrs_crack", "annotations", "train.json"),
                    os.path.join(self.base_image_dir, "annotations", "train.json"),
                    os.path.join(self.base_image_dir, "train.json"),
                ]
            )

        for path in candidates:
            if path and os.path.isfile(path):
                return path

        raise FileNotFoundError(
            "Unable to locate OSRS crack annotation JSON. "
            "Please pass --osrs_crack_data as either an absolute path or a path "
            "relative to --dataset_dir."
        )

    def _resolve_path(self, path_value: str) -> str:
        if not path_value:
            raise ValueError("Empty relative path encountered in OSRS crack sample.")
        if os.path.isabs(path_value):
            return path_value
        return os.path.join(self.base_image_dir, path_value)

    def _normalize_item(self, item: dict) -> dict:
        if "image_path" not in item or "mask_path" not in item:
            raise KeyError(
                "Each OSRS crack sample must contain 'image_path' and 'mask_path'."
            )
        prompts = item.get("prompts", [])
        if not isinstance(prompts, list) or len(prompts) == 0:
            raise ValueError(
                "Each OSRS crack sample must contain a non-empty 'prompts' list."
            )

        normalized = item.copy()
        normalized["image_path"] = self._resolve_path(item["image_path"])
        normalized["mask_path"] = self._resolve_path(item["mask_path"])
        normalized["prompts"] = [str(prompt).strip() for prompt in prompts if str(prompt).strip()]
        if len(normalized["prompts"]) == 0:
            raise ValueError("Sample contains prompts field but all prompts are empty.")
        return normalized

    def __len__(self):
        return self.samples_per_epoch

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        padh = self.img_size - h
        padw = self.img_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x

    def _load_mask(self, mask_path: str, target_hw):
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            raise FileNotFoundError(f"Failed to read OSRS crack mask: {mask_path}")
        if mask_img.shape[:2] != target_hw:
            raise ValueError(
                f"Mask/image size mismatch for OSRS crack sample. "
                f"mask={mask_img.shape[:2]}, image={target_hw}, mask_path={mask_path}"
            )
        mask_binary = (mask_img > 0).astype(np.float32)
        return mask_binary

    def __getitem__(self, idx):
        item = self.data[random.randint(0, len(self.data) - 1)]

        image_path = item["image_path"]
        mask_path = item["mask_path"]
        prompts = item["prompts"]

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Failed to read OSRS crack image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ori_size = image.shape[:2]

        mask_binary = self._load_mask(mask_path, ori_size)

        max_prompts = min(len(prompts), max(1, self.num_classes_per_sample))
        if len(prompts) > max_prompts:
            sampled_inds = np.random.choice(
                list(range(len(prompts))), size=max_prompts, replace=False
            )
            sampled_prompts = [prompts[ind] for ind in sampled_inds]
        else:
            sampled_prompts = prompts.copy()

        # generate conversations
        questions = []
        answers = []
        for text in sampled_prompts:
            text = text.strip()
            question_template = random.choice(self.short_question_list)
            questions.append(question_template.format(class_name=text.lower()))
            answers.append(random.choice(self.answer_list))

        conversations = []
        conv = conversation_lib.default_conversation.copy()
        for question, answer in zip(questions, answers):
            conv.messages = []
            conv.append_message(conv.roles[0], question)
            conv.append_message(conv.roles[1], answer)
            conversations.append(conv.get_prompt())

        # preprocess image for clip
        image_clip = self.clip_image_processor.preprocess(image, return_tensors="pt")[
            "pixel_values"
        ][0]

        # preprocess image for sam
        image = self.transform.apply_image(image)
        resize = image.shape[:2]
        image = self.preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous())

        masks = np.stack([mask_binary.copy() for _ in range(len(sampled_prompts))], axis=0)
        masks = torch.from_numpy(masks)
        label = torch.ones(ori_size) * self.ignore_label

        return (
            image_path,
            image,
            image_clip,
            conversations,
            masks,
            label,
            resize,
            questions,
            sampled_prompts,
        )
