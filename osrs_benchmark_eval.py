import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from transformers import CLIPImageProcessor

from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from model.segment_anything.utils.transforms import ResizeLongestSide
from utils.utils import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    IMAGE_TOKEN_INDEX,
)

# Keep this import path aligned with the user's current benchmark files.
from osrs_crack.model_eval_base import build_metric_path, save_data_to_json
from osrs_crack.Metric import SegMetricEvaluator


_PIXEL_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
_PIXEL_STD = torch.tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)


def preprocess_for_sam(x: torch.Tensor, img_size: int = 1024) -> torch.Tensor:
    """Normalize pixel values and pad to a square input."""
    x = (x - _PIXEL_MEAN) / _PIXEL_STD
    h, w = x.shape[-2:]
    padh = img_size - h
    padw = img_size - w
    return torch.nn.functional.pad(x, (0, padw, 0, padh))


class LISAOSRSBenchmarkAdapter:
    """
    Wrap the *current* training model (model_engine/module) and expose a
    benchmark-style inference interface:
      image + prompt -> saved binary mask png
    """

    def __init__(self, model_engine, tokenizer, args):
        self.model_engine = model_engine
        self.tokenizer = tokenizer
        self.args = args

        # Deepspeed engine -> real module
        self.model = model_engine.module if hasattr(model_engine, "module") else model_engine
        self.model.eval()

        self.clip_image_processor = CLIPImageProcessor.from_pretrained(
            self.model.config.vision_tower
        )
        self.transform = ResizeLongestSide(args.image_size)

    def _cast(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.args.precision == "fp16":
            return tensor.half()
        if self.args.precision == "bf16":
            return tensor.bfloat16()
        return tensor.float()

    def _build_prompt(self, prompt_text: str) -> str:
        conv = conversation_lib.conv_templates[self.args.conv_type].copy()
        conv.messages = []

        prompt = DEFAULT_IMAGE_TOKEN + "\n" + prompt_text
        if self.args.use_mm_start_end:
            replace_token = (
                DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
            )
            prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)

        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], "")
        return conv.get_prompt()

    @torch.no_grad()
    def one_image_inference(
        self, image_path: str, prompt: str, mask_save_path: str
    ) -> Tuple[str, bool]:
        image_np = cv2.imread(image_path)
        if image_np is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")
        image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        original_size_list = [image_np.shape[:2]]

        image_clip = self.clip_image_processor.preprocess(
            image_np, return_tensors="pt"
        )["pixel_values"][0].unsqueeze(0).cuda()
        image_clip = self._cast(image_clip)

        image = self.transform.apply_image(image_np)
        resize_list = [image.shape[:2]]
        image = preprocess_for_sam(
            torch.from_numpy(image).permute(2, 0, 1).contiguous(),
            img_size=self.args.image_size,
        ).unsqueeze(0).cuda()
        image = self._cast(image)

        prompt_for_llm = self._build_prompt(prompt)
        input_ids = tokenizer_image_token(
            prompt_for_llm, self.tokenizer, return_tensors="pt"
        ).unsqueeze(0).cuda()

        output_ids, pred_masks = self.model.evaluate(
            image_clip,
            image,
            input_ids,
            resize_list,
            original_size_list,
            max_new_tokens=512,
            tokenizer=self.tokenizer,
        )

        output_ids = output_ids[0][output_ids[0] != IMAGE_TOKEN_INDEX]
        text_output = self.tokenizer.decode(output_ids, skip_special_tokens=False)
        text_output = text_output.replace("\n", " ").replace("  ", " ").strip()

        has_mask = len(pred_masks) > 0 and pred_masks[0].shape[0] > 0
        os.makedirs(os.path.dirname(mask_save_path), exist_ok=True)

        if has_mask:
            pred_mask = pred_masks[0].detach().cpu().numpy()[0]
            pred_mask = (pred_mask > 0).astype(np.uint8) * 255
        else:
            h, w = image_np.shape[:2]
            pred_mask = np.zeros((h, w), dtype=np.uint8)

        Image.fromarray(pred_mask).save(mask_save_path)
        return text_output, has_mask


def _load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_osrs_inference_infos(
    *,
    model_name: str,
    exp_name: str,
    dataset_root_path: str,
    osrs_json_path: str,
    prediction_dir: str,
) -> List[Dict]:
    """
    Build the benchmark json schema *without* running inference.
    This keeps your benchmark format unchanged.
    """
    items = _load_json(osrs_json_path)
    output: List[Dict] = []
    for item in items:
        _id = item["id"]
        gt_mask = os.path.join(dataset_root_path, item["mask_path"])
        for i, prompt in enumerate(item["prompts"]):
            pred_name = f"{model_name}_{exp_name}_{_id}_prompt{i+1}.png"
            output.append(
                {
                    "id": pred_name,
                    "prompt": prompt,
                    "gt_mask": gt_mask,
                    "pred_mask": os.path.join(prediction_dir, pred_name),
                }
            )
    return output


@torch.no_grad()
def run_lisa_osrs_benchmark_inference(
    *,
    model_engine,
    tokenizer,
    args,
    epoch: int,
) -> str:
    """
    Run benchmark-style inference with the *current training checkpoint*.

    Returns:
      path to inference_infos json compatible with Metric.py / model_eval_base.py
    """
    
    exp_name = f"epoch_{epoch}"
    base_output_dir = getattr(
        args,
        "benchmark_output_dir",
        os.path.join(args.log_dir, "benchmark_eval"),
    )

    pred_dir = os.path.join(base_output_dir, args.exp_name, exp_name)
    os.makedirs(pred_dir, exist_ok=True)

    adapter = LISAOSRSBenchmarkAdapter(model_engine, tokenizer, args)
    data = _load_json(args.osrs_benchmark_json)
    inference_infos: List[Dict] = []

    for index, item in enumerate(data):
        _id = item["id"]
        image_path = os.path.join(args.osrs_dataset_root, item["image_path"])
        gt_mask = os.path.join(args.osrs_dataset_root, item["mask_path"])
        prompts = item["prompts"]

        print(f"[{index + 1}/{len(data)}] {_id}")
        for i, prompt in enumerate(prompts):
            pred_name = f"{args.exp_name}_{exp_name}_{_id}_prompt{i+1}.png"
            pred_path = os.path.join(pred_dir, pred_name)
            text_output, has_mask = adapter.one_image_inference(image_path, prompt, pred_path)
            inference_infos.append(
                {
                    "id": pred_name,
                    "prompt": prompt,
                    "gt_mask": gt_mask,
                    "pred_mask": pred_path,
                    "meta": {
                        "image_path": image_path,
                        "text_output": text_output,
                        "has_mask": has_mask,
                    },
                }
            )

    save_json_path = os.path.join(base_output_dir, args.exp_name, f"{exp_name}_inference_infos.json")
    save_data_to_json(inference_infos, save_json_path)
    return save_json_path


def validate_osrs_benchmark(model_engine, tokenizer, epoch, writer, args):
    """
    Validation entry used inside train_ds.py.

    Behavior:
      - rank0 runs full benchmark inference with current epoch weights
      - saves masks and inference json
      - calls your existing metric module unchanged
      - uses mIoU as the primary score ('giou' slot), Dice as the secondary ('ciou' slot)
    """
    model_engine.eval()

    if dist.is_available() and dist.is_initialized() and args.local_rank != 0:
        dist.barrier()
        return 0.0, 0.0

    inference_json = run_lisa_osrs_benchmark_inference(
        model_engine=model_engine,
        tokenizer=tokenizer,
        args=args,
        epoch=epoch,
    )

    metric_out = build_metric_path(inference_json)
    evaluator = SegMetricEvaluator()
    results = evaluator.precompute_all_metrics_and_save(
        json_path=inference_json,
        out_path=metric_out,
        tolerance_px=2,
        compute_auc=True,
        extra_meta={
            "model": getattr(args, "benchmark_model_name", "lisa"),
            "split": f"epoch_{epoch}",
        },
    )

    miou = float(results["mIoU"])
    dice = float(results["Dice"])
    cldice = float(results["CLDice"])
    boundaryf = float(results["BoundaryF"])
    refacc50 = float(results["RefAcc@0.5"])
    refacc30 = float(results["RefAcc@0.3"])
    refacc70 = float(results["RefAcc@0.7"])

    boundaryf = float(results["BoundaryF"])

    if args.local_rank == 0:
        writer.add_scalar("val/mIoU", miou, epoch)
        writer.add_scalar("val/Dice", dice, epoch)
        writer.add_scalar("val/CLDice", cldice, epoch)
        writer.add_scalar("val/RefAcc@0.5", refacc50, epoch)
        writer.add_scalar("val/BoundaryF", boundaryf, epoch)
        writer.add_scalar("val/RefAcc@0.3", refacc30, epoch)
        writer.add_scalar("val/RefAcc@0.7", refacc70, epoch)

        print(f"benchmark val | refacc50: {refacc50:.4f}, refacc30: {refacc30:.4f}, refacc70: {refacc70:.4f}"
              f"miou: {miou:.4f}, Dice: {dice:.4f}, CLDice: {cldice:.4f}, BoundaryF: {boundaryf:.4f}")
        print(f"inference json: {inference_json}")
        print(f"metric json: {metric_out}")

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    # Keep train_ds.py's existing 'giou/ciou' calling convention alive:
    # use mIoU as the main selection metric, Dice as the secondary metric.
    return miou, dice, cldice, boundaryf, refacc50, refacc30, refacc70
