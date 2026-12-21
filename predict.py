"""Распознавание породы на фотографии с помощью сохранённой модели AlexNet."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import alexnet

from prepare import center_crop


@torch.inference_mode()
def classify(path, checkpoint, top, fp32):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    classes = saved["classes"]
    if not 1 <= top <= len(classes):
        raise ValueError(f"--top должен быть в пределах 1…{len(classes)}")
    net = alexnet(weights=None, num_classes=len(classes))
    net.load_state_dict(saved["model"])
    net.to(memory_format=torch.channels_last)
    net.eval()
    with Image.open(path) as photo:
        rgb = ImageOps.exif_transpose(photo).convert("RGB")
        image = center_crop(rgb, saved.get("size", 128))
    x = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1) / 255
    mean = torch.tensor(saved.get("mean", (0.485, 0.456, 0.406)))[:, None, None]
    std = torch.tensor(saved.get("std", (0.229, 0.224, 0.225)))[:, None, None]
    x = ((x - mean) / std).unsqueeze(0).contiguous(memory_format=torch.channels_last)
    use_bf16 = next(iter(saved["model"].values())).dtype == torch.bfloat16 and not fp32
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        logits = net(x)
    values, labels = logits[0].float().softmax(0).topk(top)
    for index, value in zip(labels.tolist(), values.tolist()):
        breed = classes[index].split("-", 1)[-1].replace("_", " ")
        print(f"{breed:30} {value:7.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Путь к фотографии собаки")
    parser.add_argument("--weights", type=Path, default=Path("weights/pre_adam.pt"))
    parser.add_argument("--top", type=int, default=3, help="Число выводимых пород")
    parser.add_argument("--fp32", action="store_true", help="Отключить BF16")
    args = parser.parse_args()
    torch.set_num_threads(4)
    classify(args.image, args.weights, args.top, args.fp32)
