"""Один шаг каждой конфигурации на обучающих данных. Веса и журнал основного опыта не меняются."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from rlion import RefinedLion
from train import MEAN, STD, NAMES, build_model, run_batches


def check(results, cache, pretrained, threads):
    torch.set_num_threads(threads)
    info = json.loads((results / "data.json").read_text(encoding="utf-8"))
    cfg = json.loads((results / "config.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(results / "manifest.csv").sort_values("index")
    size = info["size"]
    data = np.memmap(cache / "images.u8", dtype="uint8", mode="r", shape=(len(frame),size,size,3))
    targets = frame.target.to_numpy(dtype="int64")
    ids = frame.loc[frame.split == "train", "index"].to_numpy()
    indices = np.random.default_rng(info["seed"]).choice(ids, cfg["batch"], replace=False)
    options = SimpleNamespace(device="cpu", seed=info["seed"], batch=len(indices), amp=cfg["amp_bfloat16"],
                              mean=torch.tensor(MEAN).view(1,3,1,1), std=torch.tensor(STD).view(1,3,1,1))
    first_loss = None
    for name in NAMES:
        model = build_model(name, pretrained, info["seed"]).to(memory_format=torch.channels_last)
        torch.manual_seed(info["seed"] + 2)
        if name == "pre_rlion":
            opt = RefinedLion(model.parameters(), lr=cfg["lr"], alpha=cfg["alpha"])
        else:
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], fused=True)
        layer = model.classifier[6]
        before = layer.weight.detach().clone()
        stats, matrix, _, _ = run_batches(model, opt, indices, data, targets, options, epoch=1)
        change = float((before - layer.weight.detach()).abs().max())
        if not np.isfinite(stats["loss"]) or matrix.sum() != len(indices) or not 0 < change < float("inf"):
            raise ValueError(f"{name}: неверный результат шага")
        if name == "pre_adam":
            first_loss = stats["loss"]
        if name == "pre_rlion" and not np.isclose(first_loss, stats["loss"], rtol=1e-5):
            raise ValueError("Различаются начальные потери предобученных сетей")
        print(f"{name}  n={len(indices)}  loss={stats['loss']:.6f}  max_delta={change:.8f}", flush=True)
        del model, opt, layer, before


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    check(**vars(parser.parse_args()))
