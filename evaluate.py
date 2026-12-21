"""Повторная оценка сохранённых весов на тестовых снимках без обучения."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torchvision.models import alexnet

from train import MEAN, STD, NAMES, run_batches


def evaluate(results, cache, weights, output, threads, fp32):
    torch.set_num_threads(threads)
    info = json.loads((results / "data.json").read_text(encoding="utf-8"))
    config = json.loads((results / "config.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(results / "manifest.csv").sort_values("index").reset_index(drop=True)
    classes = manifest.sort_values("target").breed.unique().tolist()
    targets = manifest.target.to_numpy(dtype="int64")
    test = manifest.loc[manifest.split == "test"].sort_values("path")
    size = info["size"]
    data = np.memmap(cache / "images.u8", dtype="uint8", mode="r", shape=(len(manifest), size, size, 3))
    cfg = SimpleNamespace(seed=info["seed"], device="cpu", batch=config["batch"],
                          amp=config["amp_bfloat16"] and not fp32,
                          mean=torch.tensor(MEAN).view(1, 3, 1, 1),
                          std=torch.tensor(STD).view(1, 3, 1, 1))
    records = []
    output.mkdir(exist_ok=True, parents=True)
    for name in NAMES:
        saved = torch.load(weights / (name + ".pt"), map_location="cpu", weights_only=True)
        if saved["classes"] != classes or saved.get("size", size) != size:
            raise ValueError(f"{name}: неверный порядок пород или размер изображения")
        model = alexnet(weights=None, num_classes=len(classes))
        model.load_state_dict(saved["model"])
        model.to(memory_format=torch.channels_last)
        model.eval()
        stats, matrix, labels, conf = run_batches(model, None, test["index"].to_numpy(), data,
                                                  targets, cfg, collect=True)
        baseline = pd.read_csv(results / f"{name}_predictions.csv").set_index("path")
        actual = test[["path", "target"]].copy()
        actual["predicted"] = labels
        actual["confidence"] = conf
        equal = int(np.sum(baseline.loc[actual.path, "predicted"].to_numpy() == labels))
        record = dict(run=name, epoch=saved["epoch"], **stats, matched=equal, total=len(test))
        print(record, flush=True)
        records.append(record)
        actual.to_csv(output / f"{name}_recheck.csv", index=False)
        np.savetxt(output / f"{name}_matrix.csv", matrix, fmt="%d", delimiter=",")
        del model, saved
    pd.DataFrame(records).to_csv(output / "comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--output", type=Path, default=Path("recheck"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fp32", action="store_true")
    evaluate(**vars(parser.parse_args()))
