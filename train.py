"""Train the three AlexNet configurations and evaluate their chosen checkpoints."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn
from torchvision.models import AlexNet_Weights, alexnet
from rlion import RefinedLion

NAMES = ('pre_adam', 'pre_rlion', 'scratch_adam')
CLASSES = 120
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def metrics(confusion):
    counts = confusion.astype(np.float64)
    tp = counts.diagonal()
    def divide(total):
        return np.divide(tp, total, out=np.zeros_like(tp), where=total != 0)
    return dict(accuracy=float(tp.sum() / counts.sum()),
                precision=float(divide(counts.sum(0)).mean()),
                recall=float(divide(counts.sum(1)).mean()))


def build_model(name, weights_path, seed, init=True):
    if init and name.startswith('pre'):
        if weights_path:
            model = alexnet(weights=None)
            model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        else:
            model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    else:
        torch.manual_seed(seed)
        model = alexnet(weights=None)
    torch.manual_seed(seed + 1)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, CLASSES)
    return model


def run_batches(model, optimizer, ids, data, targets, cfg, epoch=0, collect=False):
    training = optimizer is not None
    model.train(training)
    rng = np.random.default_rng(cfg.seed + epoch)
    sequence = rng.permutation(ids) if training else ids
    loss_total = 0.
    cm = np.zeros((CLASSES, CLASSES), dtype='int64')
    preds, probs = [], []
    for start in range(0, len(sequence), cfg.batch):
        indices = sequence[start:start+cfg.batch]
        imgs = data[indices].copy()
        if training:
            flip = rng.random(len(indices)) < 0.5
            imgs[flip] = imgs[flip, :, ::-1, :]
        x = torch.from_numpy(imgs).to(cfg.device, dtype=torch.float32).permute(0, 3, 1, 2)
        x.div_(255.).sub_(cfg.mean).div_(cfg.std)
        y = torch.from_numpy(targets[indices]).to(cfg.device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.amp):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits.float(), y)
            if training:
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            scores = logits.detach().float()
            predicted = scores.argmax(1).cpu().numpy()
            np.add.at(cm, (targets[indices], predicted), 1)
            loss_total += loss.item() * len(indices)
            if collect:
                preds.extend(predicted.tolist())
                probs.extend(scores.softmax(1).amax(1).cpu().tolist())
    stats = dict(loss=loss_total / len(ids), **metrics(cm))
    return stats, cm, preds, probs


def main(cfg):
    if min(cfg.batch, cfg.epochs, cfg.threads, cfg.lr, cfg.alpha) <= 0:
        raise ValueError('Expected positive values for batch, epochs, threads, lr and alpha')
    if cfg.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable. Use --device cpu.')
    torch.set_num_threads(cfg.threads)
    cfg.results.mkdir(parents=True, exist_ok=True)
    cfg.weights.mkdir(parents=True, exist_ok=True)
    data_info = json.loads((cfg.results / 'data.json').read_text())
    cfg.seed = data_info['seed']
    frame = pd.read_csv(cfg.results / 'manifest.csv').sort_values('index').reset_index(drop=True)
    expected = len(frame) * data_info['size']**2 * 3
    if (cfg.cache / 'images.u8').stat().st_size != expected:
        raise ValueError('Image cache does not match the manifest. Run prepare.py.')
    data = np.memmap(cfg.cache / 'images.u8', mode='r', dtype='uint8',
                     shape=(len(frame), data_info['size'], data_info['size'], 3))
    targets = frame.target.to_numpy(dtype='int64')
    # Canonical path order makes image archives and extracted folders equivalent.
    splits = {s: frame[frame.split.eq(s)].sort_values('path')['index'].to_numpy()
              for s in ('train', 'val', 'test')}
    cfg.amp = not cfg.fp32 and (cfg.device == 'cpu' or torch.cuda.is_bf16_supported())
    cfg.mean = torch.tensor(MEAN, device=cfg.device).view(1,3,1,1)
    cfg.std = torch.tensor(STD, device=cfg.device).view(1,3,1,1)
    config = dict(seed=cfg.seed, epochs=cfg.epochs, batch=cfg.batch, lr=cfg.lr, alpha=cfg.alpha,
                  mean=MEAN, std=STD, image_size=data_info['size'], flip_probability=0.5,
                  adam_betas=[0.9,0.999], adam_eps=1e-8, rlion_betas=[0.9,0.99],
                  rlion_bias_correction=True, dropout=0.5, pretrained='IMAGENET1K_V1',
                  device=cfg.device, threads=cfg.threads, amp_bfloat16=cfg.amp, torch=torch.__version__,
                  torchvision=torchvision.__version__, python=platform.python_version(),
                  platform=platform.platform(), scheduler=None, weight_decay=0, criterion='cross entropy',
                  checkpoint_dtype='bfloat16' if cfg.amp else 'float32', selection='maximum validation macro recall; earliest tie')
    if cfg.device == 'cuda':
        config['hardware'] = torch.cuda.get_device_name()
    elif Path('/proc/cpuinfo').exists():
        config['hardware'] = next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                                   if l.startswith('model name')), platform.machine())
    else:
        config['hardware'] = platform.processor()
    (cfg.results/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')

    best_scores = {}
    for name in NAMES:
        histpath = cfg.results / f'{name}_history.csv'
        model = build_model(name, cfg.pretrained, cfg.seed).to(cfg.device, memory_format=torch.channels_last)
        torch.manual_seed(cfg.seed + 2)
        if name == 'pre_rlion':
            opt = RefinedLion(model.parameters(), lr=cfg.lr, alpha=cfg.alpha)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, fused=True)
        history, best = [], -1.
        for epoch in range(1, cfg.epochs+1):
            start = time.monotonic()
            train = run_batches(model, opt, splits['train'], data, targets, cfg, epoch)[0]
            val = run_batches(model, None, splits['val'], data, targets, cfg)[0]
            if val['recall'] > best:
                best = val['recall']
                checkpoint = {k:v.detach().to('cpu', dtype=torch.bfloat16 if cfg.amp else torch.float32)
                              for k,v in model.state_dict().items()}
                temp = cfg.weights / f'{name}.tmp'
                torch.save(dict(model=checkpoint, epoch=epoch, run=name, size=data_info['size'],
                                mean=MEAN, std=STD, classes=frame.sort_values('target').breed.unique().tolist()), temp)
                temp.replace(cfg.weights/f'{name}.pt')
                del checkpoint
            record = dict(epoch=epoch, seconds=round(time.monotonic()-start,2),
                          **{'train_'+k:v for k,v in train.items()}, **{'val_'+k:v for k,v in val.items()})
            history.append(record)
            pd.DataFrame(history).to_csv(histpath,index=False)
            print(name,record,flush=True)
        best_scores[name] = best
        del opt, model
    chosen = max(NAMES, key=best_scores.get)
    selection_info = dict(run=chosen, criterion='highest validation macro recall', scores=best_scores)
    (cfg.results/'selected.json').write_text(json.dumps(selection_info, indent=2), encoding='utf8')
    # The held-out test split is only used after training and model selection for all three runs.
    final = []
    for name in NAMES:
        model = build_model(name, None, cfg.seed, init=False)
        saved = torch.load(cfg.weights/f'{name}.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(saved['model'])
        model.eval()
        model.to(cfg.device, memory_format=torch.channels_last)
        values, cm, labels, confidence = run_batches(model,None,splits['test'],data,targets,cfg,collect=True)
        final.append(dict(run=name,best_epoch=saved['epoch'],**values))
        np.savetxt(cfg.results / f'{name}_confusion.csv',cm,delimiter=',',fmt='%d')
        selection = frame.iloc[splits['test']][['path','target']].copy()
        selection['predicted'] = labels
        selection['confidence'] = confidence
        selection.to_csv(cfg.results/f'{name}_predictions.csv', index=False)
        print('test',name,values,flush=True)
    pd.DataFrame(final).to_csv(cfg.results / 'summary.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--weights', type=Path, default=Path('weights'))
    parser.add_argument('--pretrained', type=Path, help='Optional official AlexNet ImageNet checkpoint')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--alpha', type=float, default=10000.)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--fp32', action='store_true', help='Disable BF16 autocast')
    main(parser.parse_args())
