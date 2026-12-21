"""Verify Stanford Dogs, remove exact pixel duplicates, and build a shared split."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

URL = 'https://vision.stanford.edu/aditya86/ImageNetDogs/images.tar'
SHA256 = 'a443fc2f9a851aa1a7b8e4fa4af94b8459fce2c9f5a2f4dd4669cf9673a4ec58'


def center_crop(im, size):
    side = round(size * 256 / 224)
    w, h = im.size
    scale = side / min(w, h)
    im = im.resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR)
    left, top = (im.width - size) // 2, (im.height - size) // 2
    return im.crop((left, top, left + size, top + size))


def entries(source):
    if source.is_dir():
        for path in sorted(source.rglob('*.jpg')):
            if path.parent.name.startswith('n'):
                yield path.parent.name + '/' + path.name, path.read_bytes()
    else:
        with tarfile.open(source) as archive:
            for member in archive:
                path = Path(member.name)
                if member.isfile() and path.suffix.lower() == '.jpg':
                    yield path.parent.name + '/' + path.name, archive.extractfile(member).read()


def prepare(source, cache, results, size, seed):
    cache.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    if source is None:
        source = cache / 'images.tar'
        if not source.exists():
            partial = source.with_suffix('.part')
            urlretrieve(URL, partial)
            with partial.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
                    raise ValueError('Archive checksum mismatch')
            partial.replace(source)
        else:
            with source.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
                    raise ValueError('Invalid cache/images.tar. Remove the file and retry.')
    rows, issues, first, conflicts = [], [], {}, set()
    archive_count = 0
    # Sample offsets in the raw cache remain independent of train/val/test.
    with (cache / 'images.raw').open('wb') as output:
        for name, encoded in entries(source):
            archive_count += 1
            try:
                with Image.open(io.BytesIO(encoded)) as im:
                    im = ImageOps.exif_transpose(im).convert('RGB')
                    hasher = hashlib.sha256(str(im.size).encode('ascii'))
                    hasher.update(im.tobytes())
                    digest = hasher.hexdigest()
                    crop = center_crop(im, size)
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                issues.append(dict(path=name, reason=str(error), reference=''))
                continue
            if digest in first:
                record = rows[first[digest]]
                original = record['path']
                if name.split('/')[0] != record['breed'] or digest in conflicts:
                    conflicts.add(digest)
                    issues.append(dict(path=name, reason='conflicting labels', reference=original))
                elif name < original:
                    record['path'] = name
                    issues.append(dict(path=original, reason='duplicate', reference=name))
                else:
                    issues.append(dict(path=name, reason='duplicate', reference=original))
                continue
            first[digest] = len(rows)
            rows.append(dict(index=len(rows), path=name, breed=name.split('/')[0], sha256_rgb=digest))
            output.write(crop.tobytes())
    for digest in sorted(conflicts):
        record = rows[first[digest]]
        issues.append(dict(path=record['path'], reason='conflicting labels', reference=''))
    if not rows:
        raise ValueError('No valid images found. Provide images.tar or the Images folder.')
    frame = pd.DataFrame(rows)
    frame = frame[~frame.sha256_rgb.isin(conflicts)].sort_values('path').reset_index(drop=True)
    raw = np.memmap(cache / 'images.raw', dtype='uint8', mode='r', shape=(len(rows), size, size, 3))
    with (cache / 'images.u8').open('wb') as packed:
        for start in range(0, len(frame), 128):
            packed.write(raw[frame['index'].iloc[start:start+128].to_numpy()].tobytes())
    del raw
    (cache / 'images.raw').unlink()
    frame['index'] = np.arange(len(frame))
    if len(frame) == 0 or frame.breed.nunique() != 120:
        raise ValueError('Expected the Stanford Dogs collection with all 120 breeds')
    classes = sorted(frame.breed.unique())
    frame['target'] = frame.breed.map({name: idx for idx, name in enumerate(classes)})
    train, hold = train_test_split(frame.index, test_size=0.30, random_state=seed, stratify=frame.target)
    val, test = train_test_split(hold, test_size=0.5, random_state=seed, stratify=frame.target.loc[hold])
    for subset, indices in [('train', train), ('val', val), ('test', test)]:
        frame.loc[indices, 'split'] = subset
    if frame.path.duplicated().any() or frame.sha256_rgb.duplicated().any() or frame.split.isna().any():
        raise ValueError('Split integrity check failed')
    frame.to_csv(results / 'manifest.csv', index=False)
    pd.DataFrame(issues, columns=['path','reason','reference']).to_csv(results / 'exclusions.csv', index=False)
    counts = pd.crosstab(frame.breed, frame.split)[['train','val','test']]
    counts.to_csv(results / 'split_counts.csv')
    info = dict(raw=archive_count, used=len(frame), excluded=len(issues), classes=len(classes),
                size=size, seed=seed, split={k:int(v) for k,v in frame.split.value_counts().items()})
    (results / 'data.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Official images.tar or extracted Images folder (e.g. Kaggle)')
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    prepare(args.source, args.cache, args.results, args.size, args.seed)
