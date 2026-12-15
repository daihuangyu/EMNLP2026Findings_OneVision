"""Shared JSONL, image and checkpoint formats."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageOps
import torch


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}: expected a JSON object")
                yield row


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temp_path = Path(stream.name)
        try:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def read_catalog(path, image_root=None):
    catalog = {}
    for row in read_jsonl(path):
        view = row["view_id"]
        if not isinstance(view, str) or not view or view in catalog:
            raise ValueError(f"view_id must be a unique nonempty string: {view!r}")
        if not isinstance(row["item_id"], str) or not row["item_id"]:
            raise ValueError(f"{view}: item_id must be a nonempty string")
        if image_root is not None:
            row["image"] = Path(image_root) / row["image"]
        catalog[view] = row
    if not catalog:
        raise ValueError(f"Empty catalog: {path}")
    return catalog


def get_pairs(path, catalog):
    pairs = []
    for record in read_jsonl(path):
        views = record["views"]
        if not isinstance(views, list) or not 1 <= len(views) <= 2:
            raise ValueError("Each pair row needs one or two view IDs")
        pairs.append([catalog[view] for view in views])
    if not pairs:
        raise ValueError("Pair dataset is empty")
    return pairs


def catalog_codebook(catalog):
    identifiers = {row.get("codebook_id") for row in catalog.values()}
    if len(identifiers) != 1:
        raise ValueError("The catalog mixes SIDs from different codebooks")
    return identifiers.pop()


def read_image(path, size, mean, std, resample=Image.Resampling.BICUBIC):
    height, width = (size, size) if isinstance(size, int) else size
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = image.resize((width, height), resample)
        pixels = np.asarray(image, dtype=np.float32) / 255
    tensor = torch.from_numpy(pixels).permute(2, 0, 1)
    return (tensor - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]


def batches(rows, batch_size, rng=None):
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    indices = list(range(len(rows)))
    if rng is not None:
        rng.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        yield [rows[index] for index in indices[start : start + batch_size]]


def save_checkpoint(path, kind, model, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
    try:
        torch.save({"kind": kind, "weights": model.state_dict(), **metadata}, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_checkpoint(path, kind, *, with_digest=False):
    with Path(path).open("rb") as stream:
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
        if with_digest:
            digest = sha256()
            stream.seek(0)
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            checkpoint["digest"] = digest.hexdigest()
    if checkpoint.get("kind") != kind:
        raise ValueError(f"{path} is not a {kind} checkpoint")
    return checkpoint
