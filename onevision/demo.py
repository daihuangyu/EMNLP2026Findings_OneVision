"""Generate synthetic inputs and exercise each stage with tiny random models."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from .io import read_jsonl, write_jsonl


def create_demo_catalog(root, seed):
    image_root = root / "images"
    image_root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(seed)
    catalog, pairs = [], []
    categories = ("cup", "bag", "bottle", "box")
    category_vectors = rng.normal(size=(len(categories), 8))
    for item in range(12):
        hue = tuple(int(value) for value in rng.integers(45, 220, size=3))
        statistics = rng.normal(size=8).tolist()
        view_ids = []
        category = item % len(categories)
        for view in range(2):
            view_id = f"demo-item-{item:02d}-view-{view}"
            image = Image.new("RGB", (32, 32), (240, 240, 240))
            draw = ImageDraw.Draw(image)
            bounds = (4 + view * 3, 6, 25, 26 - view * 2)
            if item % 2:
                draw.ellipse(bounds, fill=hue)
            else:
                draw.rounded_rectangle(bounds, radius=3, fill=hue)
            draw.line((9, 13 + view, 20, 18), fill=(255, 255, 255), width=2)
            image.save(image_root / f"{view_id}.png")
            catalog.append(
                {
                    "view_id": view_id, "item_id": f"demo-item-{item:02d}",
                    "image": f"{view_id}.png", "title": f"Example {categories[category]} {item}",
                    "category": categories[category],
                    "category_features": category_vectors[category].tolist(),
                    "statistics": statistics,
                }
            )
            view_ids.append(view_id)
        pairs.append({"views": view_ids})
    pairs.append({"views": [catalog[0]["view_id"]]})
    write_jsonl(root / "catalog.jsonl", catalog)
    write_jsonl(root / "pairs.jsonl", pairs)


def demo(args, run):
    root = Path(args.output)
    create_demo_catalog(root, args.seed)
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 2))

    def stage(command, *options):
        run([command, "--device", args.device, "--seed", str(args.seed), *map(str, options)])

    catalog = root / "catalog.jsonl"
    pairs = root / "pairs.jsonl"
    alignment = root / "alignment.pt"
    features = root / "features.jsonl"
    vrq = root / "vrq.pt"
    encoded = root / "encoded.jsonl"
    sessions = root / "sessions.jsonl"
    image_args = ("--image-root", root / "images")
    train_args = ("--epochs", 1, "--batch-size", 8)
    stage(
        "align", "--catalog", catalog, "--pairs", pairs, "--output", alignment,
        "--vision", "tiny", "--dimension", 8, "--queue-size", 32, *image_args, *train_args,
    )
    stage("features", "--checkpoint", alignment, "--catalog", catalog, "--output", features, *image_args)
    stage(
        "train-vrq", "--catalog", features, "--pairs", pairs, "--output", vrq,
        "--dimension", 8, "--rq-sizes", 4, 3, 2, "--opq-sizes", 3, 3,
        "--opq-iterations", 2, *train_args,
    )
    stage("encode-catalog", "--checkpoint", vrq, "--catalog", features, "--output", encoded)
    rows = list(read_jsonl(encoded))
    session_rows = []
    for index, row in enumerate(rows[::2]):
        used = {tuple(row["sid"])}
        rejected = []
        for other in rows[::2]:
            sid = tuple(other["sid"])
            if sid not in used and other["item_id"] != row["item_id"]:
                rejected.append(other["view_id"])
                used.add(sid)
            if len(rejected) == 1 + index % 2:
                break
        if rejected:
            source = {"query": row["view_id"]} if index % 2 else {"image": row["image"]}
            session_rows.append({
                **source, "chosen": row["view_id"], "rejected": rejected,
                "short": rejected[:1], "long": rejected[1:],
            })
    if not session_rows:
        raise RuntimeError("Synthetic catalog needs at least two distinct SIDs")
    write_jsonl(sessions, session_rows)
    shared = ("--catalog", encoded, *image_args)
    stage(
        "pretrain", *shared, *train_args, "--alignment", alignment, "--bart", "tiny",
        "--sizes", 4, 3, 2, 3, 3, "--output", root / "pretrain",
    )
    previous = "pretrain"
    for name in ("sft", "personalize", "dpo", "distill"):
        rows_path = pairs if name == "sft" else sessions
        budget = ("--min-tokens", 5) if name == "distill" else ()
        epochs = 2 if name == "distill" else 1
        stage(
            name, *shared, "--epochs", epochs, "--batch-size", 8,
            "--init", root / previous, "--records", rows_path, "--output", root / name,
            *budget,
        )
        previous = name
    queries = root / "queries.jsonl"
    retrieved = root / "retrieved.jsonl"
    write_jsonl(queries, [
        {"query_id": "demo-query-1", "image": rows[0]["image"],
         "short": [rows[2]["view_id"]], "long": [rows[4]["view_id"]]},
        {"query_id": "demo-query-2", "image": rows[-1]["image"]},
    ])
    stage(
        "retrieve", *shared, "--queries", queries, "--checkpoint", root / "distill",
        "--beam-size", 6, "--limit", 5, "--output", retrieved,
    )
    results = list(read_jsonl(retrieved))
    valid = {(row["item_id"], tuple(row["sid"])) for row in rows}
    if len(results) != 2 or any(not row["results"] for row in results):
        raise RuntimeError("Expected nonempty rankings for both synthetic queries")
    for query in results:
        ranked = query["results"]
        if any((row["item_id"], tuple(row["sid"])) not in valid for row in ranked):
            raise RuntimeError("Trie returned an item/SID outside the index")
        if len({row["item_id"] for row in ranked}) != len(ranked):
            raise RuntimeError("Trie ranking returned duplicate items")
    print(f"Validated two synthetic query rankings in {retrieved}")
