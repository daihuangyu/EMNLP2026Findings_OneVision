"""Image alignment and catalog feature export."""

import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from ...io import batches, get_pairs, load_checkpoint, read_catalog, save_checkpoint, write_jsonl
from ...vision import AlignedVision, ImageAlignment, Vision


def fit_alignment(args):
    catalog = read_catalog(args.catalog, args.image_root)
    pairs = [pair for pair in get_pairs(args.pairs, catalog) if len(pair) == 2]
    if not pairs:
        raise ValueError("Image alignment requires paired views")
    items = {item: n for n, item in enumerate(sorted({row["item_id"] for row in catalog.values()}))}
    vision = Vision.from_public(args.vision)
    model = ImageAlignment(AlignedVision(vision, args.dimension), queue_size=args.queue_size)
    model.to(args.device).train()
    optimizer = torch.optim.AdamW(model.query.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    for epoch in range(args.epochs):
        epoch_loss = []
        for batch in batches(pairs, args.batch_size, rng):
            first, second = zip(*batch)
            images = [
                torch.stack([vision.image(row["image"]) for row in views]).to(args.device)
                for views in (first, second)
            ]
            ids = [
                torch.tensor([items[row["item_id"]] for row in views], device=args.device)
                for views in (first, second)
            ]
            optimizer.zero_grad(set_to_none=True)
            loss = model(*images, *ids)
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.detach())
        print(f"alignment epoch {epoch + 1}: {torch.stack(epoch_loss).mean().item():.5f}")
    save_checkpoint(
        args.output, "alignment", model.query, config=vision.config.to_dict(),
        normalization=vision.normalization, dimension=args.dimension,
    )


def load_alignment(path):
    checkpoint = load_checkpoint(path, "alignment")
    vision = Vision(checkpoint["config"], checkpoint["normalization"])
    model = AlignedVision(vision, checkpoint["dimension"])
    model.load_state_dict(checkpoint["weights"])
    return model


@torch.inference_mode()
def extract_features(args):
    catalog = list(read_catalog(args.catalog).values())
    category_features = {}
    if args.category_model:
        categories = list(dict.fromkeys(row["category"] for row in catalog))
        tokenizer = AutoTokenizer.from_pretrained(args.category_model)
        encoder = AutoModel.from_pretrained(args.category_model, use_safetensors=True)
        encoder.to(args.device).eval()
        limit = min(tokenizer.model_max_length, getattr(encoder.config, "max_position_embeddings", 512))
        for batch in batches(categories, args.batch_size):
            inputs = tokenizer(
                batch, padding=True, truncation=True, max_length=limit, return_tensors="pt",
            )
            embeddings = encoder(**inputs.to(args.device)).last_hidden_state[:, 0]
            category_features.update(zip(batch, F.normalize(embeddings, dim=-1).cpu().tolist()))
        del encoder
    model = load_alignment(args.checkpoint).to(args.device).eval()

    def records():
        for batch in batches(catalog, args.batch_size):
            images = torch.stack(
                [model.vision.image(Path(args.image_root) / row["image"]) for row in batch]
            ).to(args.device)
            for row, visual in zip(batch, model(images).cpu().tolist()):
                if category_features:
                    row["category_features"] = category_features[row["category"]]
                yield {**row, "visual_features": visual}

    write_jsonl(args.output, records())
