"""RQ-VAE and OPQ training and catalog SID encoding."""

import torch
from torch.utils.data import DataLoader, TensorDataset

from ...io import get_pairs, load_checkpoint, read_catalog, save_checkpoint, write_jsonl
from ...vrq import VRQ


def feature_matrix(catalog, key, required=True):
    rows = [row.get(key) for row in catalog.values()]
    if not required and all(value is None for value in rows):
        return torch.empty(len(rows), 0)
    if any(not isinstance(value, list) or not value for value in rows):
        raise ValueError(f"Every row needs a nonempty {key} vector")
    if any(len(value) != len(rows[0]) for value in rows):
        raise ValueError(f"Inconsistent dimensions for {key}")
    features = torch.tensor(rows, dtype=torch.float32)
    if features.ndim != 2 or not torch.isfinite(features).all():
        raise ValueError(f"{key} must be finite numeric vectors")
    return features


def fit_vrq(args):
    catalog = read_catalog(args.catalog)
    pairs = [pair for pair in get_pairs(args.pairs, catalog) if len(pair) == 2]
    if not pairs:
        raise ValueError("VRQ codebook training requires paired views")
    training_views = {record["view_id"] for pair in pairs for record in pair}
    catalog = {view: row for view, row in catalog.items() if view in training_views}
    visual = feature_matrix(catalog, "visual_features")
    category = feature_matrix(catalog, "category_features")
    statistics = (
        feature_matrix(catalog, "statistics", required=False)
        if args.opq_sizes else torch.empty(len(catalog), 0)
    )
    positions = {view: index for index, view in enumerate(catalog)}
    paired = torch.tensor([[positions[record["view_id"]] for record in pair] for pair in pairs])
    if args.temperature <= 0 or args.margin < 0 or args.opq_iterations < 0:
        raise ValueError("Invalid VRQ training hyperparameters")
    settings = {
        "visual_dim": visual.shape[1], "category_dim": category.shape[1],
        "dimension": args.dimension, "rq_sizes": args.rq_sizes, "opq_sizes": args.opq_sizes,
        "stat_dim": statistics.shape[1], "decay": args.decay,
    }
    model = VRQ(**settings).to(args.device)
    generator = torch.Generator().manual_seed(args.seed)
    selection = torch.randperm(len(catalog), generator=generator)[: args.fit_samples]
    sample_visual = visual[selection].to(args.device)
    sample_category = category[selection].to(args.device)
    model.rq.initialize(sample_visual, sample_category, args.seed)

    loader = DataLoader(
        TensorDataset(paired), batch_size=args.batch_size, shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(model.rq.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        epoch_loss = []
        for (indices,) in loader:
            first, second = [
                (visual[side].to(args.device), category[side].to(args.device))
                for side in indices.T
            ]
            optimizer.zero_grad(set_to_none=True)
            loss = model.rq.objective(first, second, args.temperature, args.margin, args.weights)
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.detach())
        print(f"VRQ epoch {epoch + 1}: {torch.stack(epoch_loss).mean().item():.5f}")
    model.eval()
    if model.opq is not None:
        with torch.no_grad():
            residuals = []
            for begin in range(0, len(selection), args.batch_size):
                end = begin + args.batch_size
                _, fused = model.rq.fuse(sample_visual[begin:end], sample_category[begin:end])
                _, residual, _, _ = model.rq.quantize(fused)
                residuals.append(residual)
            model.opq.fit(
                torch.cat(residuals), statistics[selection].to(args.device),
                args.opq_iterations, args.seed,
            )
    save_checkpoint(args.output, "vrq", model, settings=settings)


@torch.inference_mode()
def encode_catalog(args):
    catalog = read_catalog(args.catalog)
    checkpoint = load_checkpoint(args.checkpoint, "vrq", with_digest=True)
    codebook_id = checkpoint["digest"]
    settings = checkpoint["settings"]
    model = VRQ(**settings).to(args.device).eval()
    model.load_state_dict(checkpoint["weights"])
    visual = feature_matrix(catalog, "visual_features")
    category = feature_matrix(catalog, "category_features")
    statistics = (
        feature_matrix(catalog, "statistics")
        if settings["stat_dim"] else torch.empty(len(catalog), 0)
    )
    if (visual.size(1), category.size(1), statistics.size(1)) != (
        settings["visual_dim"], settings["category_dim"], settings["stat_dim"],
    ):
        raise ValueError("Catalog feature dimensions differ from the VRQ checkpoint")

    def records():
        rows = list(catalog.values())
        for start in range(0, len(rows), args.batch_size):
            stop = start + args.batch_size
            sid = model(*[features[start:stop].to(args.device) for features in (
                visual, category, statistics
            )]).cpu().tolist()
            for row, code in zip(rows[start:stop], sid):
                # Export fields needed by GR and retrieval. Numeric VRQ features stay upstream.
                public_fields = ("view_id", "item_id", "image", "title", "category", "rank_score")
                yield {
                    **{key: row[key] for key in public_fields if key in row},
                    "sid": code, "codebook_id": codebook_id,
                }

    write_jsonl(args.output, records())
