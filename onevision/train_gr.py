"""Training loops for multimodal pretraining, SFT, DPO and pruning distillation."""

from copy import deepcopy
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import BartTokenizerFast

from .gr import (
    DEFAULT_HISTORY_LIMIT, GenerativeRetrieval, SIDVocabulary, next_token_loss, recent_history,
)
from .io import (
    batches, catalog_codebook, get_pairs, load_checkpoint, read_catalog, read_jsonl, save_checkpoint,
)
from .stages import distill, dpo, personalize, pretrain, sft
from .stages.align import load_alignment
from .vision import Vision


def save_gr(path, model, vocabulary, inference_keep):
    path = Path(path)
    # The SID vocabulary and BART weights must become visible in the same atomic write.
    with TemporaryDirectory() as temporary:
        vocabulary.tokenizer.save_pretrained(temporary)
        tokenizer_files = {
            entry.name: entry.read_text(encoding="utf-8")
            for entry in Path(temporary).iterdir() if entry.is_file()
        }
    save_checkpoint(
        path / "model.pt", "gr", model, sizes=list(vocabulary.sizes),
        vision=model.vision.config.to_dict(), normalization=model.vision.normalization,
        bart=model.bart.config.to_dict(), inference_keep=inference_keep, codebook_id=model.codebook_id,
        tokenizer_files=tokenizer_files, history_limit=model.history_limit,
    )


def load_gr(path):
    path = Path(path)
    checkpoint = load_checkpoint(path / "model.pt", "gr")
    if "tokenizer_files" in checkpoint:
        with TemporaryDirectory() as temporary:
            for name, data in checkpoint["tokenizer_files"].items():
                if Path(name).name != name or name in ("", ".", ".."):
                    raise ValueError(f"Invalid tokenizer filename in {path}")
                (Path(temporary) / name).write_text(data, encoding="utf-8")
            tokenizer = BartTokenizerFast.from_pretrained(temporary, local_files_only=True)
    else:
        tokenizer = BartTokenizerFast.from_pretrained(path / "tokenizer", local_files_only=True)
    if len(tokenizer) != checkpoint["bart"]["vocab_size"]:
        raise ValueError(f"Tokenizer and model vocabulary sizes differ in {path}")
    vocabulary = SIDVocabulary(tokenizer, checkpoint["sizes"])
    vision = Vision(checkpoint["vision"], checkpoint["normalization"])
    model = GenerativeRetrieval(vision, checkpoint["bart"])
    model.load_state_dict(checkpoint["weights"])
    model.codebook_id = checkpoint.get("codebook_id")
    model.history_limit = checkpoint.get("history_limit", DEFAULT_HISTORY_LIMIT)
    return model, vocabulary, checkpoint["inference_keep"]


def resolve_history(row, catalog, history_limit=DEFAULT_HISTORY_LIMIT):
    history = {}
    for key in ("short", "long"):
        values = row.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"{key} history must be an array of view IDs")
        recent = recent_history(values, key, history_limit)
        for view in recent:
            if not isinstance(view, str) or view not in catalog:
                raise ValueError(f"{key} history references an unknown catalog view: {view!r}")
        history[key] = [catalog[view]["sid"] for view in recent]
    return history


def prepare_rows(args, catalog):
    if args.stage == "pretrain":
        return list(catalog.values())
    if args.stage == "sft":
        return get_pairs(args.records, catalog)
    rows = list(read_jsonl(args.records))
    if not rows:
        raise ValueError("Session dataset is empty")
    for row in rows:
        if ("query" in row) == ("image" in row):
            raise ValueError("Each session requires a query view ID or a query image path")
        row["query_image"] = (
            catalog[row["query"]]["image"] if "query" in row else Path(args.image_root) / row["image"]
        )
    return rows


def make_batch(rows, stage, catalog, vision, vocabulary, rng, history_limit, device):
    inputs, prompts, histories, targets, groups = [], [], [], [], []
    eos = vocabulary.tokenizer.eos_token_id
    for row in rows:
        task = "sid"
        title, history = "", {}
        if stage == "pretrain":
            source, task, title, labels = pretrain.sample(row, vocabulary, rng)
        elif stage == "sft":
            source, labels = sft.sample(row, vocabulary, rng)
        else:
            source = row["query_image"]
            history = resolve_history(row, catalog, history_limit)
            labels = (dpo if stage == "dpo" else personalize).targets(row, catalog, vocabulary)
        inputs.append(vision.image(source))
        prompt, long_tokens = vocabulary.context(task, title, **history, history_limit=history_limit)
        prompts.append(torch.tensor(prompt))
        histories.append(torch.tensor(long_tokens, dtype=torch.long))
        suffix = [] if stage == "dpo" else [eos]
        targets.extend(torch.tensor(label + suffix) for label in labels)
        groups.append(len(labels))

    image_tensor = torch.stack(inputs).to(device)
    context = pad_sequence(
        prompts, batch_first=True, padding_value=vocabulary.tokenizer.pad_token_id
    ).to(device)
    long_history = pad_sequence(
        histories, batch_first=True, padding_value=vocabulary.tokenizer.pad_token_id
    ).to(device)
    labels = pad_sequence(targets, batch_first=True, padding_value=-100).to(device)
    source_ids = torch.arange(len(groups), device=device).repeat_interleave(
        torch.tensor(groups, device=device), output_size=len(targets),
    )
    return image_tensor, context, long_history, labels, source_ids, groups


def train_gr(args):
    catalog = read_catalog(args.catalog, args.image_root)
    codebook_id = catalog_codebook(catalog)
    rows = prepare_rows(args, catalog)
    if args.stage == "pretrain":
        vision = load_alignment(args.alignment).vision if args.alignment else Vision.from_public(args.vision)
        model, vocabulary = GenerativeRetrieval.initialize(vision, args.bart, args.sizes)
        model.codebook_id = codebook_id
        inference_keep = None
    else:
        model, vocabulary, inference_keep = load_gr(args.init)
        if model.codebook_id != codebook_id:
            raise ValueError("The GR checkpoint and catalog have different VRQ codebooks")
    for view in catalog.values():
        vocabulary.sid(view["sid"])
    if args.history_limit is not None:
        model.history_limit = args.history_limit
    if model.history_limit < 0 or args.beta <= 0 or args.temperature <= 0 or args.kd_weight < 0:
        raise ValueError("Invalid GR training hyperparameters")
    model.to(args.device)
    teacher = None
    if args.stage in ("dpo", "distill"):
        teacher = deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.bart.parameters(), "lr": args.lr},
            {"params": model.project.parameters(), "lr": args.lr},
            {"params": model.vision.parameters(), "lr": args.lr / 10},
        ]
    )
    warmup = int(args.warmup * args.epochs * ((len(rows) + args.batch_size - 1) // args.batch_size))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / max(1, warmup), 1.0)
    )
    rng = random.Random(args.seed)
    # Keep DPO scores deterministic when the policy and reference start with identical weights.
    model.train(args.stage != "dpo")
    for epoch in range(1, args.epochs + 1):
        keep = inference_keep
        if args.stage == "distill":
            keep = distill.token_budget(model, args.min_tokens, epoch, args.epochs)
        epoch_loss = []
        for rows_in_batch in batches(rows, args.batch_size, rng):
            images, context, long_history, labels, sources, groups = make_batch(
                rows_in_batch, args.stage, catalog, model.vision, vocabulary, rng,
                model.history_limit, args.device,
            )
            optimizer.zero_grad(set_to_none=True)
            hidden, mask = model.encode(images, context, keep, long_history)
            logits = model.predict(hidden, mask, sources, labels)
            if teacher is not None:
                with torch.no_grad():
                    teacher_keep = inference_keep if args.stage == "dpo" else None
                    teacher_hidden, teacher_mask = teacher.encode(
                        images, context, teacher_keep, long_history,
                    )
                    teacher_logits = teacher.predict(teacher_hidden, teacher_mask, sources, labels)
            if args.stage == "dpo":
                loss = dpo.loss(logits, teacher_logits, labels, groups, args.beta)
            elif args.stage == "sft":
                loss = sft.loss(logits, labels, len(groups))
            elif args.stage == "distill":
                loss = distill.loss(
                    logits, teacher_logits, labels, len(groups), args.kd_weight, args.temperature,
                )
            else:
                loss = next_token_loss(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss.append(loss.detach())
        suffix = f" ({keep} visual tokens)" if keep is not None else ""
        print(f"{args.stage} epoch {epoch}{suffix}: {torch.stack(epoch_loss).mean().item():.5f}")
    save_gr(args.output, model, vocabulary, keep)
