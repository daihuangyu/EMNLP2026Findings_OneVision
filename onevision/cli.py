"""Command-line entry points for the public OneVision pipeline."""

import argparse
import json
import math
from pathlib import Path
import sys

import torch

from .gr import PUBLIC_BART
from .io import catalog_codebook, read_catalog, read_jsonl, write_jsonl
from .train_gr import load_gr, resolve_history, train_gr
from .stages.align import extract_features, fit_alignment
from .stages.vrq import encode_catalog, fit_vrq
from .trie import SIDTrie, ranked_items
from .vision import PUBLIC_VIT


def finite_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise argparse.ArgumentTypeError("expected a finite number") from error
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite number")
    return number


@torch.inference_mode()
def retrieve(args):
    model, vocabulary, checkpoint_keep = load_gr(args.checkpoint)
    model.to(args.device).eval()
    catalog = read_catalog(args.catalog)
    if catalog_codebook(catalog) != model.codebook_id:
        raise ValueError("The GR checkpoint and catalog have different VRQ codebooks")
    trie = SIDTrie(catalog.values(), vocabulary)
    keep = args.keep_tokens if args.keep_tokens is not None else checkpoint_keep
    if keep is not None and not 1 <= keep <= model.visual_tokens:
        raise ValueError(f"keep-tokens must be between 1 and {model.visual_tokens}")
    history_limit = model.history_limit if args.history_limit is None else args.history_limit

    def results():
        for query in read_jsonl(args.queries):
            pixels = model.vision.image(Path(args.image_root) / query["image"])
            history = resolve_history(query, catalog, history_limit)
            context, long_tokens = vocabulary.context("sid", **history, history_limit=history_limit)
            hidden, mask = model.encode(
                pixels.unsqueeze(0).to(args.device), torch.tensor([context], device=args.device), keep,
                torch.tensor([long_tokens], dtype=torch.long, device=args.device),
            )
            beams = trie.search(model, hidden, mask, args.beam_size)
            yield {
                "query_id": query["query_id"],
                "results": ranked_items(beams, vocabulary, args.limit),
            }

    if args.output:
        write_jsonl(args.output, results())
    else:
        for row in results():
            print(json.dumps(row, ensure_ascii=False, allow_nan=False))


def make_parser():
    parser = argparse.ArgumentParser(prog="onevision", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"

    def sub(name, function, help_text, *, output=True, batch_size=0, epochs=0, lr=None):
        command = subparsers.add_parser(name, help=help_text)
        command.set_defaults(function=function)
        command.add_argument("--config", help="Read command options from a JSON file")
        command.add_argument("--device", default=default_device)
        command.add_argument("--seed", type=int, default=42)
        if output:
            command.add_argument("--output", required=True)
        if batch_size:
            command.add_argument("--batch-size", type=int, default=batch_size)
        if epochs:
            command.add_argument("--epochs", type=int, default=epochs)
            command.add_argument("--lr", type=finite_float, default=lr)
        return command

    def catalog_input(command, *, images=False, pairs=False):
        command.add_argument("--catalog", required=True)
        if images:
            command.add_argument("--image-root", default=".")
        if pairs:
            command.add_argument("--pairs", required=True)

    align = sub("align", fit_alignment, "Train ViT image alignment", batch_size=32, epochs=10, lr=1e-4)
    catalog_input(align, images=True, pairs=True)
    align.add_argument("--vision", default=PUBLIC_VIT)
    align.add_argument("--dimension", type=int, default=64)
    align.add_argument("--queue-size", type=int, default=65_536)

    features = sub("features", extract_features, "Extract aligned catalog embeddings", batch_size=64)
    catalog_input(features, images=True)
    features.add_argument("--checkpoint", required=True)
    features.add_argument("--category-model", help="Embed category labels with a public BGE model")

    vrq = sub("train-vrq", fit_vrq, "Train RQ-VAE and fit the residual OPQ", batch_size=256, epochs=150, lr=1e-4)
    catalog_input(vrq, pairs=True)
    vrq.add_argument("--dimension", type=int, default=64)
    vrq.add_argument("--rq-sizes", type=int, nargs="+", default=[2048, 512, 256])
    vrq.add_argument("--opq-sizes", type=int, nargs="*", default=[256, 256])
    vrq.add_argument("--fit-samples", type=int, default=50_000)
    vrq.add_argument("--opq-iterations", type=int, default=5)
    vrq.add_argument("--decay", type=finite_float, default=0.99)
    vrq.add_argument("--temperature", type=finite_float, default=0.07)
    vrq.add_argument("--margin", type=finite_float, default=0.2)
    vrq.add_argument("--weights", type=finite_float, nargs=4, default=[1.0] * 4)

    encode = sub("encode-catalog", encode_catalog, "Encode catalog views as SIDs", batch_size=256)
    catalog_input(encode)
    encode.add_argument("--checkpoint", required=True)

    stages = {
        "pretrain": ("Pretrain multimodal BART", 10, 8e-5),
        "sft": ("Train multi-view SFT", 10, 2e-5),
        "personalize": ("Train personalized SFT", 1, 2e-5),
        "dpo": ("Train list-wise DPO", 1, 2e-5),
        "distill": ("Train curriculum pruning distillation", 10, 2e-5),
    }
    for name, (help_text, epochs, lr) in stages.items():
        stage = sub(name, train_gr, help_text, batch_size=16, epochs=epochs, lr=lr)
        stage.set_defaults(stage=name, beta=0.05, temperature=1.0, kd_weight=0.5)
        catalog_input(stage, images=True)
        stage.add_argument("--warmup", type=finite_float, default=0.05 if name == "pretrain" else 0)
        stage.add_argument("--history-limit", type=int, help="Override the saved user-history limit")
        if name == "pretrain":
            stage.add_argument("--alignment", help="Initialize ViT from a trained alignment checkpoint")
            stage.add_argument("--vision", default=PUBLIC_VIT)
            stage.add_argument("--bart", default=PUBLIC_BART)
            stage.add_argument("--sizes", type=int, nargs="+", default=[2048, 512, 256, 256, 256])
        else:
            stage.add_argument("--records", required=True)
            stage.add_argument("--init", required=True)
        if name == "dpo":
            stage.add_argument("--beta", type=finite_float, default=0.05)
        if name == "distill":
            stage.add_argument("--min-tokens", type=int, default=33)
            stage.add_argument("--temperature", type=finite_float, default=1.0)
            stage.add_argument("--kd-weight", type=finite_float, default=0.5)

    search = sub("retrieve", retrieve, "Retrieve catalog items with Trie beam search", output=False)
    catalog_input(search, images=True)
    search.add_argument("--checkpoint", required=True)
    search.add_argument("--queries", required=True)
    search.add_argument("--output")
    search.add_argument("--beam-size", type=int, default=10)
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--keep-tokens", type=int)
    search.add_argument("--history-limit", type=int, help="Override the saved user-history limit")

    sub("demo", run_demo, "Run the end-to-end synthetic demo")
    return parser


def run_demo(args):
    from .demo import demo

    demo(args, main)


def config_arguments(parser, argv):
    args = list(sys.argv[1:] if argv is None else argv)
    config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_parser.add_argument("--config")
    config, cli = config_parser.parse_known_args(args)
    if config.config is None:
        return cli
    if not cli or cli[0].startswith("-"):
        parser.error("specify a command with --config")
    try:
        with Path(config.config).open(encoding="utf-8") as stream:
            settings = json.load(stream)
    except (OSError, ValueError) as error:
        parser.error(f"cannot read config {config.config}: {error}")
    if not isinstance(settings, dict):
        parser.error("config must contain a JSON object")
    options = []
    for key, value in settings.items():
        if key in ("config", "help"):
            parser.error(f"{key} is reserved for command-line use")
        option = "--" + key.replace("_", "-")
        values = value if isinstance(value, list) else [value]
        if any(type(entry) not in (str, int, float) for entry in values):
            parser.error(f"config option {key} must contain strings or numbers")
        if isinstance(value, list):
            try:
                for entry in values:
                    finite_float(entry)
            except argparse.ArgumentTypeError:
                parser.error(f"config option {key} must contain a list of finite numbers")
            options.extend([option, *map(str, values)])
        else:
            options.append(f"{option}={value}")
    return [cli[0], *options, *cli[1:]]


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(config_arguments(parser, argv))
    for field in ("epochs", "batch_size", "fit_samples", "dimension", "queue_size",
                  "min_tokens", "keep_tokens", "beam_size", "limit"):
        value = getattr(args, field, None)
        if value is not None and value < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if hasattr(args, "lr") and args.lr <= 0:
        parser.error("--lr must be positive")
    if hasattr(args, "warmup") and not 0 <= args.warmup <= 1:
        parser.error("--warmup must be a fraction between 0 and 1")
    if getattr(args, "history_limit", None) is not None and args.history_limit < 0:
        parser.error("--history-limit must be nonnegative")
    torch.manual_seed(args.seed)
    args.function(args)


if __name__ == "__main__":
    main()
