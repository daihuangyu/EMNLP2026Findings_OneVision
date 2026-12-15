# OneVision

Public research code for **OneVision**, a generative framework for multi-view e-commerce image search. The pipeline learns semantic IDs (SIDs) for catalog items and retrieves them with a multimodal BART model and Trie-constrained beam search. [EMNLP 2026 Findings paper](https://aclanthology.org/2026.findings-emnlp.755/)

[![OneVision framework overview covering VRQ, generative retrieval training, pruning, and Trie decoding](https://arxiv.org/html/2510.05759v4/fig3.5.png)](https://aclanthology.org/2026.findings-emnlp.755.pdf#page=3)

OneVision framework overview. [Figure 3 of the authors' preprint](https://arxiv.org/html/2510.05759v4/fig3.5.png)

The public code uses `facebook/bart-base` and initializes the vision encoder from ViT-Base. The paper experiments used an internal BART checkpoint fine-tuned on Chinese e-commerce data. Some of the original code was lost. This release reconstructs those portions from the paper, including the VRQ training path, and may differ slightly from the initial implementation. It ships with a synthetic demo. [Public BART weights](https://huggingface.co/facebook/bart-base) · [Public ViT weights](https://huggingface.co/google/vit-base-patch16-224-in21k)

## Quick start

Run from the repository root with Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
onevision demo --device cpu --output runs/demo
cat runs/demo/retrieved.jsonl
```

The demo generates images and annotations locally, uses tiny randomly initialized ViT and BART models, and exercises all training stages and retrieval without downloading checkpoints. It validates catalog membership and item deduplication in the returned rankings.

## Train on your data

The [data format](docs/data-format.md) describes the JSONL inputs, view identifiers, feature vectors, and query histories. Run `onevision <command> --help` for stage defaults. The example configs use single-device batch sizes. Appendix A.5 records the effective training batch sizes used in the paper.

Each command accepts a standalone JSON config. Relative paths are resolved from the current directory, and command-line options override the file.

| Stage | Implementation | Example configuration |
| --- | --- | --- |
| Image alignment and feature extraction | [align](onevision/stages/align/) | [align](configs/align.json), [features](configs/features.json) |
| RQ-VAE, OPQ, and SID encoding | [vrq](onevision/stages/vrq/) | [train-vrq](configs/train-vrq.json), [encode-catalog](configs/encode-catalog.json) |
| GR pretraining | [pretrain](onevision/stages/pretrain/) | [pretrain](configs/pretrain.json) |
| Multi-view SFT | [sft](onevision/stages/sft/) | [sft](configs/sft.json) |
| Personalized SFT | [personalize](onevision/stages/personalize/) | [personalize](configs/personalize.json) |
| List-wise DPO | [dpo](onevision/stages/dpo/) | [dpo](configs/dpo.json) |
| Curriculum distillation | [distill](onevision/stages/distill/) | [distill](configs/distill.json) |
| Trie retrieval | [trie.py](onevision/trie.py) | [retrieve](configs/retrieve.json) |

For example, `onevision dpo --config configs/dpo.json --batch-size 8` loads the DPO config and overrides its batch size.

### Image alignment and VRQ

The alignment stage trains a ViT with a momentum encoder, contrastive queue, and triplet loss. VRQ fuses the aligned visual embedding and category embedding, initializes residual codebooks with K-means, and trains them with EMA updates and the losses in §3.1. The final two SID levels come from OPQ over the shallow residual fused with PCA-reduced statistics when available.

```bash
onevision align --catalog data/catalog.jsonl --pairs data/alignment_pairs.jsonl \
  --image-root data/images --output runs/alignment.pt
onevision features --catalog data/catalog.jsonl --image-root data/images \
  --checkpoint runs/alignment.pt --output runs/catalog.features.jsonl
onevision train-vrq --catalog runs/catalog.features.jsonl --pairs data/alignment_pairs.jsonl \
  --output runs/vrq.pt
onevision encode-catalog --catalog runs/catalog.features.jsonl \
  --checkpoint runs/vrq.pt --output runs/catalog.sid.jsonl
```

The default shallow codebook sizes are `2048 512 256`, followed by `256 256` for OPQ. Set `features --category-model BAAI/bge-small-zh-v1.5` to generate category embeddings for Chinese labels, or supply your own `category_features`. If you already have both feature vectors, start at `train-vrq`. [BGE checkpoint](https://huggingface.co/BAAI/bge-small-zh-v1.5)

### Generative retrieval

Pretraining samples image → SID, image + title → SID, image → category and image + title → category in a 7:1:1:1 ratio. Multi-view SFT chooses one input view and supervises both view SIDs. Personalized SFT mean-pools the long-term SID embeddings and appends the SIDs of up to five recent image-search clicks. DPO compares the chosen SID with one or two rejected SIDs using a frozen reference. Curriculum distillation reduces the ViT tokens from 197 to 33 over ten epochs, keeping `[CLS]` and selecting patch tokens with K-means++. The loss combines SFT with a teacher KL term weighted by 0.5. See §3.2–3.3 and Appendix A.5 for the paper settings.

```bash
CATALOG=runs/catalog.sid.jsonl
IMAGES=data/images

onevision pretrain --catalog runs/train.sid.jsonl --image-root "$IMAGES" \
  --alignment runs/alignment.pt --output runs/pretrain
onevision sft --catalog "$CATALOG" --image-root "$IMAGES" --records data/multiview_pairs.jsonl \
  --init runs/pretrain --output runs/sft
onevision personalize --catalog "$CATALOG" --image-root "$IMAGES" \
  --records data/sessions.jsonl --init runs/sft --output runs/personalize
onevision dpo --catalog "$CATALOG" --image-root "$IMAGES" \
  --records data/preferences.jsonl --init runs/personalize --output runs/dpo
onevision distill --catalog "$CATALOG" --image-root "$IMAGES" \
  --records data/sessions.jsonl --init runs/dpo --output runs/distill
```

Create `runs/train.sid.jsonl` by selecting the pretraining views from the encoded catalog. Keep the VRQ encoder, SID catalog, and GR checkpoint from the same vocabulary build. If you change the codebook sizes, pass the corresponding sizes in level order to `pretrain --sizes`.

### Trie-constrained retrieval

Build a Trie from the encoded catalog. Search expands valid SID prefixes by cumulative token log-probability, maps leaf SIDs to their catalog items, and deduplicates item IDs. GR checkpoints store the tokenizer and the history limit alongside the model weights. A distilled checkpoint also stores its visual token budget. Use `--history-limit` and `--keep-tokens` to override those settings.

```bash
onevision retrieve --catalog runs/catalog.sid.jsonl --image-root data/images \
  --checkpoint runs/distill --queries data/queries.jsonl \
  --beam-size 10 --limit 10 --output runs/retrieved.jsonl
```

## BibTeX

```bibtex
@inproceedings{zheng-etal-2026-onevision,
  title     = {{O}ne{V}ision: An End-to-End Generative Framework for Multi-view {E}-commerce Vision Search},
  author    = {Zheng, Zexin and Dai, Huangyu and Mao, Lingtao and Sun, Xinyu and
               Liang, Zihan and Chen, Ben and Lei, Chenyi},
  editor    = {Lee, Hung-Yi and Dev, Sunipa and Li, Jessy and Elliott, Desmond},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2026},
  month     = oct,
  year      = {2026},
  address   = {Budapest, Hungary},
  publisher = {Association for Computational Linguistics},
  pages     = {15895--15914},
  doi       = {10.18653/2026.findings-emnlp.755},
  url       = {https://aclanthology.org/2026.findings-emnlp.755/}
}
```
