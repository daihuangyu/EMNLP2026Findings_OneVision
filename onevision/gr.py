"""Multimodal BART, SID vocabulary and generative retrieval objectives."""

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import torch.nn.functional as F
from transformers import BartConfig, BartForConditionalGeneration, BartTokenizerFast
from transformers.modeling_outputs import BaseModelOutput


PUBLIC_BART = "facebook/bart-base"
PRETRAIN_TASKS = ("sid", "sid_title", "category", "category_title")
DEFAULT_HISTORY_LIMIT = 8


def recent_history(values, key, limit):
    if limit < 0:
        raise ValueError("History limit must be nonnegative")
    count = min(limit, 5) if key == "short" else limit
    return values[-count:] if count else ()


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers

    special = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: i for i, token in enumerate(special + alphabet)}
    tokenizer = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return BartTokenizerFast(tokenizer_object=tokenizer)


class SIDVocabulary:
    def __init__(self, tokenizer, sizes, add_tokens=False):
        self.tokenizer = tokenizer
        self.sizes = tuple(sizes)
        if not self.sizes or any(type(size) is not int or size < 1 for size in self.sizes):
            raise ValueError("Codebook sizes must be positive integers")
        names = [
            [f"<sid_{level}_{index}>" for index in range(size)]
            for level, size in enumerate(sizes)
        ]
        self.markers = {key: f"<{key}>" for key in (*PRETRAIN_TASKS, "long", "short", "end_view")}
        tokens = [token for level in names for token in level] + list(self.markers.values())
        if add_tokens:
            # Preserve the base BART vocabulary and add an independent token at each level.
            tokenizer.add_tokens(tokens, special_tokens=True)
        actual = tokenizer.convert_tokens_to_ids(tokens)
        if tokenizer.unk_token_id in actual or len(set(actual)) != len(actual):
            raise ValueError("Tokenizer is missing the checkpoint's SID vocabulary")
        self.levels = [tokenizer.convert_tokens_to_ids(terms) for terms in names]
        self.decode_levels = [
            {token: index for index, token in enumerate(level)} for level in self.levels
        ]

    def sid(self, codes):
        if len(codes) != len(self.levels):
            raise ValueError(f"Expected a {len(self.levels)}-level SID, got {codes!r}")
        result = []
        for level, code in zip(self.levels, codes):
            if type(code) is not int or not 0 <= code < len(level):
                raise ValueError(f"Out-of-range code in SID: {codes!r}")
            result.append(level[code])
        return result

    def decode(self, tokens):
        if len(tokens) != len(self.levels):
            raise ValueError("Invalid SID token count")
        return [level[token] for level, token in zip(self.decode_levels, tokens)]

    def marker(self, name):
        return self.tokenizer.convert_tokens_to_ids(self.markers[name])

    def text(self, value, limit):
        return self.tokenizer.encode(
            value, add_special_tokens=False, truncation=True, max_length=limit
        )

    def context(self, task, title="", short=(), long=(), history_limit=DEFAULT_HISTORY_LIMIT):
        tokens = [self.marker(task)]
        if task.endswith("_title"):
            tokens.extend(self.text(title, 64))
        long_tokens = [
            token for codes in recent_history(long, "long", history_limit) for token in self.sid(codes)
        ]
        if long_tokens:
            tokens.insert(0, self.marker("long"))
        short = recent_history(short, "short", history_limit)
        if short:
            tokens.append(self.marker("short"))
            for codes in short:
                tokens.extend(self.sid(codes))
                tokens.append(self.marker("end_view"))
        return tokens + [self.tokenizer.eos_token_id], long_tokens


def retained_tokens(total, minimum, epoch, epochs):
    if not 1 <= minimum <= total or not 0 <= epoch <= epochs or epochs < 1:
        raise ValueError("Invalid pruning curriculum")
    return (total * epochs - epoch * (total - minimum)) // epochs


def prune_tokens(tokens, keep):
    if keep is None or keep >= tokens.size(1):
        return tokens
    if keep < 1:
        raise ValueError("At least one visual token must be kept")
    cls, patches = tokens[:, :1], tokens[:, 1:]
    if keep == 1:
        return cls
    keep -= 1
    indices = []
    with threadpool_limits(limits=1):
        for image in patches.detach().float().cpu().numpy():
            kmeans = KMeans(n_clusters=keep, init="k-means++", n_init=1, max_iter=10, random_state=0)
            # Duplicate input tokens can produce empty clusters. Keep the nearest unique
            # representative for each nonempty cluster and fill the remaining budget.
            unique, first = np.unique(image, axis=0, return_index=True)
            if len(unique) < keep:
                selected = first.tolist()
            else:
                assignment = kmeans.fit_predict(image)
                selected = []
                for group, center in enumerate(kmeans.cluster_centers_):
                    members = np.flatnonzero(assignment == group)
                    if len(members):
                        distance = ((image[members] - center) ** 2).sum(axis=1)
                        selected.append(int(members[distance.argmin()]))
            if len(selected) < keep:
                missing = np.setdiff1d(np.arange(len(image)), selected)
                selected.extend(missing[: keep - len(selected)].tolist())
            indices.append(sorted(selected))
    index = torch.tensor(indices, device=tokens.device)
    selected = patches.gather(1, index[..., None].expand(-1, -1, patches.size(-1)))
    return torch.cat((cls, selected), dim=1)


class GenerativeRetrieval(nn.Module):
    def __init__(self, vision, bart_config, bart=None):
        super().__init__()
        self.codebook_id = None
        self.history_limit = DEFAULT_HISTORY_LIMIT
        self.vision = vision
        self.bart = bart if bart is not None else BartForConditionalGeneration(
            BartConfig.from_dict(bart_config)
        )
        width = self.bart.config.d_model
        self.project = nn.Sequential(
            nn.Linear(vision.config.hidden_size, width), nn.GELU(), nn.Linear(width, width)
        )

    @classmethod
    def initialize(cls, vision, model_id, sizes):
        if model_id == "tiny":
            tokenizer = tiny_tokenizer()
            config = BartConfig(
                vocab_size=len(tokenizer), d_model=32, encoder_layers=1, decoder_layers=1,
                encoder_attention_heads=4, decoder_attention_heads=4,
                encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=256,
            )
            bart = BartForConditionalGeneration(config)
        else:
            tokenizer = BartTokenizerFast.from_pretrained(model_id)
            bart = BartForConditionalGeneration.from_pretrained(model_id, use_safetensors=True)
        vocabulary = SIDVocabulary(tokenizer, sizes, add_tokens=True)
        bart.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        bart.config.decoder_start_token_id = tokenizer.bos_token_id
        bart.generation_config.decoder_start_token_id = tokenizer.bos_token_id
        return cls(vision, bart.config.to_dict(), bart), vocabulary

    @property
    def visual_tokens(self):
        return self.vision.visual_tokens

    def encode(self, images, context, keep=None, long_history=None):
        visual = self.project(prune_tokens(self.vision(images), keep))
        embed = self.bart.model.encoder.embed_tokens
        text = embed(context)
        if long_history is not None and long_history.size(1):
            valid = long_history.ne(self.bart.config.pad_token_id).unsqueeze(-1)
            pooled = (embed(long_history) * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
            text = torch.cat((text[:, :1] + pooled[:, None], text[:, 1:]), dim=1)
        inputs = torch.cat((visual, text), dim=1)
        if inputs.size(1) > self.bart.config.max_position_embeddings:
            raise ValueError("Visual tokens and text exceed BART's encoder context length")
        mask = torch.cat(
            (torch.ones_like(visual[..., 0], dtype=torch.bool),
             context.ne(self.bart.config.pad_token_id)),
            dim=1,
        )
        encoder = self.bart.get_encoder()(inputs_embeds=inputs, attention_mask=mask)
        return encoder.last_hidden_state, mask

    def decode(self, hidden, mask, decoder_ids):
        return self.bart(
            encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
            attention_mask=mask,
            decoder_input_ids=decoder_ids,
            use_cache=False,
            return_dict=True,
        ).logits

    def predict(self, hidden, mask, source_indices, labels):
        # Explicit teacher forcing with one shifted sequence per target.
        start = torch.full_like(labels[:, :1], self.bart.config.decoder_start_token_id)
        previous = labels[:, :-1].masked_fill(labels[:, :-1].eq(-100), self.bart.config.pad_token_id)
        decoder = torch.cat((start, previous), dim=1)
        return self.decode(hidden[source_indices], mask[source_indices], decoder)


def sequence_log_probabilities(logits, labels):
    valid = labels.ne(-100)
    gathered = F.log_softmax(logits.float(), dim=-1).gather(
        -1, labels.masked_fill(~valid, 0).unsqueeze(-1)
    ).squeeze(-1)
    return gathered.masked_fill(~valid, 0).sum(dim=-1)


def listwise_dpo(policy, reference, group_sizes, beta=0.05):
    relative = policy - reference
    losses = []
    for scores in relative.split(group_sizes):
        preferred, negatives = scores[0], scores[1:]
        margins = beta * (negatives - preferred)
        losses.append(torch.logsumexp(torch.cat((margins.new_zeros(1), margins)), dim=0))
    return torch.stack(losses).mean()


def next_token_loss(logits, labels):
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100)


def mean_query_nll(logits, labels, query_count):
    # A multi-view query can have two independent target sequences.
    return -sequence_log_probabilities(logits, labels).sum() / query_count


def distillation_loss(student, teacher, labels, temperature=1.0):
    student_log = F.log_softmax(student.float() / temperature, dim=-1)
    teacher_prob = F.softmax(teacher.detach().float() / temperature, dim=-1)
    per_token = F.kl_div(student_log, teacher_prob, reduction="none").sum(dim=-1)
    valid = labels.ne(-100)
    return per_token.masked_fill(~valid, 0).sum() / len(labels) * temperature**2
