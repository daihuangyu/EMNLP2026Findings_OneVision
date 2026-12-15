"""ViT initialization and momentum-contrastive image alignment."""

from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, ViTConfig, ViTModel

from .io import read_image


PUBLIC_VIT = "google/vit-base-patch16-224-in21k"


class Vision(nn.Module):
    def __init__(self, config, normalization, backbone=None):
        super().__init__()
        self.backbone = backbone if backbone is not None else ViTModel(
            ViTConfig.from_dict(config), add_pooling_layer=False
        )
        self.normalization = normalization

    @classmethod
    def from_public(cls, model_id):
        if model_id == "tiny":
            config = ViTConfig(
                image_size=32, patch_size=8, hidden_size=32, num_hidden_layers=1,
                num_attention_heads=4, intermediate_size=64,
            )
            return cls(config.to_dict(), {"mean": [0.5] * 3, "std": [0.5] * 3})
        processor = AutoImageProcessor.from_pretrained(model_id, use_fast=False)
        backbone = ViTModel.from_pretrained(model_id, add_pooling_layer=False, use_safetensors=True)
        normalization = {
            "mean": processor.image_mean, "std": processor.image_std, "resample": int(processor.resample),
        }
        return cls(backbone.config.to_dict(), normalization, backbone)

    @property
    def config(self):
        return self.backbone.config

    @property
    def visual_tokens(self):
        return self.backbone.embeddings.patch_embeddings.num_patches + 1

    def image(self, path):
        return read_image(path, self.config.image_size, **self.normalization)

    def forward(self, images):
        return self.backbone(pixel_values=images).last_hidden_state


class AlignedVision(nn.Module):
    def __init__(self, vision, dimension=64):
        super().__init__()
        self.vision = vision
        self.dimension = dimension
        self.project = nn.Sequential(
            nn.Linear(vision.config.hidden_size, 256), nn.GELU(), nn.Linear(256, dimension)
        )

    def forward(self, images):
        return F.normalize(self.project(self.vision(images)[:, 0]), dim=-1)


class ImageAlignment(nn.Module):
    def __init__(self, query, queue_size=65_536, momentum=0.99, temperature=0.07, margin=0.4):
        super().__init__()
        if queue_size < 1 or not 0 <= momentum < 1 or temperature <= 0 or margin < 0:
            raise ValueError("Invalid alignment hyperparameters")
        self.query = query
        self.key = deepcopy(query).requires_grad_(False).eval()
        self.momentum = momentum
        self.temperature = temperature
        self.margin = margin
        self.register_buffer("queue", torch.zeros(queue_size, query.dimension))
        self.register_buffer("queue_items", torch.full((queue_size,), -1))
        self.position = 0

    def train(self, mode=True):
        super().train(mode)
        self.key.eval()
        return self

    def forward(self, first, second, first_ids, second_ids):
        query = self.query(first)
        with torch.no_grad():
            if self.training:
                for key_param, query_param in zip(self.key.parameters(), self.query.parameters()):
                    key_param.mul_(self.momentum).add_(query_param, alpha=1 - self.momentum)
            key = self.key(second)
        positive = (query * key).sum(dim=-1)
        valid_queue = self.queue_items.ge(0)
        candidates = torch.cat((key, self.queue[valid_queue]), dim=0)
        item_ids = torch.cat((second_ids, self.queue_items[valid_queue]), dim=0)
        excluded = first_ids[:, None].eq(item_ids) | second_ids[:, None].eq(item_ids)
        negative = (query @ candidates.T).masked_fill(excluded, -torch.inf)
        logits = torch.cat((positive[:, None], negative), dim=1) / self.temperature
        contrastive = F.cross_entropy(logits, torch.zeros_like(first_ids))
        triplet = F.relu(self.margin + negative.max(dim=1).values - positive).mean()
        if self.training:
            with torch.no_grad():
                self.enqueue(key, second_ids)
        return contrastive + triplet

    def enqueue(self, keys, item_ids):
        count = min(len(keys), len(self.queue))
        indices = (torch.arange(count, device=keys.device) + self.position) % len(self.queue)
        self.queue[indices] = keys[-count:]
        self.queue_items[indices] = item_ids[-count:]
        self.position = (self.position + count) % len(self.queue)
