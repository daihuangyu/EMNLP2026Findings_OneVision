"""Vision-aligned residual codebooks, followed by optimized product quantization."""

import math

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import torch.nn.functional as F


def centroids(features, count, seed):
    if count < 1 or len(features) < count:
        raise ValueError(f"K-means needs at least {count} feature rows")
    with threadpool_limits(limits=2):
        kmeans = MiniBatchKMeans(n_clusters=count, n_init=3, random_state=seed)
        kmeans.fit(np.ascontiguousarray(features.detach().cpu().numpy()))
    return torch.as_tensor(kmeans.cluster_centers_, device=features.device)


def nearest(features, codebook):
    # The feature norm is constant across candidate codes.
    return (codebook.square().sum(dim=1) - 2 * features @ codebook.T).argmin(dim=1)


class ResidualLevel(nn.Module):
    def __init__(self, size, dimension, decay):
        super().__init__()
        self.decay = decay
        self.register_buffer("codes", torch.zeros(size, dimension))
        self.register_buffer("ema_count", torch.zeros(size))
        self.register_buffer("ema_sum", torch.zeros_like(self.codes))

    @torch.no_grad()
    def initialize(self, features, seed):
        self.codes.copy_(centroids(features, len(self.codes), seed))
        self.ema_count.zero_()
        self.ema_sum.zero_()
        ids = nearest(features, self.codes)
        self.ema_count.index_add_(0, ids, torch.ones_like(ids, dtype=features.dtype))
        self.ema_sum.index_add_(0, ids, features)
        return features - self.codes[ids]

    @torch.no_grad()
    def update(self, residual, ids):
        counts = torch.zeros_like(self.ema_count)
        sums = torch.zeros_like(self.ema_sum)
        counts.index_add_(0, ids, torch.ones_like(ids, dtype=residual.dtype))
        sums.index_add_(0, ids, residual)
        self.ema_count.lerp_(counts, 1 - self.decay)
        self.ema_sum.lerp_(sums, 1 - self.decay)
        used = self.ema_count > 1e-6
        self.codes[used] = self.ema_sum[used] / self.ema_count[used, None]

    def forward(self, residual):
        ids = nearest(residual.detach(), self.codes)
        selected = self.codes[ids]
        if self.training:
            self.update(residual.detach(), ids)
        return ids, selected


class VisionAlignedRQ(nn.Module):
    def __init__(self, visual_dim, category_dim, dimension, sizes, decay=0.99, alpha=0.9):
        super().__init__()
        if not sizes or any(size < 1 for size in sizes):
            raise ValueError("RQ codebook sizes must be positive")
        if not 0 <= decay < 1 or not 0 < alpha < 1:
            raise ValueError("Invalid EMA decay or initial fusion weight")
        self.visual = nn.Sequential(
            nn.Linear(visual_dim, dimension), nn.GELU(), nn.Linear(dimension, dimension)
        )
        self.category = nn.Sequential(
            nn.Linear(category_dim, dimension), nn.GELU(), nn.Linear(dimension, dimension)
        )
        self.concat = nn.Sequential(
            nn.Linear(2 * dimension, dimension), nn.GELU(), nn.Linear(dimension, dimension)
        )
        self.gate = nn.Sequential(
            nn.Linear(2 * dimension, dimension), nn.GELU(), nn.Linear(dimension, 1),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.gate[2].weight)
        nn.init.constant_(self.gate[2].bias, math.log(alpha / (1 - alpha)))
        self.levels = nn.ModuleList(ResidualLevel(size, dimension, decay) for size in sizes)

    def fuse(self, visual, category):
        visual = F.normalize(self.visual(visual), dim=-1)
        category = F.normalize(self.category(category), dim=-1)
        joined = torch.cat((visual, category), dim=-1)
        alpha = self.gate(joined)
        fused = (1 - alpha) * visual + alpha * category + self.concat(joined)
        return visual, fused

    @torch.no_grad()
    def initialize(self, visual, category, seed):
        _, residual = self.fuse(visual, category)
        for number, level in enumerate(self.levels):
            residual = level.initialize(residual, seed + number)

    def quantize(self, fused):
        residual = fused
        ids, prefixes, commitment = [], [], []
        cumulative = torch.zeros_like(fused)
        for level in self.levels:
            code, selected = level(residual)
            ids.append(code)
            commitment.append((residual - selected).square().sum(dim=-1).mean())
            residual = residual - selected
            cumulative = cumulative + selected
            # Straight-through gradient for the hard prefix selection in Eq. 6.
            prefixes.append(cumulative + (fused - fused.detach()))
        return torch.stack(ids, dim=-1), residual, prefixes, torch.stack(commitment).sum()

    def objective(self, first, second, temperature, margin, weights):
        n = len(first[0])
        visual, fused = self.fuse(
            torch.cat((first[0], second[0])), torch.cat((first[1], second[1]))
        )
        # Assign and update each EMA level once using both views of the minibatch.
        _, _, prefixes, commitment = self.quantize(fused)
        v1 = visual[:n]
        f1, f2 = fused.split(n)
        targets = torch.arange(n, device=fused.device)
        ff = f1 @ f2.T
        vf = v1 @ f2.T
        contrastive = (
            F.cross_entropy(ff / temperature, targets)
            + F.cross_entropy(vf / temperature, targets)
        )
        alignment_margin = F.relu(margin + vf.diagonal() - ff.diagonal()).mean()
        hierarchy = sum(
            (prefix[:n] - prefix[n:]).square().sum(dim=-1).mean() for prefix in prefixes
        )
        return sum(
            weight * loss for weight, loss in zip(
                weights, (contrastive, alignment_margin, commitment, hierarchy)
            )
        )


class ResidualOPQ(nn.Module):
    def __init__(self, dimension, sizes, stat_dim):
        super().__init__()
        if len(sizes) != 2 or any(size < 1 for size in sizes) or dimension % 2:
            raise ValueError("OPQ requires two positive sizes and an even latent dimension")
        self.register_buffer("rotation", torch.eye(dimension))
        self.register_buffer("stat_mean", torch.zeros(stat_dim))
        self.register_buffer("stat_projection", torch.zeros(stat_dim, dimension))
        for level, size in enumerate(sizes):
            self.register_buffer(f"codes_{level}", torch.zeros(size, dimension // 2))

    @property
    def codebooks(self):
        return self.codes_0, self.codes_1

    def fuse(self, residual, statistics):
        residual = F.normalize(residual, dim=-1)
        if self.stat_mean.numel() == 0:
            return residual
        projected = (statistics - self.stat_mean) @ self.stat_projection
        return 0.9 * residual + 0.1 * F.normalize(projected, dim=-1)

    @torch.no_grad()
    def fit(self, residual, statistics, iterations, seed):
        if self.stat_mean.numel():
            dimension = self.rotation.size(0)
            if min(statistics.shape) < dimension:
                raise ValueError("PCA requires at least latent_dim rows and statistic features")
            self.stat_mean.copy_(statistics.mean(dim=0))
            _, _, vh = torch.linalg.svd(statistics - self.stat_mean, full_matrices=False)
            self.stat_projection.copy_(vh[:dimension].T)
        features = self.fuse(residual, statistics)
        # Alternate product codebooks and an orthogonal Procrustes update.
        for step in range(iterations + 1):
            blocks = (features @ self.rotation).chunk(2, dim=-1)
            reconstructed = []
            for level, (block, codes) in enumerate(zip(blocks, self.codebooks)):
                codes.copy_(centroids(block, len(codes), seed + level))
                reconstructed.append(codes[nearest(block, codes)])
            if step < iterations:
                target = torch.cat(reconstructed, dim=-1)
                u, _, vh = torch.linalg.svd(features.T @ target, full_matrices=False)
                self.rotation.copy_(u @ vh)

    def forward(self, residual, statistics):
        blocks = (self.fuse(residual, statistics) @ self.rotation).chunk(2, dim=-1)
        return torch.stack(
            [nearest(block, codes) for block, codes in zip(blocks, self.codebooks)], dim=-1
        )


class VRQ(nn.Module):
    def __init__(self, visual_dim, category_dim, dimension, rq_sizes, opq_sizes, stat_dim, decay):
        super().__init__()
        self.rq = VisionAlignedRQ(visual_dim, category_dim, dimension, rq_sizes, decay)
        self.opq = ResidualOPQ(dimension, opq_sizes, stat_dim) if opq_sizes else None

    def forward(self, visual, category, statistics):
        _, fused = self.rq.fuse(visual, category)
        shallow, residual, _, _ = self.rq.quantize(fused)
        if self.opq is None:
            return shallow
        return torch.cat((shallow, self.opq(residual, statistics)), dim=-1)
