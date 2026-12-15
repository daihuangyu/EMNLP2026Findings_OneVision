"""Catalog indexing and fixed-depth, Trie-constrained beam search."""

from dataclasses import dataclass, field
import math

import torch
import torch.nn.functional as F


@dataclass
class Node:
    children: dict[int, "Node"] = field(default_factory=dict)
    items: dict[str, float] = field(default_factory=dict)


class SIDTrie:
    def __init__(self, catalog, vocabulary):
        self.root = Node()
        self.depth = len(vocabulary.sizes)
        for record in catalog:
            node = self.root
            for token in vocabulary.sid(record["sid"]):
                node = node.children.setdefault(token, Node())
            item = record["item_id"]
            score = float(record.get("rank_score", 0))
            if not math.isfinite(score):
                raise ValueError(f"{item}: rank_score must be finite")
            node.items[item] = max(score, node.items.get(item, -math.inf))
        if not self.root.children:
            raise ValueError("The Trie requires a nonempty catalog")

    @torch.inference_mode()
    def search(self, model, hidden, mask, beam_size):
        if beam_size < 1 or len(hidden) != 1:
            raise ValueError("Beam search requires one query and a positive beam size")
        start = model.bart.config.decoder_start_token_id
        beams = [((), self.root)]
        scores = hidden.new_zeros(1, dtype=torch.float32)
        for _ in range(self.depth):
            decoder = torch.tensor([(start, *prefix) for prefix, _ in beams], device=hidden.device)
            logits = model.decode(
                hidden.expand(len(beams), -1, -1), mask.expand(len(beams), -1), decoder
            )
            probability = F.log_softmax(logits[:, -1].float(), dim=-1)
            expansions = [
                (parent, token, child)
                for parent, (_, node) in enumerate(beams)
                for token, child in node.children.items()
            ]
            parents = torch.tensor([entry[0] for entry in expansions], device=hidden.device)
            tokens = torch.tensor([entry[1] for entry in expansions], device=hidden.device)
            candidates = scores[parents] + probability[parents, tokens]
            scores, best = candidates.topk(min(beam_size, len(expansions)))
            next_beams = []
            for index in best.tolist():
                parent, token, child = expansions[index]
                next_beams.append(((*beams[parent][0], token), child))
            beams = next_beams
        results = []
        for (prefix, node), score in zip(beams, scores.tolist()):
            if score == -math.inf:
                continue
            if not math.isfinite(score):
                raise ValueError("BART produced a non-finite SID score")
            results.append((prefix, node, score))
        return results


def ranked_items(beams, vocabulary, limit):
    if limit < 1:
        raise ValueError("Retrieval limit must be positive")
    results, seen = [], set()
    for prefix, node, probability in beams:
        sid = vocabulary.decode(prefix)
        for item, _ in sorted(node.items.items(), key=lambda entry: (-entry[1], entry[0])):
            if item in seen:
                continue
            results.append({"item_id": item, "sid": sid, "sid_log_probability": probability})
            seen.add(item)
            if len(results) == limit:
                return results
    return results
