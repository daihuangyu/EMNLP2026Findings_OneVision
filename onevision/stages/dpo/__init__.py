"""List-wise preference optimization against a frozen reference."""

from ...gr import listwise_dpo, sequence_log_probabilities
from ..personalize import targets as preferred_targets


def targets(row, catalog, vocabulary):
    rejected = row["rejected"]
    if not isinstance(rejected, list) or len(rejected) not in (1, 2):
        raise ValueError("DPO needs one or two rejected views per session")
    labels = preferred_targets(row, catalog, vocabulary)
    labels.extend(vocabulary.sid(catalog[view]["sid"]) for view in rejected)
    if len({tuple(label) for label in labels}) != len(labels):
        raise ValueError("DPO rows require distinct chosen and rejected SIDs")
    return labels


def loss(logits, reference_logits, labels, groups, beta):
    return listwise_dpo(
        sequence_log_probabilities(logits, labels),
        sequence_log_probabilities(reference_logits, labels),
        groups, beta,
    )
