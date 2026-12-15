"""Supervise the distinct SIDs of both views from one randomly chosen image."""

from ...gr import mean_query_nll


def sample(views, vocabulary, rng):
    distinct = dict.fromkeys(tuple(view["sid"]) for view in views)
    return rng.choice(views)["image"], [vocabulary.sid(sid) for sid in distinct]


def loss(logits, labels, query_count):
    return mean_query_nll(logits, labels, query_count)
