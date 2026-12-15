"""Multitask image, title, SID and category pretraining."""

from ...gr import PRETRAIN_TASKS


def sample(row, vocabulary, rng):
    task = rng.choices(PRETRAIN_TASKS, weights=(7, 1, 1, 1), k=1)[0]
    if task.startswith("category"):
        label = vocabulary.text(row["category"], 32)
        if not label:
            raise ValueError("Pretraining needs a nonempty category")
    else:
        label = vocabulary.sid(row["sid"])
    return row["image"], task, row.get("title", ""), [label]
