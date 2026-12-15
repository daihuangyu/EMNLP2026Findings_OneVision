"""Curriculum-based visual-token pruning with a full-token teacher."""

from ...gr import distillation_loss, mean_query_nll, retained_tokens


def token_budget(model, minimum, epoch, epochs):
    return retained_tokens(model.visual_tokens, minimum, epoch, epochs)


def loss(logits, teacher_logits, labels, query_count, weight, temperature):
    supervised = mean_query_nll(logits, labels, query_count)
    return supervised + weight * distillation_loss(logits, teacher_logits, labels, temperature)
