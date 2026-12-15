"""Prepare a behavior-conditioned next-token target."""

def targets(row, catalog, vocabulary):
    return [vocabulary.sid(catalog[row["chosen"]]["sid"])]
