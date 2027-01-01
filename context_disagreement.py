"""Revisit an alarm only when a verified alternative points somewhere else."""


def alternatives(prior, proposal):
    if prior.shape != proposal.shape or prior.dtype != bool or proposal.dtype != bool:
        raise ValueError("Expected aligned Boolean masks")
    if not prior.any() or proposal.sum() <= prior.sum():
        return dict.fromkeys(("larger", "disjoint", "union"), prior)
    conflict = not (proposal & prior).any()
    return {
        "larger": proposal,
        "disjoint": proposal if conflict else prior,
        "union": proposal | prior if conflict else prior,
    }
