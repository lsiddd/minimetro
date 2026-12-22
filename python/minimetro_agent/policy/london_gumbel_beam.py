"""Sample complete autoregressive controls without replacement, one operand at a time."""

import numpy as np
import torch


class GumbelBeam:
    def __init__(self, k, rng, advance=None):
        if type(k) is not int or k < 1:
            raise ValueError("expected a positive number of candidate controls")
        self.k = k
        self.advance = advance
        self.reserved = 0
        self.waits: np.ndarray | None = None
        self.rng = rng
        self.logp = np.zeros(1)
        self.scores: np.ndarray | None = None
        self.parents: torch.Tensor | None = None

    def expand(self, logits, available, current, owners, col, offset):
        parents, tokens = np.nonzero(available)
        if self.scores is not None and len(parents) == len(self.logp):
            # Every surviving prefix has exactly one continuation at this operand.
            self.parents = None
            return torch.from_numpy(tokens), current, owners
        masked = np.where(available, logits.numpy(), -np.inf)
        normalizer = np.logaddexp.reduce(masked, axis=1)
        if not np.isfinite(normalizer).all():
            raise ValueError("nonfinite logits or empty control support")
        logp = self.logp[parents] + (masked[parents, tokens] - normalizer[parents])
        scores = self.rng.gumbel(loc=logp)
        if self.scores is not None:
            # Each prefix already carries its best leaf's Gumbel score. In exponential
            # race time, shift the first child arrival to that time and keep all gaps.
            peak = np.full(len(self.scores), -np.inf)
            np.maximum.at(peak, parents, scores)
            with np.errstate(divide="ignore"):
                gap = -scores + np.log(-np.expm1(scores - peak[parents]))
            scores = -np.logaddexp(-self.scores[parents], gap)

        order = np.argsort(-scores, kind="stable")
        if self.advance is not None:
            # Preserve the entire advance subtree. Its prefixes occupy one slot
            # until the duration selector expands them into separate controls.
            if self.waits is None:
                self.reserved = int(np.count_nonzero(current[:, col] == self.advance))
                waits = tokens + offset == self.advance
                if self.reserved >= self.k and not waits.all():
                    raise ValueError("candidate limit leaves no room for interventions")
            else:
                waits = self.waits[parents]
            edits = np.cumsum(~waits[order])
            keep = order[waits[order] | (edits <= self.k - self.reserved)]
            self.waits = waits[keep]
        else:
            keep = order[: self.k]
        self.logp = logp[keep]
        self.scores = scores[keep]
        self.parents = torch.from_numpy(parents[keep])
        chosen = torch.from_numpy(tokens[keep])
        # Each legal completion belongs to exactly one new prefix, even when
        # several children of the same parent survive.
        index = np.full(available.shape, -1, dtype=np.intp)
        index[parents[keep], tokens[keep]] = np.arange(len(keep))
        owners = index[0 if owners is None else owners, current[:, col] - offset]
        live = owners >= 0
        return chosen, current[live], owners[live]

    def gather(self, *tensors):
        if self.parents is None:
            return tensors
        return [x.index_select(0, self.parents) for x in tensors]
