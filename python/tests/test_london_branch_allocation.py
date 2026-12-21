from types import SimpleNamespace

import pytest
import torch
from minimetro_agent.learning.london_branches import branch_policy_weights, branch_roots


def test_late_branches_exclude_other_cities_and_allocate_the_declared_policy_loss():
    fs = [SimpleNamespace(public={"score": k}) for k in (900, 120, 750)]
    assert branch_roots([3, 8, 2], fs, 750) == [(3, fs[0]), (2, fs[2])]
    w = branch_policy_weights(5, 2, 0.25)
    assert w is not None
    torch.testing.assert_close(w.mean(), torch.tensor(1.0))
    torch.testing.assert_close(w[5:].sum() / w.sum(), torch.tensor(0.25))
    assert branch_policy_weights(5, 0, 0.25) is None and branch_policy_weights(5, 2, 0.0) is None
    with pytest.raises(ValueError):
        branch_policy_weights(5, 2, 1.1)
