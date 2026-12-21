import torch
from minimetro_agent.policy.london_attention import D
from minimetro_agent.policy.london_graph import EntityInputs


def test_typed_projection_preserves_order_padding_and_gradients():
    torch.manual_seed(178)
    project = EntityInputs(16)
    kinds = [3, 1, 2, 2, 0, None, 1, None]
    x = torch.randn(2, 4, D)
    x[..., :4] = 0
    for i, kind in enumerate(kinds):
        if kind is not None:
            x.view(-1, D)[i, kind] = 1
    x.requires_grad_()
    expected = torch.stack(
        [
            project.encoders[kind](row[list(project.columns[kind])])
            if kind is not None
            else x.new_zeros(16)
            for kind, row in zip(kinds, x.flatten(0, 1))
        ]
    ).view(2, 4, 16)
    result = project(x)
    torch.testing.assert_close(result, expected)
    weights = torch.randn_like(result)
    inputs = (x, *project.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(result, inputs, weights),
        torch.autograd.grad(expected, inputs, weights),
    )
    assert not project(torch.zeros_like(x)).any()
