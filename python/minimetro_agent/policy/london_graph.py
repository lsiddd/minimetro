from torch import nn


class EntityInputs(nn.Module):
    columns = (
        (*range(26, 34), 41, 42, *range(45, 51)),
        (*range(4, 41), *range(42, 50)),
        (*range(4, 33), *range(34, 41)),
        (*range(4, 10), *range(14, 52)),
    )

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.encoders = nn.ModuleList(
            nn.Sequential(
                nn.Linear(len(fields), width), nn.SiLU(), nn.Linear(width, width), nn.RMSNorm(width)
            )
            for fields in self.columns
        )

    def forward(self, x):
        flat = x.flatten(0, -2)
        result = x.new_zeros((len(flat), self.width))
        for kind, (fields, encoder) in enumerate(zip(self.columns, self.encoders)):
            ids = flat[:, kind].nonzero().flatten()
            if ids.numel():
                result[ids] = encoder(flat.index_select(0, ids)[:, fields])
        return result.view(*x.shape[:-1], self.width)
