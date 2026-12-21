"""Learn the late game without changing the already learned opening."""

import torch

from .london_attention import LondonAttention, frozen_decisions


class LondonEndgameAttention(LondonAttention):
    def __init__(self, width=64, heads=4, depth=2, legality=False, endgame_score=700):
        if type(endgame_score) is not int or endgame_score <= 0:
            raise ValueError("positive public score required")
        super().__init__(width, heads, depth, legality)
        self.opening = LondonAttention(width, heads, depth, legality)
        self.opening.requires_grad_(False)
        self.config["endgame_score"] = endgame_score

    def transfer_spatial_weights(self, weights):
        missing, extra = self.load_state_dict(weights, strict=False)
        if extra or not missing or any(not k.startswith("opening.") for k in missing):
            raise ValueError("expected one complete spatial policy")
        self.opening.load_state_dict(weights)

    def phases(self, frames):
        return [
            [
                i
                for i, f in enumerate(frames)
                if (f.public["score"] >= self.config["endgame_score"]) == late
            ]
            for late in (False, True)
        ]

    def decide(
        self,
        fs,
        actions=None,
        greedy=False,
        uniforms=None,
        temperature=1.0,
        behavior_temperature=1.0,
        actions_only=False,
        return_forecast=False,
    ):
        options = dict(
            greedy=greedy,
            temperature=temperature,
            behavior_temperature=behavior_temperature,
            actions_only=actions_only,
            return_forecast=return_forecast,
        )
        early, late = self.phases(fs)
        if not early:
            return super().decide(fs, actions, uniforms=uniforms, **options)
        if not late:
            return self.opening.decide(fs, actions, uniforms=uniforms, **options)
        # Frozen evaluation uses one city per forward. This path also supports
        # regular callers with mixed cities and preserves the original batch order.
        out = []
        for ix, method in ((early, self.opening.decide), (late, super().decide)):
            out.append(
                method(
                    [fs[i] for i in ix],
                    None if actions is None else torch.as_tensor(actions)[ix],
                    uniforms=None if uniforms is None else uniforms[ix],
                    **options,
                )
            )
        order = torch.tensor(early + late).argsort()
        return tuple(torch.cat(v)[order] for v in zip(*out))

    @torch.no_grad()
    def training_decisions(self, fs, uniforms, temperature, behavior_temperature):
        early, late = self.phases(fs)
        a = torch.zeros((len(fs), 6), dtype=torch.long)
        p = torch.zeros(len(fs))
        v = torch.zeros(len(fs))
        if early:
            a[early] = frozen_decisions(
                self.opening,
                [fs[i] for i in early],
                None if uniforms is None else uniforms[early],
                temperature,
                actions_only=True,
            )[0]
        if late:
            a[late], p[late], v[late], _ = super().decide(
                [fs[i] for i in late], behavior_temperature=behavior_temperature
            )
        return a, p, v
