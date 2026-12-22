from contextlib import closing

import numpy as np
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.learning.london_distillation import search_losses
from minimetro_agent.learning.london_replay import ReplayWindow
from minimetro_agent.learning.london_returns import control_replay_frame
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_control_actions import control_plan, control_ticks
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_search import SearchConfig, search_control


def test_replay_preserves_masks_hidden_history_and_gradients_across_save(tmp_path):
    torch.manual_seed(15)
    actor = LondonControlAttention(16, 4, 1, True, self_play=True)
    history = actor.new_history()
    rng = np.random.default_rng(33)
    episode = []
    with closing(native_module().SimBatch([712])) as b:
        obs = b.observe_objects(controls=True)[0]
        for i in range(11):
            f = frame(obs, history)
            result = search_control(
                actor, f, history, rng, SearchConfig(simulations=16, workers=1), compact=True
            )
            result.value_target = np.array([1.0, 3.0])
            result.pressure_target = np.full(f.ns, i / 12, np.float32)
            result.full = i % 2 == 0
            result.survival_target = 6.0 - i / 10
            a = result.action
            episode.append((control_replay_frame(f, a, candidates=result.actions), a, result))
            plan = control_plan(obs, a)
            out = b.step_active([0], [plan], [control_ticks(a)], controls=True, events=True)
            history.observe(obs["tick"], plan, out["outcomes"][0]["accepted"])
            obs = out["observations"][0]
    window = ReplayWindow(limit=2)
    window.extend(1, [episode])
    path = tmp_path / "replay.pt"
    torch.save(window.state_dict(), path)
    loaded = ReplayWindow(torch.load(path, weights_only=True), limit=2)

    def losses(rows):
        aux = {}
        loss = sum(search_losses(actor, rows, 1.0, aux)) + sum(aux.values())
        assert (
            torch.autograd.grad(aux["survival"], actor.survival_head.weight, retain_graph=True)[
                0
            ].norm()
            > 0
        )
        assert (
            torch.autograd.grad(aux["pressure"], actor.pressure_head.weight, retain_graph=True)[
                0
            ].norm()
            > 0
        )
        return loss, torch.autograd.grad(loss, actor.memory.cell.weight_ih)[0]

    torch.testing.assert_close(
        losses([loaded[i] for i in (0, 5, 10)]), losses([episode[i] for i in (0, 5, 10)])
    )
    small = ReplayWindow(loaded.state_dict(), max_bytes=loaded.nbytes - 1)
    assert small.size == small.nbytes == 0
    bounded = ReplayWindow(max_bytes=loaded.nbytes)
    bounded.extend(2, [episode, episode])
    assert bounded.size == len(episode) and bounded.nbytes == loaded.nbytes
    loaded.extend(2, [episode])
    loaded.extend(3, [episode])
    assert loaded.size == 22 and [k for k, _ in loaded.episodes] == [2, 3]
