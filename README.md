# Mini Metro

A Rust/Bevy metro simulation with a desktop game and a headless reinforcement
learning environment. Train a policy from scratch using Transformer PPO,
recurrent PPO, a recurrent world model or population search.
The workspace uses the toolchain in `rust-toolchain.toml` and one root `Cargo.lock`.

## Train and watch the London attention agent

The [SWA160 Transformer](models/london-attention-swa160-mask65-v6.pt) averaged
**1,352.59 deliveries** on 32 London Normal games and **1,340.81** on 32 independent
confirmation games under simulation rules v6. The policy uses the public map and
checks potential routes every 65 ticks. [Scores and verification](docs/experiments/london-attention-cert-v6/swa160-mask65/README.md).

To watch the certified agent in the desktop game, run

```sh
uv sync --python 3.11 --frozen
cargo run --locked -- --agent-model models/london-attention-swa160-mask65-v6.pt --agent-city London
```

New London Transformer runs use the existing 52-feature encoder and rail-segment
attention. The policy chooses stations before the line and locomotive. It can
edit a route, place stock or move an existing train without replacing the route.
After up to four edits at one simulated instant it advances 25, 75 or 200 ticks.
Weekly offers, station births, completed boarding, empty trains and critical
pressure crossings can end an advance early. A refused command ends the edit
budget until the next advance.

To train from random weights with PPO, use a fresh run directory. To initialize
the shared weights from the certified policy, append
`--load models/london-attention-swa160-mask65-v6.pt` to the training command.
Loading that checkpoint for play or evaluation retains its original behavior.

```sh
uv sync --python 3.11 --frozen
uv run --no-sync python scripts/train_london_attention.py artifacts/agents/london-attention
cargo run --locked -- --agent-model artifacts/agents/london-attention/best.pt --agent-city London
```

PPO uses two HL-Gauss value heads with 101 symlog bins and simulated half-lives
of 90 and 600 seconds. The short-term share of the normalized advantage falls
linearly from 70% to 15% over training. The simulator supplies a training-only
potential with 0.50 per rider and 0.22, 0.14 or 0.06 per waiting passenger for
trips with zero, one or at least two transfers on staffed lines, respectively.
The overcrowding penalty is
`sum((overcrowding_seconds / 47)^2)`. Each head uses its own elapsed-time
discount for the potential difference. Evaluation counts raw deliveries.

Each development report includes move refusals, weekly choices and the median
time a line keeps at least three stops, including time up to game over. The
separate two-stop interval ends at the next accepted edit on that line. A
missing interval or refusal rate is recorded as `null`. To verify a frozen
episode independently, run

```sh
cargo build --locked --release -p metro-sim --example london_audit
uv run --no-sync python scripts/audit_london_attention.py artifacts/agents/london-attention/best.pt artifacts/agents/london-audit --seeds 850001
```

Training and model selection exclude the certification seeds (890001–890032)
and confirmation seeds (870001–870032). The [experiment log](docs/london-rl-experiments.md)
separates results by rules version. Use the matching simulator for historical checkpoints.

The [earlier dispatcher](models/london-dispatch-adaptive-v3.pt) averaged
[1,660.8 and 1,711.1 deliveries under rules v3](docs/experiments/dispatch-adaptive-london-v3.json).
The [paired v6 evaluation](docs/experiments/london-placement-v6.json) measures
dispatch performance with the corrected placement clock.

The [volunteer comparison protocol](docs/experiments/london-human-comparison-v6.md) records first attempts on the same 32 London seeds through the usual desktop controls and compares them with the frozen attention agent.

## Layout and boundaries

| Area | Responsibility |
| --- | --- |
| `crates/metro-core` | Deterministic game rules, commands, object identities, geometry and simulation snapshots |
| `crates/metro-sim` | Headless application, public observations, scenario construction and stepping |
| `src` | Desktop composition, presentation, persistence and platform adapters |
| `bindings/python` | PyO3 API, Rust simulation owners, batch dispatch and public planning features |
| `python/minimetro_agent/contracts.py` | Shared public contracts and private-field filtering |
| `features` | Public graph/action/history features and bounded immutable input preparation |
| `policy` | Learned plan scores, recurrent models, episode state and checkpoint loading |
| `learning` | Population search, PPO, world-model updates, diagnostics and training configuration |
| `runtime` | Collection, training coordination, evaluation, service and session lifecycle |
| `engine` | Typed native adapter and checkpoint ownership |
| `artifacts` | Durable commits, run metadata, strict JSONL and bounded dashboard readers |
| `examples/runner.rs` | One executable for all simulation and graphical scenarios |

The native dependency graph excludes desktop rendering, window and audio crates. Rust owns
simulation threads and drops each Bevy world on its owner thread. Python submits active batch
slots through typed objects; inactive worlds are not stepped or serialized. Planning and
scenario construction retain separate cold-path adapters.

The [architecture guide](ARCHITECTURE.md) follows a route edit from input to simulation
and a training decision from observation to checkpoint. It also describes the module
boundaries checked in CI.

## Run

```sh
cargo run --locked
uv sync --python 3.11 --frozen --extra dev
uv run --no-sync minimetro-agent train --algorithm cem --print-config
uv run --no-sync minimetro-agent train --algorithm cem --run-dir artifacts/agents/demo
uv run --no-sync minimetro-agent train --resume artifacts/agents/demo --episodes 2000
uv run --no-sync minimetro-agent evaluate --checkpoint artifacts/agents/demo/best.pt --seeds 10001:10033
```

`uv sync` builds the native extension and rebuilds it after changes to its Rust sources.
To request a release build explicitly:

```sh
uv run --with maturin maturin develop --release
```

Drag from a terminal station or its coloured end handle to extend an existing line.
Dragging from an unconnected station automatically uses a free colour. To start a separate
line at a station already served, first select a free colour in the palette or with keys 1–7.
Crossing water consumes one tunnel per colour and station-to-station connection; the HUD
shows the remaining stock. Removed crossings remain reserved while a train is using the old track.

Install the optional dashboard with `uv sync --frozen --extra dev --extra dashboard`, then use
`minimetro-agent start` or `minimetro-agent dashboard`. The CLI and Python API resolve
the same configuration for each algorithm. Use `--print-config` to inspect the defaults
or the configuration of a resumed run.
From the checkout, `./treinar --algorithm cem` starts continuous population training
and opens its dashboard. The CLI and launcher retain recurrent PPO as the default
when the algorithm is omitted. When `uv` is available, the launcher syncs the
dashboard dependencies and the compiled simulator first.
Wheel installations use the `mini-metro` desktop executable on PATH for episode replay.

## Training and public information

All three learners use passenger deliveries as their reward. Each starts from
untrained weights unless a PPO warm start or an existing run is explicitly selected.
The random, heuristic and feasible-heuristic agents are independent evaluation
references. Training uses public observations, public command outcomes and scores.

**Population search** (`--algorithm cem`) learns a linear score for each candidate
plan. Inputs describe the commands, public network, visible demand, resources
and requested duration. At each decision the actor chooses the highest learned
score among the available plans. A generation samples 20 weight vectors in
opposite perturbation pairs. Each vector plays the same two newly seeded games.
The top quarter by mean passenger score updates the search distribution.
A tied cutoff splits weight equally, and a generation with identical returns
leaves the search distribution unchanged. A run can resume with a partly scored
population. This is an application of model-free cross-entropy policy search.
[Szita and Lőrincz, 2006](https://doi.org/10.1162/neco.2006.18.12.2936)

Fresh CEM runs learn four additional weights from visible route crossings,
waiting passengers whose destination shape is served on the route, transfer stations
and estimated tunnel demand above free stock. These are approximate public inputs.
The engine validates each submitted edit against the actual game state. Pass
`--no-route-context` for the 123-weight baseline. Resuming an older run preserves
its original feature set. CEM uses `--simulation-workers` for parallel games.
`--catalog-workers` controls concurrent catalog preparation for recurrent policies.

**Recurrent PPO** (`--algorithm recurrent_ppo`) learns a hierarchical
family/object/plan distribution and a score-unit critic. Its GRU receives the
previous public observation, selected plan and outcome. Gamma is fixed to one.
The default entropy coefficient is 0.005. With a zero coefficient, PPO can
evaluate the exact likelihood by encoding only the chosen plan group.
[Schulman et al., 2017](https://arxiv.org/abs/1707.06347)

`--city` selects a Normal-mode training city. London is the default.
Evaluation inherits both the city and the decision interval from the checkpoint.
Pass `--city` or `--decision-ticks` to test under different conditions.
To watch locally, start the desktop game with a checkpoint. The `export-policy`
command produces a standalone file with the actor weights and play settings.

```sh
uv run --no-sync minimetro-agent export-policy artifacts/agents/demo/best.pt artifacts/demo-policy.pt
cargo run --locked -- --agent-model artifacts/demo-policy.pt --agent-city London
```

Station observations list the passenger glyphs visible in the viewport, in FIFO order.
The queue length excludes passengers hidden by the display cutoff or clipped by the viewport.
Observations also include Shinkansen attributes and public resource stock. Unknown stops break adjacency instead of
creating fictitious track segments. A socket reply must match its source request and
revision. Before applying it, the host checks for edits, resource or offer changes and
station movement beyond the camera's pixel resolution. Zoom can round a stationary
point to a different displayed coordinate. A discarded reply can be retried, while a
command actually refused by the engine temporarily leaves the policy's action catalog.
Policy inputs contain only public fields, and cached feature inputs are frozen.
The recurrent learner reconstructs each prefix from the episode boundary. Older checkpoints
with the retired `burn_in` setting resume using the same calculation.
Preparation caches have byte and entry limits. The optimizer batches overlapping
prefixes within each minibatch and reconstructs them with the current weights.

## World-model agent

The world-model agent is a recurrent model-based actor-critic trained from scratch.
It shares the public graph features and hierarchical plan grammar with PPO, but
uses a 128-unit belief GRU, three probabilistic dynamics heads, episode replay,
real-data V-trace updates and short imagined policy updates. This is a
game-specific algorithm inspired by Dreamer/MBPO, not a reproduction of either.

The model predicts the next decision's latent belief, raw passenger reward,
termination, command acceptance, executed duration and public queue/resource
summaries. Imagination spans one complete interruptible option and bootstraps
the remaining lifetime score from a target critic. Future legal action catalogs
are never guessed. Deployment uses the actor directly.

```sh
uv run --no-sync minimetro-agent train --algorithm world_model --print-config
uv run --no-sync minimetro-agent train --algorithm world_model \
  --run-dir artifacts/agents/world --forever --wall-seconds 9000
uv run --no-sync minimetro-agent train --resume artifacts/agents/world \
  --wall-seconds 10800
uv run --no-sync minimetro-agent evaluate --checkpoint artifacts/agents/world/best.pt \
  --seeds 10001:10065
```

Defaults are eight environments, four simulation workers at most, sequences of
32 decisions, eight sampled sequences per update, and one update per 64 new real
decisions. Replay retains whole episodes up to 50,000 transitions or 1 GiB of
compressed data. It preserves the actual behavior catalog and likelihood, including
rejection masks; learned hidden states are reconstructed under current weights.
Decoded minibatches and feature caches require additional memory, reported as
peak resident bytes in learning metrics.

Imagined learning begins after 5,000 real decisions and ramps to weight 0.5 over
500 eligible updates. It samples eight actions at up to 32 real roots per update.
Dynamics, representation and critic parameters are frozen for that objective;
the policy's real-data objective remains active. Ensemble disagreement subtracts
one standard deviation from imagined return estimates. It is an uncertainty
heuristic, not a calibrated safety bound. Set `--imagination-weight 0` for the
otherwise identical ablation.

Reward and evaluation remain undiscounted passenger score. Horizon truncation
bootstraps value and is never relabeled as game over. Public tunnel estimates
remain approximate features; actual command rejections remain real transitions.
No simulator checkpoints, private seeds or hidden scheduling state enter the model.

World-model checkpoints atomically include replay bytes, target parameters,
optimizer state, replay sampler and device RNG. `--wall-seconds` is a cumulative
training-time budget across resumes; updates stop at its deadline and collection
finishes its current bounded batch before committing.

## Saved games and training runs

`commit.json` is the authority for a training run. It points to immutable checkpoint bytes with
a SHA-256 digest and records committed log prefixes. A checkpoint includes the model,
learner state, configuration, RNG, tick accounting and validation state. Resume verifies
that state and the committed logs before changing run metadata. Uncommitted JSONL tails and episode files are
preserved under `incomplete/` before recovery. Strict JSONL readers reject corrupt complete
records; partial final records require an explicit opt-in.

Retention keeps the initial checkpoint, the current checkpoint, the configured recent set and
protected validation winners. Finite episode and tick runs with validation enabled also
evaluate the final batch. Compact episode logs keep public observations, decisions and
outcomes for playback. The desktop checks the simulation rules in the episode header
or its observations before playback. Old recordings keep their original scores and
require the matching engine. A recording with no rules version cannot be verified.
Use `--record-behavior` to retain full behavior catalogs
and, for recurrent policies, the inputs and likelihood used for learning.
Increasing an episode horizon invalidates prior calibration and
best-model selection while preserving the old winner. Other learning-configuration changes
require a new run. Evaluation loads immutable bytes once and rejects duplicate seeds.

If the game cannot read a save, choose **Archive and recover save** in the menu
to keep a copy and start a new game.

Native simulation checkpoints are owner-bound, invalidated by reset and explicitly released
with `release`; at most 64 outstanding checkpoints per world are retained.

## Verification

Use Python 3.11 and include the dashboard extra to exercise its tests alongside the agent.

```sh
uv sync --python 3.11 --frozen --extra dev --extra dashboard
uv run --no-sync cargo build --workspace --locked
uv run --no-sync cargo check --workspace --locked --all-targets
cargo fmt --all --check
rustfmt --edition 2024 --check examples/*.rs
uv run --no-sync cargo clippy --workspace --locked --all-targets -- -D warnings
cargo test --workspace --exclude minimetro-native --locked --lib --tests
cargo test --workspace --exclude minimetro-native --locked --doc
cargo test --locked --example runner
uv run --no-sync ruff check python scripts
uv run --no-sync ruff format --check python/minimetro_agent
uv run --no-sync mypy
python scripts/check_architecture.py
python scripts/check_native_dependencies.py
uv run --no-sync pytest -q
python -B -m unittest discover -s scripts -p 'test_*.py'
uv run --no-sync python scripts/agent_smoke.py
```

For graphical checks on Linux with Xvfb and Mesa/Vulkan installed:

```sh
cargo build --locked --example runner
python scripts/graphics_smoke.py --no-build photo_smoke
python scripts/test_campaign.py --profile short
```

Pass `--profile nightly` for the full graphical suite. To keep screenshots and logs,
pass `--artifacts DIRECTORY`. The manual CI workflow offers the same full campaign
and checks audio playback when `full_campaign` is enabled.

The pinned Linux test image also runs the short campaign on Intel and ARM hosts. Mount the
checkout read-only and give Cargo a separate target directory inside the container.

```sh
docker build -f Dockerfile.tests -t minimetro-tests .
docker run --rm --mount "type=bind,src=$PWD,dst=/workspace,readonly" \
  --mount type=volume,dst=/workspace/target minimetro-tests
```

On Linux with PulseAudio or PipeWire's PulseAudio server and the ALSA PulseAudio plugin,
`python scripts/audio_capture_smoke.py` checks playback, mute and pause using a private sink.
