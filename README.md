# Mini Metro

A Rust/Bevy metro simulation with a desktop application, recurrent PPO and a local
model-based reinforcement learning agent.
The workspace uses the toolchain in `rust-toolchain.toml` and one root `Cargo.lock`.

## Layout and boundaries

| Area | Responsibility |
| --- | --- |
| `crates/metro-core` | Deterministic game rules, commands, object identities, geometry and simulation snapshots |
| `crates/metro-sim` | Headless application, public observations, scenario construction and stepping |
| `src` | Desktop composition, presentation, persistence and platform adapters |
| `bindings/python` | PyO3 API, Rust simulation owners, batch dispatch and public planning features |
| `python/minimetro_agent/contracts.py` | Shared public contracts and private-field filtering |
| `features` | Public graph/action/history features and bounded immutable input preparation |
| `policy` | Hierarchical recurrent model, per-episode memory and checkpoint loading |
| `learning` | PPO, recurrent unrolling, diagnostics and validated training configuration |
| `runtime` | Collection, training coordination, evaluation, service and session lifecycle |
| `engine` | Typed native adapter and checkpoint ownership |
| `artifacts` | Durable commits, run metadata, strict JSONL and bounded dashboard readers |
| `examples/runner.rs` | One executable for all simulation and graphical scenarios |

The native dependency graph excludes desktop rendering, window and audio crates. Rust owns
simulation threads and drops each Bevy world on its owner thread. Python submits active batch
slots through typed objects; inactive worlds are not stepped or serialized. Planning and
scenario construction retain separate cold-path adapters.

The Python dependency checker enforces lower-layer imports. Runtime coordinates those layers;
the policy and learner do not import runtime. `TrackPath` exposes read-only points and computes
length internally. Rendering reuses unchanged route geometry during cursor previews, and PNG
encoding/writing runs on the I/O task pool.

## Run

```sh
cargo run --locked
uv sync --frozen --extra dev
uv run --no-sync minimetro-agent train --print-config
uv run --no-sync minimetro-agent train --run-dir artifacts/agents/demo --episodes 50
uv run --no-sync minimetro-agent train --resume artifacts/agents/demo --episodes 100
uv run --no-sync minimetro-agent evaluate --checkpoint artifacts/agents/demo --seeds 10001:10011
```

`uv sync` builds the native extension. To rebuild it explicitly during Rust development:

```sh
uv run --with maturin maturin develop --release
```

Drag from a terminal station or its coloured end handle to extend an existing line.
Dragging from an unconnected station automatically uses a free colour. To start a separate
line at a station already served, first select a free colour in the palette or with keys 1–7.
Crossing water consumes one tunnel per colour and station-to-station connection; the HUD
shows the remaining stock. Removed crossings remain reserved while a train is using the old track.

Install the optional dashboard with `uv sync --frozen --extra dev --extra dashboard`, then use
`minimetro-agent start` or `minimetro-agent dashboard`. The CLI and Python API resolve the same
`TrainConfig`; use `--print-config` to inspect defaults or the configuration of a resumed run.
`scripts/experiment.py` exposes the same train/evaluate/compare/benchmark commands.

## Training and public information

The default model is architecture 7: recurrent PPO with a hierarchical family/object/plan
actor and causal memory of the previous observation and complete action. Rewards are raw
passenger score, with gamma fixed to 1. The default entropy coefficient remains 0.005.
The selected-group likelihood optimization runs only when that coefficient is explicitly zero.
Tests compare likelihoods, gradients, full optimizer updates, Adam moments, RNG and KL stopping
against full-support scoring. This is a numerical-equivalence check, not evidence of better
policy quality or a measured training speedup.

Station observations list the passenger glyphs visible in the viewport, in FIFO order.
The queue length excludes passengers hidden by the display cutoff or clipped by the viewport.
Observations also include Shinkansen attributes and public resource stock. Unknown stops break adjacency instead of
creating fictitious track segments. Public geometry participates in the revision used to reject
stale decisions. Policy inputs contain only public fields, and cached feature inputs are frozen.
Preparation caches have byte and entry limits; learned recurrent prefixes are invalidated by an
explicit parameter version after updates.

## World-model agent

Architecture 8 is a new recurrent model-based actor-critic, trained from scratch.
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

Defaults are eight environments, four simulation workers (on the M1), sequences of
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
finishes its current bounded batch before committing. PPO v7 remains loadable.

### Bounded quality experiment

```sh
uv run --no-sync minimetro-agent world-experiment \
  --baseline artifacts/agents/runs/EXISTING_PPO_RUN \
  --run-dir artifacts/agents/world-pilot --budget-seconds 14400
```

Use an empty destination. The runner freezes the PPO reference, profiles numerical
agreement and a complete collection/update cycle on CPU and MPS, and chooses MPS
only if it is at least 20% faster. It trains the new model for 150 minutes (saving
a 30-minute reference), trains the imagination-off ablation for 30 minutes, and
evaluates five frozen agents on 64 common test seeds. The extra time is reserved
for profiling and evaluation; subprocess deadlines bound the overall pilot.

Validation uses seeds 910001–910016; final testing uses 10001–10064. New-model and
ablation comparisons at 30 minutes isolate the imagination contribution at equal
wall-clock budgets. Comparison with the existing PPO is a practical score
comparison; its historical training cost is reported separately when available.
One training seed cannot establish robustness across initializations.

`experiment.json` records phases, immutable model hashes, device measurements,
score comparisons and whether the target was met: at least 50% higher mean score,
a positive 95% paired-bootstrap interval, and all 64 uncensored pairs. Missing or
censored evaluation stays inconclusive. Forecast metrics in validation and
`forecasts.jsonl` evaluate predictions before conditioning on their real outcomes;
their constant-predictor references are not evidence of policy improvement.


## Durable runs and compatibility

`commit.json` is the authority for a training run. It points to immutable checkpoint bytes with
a SHA-256 digest and records committed log prefixes. A checkpoint includes model, optimizer,
configuration, RNG, tick accounting and validation state. Resume verifies that state and the
committed logs before changing run metadata. Uncommitted JSONL tails and episode files are
preserved under `incomplete/` before recovery. Strict JSONL readers reject corrupt complete
records; partial final records require an explicit opt-in.

Retention keeps the initial checkpoint, the current checkpoint, the configured recent set and
protected validation winners. Increasing an episode horizon invalidates prior calibration and
best-model selection while preserving the old winner. Other learning-configuration changes
require a new run. Evaluation loads immutable bytes once and rejects duplicate seeds.

Current versions are simulation rules 2, native API 2, public observation 2, feature schema 2,
run/checkpoint 2, model architectures 7 (PPO) and 8 (world model), and desktop save header
`minimetro-session-v2`. The socket and episode replay envelopes remain version 1.

Rules 2 use 20-second days, individual passenger service and decoded London schedules.
Existing v2 desktop saves migrate their calendar progress once (20/12), preserving passengers,
RNG, geometry, accrued waiting, pressure and rolling stock. New stops persist their phase,
reservation and remaining service time. Existing saved geography remains intact; new London
sessions use the recovered Thames. Corrupt or incompatible files remain protected until the
player explicitly archives them through recovery.

Agent observations, native builds, checkpoint metadata and evaluation manifests identify the
rules version. Resuming training across rule versions requires a new run. Older policy weights
remain loadable, with value calibration invalidated. Historical regression fixtures remain
unchanged; the active reference is `native-regression-rules-v2.json.gz`.
See [the fidelity audit](artifacts/fidelity-audit-2026-11-14/AUDITORIA.md) for evidence and the
per-item implementation checklist.

The complete earlier implementation is preserved by tag `archive/pre-refactor-20261101`
(commit `c56a181ed18d3224d562e5df8558a8ffea7ddee6`). See `archive/manifest.json` for retired hybrid,
PQN, joint-actor, one-option and experiment entrypoints. Use a separate checkout of that tag to
reproduce those runs.

Native simulation checkpoints are owner-bound, invalidated by reset and explicitly released
with `release`; at most 64 outstanding checkpoints per world are retained.

## Verification

```sh
cargo fmt --all --check
cargo clippy --workspace --locked --all-targets -- -D warnings
cargo test --workspace --exclude minimetro-native --locked --lib --tests
cargo test --workspace --exclude minimetro-native --locked --doc
uv run --no-sync ruff check python/minimetro_agent
uv run --no-sync ruff format --check python/minimetro_agent
uv run --no-sync mypy
python scripts/check_architecture.py
python scripts/check_native_dependencies.py
uv run --no-sync pytest -q
python -B -m unittest discover -s scripts -p 'test_*.py'
uv run --no-sync python scripts/agent_smoke.py
```

CI builds the native extension and runs these bounded checks. Mypy currently covers shared
contracts, model/training configuration and prepared-feature storage. The native extension is
tested through pytest, including frozen simulator regression fixtures and buffer lifetimes.
The smoke script exercises real-engine collection, a PPO update, resume and evaluation; it is
not a learning-quality benchmark.

For graphical checks on Linux with Xvfb and Mesa/Vulkan installed:

```sh
cargo build --locked --example runner
python scripts/graphics_smoke.py --no-build photo_smoke
python scripts/test_campaign.py --profile short
```

The campaign runs every scenario through the same runner binary, writes isolated artifacts and
preserves failure logs. Long training, statistical performance comparisons and the full nightly
graphical campaign are separate from the fast CI lane.
