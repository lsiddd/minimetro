# Mini Metro

A Rust/Bevy metro simulation with a desktop application and a local recurrent PPO agent.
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

Install the optional dashboard with `uv sync --frozen --extra dev --extra dashboard`, then use
`minimetro-agent start` or `minimetro-agent dashboard`. The CLI and Python API resolve the same
`TrainConfig`; use `--print-config` to inspect defaults or the configuration of a resumed run.
`scripts/experiment.py` exposes the same train/evaluate/compare/benchmark commands.

## Training and public information

The supported model is architecture 7: recurrent PPO with a hierarchical family/object/plan
actor and causal memory of the previous observation and complete action. Rewards are raw
passenger score, with gamma fixed to 1. The default entropy coefficient remains 0.005.
The selected-group likelihood optimization runs only when that coefficient is explicitly zero.
Tests compare likelihoods, gradients, full optimizer updates, Adam moments, RNG and KL stopping
against full-support scoring. This is a numerical-equivalence check, not evidence of better
policy quality or a measured training speedup.

Observations preserve visible passenger FIFO order separately from unordered overflow counts,
Shinkansen attributes and public resource stock. Unknown stops break adjacency instead of
creating fictitious track segments. Public geometry participates in the revision used to reject
stale decisions. Policy inputs contain only public fields, and cached feature inputs are frozen.
Preparation caches have byte and entry limits; learned recurrent prefixes are invalidated by an
explicit parameter version after updates.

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

Current versions are native API 2, public observation 2, feature schema 2, run/checkpoint 2,
model architecture 7 and desktop save header `minimetro-session-v2`. The socket envelope and
episode replay envelope remain version 1; they are independent protocols. Legacy checkpoints
and saves are rejected explicitly; existing artifacts are not migrated or overwritten.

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
