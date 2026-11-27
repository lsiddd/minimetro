# Architecture

Mini Metro runs the same deterministic rules in a Bevy desktop game and in headless
simulations controlled by Python. The root Cargo workspace pins their dependencies and
simulation rules together.

## Workspace

Arrows below point from a consumer to its dependency.

```text
mini-metro (desktop) ──► metro-sim ──► metro-core
     └──────────────────────────────► metro-core
minimetro-native (PyO3) ──► metro-sim
```

| Location | Responsibility |
| --- | --- |
| `crates/metro-core/src/game/` | ECS state and fixed-step rules, route and fleet commands, passenger events, deterministic identities and simulation snapshots |
| `crates/metro-sim/src/application/` | Session actions, observations, scenarios and stepping a headless world |
| `src/application/composition.rs` | Desktop plugin assembly |
| `src/presentation/input_schedule.rs` | Update ordering for input, camera and HUD systems, and their relationship to fleet and route commands |
| `src/presentation/` | Pointer and keyboard input, camera, screens, drawing and media capture |
| `src/platform/` | Desktop preferences, saved sessions, agent sockets, playback and exported media |
| `bindings/python/src/` | Native Python API, active batch dispatch, per-thread ownership of worlds and public planning features |
| `python/minimetro_agent/` | CLI, features, policies, learning algorithms, episode orchestration, run artifacts and dashboard |
| `tests/`, `src/game_integration/`, `crates/metro-sim/tests/`, `python/tests/` | Public contracts, simulation regressions, desktop integration and agent tests |
| `examples/runner.rs`, `scripts/` | Seeded campaigns, platform-specific smoke tests and CI checks |

## A route edit

1. Desktop input hit-tests the displayed HUD before rebuilding it. On the map it builds
   a draft. The network validates the stop sequence, the number of
   lines sharing a connection and the game mode. The tunnel budget checks the proposed
   geometry and accounts for trains still occupying the former track.
2. An agent submits an `ActionPlan` through the command API. The core stages actions
   in order and publishes the edits once the whole plan succeeds. The existing
   `game::commands` functions expose the same validation used for pointer previews.
3. Fixed updates advance trains and passenger service. For operations due together,
   the service system orders unloading, transfers and boarding, with train and unit
   identifiers breaking ties. A forecast for a withdrawing train contributes to the
   time at which its old lane becomes available.
4. Presentation reads the updated world. The headless host exposes a public observation.
   Both hosts use `metro_sim::configure_seed` to initialize the city generator, passenger
   demand, weekly progress and session seed.

## Planning pause

The map remains editable when the clock is paused. Tracks, station queues and direction
markers use the same sharp world pass as normal play. Session actions sit along the
bottom edge. Stock and line selectors keep their play positions, and secondary actions
wrap across the top on small screens. Drawing and pointer hit tests use the same
logical-pixel anchors and button dimensions.

## A training decision

1. `runtime` obtains public observations through `engine.native`. PyO3 dispatches
   active slots to Rust threads. Each thread owns and drops its Bevy worlds. A scenario
   replacement is staged on every owning thread before the batch publishes new worlds
   and invalidates earlier checkpoints.
2. `features` prepares public inputs and `policy` chooses a plan. Recurrent learners
   update from transitions. CEM keeps weights fixed throughout each game and ranks
   candidates by their scores at game over or a shared simulation horizon. All candidates
   see the same city seeds within a generation. The desktop service uses the same public
   action catalog and option state. The runtime controls decision budgets, training,
   evaluation and resume. Real-time evaluation and the desktop share the same
   public-structure comparison for asynchronous responses. Both report whether the
   previous proposal was applied, refused by the game or discarded in transit.
   Real-time evaluation joins its inference worker before releasing the engine.
3. Individual and batched accelerated collection share the episode loop in
   `runtime.collection` and use `runtime.episode_records` to construct records. Individual
   collection records the live observation. Batched collection uses the retained training
   observation when available and includes decision latency. Real-time evaluation uses its
   own timing and record format.
4. `artifacts.store` appends JSONL and publishes run metadata. `artifacts.checkpoints`
   publishes immutable checkpoint bytes, their digest and committed log prefixes in
   `commit.json`. Resume verifies this authority before recovering a run.

## Dependency rules and verification

Desktop devices and file paths belong to the desktop crate. The headless host depends on
core rules. The native binding depends on the headless host. In Python, `runtime`
coordinates the engine, policy, learning and artifacts. The shared data contracts are
at the bottom of the Python dependency graph.

`scripts/check_architecture.py` checks static module references and Python imports.
`scripts/check_native_dependencies.py` checks the resolved Cargo graph for desktop
dependencies in the binding. The verification commands and Linux graphics and audio
requirements are listed in the [README](README.md#verification).

The ownership decisions are recorded in [Route validation](docs/adr/0001-route-validation.md)
and [Local storage](docs/adr/0002-local-storage.md).
