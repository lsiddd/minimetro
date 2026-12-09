# London v6 river geometry timing

The frozen public-mask attention policy repeatedly asks whether a proposed track crosses the Thames. The tunnel query now prepares river triangles once and tests four at a time on NEON or SSE2 targets. It uses the scalar winding tests, inclusive edge tolerances and island exclusion. Other targets retain the scalar containment test.

## Measurement

Each row summarizes four pairs of fresh Python processes on an Apple M1. Each process ran the same two cities once, in chronological order. The order of the binaries alternated between pairs. The measure is CPU seconds per process, excluding interpreter startup. These are medians and depend on hardware and workload.

| Workload | Scalar | Four triangles at a time | CPU reduction |
| --- | ---: | ---: | ---: |
| Frozen neural agent playing both games to termination | 15.108 s | 11.871 s | 21.4% |
| Replaying all ordered geometry queries for both games | 6.733 s | 3.639 s | 46.0% |

Both workloads used less CPU in every pair. Two additional full-game pairs compared the candidate directly with the previously installed extension and also favored the candidate in both pairs (median 15.462 s to 12.905 s). The mask fixture covers 1,093 decisions that issued geometry queries. All 19,010 route proposals produced the same ordered lists of 16,350 permitted choices. The two complete episodes also matched at every public command, acceptance, clock tick and score in the recorded transcript digest.

| Diagnostic seed | Deliveries | Final tick | Agent decisions |
| ---: | ---: | ---: | ---: |
| 830219 | 1,246 | 55,994 | 560 |
| 830220 | 1,224 | 55,942 | 560 |

All 165 Rust core tests passed. Boundary cases cover the scalar area cutoff, points on both sides of the inclusive edge thresholds, clockwise and counterclockwise triangles, padded SIMD lanes and points one representable coordinate away from actual river vertices. The twelve independent crossing traces reproduced all 5,146 public observations and command outcomes. This experiment measures CPU savings. It provides no evidence of a policy score improvement.

Two other candidates were discarded. Special-casing short route previews increased median CPU time across complete games by 1.9%. Caching corridor overlaps saved 2.4% on the geometry sequence but increased full-game CPU time by 2.7%. Raw pairs, binary hashes and per-game transcript digests are in [result.json](result.json).

## Reproduction

From the repository root, build release Python extensions from this change and its parent with the same locked dependencies, toolchain and flags. Keep each extension in its own directory. Run the following in a project Python environment with PyTorch. Set `EXTENSION` to a single extension file, then repeat with the other build.

```sh
export PYTHONPATH="$PWD/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/benchmark_london_river.py games "$EXTENSION"
python scripts/benchmark_london_river.py mask "$EXTENSION"
python scripts/verify_london_public_mask.py docs/experiments/london-river-simd-v6
cargo test --release --locked -p metro-core --lib
cargo build --release --locked -p metro-sim --example london_public
python scripts/verify_london_crossings.py target/release/examples/london_public
python scripts/verify_london_crossings.py target/release/examples/london_public --occupied
```

The benchmarking script selects the supplied binary and checks the fixture digest or entire episode transcript. The public-mask verification script independently compares individual ordered index lists using the installed extension. Fixture parsing is outside the mask timer. The games timer includes checkpoint loading, inference, simulation, legality checks and command hashing.
