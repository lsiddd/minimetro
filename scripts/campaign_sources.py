"""Resume expensive simulation stages only when all their source inputs match."""
import hashlib
import json
from pathlib import Path
import re


def simulation_sources(project):
    paths = [Path(name) for name in ("Cargo.lock", "Cargo.toml", "rust-toolchain.toml",
             "tests/support/campaign.rs", "examples/simulation_campaign.rs")]
    paths += sorted(path.relative_to(project) for path in (project / "src").rglob("*.rs"))
    paths += sorted(path.relative_to(project) for path in (project / "crates").rglob("*.rs"))
    paths += sorted(path.relative_to(project) for path in (project / "crates").rglob("Cargo.toml"))
    return {str(path): hashlib.sha256((project / path).read_bytes()).hexdigest() for path in paths}


def simulation_directory(directory, seed):
    standard = directory / f"simulation-{seed}"
    return standard if standard.is_dir() else directory / str(seed)


def simulation_log(directory, seed):
    standard = directory / f"simulation-{seed}.log"
    return standard if standard.is_file() else directory / f"{seed}.log"


def completed_simulation(project, directory, seed, steps):
    expected = simulation_sources(project)
    actual = json.loads((directory / "sources.json").read_text())
    changed = sorted(path for path in expected.keys() | actual.keys() if expected.get(path) != actual.get(path))
    if changed:
        raise ValueError("Completed simulations have different sources: " + ", ".join(changed))
    entry = json.loads((directory / f"{seed}.json").read_text())
    if not entry.get("success") or entry.get("seed") != seed or entry.get("steps") != steps:
        raise ValueError(f"No successful {steps}-update campaign for seed {seed} in {directory}")
    report = (simulation_directory(directory, seed) / "report.ron").read_text()
    recorded = {key: int(value) for key, value in re.findall(r"^    (seed|updates): (\d+),$", report, re.MULTILINE)}
    if recorded.get("seed") != seed or recorded.get("updates", 0) < steps:
        raise ValueError(f"Incomplete report for seed {seed}")
    return entry
