"""From the repository root, run python3 docs/experiments/london-attention-mask-v6/replay.py."""
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

root = Path(__file__).resolve().parents[3]
here = Path(__file__).resolve().parent
program = root / "target/release/examples/london_audit"
manifest = json.loads((here / "protocol.json").read_text())
models = {
    "base": "london-attention-1000-v6.pt",
    "mask": "london-attention-ppo120-public-mask-v6.pt",
}
for arm, name in models.items():
    if hashlib.sha256((root / "models" / name).read_bytes()).hexdigest() != manifest["checkpoints"][arm]["sha256"]:
        raise ValueError(f"wrong {arm} checkpoint")
rows = [json.loads(line) for line in (here / "episodes.jsonl").read_text().splitlines()]
expected = {(seed, arm) for seed in manifest["seeds"] for arm in ("base", "mask")}
if len(rows) != len(expected) or {(r["seed"], r["actor"]) for r in rows} != expected:
    raise ValueError("missing or duplicate seed or actor")
reports = []
for row in rows:
    raw = gzip.decompress((here / "transcripts" / row["transcript"]).read_bytes())
    if hashlib.sha256(raw).hexdigest() != row["transcript_sha256"]:
        raise ValueError("transcript digest differs")
    result = subprocess.run([program], input=raw, capture_output=True, check=True)
    audit = json.loads(result.stdout)
    keys = ("seed", "score", "decisions", "ticks", "terminal")
    if any(audit[k] != row[k] for k in keys) or not audit["terminal"]:
        raise ValueError("episode does not match audit")
    if audit["rules_version"] != 6 or audit["delivered"] != audit["score"]:
        raise ValueError("wrong rules or score")
    # The native verifier exits unsuccessfully for any violated invariant.
    reports.append({"actor": row["actor"], "transcript_sha256": row["transcript_sha256"], **audit})
result = {
    "auditor_sha256": hashlib.sha256(program.read_bytes()).hexdigest(),
    "means": {arm: statistics.mean(r["score"] for r in reports if r["actor"] == arm)
              for arm in ("base", "mask")},
    "total_ticks": sum(r["ticks"] for r in reports),
    "total_boardings": sum(r["boarded"] for r in reports),
    "episodes": reports,
}
print(json.dumps(result, indent=2))
