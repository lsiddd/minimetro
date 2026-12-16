"""Verifica o histórico de cada trecho nos eventos de embarque das partidas arquivadas."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def records(seed, kind):
    with gzip.open(HERE / f"seed{seed}.{kind}.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def verify(seed):
    decisions = records(seed, "episode")
    header = next(decisions)
    if (header["rules_version"], header["seed"]) != (5, seed):
        raise ValueError("Cabeçalho de replay inesperado")
    current = next(decisions)
    revision = 0
    stops = [[] for _ in range(7)]
    closed = [False] * 7
    generation = [0] * 7
    edges = [{} for _ in range(7)]
    counts = Counter()

    def apply(row):
        nonlocal revision
        if not row["outcomes"]["accepted"]:
            return
        for action in row["plan"]["actions"]:
            if action["type"] != "set_line":
                continue
            i, new, loop = action["line"], action["stops"], action["closed"]
            if new == stops[i] and loop == closed[i]:
                continue
            revision += 1
            pairs = list(zip(new, new[1:]))
            if loop and new:
                pairs.append((new[-1], new[0]))
            pairs = [tuple(sorted(pair)) for pair in pairs]
            edges[i] = {pair: edges[i].get(pair, revision) for pair in pairs}
            if stops[i] and not set(stops[i]).intersection(new):
                generation[i] = revision
            stops[i], closed[i] = new, loop

    for event in records(seed, "events"):
        (
            tick,
            _,
            kind,
            i,
            _,
            station,
            leg,
            route,
            loop,
            adjacency,
            at_origin,
            retiring,
            track_revision,
            line_start,
            serves,
        ) = event
        while current["type"] == "decision" and current["tick"] < tick:
            apply(current)
            current = next(decisions)
        if (stops[i], closed[i], generation[i]) != (route, loop, line_start):
            raise ValueError(f"Histórico da linha {i} difere do simulador no tick {tick}")
        key = tuple(sorted(leg)) if leg else None
        born = edges[i].get(key)
        fresh = (
            born is not None
            and track_revision is not None
            and track_revision >= max(born, generation[i])
        )
        if (born is not None) != adjacency or fresh != serves:
            raise ValueError(f"O estado do trilho difere do histórico no tick {tick}")
        counts[kind] += 1
        if kind == "boarded":
            if (
                not fresh
                or born != track_revision
                or not leg
                or leg[0] != station
                or not at_origin
                or retiring
            ):
                raise ValueError(f"Embarque inválido na linha {i}, tick {tick}")
    while current["type"] != "result":
        current = next(decisions)
    if current["score"] != counts["delivered"] or not current["terminal"] or not counts["boarded"]:
        raise ValueError("O placar e os eventos não conferem")
    return dict(
        seed=seed,
        tick=current["tick"],
        score=current["score"],
        valid_boardings=counts["boarded"],
        transfers=counts["transferred"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="*", type=int, default=[42, 43])
    for seed in parser.parse_args().seeds:
        print(json.dumps(verify(seed), ensure_ascii=False))
