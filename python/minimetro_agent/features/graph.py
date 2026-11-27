"""Weight-independent public graph representation."""

from minimetro_agent.contracts import CITIES
from minimetro_agent.features.actions import UPGRADE_TYPES, adjacent_stops

SHAPES = (
    "circle",
    "triangle",
    "square",
    "pentagon",
    "star",
    "diamond",
    "cross",
    "wedge",
    "egg",
    "gem",
)
# London/Normal, the original training environment, is the reference category.
OTHER_CITIES = tuple(city for city in CITIES if city != "London")
OTHER_MODES = ("Endless", "Extreme", "Creative")
FEATURE_SCHEMA = 3
VISIBLE_QUEUE_LIMIT = 24
TOKEN_DIM = 40 + VISIBLE_QUEUE_LIMIT * len(SHAPES) + len(SHAPES) + 2
EDGE_DIM = 8


def queue_shapes(values):
    result = []
    for value in values or []:
        if isinstance(value, list):
            result.extend(queue_shapes(value))
        elif isinstance(value, dict):
            result.append(str(value.get("destination", value.get("shape", "circle"))).lower())
        else:
            result.append(str(value).lower())
    return result


def encode_objects(observation):
    rows: list[list[float]] = []
    identities, edges = {}, []

    def node(identity, kind, x=0.0, y=0.0):
        row = [0.0] * TOKEN_DIM
        row[kind] = 1.0
        row[4:6] = [float(x) / 1000, float(y) / 1000]
        identities[identity] = len(rows)
        rows.append(row)
        return row

    def edge(source, target, kind, order=0.0):
        features = [0.0] * EDGE_DIM
        features[kind] = 1.0
        features[5] = order
        edges.append((source, target, features))

    for station in sorted(observation.get("stations", []), key=lambda value: value["id"]):
        row = node(("station", station["id"]), 0, station["x"], station["y"])
        shape = str(station.get("shape", "circle")).lower()
        if shape in SHAPES:
            row[6 + SHAPES.index(shape)] = 1.0
        shapes = queue_shapes(station.get("queue", []))
        for index, target in enumerate(SHAPES):
            row[16 + index] = shapes.count(target) / 24
        row[26] = len(shapes) / 24
        row[27] = float(station.get("pressure", 0))
        row[28] = float(station.get("interchange", False))
        observed_visible = int(
            station.get("queue_visible_count", min(len(shapes), VISIBLE_QUEUE_LIMIT))
        )
        if not 0 <= observed_visible <= len(shapes):
            raise ValueError("invalid visible queue count")
        # Keep the established model layout: 24 positional slots, then counts
        # of additional *visible* glyphs. Native rules may show 31 at an interchange.
        visible = min(observed_visible, VISIBLE_QUEUE_LIMIT)
        for position, shape in enumerate(shapes[:visible]):
            if shape in SHAPES:
                row[40 + position * len(SHAPES) + SHAPES.index(shape)] = 1.0
        for index, shape in enumerate(SHAPES):
            row[40 + VISIBLE_QUEUE_LIMIT * len(SHAPES) + index] = shapes[visible:].count(shape) / 24

    for line in sorted(observation.get("lines", []), key=lambda value: value["index"]):
        row = node(("line", line["index"]), 1)
        row[29] = line["index"] / 7
        row[30] = len(line.get("stops", [])) / 32
        row[31] = float(line.get("closed", False))
    for train in sorted(observation.get("trains", []), key=lambda value: value["id"]):
        row = node(("train", train["id"]), 2, train.get("x", 0), train.get("y", 0))
        shapes = queue_shapes(train.get("passengers", []))
        for index, shape in enumerate(SHAPES):
            row[16 + index] = shapes.count(shape) / 24
        row[26] = len(shapes) / 24
        row[29] = train.get("line", 0) / 7
        row[32] = train.get("carriages", 0) / 4
        row[33] = float(train.get("angle", 0)) / 6.283185307
        row[-2] = float(train.get("shinkansen", False))
    global_row = node(("global", 0), 3)
    stock = observation.get("stock", {})
    global_row[26] = float(observation.get("score", 0)) / 1000
    global_row[27] = float(observation.get("elapsed_seconds", 0)) / 600
    for offset, name in enumerate(
        ("locomotives", "carriages", "tunnels", "interchanges", "unlocked_lines")
    ):
        global_row[29 + offset] = float(stock.get(name, 0)) / 8
    global_row[-1] = float(stock.get("shinkansens", 0)) / 8
    offers = [str(value).lower() for value in observation.get("upgrade_offers") or []]
    # The global token reuses station-only slots for city and mode.
    global_row[6:13] = [float(observation.get("map") == city) for city in OTHER_CITIES]
    global_row[16:19] = [float(observation.get("mode") == mode) for mode in OTHER_MODES]
    # Preserve the original four offer slots and the existing presence bit.
    for slot, name in zip((34, 35, 36, 37, 39, 40), UPGRADE_TYPES, strict=True):
        global_row[slot] = offers.count(name)
    global_row[38] = float(bool(offers))
    global_index = identities[("global", 0)]
    for index in range(len(rows)):
        edge(index, global_index, 0)
        edge(global_index, index, 0)
    for line in observation.get("lines", []):
        line_index = identities[("line", line["index"])]
        raw_stops = line.get("stops", [])
        for offset, station in enumerate(raw_stops):
            station_index = identities.get(("station", station))
            if station_index is not None:
                edge(station_index, line_index, 1, offset / max(1, len(raw_stops) - 1))
                edge(line_index, station_index, 1, offset / max(1, len(raw_stops) - 1))
        pairs = [
            (identities[("station", a)], identities[("station", b)])
            for a, b in adjacent_stops(raw_stops, line.get("closed", False))
            if ("station", a) in identities and ("station", b) in identities
        ]
        for first, second in pairs:
            edge(first, second, 2, 1.0)
            edge(second, first, 2, -1.0)
    for train in observation.get("trains", []):
        train_line = identities.get(("line", train.get("line")))
        if train_line is not None:
            train_index = identities[("train", train["id"])]
            edge(train_index, train_line, 3)
            edge(train_line, train_index, 3)
    return rows, identities, edges
