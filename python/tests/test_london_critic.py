import numpy as np
from minimetro_agent.engine.native import native_module


def test_training_entities_preserve_the_public_observation_and_follow_slot_order():
    batch = native_module().SimBatch([6501241, 6501242], 2, "London")
    try:
        public = batch.observe_objects(controls=True)
        rows = batch.training_entities()
        assert len(rows) == 2 and rows[0] != rows[1]
        assert public == batch.observe_objects(controls=True)
        for city, cells in zip(public, rows, strict=True):
            stations = np.asarray(cells)
            assert stations.shape[1] == 48 and np.isfinite(stations).all()
            assert stations[:, 0].sum() >= len(city["stations"])
            assert np.all(stations[:, 1] == 0)
        ids = [s["id"] for s in public[1]["stations"]]
        edit = {"actions": [dict(type="set_line", line=0, stops=ids[:2], closed=False)]}
        batch.step_active([1], [edit], [1], controls=True, events=True)
        first, second = batch.training_entities()
        assert first == rows[0]
        assert any(row[1] and row[24] for row in second)
    finally:
        batch.close()
