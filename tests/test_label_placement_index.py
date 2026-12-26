"""Behavior checks for the broad phase shared by greedy and optimal placement."""
import math
import random
from types import SimpleNamespace

from forge3d import label_plan as lp


def test_index_matches_ordered_linear_scan():
    randomizer = random.Random(934)
    boxes = [
        None, (), (0, 0, math.nan, 3), (0, 0, 0, 0),
        (64, 64, 0, 0), (-64, -64, 0, 0), (64, 64, 128, 128),
        (63.5, 63.5, 128, 192), (-math.inf, 0, 2, math.inf),
        (-1e300, -1e300, 1e300, 1e300), (1e300, 0, 1e300, 1),
    ]
    for _ in range(120):
        x, y = (randomizer.uniform(-512, 512) for _ in range(2))
        boxes.append((x, y, x + randomizer.uniform(-200, 200), y + randomizer.uniform(-60, 60)))

    index = lp._PlacementIndex()
    labels = [SimpleNamespace(label_id=i, screen_bounds=box) for i, box in enumerate(boxes)]
    for label in labels:
        index.add(label)
    for box in boxes:
        expected = [label for label in labels if lp._rects_intersect(box, label.screen_bounds)]
        assert list(index.intersections(box)) == expected


def _point(name, x, priority, width=16):
    return {
        "id": name, "text": name,
        "geometry": {"type": "Point", "coordinates": (x, 50.0, 0.0)},
        "label_size": (width, 12.0),
        "candidate_policy": {"offset_px": 0.0, "radial_count": 0},
        "priority": priority,
    }


def _compile(mode):
    # The left cell is visited first, but the right label has higher priority.
    return lp.LabelPlan.compile(
        labels=[_point("left", 48, 4), _point("right", 96, 7), _point("wide", 72, 1, 80)],
        camera={}, viewport=(180, 100), seed=4, declutter=mode,
    )


def test_greedy_first_blocker_follows_priority_order():
    plan = _compile("greedy")
    assert len(plan.rejected) == 1
    assert plan.rejected[0].label_id == "wide"
    assert plan.rejected[0].details["collides_with"] == "right"


def test_optimal_rejection_uses_best_blocker_across_cells(monkeypatch):
    def solver(rows, **kwargs):
        # Keep the two narrow labels, independent of input ordering.
        winners = [(label, candidate) for label, candidate, bounds, _, _ in rows
                   if candidate == 0 and bounds[2] - bounds[0] < 30]
        return winners, 0.0, SimpleNamespace(records=lambda: [])

    monkeypatch.setattr(lp, "_native_declutter_optimal", lambda: solver)
    plan = _compile("optimal")
    assert len(plan.rejected) == 1
    assert plan.rejected[0].label_id == "wide"
    assert plan.rejected[0].details["collides_with"] == "right"


def test_small_winner_set_defers_bucket_build_and_keeps_order(monkeypatch):
    index = lp._PlacementIndex()
    cells = index._cells
    bucket_calls = []

    def track(bounds):
        bucket_calls.append(bounds)
        return cells(bounds)

    monkeypatch.setattr(index, "_cells", track)
    labels = [
        SimpleNamespace(label_id=i, screen_bounds=(32, 0, 64, 32))
        for i in range(index._LINEAR_LIMIT + 1)
    ]
    touching = (64, 0, 96, 32)
    for label in labels[:-1]:
        index.add(label)
    assert list(index.intersections(touching)) == labels[:-1]
    assert bucket_calls == []

    index.add(labels[-1])
    assert len(bucket_calls) == len(labels)
    assert list(index.intersections(touching)) == labels
