"""Seating the model and its opponents at tables of any size."""

from tmbot.play import seatings


def test_the_model_takes_every_seat_once():
    model, other = object(), object()
    tables = seatings(3, "stdio", model, other)
    assert [seats for seats, _, _ in tables] == [["stdio"] * 3] * 3
    assert [seat for _, _, seat in tables] == [0, 1, 2]
    for _, policies, seat in tables:
        assert policies[seat] is model
        assert [policies[s] for s in range(3) if s != seat] == [other, other]


def test_harness_opponents_need_no_python_policy():
    model = object()
    tables = seatings(2, "heuristic", model, None)
    assert [seats for seats, _, _ in tables] == [["stdio", "heuristic"], ["heuristic", "stdio"]]
    assert [policies for _, policies, _ in tables] == [{0: model}, {1: model}]
