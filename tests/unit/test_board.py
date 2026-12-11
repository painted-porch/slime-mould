"""
Unit tests for the tube network on a board, with a fake kernel (no server).
"""

import numpy as np
import pytest
from fake_kernel import FakeKernel

from slime_mould.board import BoardError, LinkBoard, encode_city, encode_world, subject
from slime_mould.board_rounds import BoardRounds, RuleBrain, in_memory_rounds
from slime_mould.networks import delaunay_pairs
from slime_mould.tero import TeroNetwork, TeroParams

pytestmark = pytest.mark.unit

#: Five cities: a square and its centre, linked by their Delaunay triangulation.
CITIES = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0], [2.0, 1.5]])


def board(kernel: FakeKernel) -> LinkBoard:
    """A board session on the fake kernel, whose clock marks each round's start."""
    return LinkBoard(kernel, "p1", clock=lambda: str(kernel.clock + 1))


def network(seed: int = 4) -> TeroNetwork:
    """The five cities' tube network at the typical setting."""
    edges = np.array(delaunay_pairs(CITIES))
    return TeroNetwork(CITIES, edges, list(range(5)), [1.0] * 5, TeroParams(1.8, 2.0), np.random.default_rng(seed))


def rounds_on_board(kernel: FakeKernel, net: TeroNetwork) -> BoardRounds:
    """Register the world and five cities and return their rounds."""
    world = board(kernel)
    world.register("world", "world")
    cities = []
    for c in range(5):
        b = board(kernel)
        b.register(f"city-{c:02d}", "city")
        cities.append(b)
    return BoardRounds(net, world, cities, RuleBrain(20.0), workers=3)


class TestMarks:
    """Test suite for the marks' text."""

    def test_subject_orders_the_cities(self) -> None:
        """A tube is the same subject whichever way it is named."""
        assert subject((17, 3)) == subject((3, 17)) == "link.3.17"

    def test_numbers_round_trip_exactly(self) -> None:
        """A conductivity written to the board reads back as the same float."""
        kernel = FakeKernel()
        b = board(kernel)
        b.register("world", "world")
        b.register("city-03", "city")
        since = b.mark_round()
        value = 0.1 + 0.2
        b.post_world("world", 1, (3, 17), value, 1 / 3, 2 / 7)
        b.post_city("city-03", 1, 3, (3, 17), value / 3)
        reading = b.read(since, 1)[(3, 17)]
        assert (reading.conductivity, reading.signal, reading.flow, reading.cities) == (value, 1 / 3, 2 / 7,
                                                                                         {3: value / 3})

    def test_marks_say_what_they_are(self) -> None:
        """The marks read plainly."""
        assert (encode_world(2, 0.5, 0.25, 1.0), encode_city(2, 4, 0.5)) == (
            "round 2: conductivity 0.5, growth signal 0.25, mean flow 1.0", "round 2: city 4 sets conductivity 0.5")

    def test_unreadable_mark_is_refused(self) -> None:
        """A mark on a tube's subject that is not a world or city mark raises."""
        kernel = FakeKernel()
        b = board(kernel)
        b.register("world", "world")
        since = b.mark_round()
        kernel.call_tool("give_opinion", {"agent_id": "world", "subject": "link.0.1", "what": "hello"})
        with pytest.raises(BoardError):
            b.read(since, 1)

    def test_old_round_marks_are_not_counted(self) -> None:
        """A mark naming another round, posted after the round began, trips the count check."""
        kernel = FakeKernel()
        b = board(kernel)
        b.register("world", "world")
        since = b.mark_round()
        b.post_world("world", 1, (0, 1), 0.5, 0.5, 0.5)
        with pytest.raises(BoardError):
            b.read(since, 2)


class TestBoardRounds:
    """Test suite for the rounds through the board."""

    def test_board_rounds_equal_memory_rounds_exactly(self) -> None:
        """Three rule rounds through the board give bit for bit the conductivities of three rounds in memory."""
        kernel = FakeKernel()
        on_board = rounds_on_board(kernel, network())
        for r in range(1, 4):
            on_board.play_round(r)
        on_board.close()
        expected = in_memory_rounds(network(), 3, 20.0)[-1]
        assert on_board.net.conductivity.tolist() == expected.tolist()

    def test_each_tube_gets_three_marks_a_round(self) -> None:
        """Every round, every tube gets the world's mark and one from each of its two cities."""
        kernel = FakeKernel()
        on_board = rounds_on_board(kernel, network())
        on_board.play_round(1)
        on_board.close()
        per_subject: dict[str, int] = {}
        for o in kernel.opinions:
            per_subject[o["subject"]] = per_subject.get(o["subject"], 0) + 1
        assert set(per_subject.values()) == {3}

    def test_cities_agree_under_the_rule(self) -> None:
        """Under the rule both cities of a tube choose the same conductivity."""
        kernel = FakeKernel()
        on_board = rounds_on_board(kernel, network())
        record = on_board.play_round(1)
        on_board.close()
        assert record["largest_disagreement"] == 0.0
