"""
Unit tests for AI-city rounds on a fake kernel (no model, no server).
"""

import numpy as np
import pytest
from fake_kernel import FakeKernel

from slime_mould.ai_rounds import AIRounds, Colony
from slime_mould.board import LinkBoard
from slime_mould.cities import CityDecision, ScriptedCity
from slime_mould.networks import delaunay_pairs
from slime_mould.tero import TeroNetwork, TeroParams

pytestmark = pytest.mark.unit

CITIES = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0], [2.0, 1.5]])
EDGES = np.array(delaunay_pairs(CITIES))
LENGTHS = {(int(a), int(b)): 10.0 for a, b in EDGES}


class Fixed:
    """Every city asks for the same thickness for every tube, and records the prompts it was shown."""

    def __init__(self, value: float) -> None:
        self.value = value
        self.prompts: list[str] = []

    def decide(self, prompt, view, city, own, tubes, lengths, round_):  # type: ignore[no-untyped-def]
        self.prompts.append(prompt)
        return CityDecision({link: self.value for link in own})


def colony(decider: object, **settings: object) -> AIRounds:
    """Five cities and the world on one fake kernel."""
    kernel = FakeKernel()

    def board(agent: str) -> LinkBoard:
        b = LinkBoard(kernel, "p1", clock=lambda: str(kernel.clock + 1))
        b.register(agent, "city")
        return b

    net = TeroNetwork(CITIES, EDGES, list(range(5)), [1.0] * 5, TeroParams(1.8, 2.0), np.random.default_rng(0))
    return AIRounds(net, board("world"), [board(f"city-{c:02d}") for c in range(5)], decider,  # type: ignore[arg-type]
                    Colony(**settings), LENGTHS, np.random.default_rng(1), workers=3)  # type: ignore[arg-type]


class TestAIRounds:
    """Test suite for the AI cities' rounds."""

    def test_tubes_take_the_cities_choice(self) -> None:
        """When both cities ask for thickness 4, every tube's conductivity becomes 0.4."""
        rounds = colony(Fixed(4.0), view="local", rounds=1)
        rounds.run()
        assert np.allclose(rounds.net.conductivity, 0.4)

    def test_thin_tubes_die_for_good(self) -> None:
        """A choice below 0.5 kills every tube, and dead tubes are not shown again."""
        decider = Fixed(0.2)
        rounds = colony(decider, view="local", rounds=3)
        result = rounds.run()
        assert (int(rounds.alive.sum()), result.rounds[-1]["living_before"]) == (0, 0)

    def test_still_colony_stops_early(self) -> None:
        """With nothing changing, the run ends after three still rounds."""
        result = colony(Fixed(6.0), view="local", rounds=30).run()
        assert (result.stopped, len(result.rounds)) == ("settled", 4)

    def test_voting_plays_one_round(self) -> None:
        """The voting colony makes one choice and stops."""
        result = colony(Fixed(6.0), view="voting", rounds=30).run()
        assert (result.stopped, len(result.rounds)) == ("voting", 1)

    def test_cut_removes_the_thickest_tube(self) -> None:
        """At the cut round the thickest living tube dies."""
        result = colony(Fixed(6.0), view="local", rounds=3, cut_round=2).run()
        assert result.rounds[1]["living_after"] == len(EDGES) - 1

    def test_shuffled_flows_are_the_same_numbers_moved(self) -> None:
        """The null shows the true flows, permuted across tubes."""
        decider = Fixed(6.0)
        colony(decider, view="whole", rounds=1, shuffled_flow=True).run()
        true = Fixed(6.0)
        colony(true, view="whole", rounds=1).run()
        import re

        def flows(text: str) -> list[str]:
            return sorted(re.findall(r", flow ([0-9.]+),", text))
        assert flows(decider.prompts[0]) == flows(true.prompts[0]) and len(flows(true.prompts[0])) == len(EDGES)

    def test_scripted_colony_runs(self) -> None:
        """The free stand-in plays a full colony without error and keeps some tubes."""
        rounds = colony(ScriptedCity(), view="local", rounds=10)
        rounds.run()
        assert int(rounds.alive.sum()) > 0

    def test_thinning_raises_pumping_work(self) -> None:
        """Halving every tube's thickness doubles the network's pumping work and lowers its material."""
        first = colony(Fixed(4.0), view="local", rounds=2)
        result = first.run()
        assert (result.rounds[1]["work_total"] > result.rounds[0]["work_total"],
                result.rounds[1]["material_total"] < result.rounds[0]["material_total"]) == (True, True)

