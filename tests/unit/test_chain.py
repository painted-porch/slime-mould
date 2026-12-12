"""
Unit tests for the chain task: candidate tubes that can be built again, flow only between joined food sources,
the stand-in letting a flowless tube go, the three views of the new places, and the independent builders.
"""

from typing import ClassVar

import numpy as np
import pytest
from fake_kernel import FakeKernel

from slime_mould.ai_rounds import AIRounds, Colony
from slime_mould.board import Link, LinkBoard, TubeReading
from slime_mould.chain import (
    CHAIN_TEXT,
    PLACES,
    ROUTE,
    ChainView,
    GamblerCity,
    route_complete,
)
from slime_mould.cities import CityDecision, ScriptedCity, system_prompt
from slime_mould.tero import TeroNetwork, TeroParams

pytestmark = pytest.mark.unit

# A line of four nodes: food at 0 and 3, empty places 1 and 2 between them, and food at 4 joined to 0.
LINE = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [0.0, 1.0]])
LINE_EDGES = np.array([[0, 1], [1, 2], [2, 3], [0, 4]])


def line(conductivity: list[float]) -> TeroNetwork:
    """The line network with the given conductivities, flow only between joined food sources."""
    net = TeroNetwork(LINE, LINE_EDGES, [0, 3, 4], [1.0, 1.0, 1.0], TeroParams(1.8, 2.0), np.random.default_rng(0))
    net.conductivity = np.array(conductivity, dtype=np.float64)
    net.connected_only = True
    return net


class TestConnectedFlow:
    """Flow is worked out only between food sources that built tubes join."""

    def test_unjoined_food_sends_no_flow(self) -> None:
        """With the middle tube unbuilt, the half-route 0-1 carries nothing."""
        _, flow, square = line([0.5, 0.0, 0.5, 0.5]).expected_all()
        assert (flow[0], square[0], flow[2]) == (0.0, 0.0, 0.0)

    def test_joined_food_sends_flow(self) -> None:
        """With every tube built, the route carries flow."""
        _, flow, _ = line([0.5, 0.5, 0.5, 0.5]).expected_all()
        assert flow[1] > 0.0

    def test_default_keeps_the_old_behaviour(self) -> None:
        """Without the setting, a part-built route still shows the leak's flow, as before."""
        net = line([0.5, 0.0, 0.5, 0.5])
        net.connected_only = False
        assert net.expected_all()[1][0] > 0.0


def five_city_colony(decider: object, regrow: frozenset[Link]) -> AIRounds:
    """Five cities in a ring, on a fake kernel."""
    kernel = FakeKernel()

    def board(agent: str) -> LinkBoard:
        b = LinkBoard(kernel, "p1", clock=lambda: str(kernel.clock + 1))
        b.register(agent, "city")
        return b

    points = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0], [2.0, 1.5]])
    edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3], [0, 4], [2, 4]])
    lengths = {(int(a), int(b)): 10.0 for a, b in edges}
    net = TeroNetwork(points, edges, list(range(5)), [1.0] * 5, TeroParams(1.8, 2.0), np.random.default_rng(0))
    return AIRounds(net, board("world"), [board(f"city-{c:02d}") for c in range(5)], decider,  # type: ignore[arg-type]
                    Colony(view="local", rounds=3, still_rounds=99, regrow=regrow), lengths,
                    np.random.default_rng(1), workers=3)


class Toggle:
    """Asks for 0 on tube 0-1 in round 1, and 4 on every tube after."""

    def decide(self, prompt, view, city, own, tubes, lengths, round_):  # type: ignore[no-untyped-def]
        return CityDecision({link: (0.0 if round_ == 1 and link == (0, 1) else 4.0) for link in own})


class TestRegrow:
    """A candidate tube that falls below 0.5 is unbuilt, not dead, and can be built again."""

    def test_candidate_tube_is_built_again(self) -> None:
        """Tube 0-1, let go in round 1, is back at 0.4 after round 2."""
        rounds = five_city_colony(Toggle(), frozenset({(0, 1)}))
        result = rounds.run()
        assert (float(result.frames[1][0]), float(result.frames[2][0])) == (0.0, 0.4)

    def test_ordinary_tube_still_dies_for_good(self) -> None:
        """Without the setting, tube 0-1 stays dead."""
        rounds = five_city_colony(Toggle(), frozenset())
        result = rounds.run()
        assert (bool(rounds.alive[0]), float(result.frames[2][0])) == (False, 0.0)


class TestStandIn:
    """The stand-in lets a built tube with no flow go."""

    def test_flowless_built_tube_is_let_go(self) -> None:
        """A built tube with material but no pumping work is set to 0."""
        tubes = {(1, 2): TubeReading(0.3, 0.0, 0.0, material=1.2, work=0.0)}
        assert ScriptedCity().decide("", "local", 1, [(1, 2)], tubes, {(1, 2): 10.0}, 1).thickness == {(1, 2): 0.0}

    def test_unbuilt_tube_stays_unbuilt(self) -> None:
        """An unbuilt tube stays at 0."""
        tubes = {(1, 2): TubeReading(0.0, 0.0, 0.0, material=0.0, work=0.0)}
        assert ScriptedCity().decide("", "local", 1, [(1, 2)], tubes, {(1, 2): 10.0}, 1).thickness == {(1, 2): 0.0}


class TestChainView:
    """What the new places are told and shown."""

    LENGTHS: ClassVar[dict[Link, float]] = {link: 28.0 for link in ROUTE}
    TUBES: ClassVar[dict[Link, TubeReading]] = {
        ROUTE[0]: TubeReading(0.15, 0.0, 0.0, material=2.0, work=0.0),
        ROUTE[1]: TubeReading(0.0, 0.0, 0.0, material=0.0, work=0.0),
        ROUTE[2]: TubeReading(0.3, 0.0, 0.0, material=3.0, work=0.0),
        ROUTE[3]: TubeReading(0.0, 0.0, 0.0, material=0.0, work=0.0),
    }

    def view(self, kind: str) -> ChainView:
        v = ChainView(kind, price=0.5)
        v.remember({ROUTE[1]: TubeReading(cities={PLACES[0]: 0.2, PLACES[1]: 0.0})})
        return v

    def test_system_prompt_names_the_route(self) -> None:
        """The chain goal adds the route and the rule for building to the colony's instructions."""
        assert CHAIN_TEXT in system_prompt("local", "chain")

    def test_own_view_shows_true_thickness(self) -> None:
        """Place 33 sees its tube from 23 at its true thickness, 1.5, as built."""
        text = self.view("own").prompt("local", PLACES[0], 2, 30, self.TUBES, self.LENGTHS)
        assert "to city 23: 28 km long, built, thickness 1.5" in text

    def test_blind_view_shows_only_its_own_choice(self) -> None:
        """In the blind view place 33 is shown its own last choice for 33-34 (2.0), not the tube's thickness."""
        text = self.view("blind").prompt("local", PLACES[0], 2, 30, self.TUBES, self.LENGTHS)
        assert ("to city 34: 28 km long, your last choice 2.0" in text, "thickness 1.5" in text) == (True, False)

    def test_next_view_shows_the_tube_beyond(self) -> None:
        """Place 33 also sees route tube 34-35, beyond its neighbour 34; the own view does not."""
        beyond = "- 34-35: built, thickness 3.0"
        nxt = self.view("next").prompt("local", PLACES[0], 2, 30, self.TUBES, self.LENGTHS)
        own = self.view("own").prompt("local", PLACES[0], 2, 30, self.TUBES, self.LENGTHS)
        assert (beyond in nxt, beyond in own) == (True, False)

    def test_old_city_gets_the_ordinary_prompt(self) -> None:
        """City 23 (an old city) is asked the ordinary question."""
        text = self.view("next").prompt("local", 23, 2, 30, self.TUBES, self.LENGTHS)
        assert "carried an average flow" in text

    def test_route_is_incomplete_until_every_tube_is_built(self) -> None:
        """Two unbuilt tubes leave the route incomplete; all four built complete it."""
        built = {link: TubeReading(0.1) for link in ROUTE}
        assert (route_complete(self.TUBES), route_complete(built)) == (False, True)


class TestGambler:
    """Independent builders: build at random, never looking at anyone."""

    def test_rate_zero_never_builds(self) -> None:
        """At chance 0 a place never builds."""
        g = GamblerCity(chance=0.0, level=2.0, seed=1)
        tubes = {link: TubeReading(0.0, 0.0, 0.0, material=0.0, work=0.0) for link in ROUTE}
        own = [link for link in ROUTE if PLACES[1] in link]
        assert set(g.decide("", "local", PLACES[1], own, tubes, {}, 1).thickness.values()) == {0.0}

    def test_rate_one_always_builds(self) -> None:
        """At chance 1 a place builds every route tube at the level."""
        g = GamblerCity(chance=1.0, level=2.0, seed=1)
        tubes = {link: TubeReading(0.0, 0.0, 0.0, material=0.0, work=0.0) for link in ROUTE}
        own = [link for link in ROUTE if PLACES[1] in link]
        assert set(g.decide("", "local", PLACES[1], own, tubes, {}, 1).thickness.values()) == {2.0}

    def test_complete_route_follows_the_rule(self) -> None:
        """Once the route carries flow, a gambler chooses as the stand-in does."""
        g = GamblerCity(chance=0.0, level=2.0, seed=1)
        tubes = {link: TubeReading(0.3, 0.0, 0.5, material=2.0, work=4.0) for link in ROUTE}
        own = [link for link in ROUTE if PLACES[1] in link]
        rule = ScriptedCity().decide("", "local", PLACES[1], own, tubes, {}, 1).thickness
        assert g.decide("", "local", PLACES[1], own, tubes, {}, 1).thickness == rule
