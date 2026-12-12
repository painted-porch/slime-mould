"""
Unit tests for the branch task (M-0237): candidate tubes that can be built again, tubes that need both ends or
one, flow only between joined food sources, the stand-in letting a flowless tube go, what the new places are shown
in each view (and that the blind view hides where the food is), what asking costs, and the scripted strategies.
"""

from typing import ClassVar

import numpy as np
import pytest
from fake_kernel import FakeKernel

from slime_mould.ai_rounds import AIRounds, Colony
from slime_mould.board import Link, LinkBoard, TubeReading
from slime_mould.chain import (
    ANCHOR,
    BRANCHES,
    CANDIDATES,
    CHAIN_TEXT,
    FAR,
    NEEDS_BOTH,
    ONE_END,
    PLACES,
    AskBranches,
    ChainView,
    GamblerCity,
    Relay,
    ask_cost,
    branch_links,
    dead_spend,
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


def five_city_colony(decider: object, **settings: object) -> AIRounds:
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
                    Colony(view="local", rounds=3, still_rounds=99, **settings), lengths,  # type: ignore[arg-type]
                    np.random.default_rng(1), workers=3)


class Toggle:
    """Asks for 0 on tube 0-1 in round 1, and 4 on every tube after."""

    def decide(self, prompt, view, city, own, tubes, lengths, round_):  # type: ignore[no-untyped-def]
        return CityDecision({link: (0.0 if round_ == 1 and link == (0, 1) else 4.0) for link in own})


class ByCity:
    """Each city asks for its own fixed thickness on every tube."""

    def __init__(self, asks: dict[int, float]) -> None:
        self.asks = asks

    def decide(self, prompt, view, city, own, tubes, lengths, round_):  # type: ignore[no-untyped-def]
        return CityDecision({link: self.asks.get(city, 4.0) for link in own})


class TestRegrow:
    """A candidate tube that falls below 0.5 is unbuilt, not dead, and can be built again."""

    def test_candidate_tube_is_built_again(self) -> None:
        """Tube 0-1, let go in round 1, is back at 0.4 after round 2."""
        rounds = five_city_colony(Toggle(), regrow=frozenset({(0, 1)}))
        result = rounds.run()
        assert (float(result.frames[1][0]), float(result.frames[2][0])) == (0.0, 0.4)

    def test_ordinary_tube_still_dies_for_good(self) -> None:
        """Without the setting, tube 0-1 stays dead."""
        rounds = five_city_colony(Toggle())
        result = rounds.run()
        assert (bool(rounds.alive[0]), float(result.frames[2][0])) == (False, 0.0)


class TestPairRules:
    """How a tube's thickness follows from its two ends' asks."""

    def test_needs_both_takes_the_smaller_ask(self) -> None:
        """City 0 asks 6 and city 1 asks 2: a tube needing both is built at 2."""
        rounds = five_city_colony(ByCity({0: 6.0, 1: 2.0}), needs_both=frozenset({(0, 1)}),
                                  regrow=frozenset({(0, 1)}))
        assert float(rounds.run().frames[1][0]) == pytest.approx(0.2)

    @pytest.mark.parametrize("ask", [0.5, 1.0, 5.0, 10.0])
    def test_needs_both_is_never_built_by_one_end(self, ask: float) -> None:
        """Whatever city 0 asks, a tube needing both stays unbuilt while city 1 asks 0."""
        rounds = five_city_colony(ByCity({0: ask, 1: 0.0}), needs_both=frozenset({(0, 1)}),
                                  regrow=frozenset({(0, 1)}))
        assert float(rounds.run().frames[1][0]) == 0.0

    def test_one_end_is_set_by_that_end_alone(self) -> None:
        """A tube set by city 1 alone takes city 1's ask (3), whatever city 0 asks (0)."""
        rounds = five_city_colony(ByCity({0: 0.0, 1: 3.0}), one_end=((((0, 1)), 1),), regrow=frozenset({(0, 1)}))
        assert float(rounds.run().frames[1][0]) == pytest.approx(0.3)

    def test_other_tubes_keep_the_average(self) -> None:
        """An ordinary tube still takes the average: (6 + 2) / 2 = 4."""
        rounds = five_city_colony(ByCity({0: 6.0, 1: 2.0}))
        assert float(rounds.run().frames[1][0]) == pytest.approx(0.4)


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


class TestLayout:
    """Three branches of three new tubes from city 23, no tube between branches."""

    def test_nine_candidate_tubes(self) -> None:
        """Three branches of three tubes each."""
        assert (len(CANDIDATES), len(set(CANDIDATES))) == (9, 9)

    def test_first_tubes_need_one_end(self) -> None:
        """Each branch's tube from city 23 is set by its first place; every other new tube needs both."""
        assert (ONE_END, NEEDS_BOTH) == ({(ANCHOR, b[0]): b[0] for b in BRANCHES},
                                          frozenset(CANDIDATES) - set(ONE_END))

    def test_no_tube_joins_two_branches(self) -> None:
        """Every candidate tube lies within one branch."""
        within = [all(any(c in BRANCHES[k] or c == ANCHOR for c in link) and set(link) <= {ANCHOR, *BRANCHES[k]}
                      for link in branch_links(k)) for k in range(3)]
        assert within == [True, True, True]


def unbuilt() -> dict[Link, TubeReading]:
    """Every candidate tube unbuilt, with no flow."""
    return {link: TubeReading(0.0, 0.0, 0.0, material=0.0, work=0.0) for link in CANDIDATES}


def remembered(view: str, food: int, asks: dict[tuple[int, Link], float]) -> ChainView:
    """A view of the given kind with the food on branch ``food`` and the given asks as last round's."""
    v = ChainView(view, price=0.5, food_branch=food)
    by_link: dict[Link, dict[int, float]] = {}
    for (city, link), ask in asks.items():
        by_link.setdefault(link, {})[city] = ask / 10.0
    v.remember({link: TubeReading(cities=c) for link, c in by_link.items()})
    return v


LENGTHS: dict[Link, float] = {link: 28.0 for link in CANDIDATES}


class TestBlindHidesTheFood:
    """Before the food is joined, nothing in a blind prompt says where the food is, except to the far place with it."""

    ASKS: ClassVar[dict[tuple[int, Link], float]] = {
        (34, (34, 35)): 1.0, (35, (34, 35)): 2.0, (37, (37, 38)): 3.0, (38, (37, 38)): 1.0}

    @pytest.mark.parametrize("place", [p for p in PLACES if p not in FAR])
    def test_inner_place_prompt_is_the_same_wherever_the_food_is(self, place: int) -> None:
        """A first or middle place is asked word for word the same question with the food on any branch."""
        texts = {remembered("blind", k, self.ASKS).prompt("local", place, 2, 15, unbuilt(), LENGTHS)
                 for k in range(3)}
        assert len(texts) == 1

    @pytest.mark.parametrize("place", list(FAR))
    def test_empty_far_place_cannot_tell_which_other_branch_has_food(self, place: int) -> None:
        """A far place without food is asked the same question whichever of the other two branches has it."""
        others = [k for k in range(3) if FAR[k] != place]
        texts = {remembered("blind", k, self.ASKS).prompt("local", place, 2, 15, unbuilt(), LENGTHS) for k in others}
        assert len(texts) == 1

    def test_built_tubes_are_hidden_in_the_blind_view(self) -> None:
        """A built tube on a dead branch reads the same as an unbuilt one to a blind place."""
        built = unbuilt()
        built[(33, 34)] = TubeReading(0.1, 0.0, 0.0, material=1.0, work=0.0)
        v = remembered("blind", 1, self.ASKS)
        assert v.prompt("local", 34, 2, 15, built, LENGTHS) == v.prompt("local", 34, 2, 15, unbuilt(), LENGTHS)

    def test_far_place_with_food_is_told(self) -> None:
        """The far place with food is told it has food; one without is told it has none."""
        v = remembered("blind", 1, {})
        assert ("Your place has the new food." in v.prompt("local", 38, 1, 15, unbuilt(), LENGTHS),
                "Your place has no food." in v.prompt("local", 35, 1, 15, unbuilt(), LENGTHS)) == (True, True)


class TestSeeView:
    """The see view shows the far end's ask and whether the tube is built."""

    def test_see_view_shows_the_far_ends_ask(self) -> None:
        """Place 34 sees that city 35 asked 2.0 for their tube."""
        v = remembered("see", 0, {(34, (34, 35)): 1.0, (35, (34, 35)): 2.0})
        assert "you asked 1.0 and city 35 asked 2.0" in v.prompt("local", 34, 2, 15, unbuilt(), LENGTHS)

    def test_blind_view_does_not(self) -> None:
        """The blind view never shows what the far end asked."""
        v = remembered("blind", 0, {(34, (34, 35)): 1.0, (35, (34, 35)): 2.0})
        assert "asked 2.0" not in v.prompt("local", 34, 2, 15, unbuilt(), LENGTHS)

    def test_old_city_gets_the_ordinary_prompt(self) -> None:
        """City 23 (an old city) is asked the ordinary question."""
        v = remembered("see", 0, {})
        assert "carried an average flow" in v.prompt("local", ANCHOR, 2, 15, unbuilt(), LENGTHS)

    def test_joined_food_is_shown_truly_in_both_views(self) -> None:
        """Once the food branch is built, a blind place on it sees its tube built and its flow."""
        tubes = unbuilt()
        for link in branch_links(0):
            tubes[link] = TubeReading(0.1, 0.0, 0.2, material=1.0, work=2.0)
        text = remembered("blind", 0, {}).prompt("local", 34, 5, 15, tubes, LENGTHS)
        assert ("The new food is joined" in text, "built, thickness 1.0" in text) == (True, True)


class TestCosts:
    """What a place pays for what it asks."""

    def test_tube_from_23_costs_its_whole_material(self) -> None:
        """Asking 4 on a 28 km tube from city 23 costs 0.5 * 28 * 2 = 28."""
        assert ask_cost((ANCHOR, 33), 4.0, LENGTHS, 0.5) == pytest.approx(28.0)

    def test_shared_tube_costs_half(self) -> None:
        """Asking 4 on a 28 km tube between two new places costs half of that, 14."""
        assert ask_cost((33, 34), 4.0, LENGTHS, 0.5) == pytest.approx(14.0)

    def test_dead_spend_counts_only_new_places_on_dead_branches(self) -> None:
        """With food on branch 1, asks on branch 1 and city 23's choices cost nothing toward the waste."""
        asks = {(33, (23, 33)): 1.0, (23, (23, 36)): 9.0, (36, (23, 36)): 1.0, (37, (36, 37)): 1.0}
        # Branch 1 (index 0) has the food: only 36's ask (28 * 0.5 = 14) and 37's half (7) are waste.
        assert dead_spend(asks, 0, LENGTHS, 0.5) == pytest.approx(21.0)


class TestStrategies:
    """The scripted places used as baselines."""

    def test_relay_waits_until_the_place_beyond_asks(self) -> None:
        """Place 34 asks nothing while 35 has asked nothing, and asks for both its tubes once 35 has."""
        quiet = Relay(remembered("see", 0, {}), level=1.0)
        heard = Relay(remembered("see", 0, {(35, (34, 35)): 1.0}), level=1.0)
        own = [(33, 34), (34, 35)]
        assert (quiet.decide("", "local", 34, own, unbuilt(), LENGTHS, 2).thickness,
                heard.decide("", "local", 34, own, unbuilt(), LENGTHS, 2).thickness) == (
            {(33, 34): 0.0, (34, 35): 0.0}, {(33, 34): 1.0, (34, 35): 1.0})

    def test_food_place_asks_from_round_one(self) -> None:
        """The far place with food asks for its tube in round 1 under the relay."""
        relay = Relay(remembered("see", 0, {}), level=1.0)
        assert relay.decide("", "local", 35, [(34, 35)], unbuilt(), LENGTHS, 1).thickness == {(34, 35): 1.0}

    def test_ask_branches_asks_only_on_its_branches(self) -> None:
        """Asking on branch 1 only: place 33 asks, place 36 does not, and an empty far place never does."""
        guess = AskBranches(remembered("blind", 1, {}), level=1.0, branches=(0,))
        own33, own36, own35 = [(23, 33), (33, 34)], [(23, 36), (36, 37)], [(34, 35)]
        assert (set(guess.decide("", "local", 33, own33, unbuilt(), LENGTHS, 1).thickness.values()),
                set(guess.decide("", "local", 36, own36, unbuilt(), LENGTHS, 1).thickness.values()),
                set(guess.decide("", "local", 35, own35, unbuilt(), LENGTHS, 1).thickness.values())) == (
            {1.0}, {0.0}, {0.0})

    def test_gambler_food_place_always_asks(self) -> None:
        """At chance 0 the far place with food still asks; an inner place does not."""
        g = GamblerCity(remembered("blind", 2, {}), chance=0.0, level=1.0, seed=1)
        assert (g.decide("", "local", 41, [(40, 41)], unbuilt(), LENGTHS, 1).thickness,
                g.decide("", "local", 40, [(39, 40), (40, 41)], unbuilt(), LENGTHS, 1).thickness) == (
            {(40, 41): 1.0}, {(39, 40): 0.0, (40, 41): 0.0})

    def test_joined_strategies_follow_the_rule(self) -> None:
        """Once the food is joined, a relay place chooses as the stand-in does."""
        tubes = unbuilt()
        for link in branch_links(0):
            tubes[link] = TubeReading(0.3, 0.0, 0.5, material=2.0, work=4.0)
        own = [(33, 34), (34, 35)]
        rule = ScriptedCity().decide("", "local", 34, own, tubes, LENGTHS, 4).thickness
        assert Relay(remembered("see", 0, {}), 1.0).decide("", "local", 34, own, tubes, LENGTHS, 4).thickness == rule


class TestSystemPrompt:
    """What every place is told once."""

    def test_system_prompt_names_the_branches(self) -> None:
        """The chain goal adds the branches and the building rules to the colony's instructions."""
        assert CHAIN_TEXT in system_prompt("local", "chain")

    def test_system_prompt_does_not_say_where_the_food_is(self) -> None:
        """The shared instructions name all three far places and none as the one with food."""
        assert ("exactly one new food source, at one of the three far places (35, 38 or 41)" in CHAIN_TEXT,
                any(f"{p} has" in CHAIN_TEXT for p in FAR)) == (True, False)
