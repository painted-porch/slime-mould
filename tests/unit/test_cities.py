"""
Unit tests for the AI cities' prompts and answer reading (no model, no server).
"""

import pytest

from slime_mould.board import TubeReading
from slime_mould.cities import ScriptedCity, city_prompt, parse_choices, system_prompt

pytestmark = pytest.mark.unit

TUBES = {(3, 7): TubeReading(0.6, 0.0, 0.42), (3, 9): TubeReading(0.25, 0.0, 0.05), (7, 9): TubeReading(0.8, 0.0, 1.1)}
LENGTHS = {(3, 7): 18.2, (3, 9): 31.0, (7, 9): 12.0}


class TestPrompts:
    """Test suite for what a city is told and shown."""

    def test_local_city_sees_only_its_own_tubes(self) -> None:
        """City 3 sees its tubes to 7 and 9, not the tube between 7 and 9."""
        text = city_prompt("local", 3, 2, 30, TUBES, LENGTHS)
        assert ("to city 7: 18 km long, thickness 6.0, carried an average flow of 0.42" in text,
                "7-9" in text) == (True, False)

    def test_whole_map_lists_every_tube(self) -> None:
        """The whole-map city also sees the tube between 7 and 9."""
        assert "- 7-9: 12 km, thickness 8.0, flow 1.10" in city_prompt("whole", 3, 2, 30, TUBES, LENGTHS)

    def test_ablation_never_names_the_slime_mould(self) -> None:
        """The abstract colony's words carry no slime mould, food, Tokyo, cities or kilometres."""
        text = (system_prompt("ablation") + city_prompt("ablation", 3, 2, 30, TUBES, LENGTHS)).lower()
        assert not any(word in text for word in ("slime", "food", "tokyo", "city", "cities", " km"))

    def test_voting_shows_no_flow(self) -> None:
        """The voting city chooses from geometry alone."""
        assert "flow of" not in city_prompt("voting", 3, 1, 30, TUBES, LENGTHS)

    def test_no_prompt_mentions_cuts_or_robustness(self) -> None:
        """Surviving a cut tube is never asked for, so tolerance stays a property no city is told about."""
        text = (system_prompt("local") + city_prompt("whole", 3, 2, 30, TUBES, LENGTHS)).lower()
        assert not any(word in text for word in ("cut", "robust", "fail", "redundan"))


class TestParsing:
    """Test suite for reading a city's answer."""

    def test_choices_are_read_per_tube(self) -> None:
        """`city N: T` lines set each tube; a missing tube is reported."""
        found, problems = parse_choices("city 7: 8\nkeep the busy one", 3, [(3, 7), (3, 9)], "local")
        assert (found, problems) == ({(3, 7): 8.0}, ["no choice for city 9"])

    def test_out_of_range_is_clamped_and_reported(self) -> None:
        """A thickness above 10 is held to 10 and noted."""
        found, problems = parse_choices("city 7: 14\ncity 9: 0", 3, [(3, 7), (3, 9)], "local")
        assert (found[(3, 7)], found[(3, 9)], len(problems)) == (10.0, 0.0, 1)

    def test_ablation_answers_use_nodes(self) -> None:
        """The abstract colony answers `node N: T`."""
        found, _ = parse_choices("node 9: 3.5", 3, [(3, 9)], "ablation")
        assert found == {(3, 9): 3.5}

    def test_a_non_neighbour_is_reported(self) -> None:
        """Naming a city the asking city has no tube to is a problem, not a choice."""
        found, problems = parse_choices("city 12: 5\ncity 7: 5\ncity 9: 5", 3, [(3, 7), (3, 9)], "local")
        assert (len(found), problems) == (2, ["named city 12, not a neighbour"])


class TestScripted:
    """Test suite for the free stand-in."""

    def test_busier_tube_is_kept_thicker(self) -> None:
        """Thickness tracks flow."""
        d = ScriptedCity().decide("", "local", 3, [(3, 7), (3, 9)], TUBES, LENGTHS, 1)
        assert d.thickness[(3, 7)] > d.thickness[(3, 9)]


class TestAnswerForm:
    """Test suite for the answer form, after a smoke answer named its own city instead of the other end."""

    def test_prompt_says_n_is_the_other_end(self) -> None:
        """The form names the city at the other end of the tube."""
        assert "where N is the city at the other end of the tube" in city_prompt("local", 3, 1, 30, TUBES, LENGTHS)

    def test_to_city_lines_are_read(self) -> None:
        """`to city N: T` lines are read like `city N: T`."""
        found, problems = parse_choices("to city 7: 6\nto city 9: 0", 3, [(3, 7), (3, 9)], "local")
        assert (found, problems) == ({(3, 7): 6.0, (3, 9): 0.0}, [])

