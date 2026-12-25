import json
from pathlib import Path

import pytest

from agentserve.backends.fake import FakeBackend
from agentserve.chat import ChatFormat
from agentserve.config import EngineConfig, policy
from agentserve.report import fill, results_page, table
from agentserve.simulate import CostModel, Simulation
from agentserve.timeline import memory, render, spans
from agentserve.traffic import TrafficConfig, generate

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def events(chat: ChatFormat) -> list[dict[str, object]]:
    made = generate(TrafficConfig(minutes=0.1, chats_per_minute=60), 2, chat)
    config = policy("soft hold", EngineConfig(num_blocks=80), 4000)
    simulation = Simulation(FakeBackend(), config, CostModel(5, 0.05), chat, record=True)
    return simulation.run(made).events


def test_spans_are_ordered(events: list[dict[str, object]]) -> None:
    rows = spans(events)
    assert any(row["holds"] for row in rows)
    for row in rows:
        for arrived, admitted, first, done, prompt, cached, *_ in row["turns"]:
            assert arrived <= admitted <= first <= done
            assert cached < prompt


def test_memory_never_exceeds_the_pool(events: list[dict[str, object]]) -> None:
    points = memory(events)
    assert points
    assert all(sum(point[1:]) <= 80 for point in points)


def test_page_is_self_contained(events: list[dict[str, object]]) -> None:
    page = render(events, "A title", "A </script> note")
    assert "__DATA__" not in page
    assert page.count("</script>") == 2
    assert "http://www.w3.org/2000/svg" in page
    assert "https://" not in page
    packed = page.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(packed)["note"] == "A </script> note"


def test_fill_replaces_only_marked_tables() -> None:
    text = "a\n<!-- table:x -->\nold\n<!-- end -->\nb"
    assert fill(text, {"x": "new"}) == "a\n<!-- table:x -->\nnew\n<!-- end -->\nb"
    assert table(["h"], [["1"]]) == "| h |\n| --- |\n| 1 |"


def test_published_numbers_match_the_raw_files() -> None:
    """RESULTS.md and the README tables must be what the raw files give today."""
    from agentserve.report import blocks

    page = (ROOT / "results" / "RESULTS.md").read_text(encoding="utf-8")
    assert page == results_page(ROOT / "results")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert readme == fill(readme, blocks(ROOT / "results"))
    assert "<!-- table:" in readme
