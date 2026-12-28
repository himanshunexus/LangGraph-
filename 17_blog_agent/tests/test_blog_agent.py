import importlib.util
import sys
from pathlib import Path

import httpx
import pytest
from google.genai.errors import ClientError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException

from graph import build_blog_graph
from schemas import GlobalImagePlan, ImageSpec, Plan, RouterDecision, Task
from settings import create_chat_model, invoke_with_transport_retry
from workflow_nodes import research_node


class FakeStructuredModel:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, _prompt):
        if self.schema is RouterDecision:
            return RouterDecision(
                research_mode="open_book",
                needs_research=True,
                queries=["test topic"],
                reasoning="The test exercises the research branch.",
            )
        if self.schema is Plan:
            return Plan(
                title="A Test Blog",
                tasks=[
                    Task(id="second", title="Second", instructions="Second section", order=1),
                    Task(id="first", title="First", instructions="First section", order=0),
                ],
            )
        if self.schema is GlobalImagePlan:
            return GlobalImagePlan(
                images=[
                    ImageSpec(
                        image_id="cover",
                        alt_text="A test illustration",
                        prompt="A simple diagram",
                        placement_after="first",
                    )
                ]
            )
        raise AssertionError(f"Unexpected structured schema: {self.schema}")


class FakeChatModel:
    def with_structured_output(self, schema):
        return FakeStructuredModel(schema)

    def invoke(self, _messages):
        return AIMessage(content="A concise section draft.")


class FakeSearch:
    def invoke(self, _request):
        return {
            "results": [
                {
                    "title": "Source A",
                    "url": "https://example.com/page?utm_source=test",
                    "content": "Evidence.",
                },
                {
                    "title": "Duplicate Source",
                    "url": "https://example.com/page#fragment",
                    "content": "Same URL.",
                },
            ]
        }


def _load_stage(filename, module_name):
    stage_path = Path(__file__).resolve().parents[1] / "stages" / filename
    spec = importlib.util.spec_from_file_location(module_name, stage_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_graph_routes_research_and_assembles_markdown():
    result = build_blog_graph(
        chat_model=FakeChatModel(),
        search_tool=FakeSearch(),
    ).invoke(
        {
            "topic": "A test topic",
            "audience": "learners",
            "tone": "friendly",
            "research_mode": "auto",
        }
    )

    assert len(result["evidence"]) == 1
    assert len(result["image_assets"]) == 1
    assert result["markdown"].startswith("# A Test Blog")
    assert result["markdown"].index("## First") < result["markdown"].index("## Second")
    assert "data:image/png;base64," in result["markdown"]
    assert result["events"][-1] == "Blog Markdown assembled."


def test_closed_book_override_skips_search():
    class NoSearch:
        def invoke(self, _request):
            raise AssertionError("Closed-book routing must not call search.")

    result = build_blog_graph(
        chat_model=FakeChatModel(),
        search_tool=NoSearch(),
    ).invoke(
        {
            "topic": "A timeless topic",
            "audience": "learners",
            "tone": "friendly",
            "research_mode": "closed_book",
        }
    )

    assert result["decision"].needs_research is False
    assert result.get("evidence", []) == []


def test_basic_orchestrator_stage_builds_and_joins_sections():
    stage = _load_stage("01_basic_orchestrator.py", "basic_orchestrator")
    result = stage.build_graph(model=FakeChatModel()).invoke(
        {"topic": "A test topic"}
    )

    assert result["markdown"].index("## First") < result["markdown"].index("## Second")


def test_rich_planning_stage_routes_and_collects_research():
    stage = _load_stage("02_rich_planning_router.py", "rich_planning_router")
    result = stage.build_graph(
        model=FakeChatModel(),
        search_tool=FakeSearch(),
    ).invoke(
        {
            "topic": "A test topic",
            "audience": "learners",
            "tone": "friendly",
            "research_mode": "auto",
        }
    )

    assert result["decision"].needs_research
    assert len(result["evidence"]) == 1


def test_tavily_empty_results_produce_visible_warning():
    class EmptySearch:
        def invoke(self, _request):
            raise ToolException("No search results found for the query.")

    result = research_node(
        {
            "topic": "No results",
            "decision": RouterDecision(
                research_mode="open_book",
                needs_research=True,
                queries=["No results"],
                reasoning="Test",
            ),
        },
        search_tool=EmptySearch(),
    )

    assert result["evidence"] == []
    assert any(
        "no usable search results" in warning.lower()
        for warning in result["research_warnings"]
    )


def test_transport_failures_retry_then_succeed(monkeypatch):
    monkeypatch.setattr("settings.time.sleep", lambda _delay: None)

    class FlakyModel:
        calls = 0

        def invoke(self, _prompt):
            self.calls += 1
            if self.calls < 3:
                raise httpx.RemoteProtocolError("connection reset")
            return "ok"

    model = FlakyModel()
    assert invoke_with_transport_retry(model, "prompt", operation="test") == "ok"
    assert model.calls == 3


def test_httpx2_remote_protocol_errors_are_retried(monkeypatch):
    httpx2 = pytest.importorskip("httpx2")
    monkeypatch.setattr("settings.time.sleep", lambda _delay: None)

    class FlakyModel:
        calls = 0

        def invoke(self, _prompt):
            self.calls += 1
            if self.calls == 1:
                raise httpx2.RemoteProtocolError("server disconnected")
            return "ok"

    model = FlakyModel()
    assert invoke_with_transport_retry(model, "prompt", operation="test") == "ok"
    assert model.calls == 2


def test_api_client_errors_are_not_retried():
    class InvalidRequestModel:
        calls = 0

        def invoke(self, _prompt):
            self.calls += 1
            raise ClientError(400, {"error": {"status": "INVALID_ARGUMENT"}})

    model = InvalidRequestModel()
    with pytest.raises(ClientError):
        invoke_with_transport_retry(model, "prompt", operation="test")
    assert model.calls == 1


def test_gemini_client_uses_short_keepalive_and_bounded_sdk_retries(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    model = create_chat_model()

    assert model.client_args["limits"].keepalive_expiry == 2.0
    assert model.timeout == 60.0
    assert model.max_retries == 2
