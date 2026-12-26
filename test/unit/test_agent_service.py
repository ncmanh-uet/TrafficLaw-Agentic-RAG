"""Facade, composition, resource ownership and real graph concurrency offline."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from Sources.agentic_rag import AgentConfig, AgenticRAG
from Sources.agentic_rag.example import main as cli_main
from Sources.application.agent_service import AgentService, ResourceCleanupError, ServiceClosedError, map_agent_state
from Sources.application.factory import AgentInitializationError, build_agent_service
from Sources.application.settings import ConfigurationError, Settings


def state(query="question"):
    return {
        "final_answer": f"{query} [S1]", "stop_reason": "SUCCESS",
        "final_sources": [{"source_id": "S1", "source_type": "internal", "doc_id": query,
                           "title": "Fixture", "dieu": 6, "khoan": "9", "diem": "b"}],
        "answer_draft": {"citation_valid": True, "answer_status": "ANSWERED"},
        "evidence": [{"secret": "fixture-private-evidence"}],
        "execution_trace": [{"secret": "fixture-private-trace"}],
        "errors": [{"message": "fixture-private-error"}],
    }


def settings(**overrides):
    return Settings(_env_file=None, anthropic_api_key="fixture-key", **overrides)


class AgentServiceTests(unittest.TestCase):
    def test_mapping_is_allowlisted_and_normalizes_source_metadata(self):
        result = map_agent_state(state(), 12)
        payload = result.model_dump_json()
        self.assertEqual(result.sources[0].document_id, "question")
        self.assertEqual(result.sources[0].legal_locator, "Điều 6; khoản 9; điểm b")
        self.assertIsNone(result.sources[0].effective_date)
        self.assertNotIn("fixture-private", payload)
        self.assertNotIn("answer_draft", payload)
        self.assertEqual(result.status, "completed")

    def test_failure_has_no_answer_or_raw_error(self):
        raw = state()
        raw["stop_reason"] = "TOOL_FAILURE"
        result = map_agent_state(raw, 1)
        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.content)
        self.assertIsNone(result.answer_status)
        self.assertEqual(result.sources, ())
        self.assertNotIn("fixture-private", result.model_dump_json())

    def test_refusal_and_budget_are_completed_without_sources(self):
        for reason in ("INSUFFICIENT_EVIDENCE", "MAX_ITERATIONS", "MAX_TOOL_CALLS"):
            with self.subTest(reason=reason):
                result = map_agent_state({"stop_reason": reason, "final_answer": "Chưa đủ căn cứ."}, 1)
                self.assertEqual(result.status, "completed")
                self.assertEqual(result.answer_status, "insufficient_evidence")

    def test_invalid_results_are_rejected_without_publishing_draft(self):
        for mutation in (
            {"stop_reason": "UNKNOWN"}, {"final_answer": "Unresolved [S99]"},
            {"final_answer": "Uncited answer"}, {"final_answer": {"secret": "fixture-private"}},
            {"answer_draft": {"citation_valid": False}},
            {"final_sources": [{"source_id": "S1", "source_type": "web", "url": "javascript:alert(1)"}]},
        ):
            raw = state(); raw.update(mutation)
            with self.subTest(mutation=mutation):
                service = AgentService(SimpleNamespace(invoke=lambda _: raw))
                result = service.ask("question")
                self.assertEqual(result.error.code, "INVALID_AGENT_RESULT")
                self.assertIsNone(result.content)

    def test_web_sources_and_recovered_errors(self):
        raw = state()
        raw["final_sources"] = [{"source_id": "S1", "source_type": "web", "url": "https://example.gov.vn/page"}]
        result = map_agent_state(raw, 1)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.sources[0].domain, "example.gov.vn")

    def test_exception_is_sanitized_and_debug_state_is_per_call(self):
        def fail(_):
            raise RuntimeError("fixture-sensitive-key")
        result = AgentService(SimpleNamespace(invoke=fail)).ask("question")
        self.assertEqual(result.error.code, "AGENT_EXECUTION_FAILED")
        self.assertNotIn("fixture-sensitive-key", result.model_dump_json())
        shared = state()
        service = AgentService(SimpleNamespace(invoke=lambda _: shared))
        debug = service.ask_debug("question")
        debug.state["final_sources"][0]["title"] = "mutated"
        self.assertEqual(shared["final_sources"][0]["title"], "Fixture")
        self.assertEqual(service.ask("question").sources[0].title, "Fixture")

    def test_bad_query_never_calls_agent(self):
        agent = Mock()
        service = AgentService(agent)
        for query in ("  ", "x" * 4001, None):
            with self.assertRaises(ValueError):
                service.ask(query)
        agent.invoke.assert_not_called()

    def test_close_drains_active_calls_and_rejects_new_ones(self):
        entered, release, close_entered = Event(), Event(), Event()
        def invoke(query):
            entered.set()
            self.assertTrue(release.wait(5))
            return state(query)
        cleanup = Mock()
        service = AgentService(SimpleNamespace(invoke=invoke), cleanup=cleanup)
        def close():
            close_entered.set()
            service.close()
        with ThreadPoolExecutor(max_workers=2) as pool:
            answer = pool.submit(service.ask, "question")
            self.assertTrue(entered.wait(5))
            closing = pool.submit(close)
            self.assertTrue(close_entered.wait(5))
            # Wait on the lifecycle condition instead of a timing-based sleep.
            with service._condition:
                service._condition.wait_for(lambda: service._closing, timeout=5)
            self.assertFalse(closing.done())
            with self.assertRaises(ServiceClosedError):
                service.ask("another")
            release.set()
            self.assertEqual(answer.result(timeout=5).status, "completed")
            closing.result(timeout=5)
        service.close()
        cleanup.assert_called_once()

    def test_cleanup_error_is_safe_and_service_stays_closed(self):
        service = AgentService(Mock(), cleanup=Mock(side_effect=ValueError("fixture-secret")))
        with self.assertRaisesRegex(ResourceCleanupError, "Unable to close") as error:
            service.close()
        self.assertNotIn("fixture-secret", str(error.exception))
        service.close()
        with self.assertRaises(ServiceClosedError):
            service.ask("question")

    def test_async_shutdown_offloads_sync_cleanup(self):
        cleanup = Mock()
        service = AgentService(Mock(), cleanup=cleanup)
        async def shutdown():
            with self.assertRaisesRegex(RuntimeError, "aclose"):
                service.close()
            await service.aclose()
        asyncio.run(shutdown())
        cleanup.assert_called_once()

    def test_five_real_graph_invocations_overlap_and_keep_sources_isolated(self):
        barrier = Barrier(5)
        class Retriever:
            def get_relevant_chunks(self, query, top_k):
                return [{"id": query, "score": 1, "content": query,
                         "metadata": {"doc_id": query, "ten_van_ban": query}}]
        class Generator:
            def generate(self, query, chunks):
                barrier.wait(timeout=10)  # A whole-agent lock would fail this test.
                return {"answer": f"{query} [S1]", "citation_valid": True,
                        "sources": [{"source_id": "S1", "source_type": "internal", "doc_id": query}]}
        class Verifier:
            def verify(self, query, evidence):
                assert all(item["metadata"]["doc_id"] == query for item in evidence)
                return SimpleNamespace(sufficient=True, issues=[], relevant_count=1)
        graph = AgenticRAG(Retriever(), Generator(), config=AgentConfig(max_retrieval_queries=1), verifier=Verifier())
        with AgentService(graph) as service, ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(service.ask_debug, f"fixture-{i}") for i in range(5)]
            outputs = [future.result(timeout=15) for future in futures]
        for i, output in enumerate(outputs):
            self.assertEqual(output.result.status, "completed")
            self.assertEqual(output.result.sources[0].document_id, f"fixture-{i}")
            self.assertEqual(output.state["retrieval_calls"], 1)
            self.assertEqual(output.state["web_searches"], 0)
            self.assertEqual(output.state["execution_trace"][0]["step"], 1)
            self.assertEqual(output.state["query"], f"fixture-{i}")


class AgentFactoryTests(unittest.TestCase):
    def test_settings_are_passed_once_and_missing_tavily_disables_fallback(self):
        gen, ret, web, agent = Mock(), Mock(), Mock(), Mock()
        generator = SimpleNamespace(close=Mock())
        retriever = SimpleNamespace(close=Mock())
        gen.return_value = generator; ret.return_value = retriever
        agent.return_value = SimpleNamespace(invoke=lambda query: state(query))
        with patch.dict(os.environ, {}, clear=True):
            service = build_agent_service(settings(), generator_factory=gen, retriever_factory=ret,
                                          web_search_factory=web, agent_factory=agent)
        self.assertFalse(service.web_search_available)
        web.assert_not_called()
        self.assertEqual(gen.call_args.kwargs["provider"], "anthropic")
        self.assertEqual(gen.call_args.kwargs["model"], "claude-haiku-5-5")
        self.assertTrue(gen.call_args.kwargs["own_clients"])
        self.assertEqual(gen.call_args.kwargs["request_timeout"], 90)
        self.assertEqual(ret.call_args.kwargs["qdrant_timeout"], 60)
        service.ask("one"); service.ask("two")
        self.assertEqual(gen.call_count, 1); self.assertEqual(ret.call_count, 1)
        service.close()
        generator.close.assert_called_once(); retriever.close.assert_called_once()

    def test_factory_closes_partial_resources_on_failure_without_leaking_exception(self):
        closed = Mock()
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(AgentInitializationError) as error:
            build_agent_service(settings(), generator_factory=lambda **_: SimpleNamespace(close=closed),
                                retriever_factory=Mock(side_effect=RuntimeError("fixture-secret")))
        closed.assert_called_once()
        self.assertNotIn("fixture-secret", str(error.exception))

    def test_web_and_all_components_close_in_reverse_order_even_when_one_fails(self):
        calls = []
        def bad_close():
            calls.append("web")
            raise RuntimeError("fixture-secret")
        with patch.dict(os.environ, {}, clear=True):
            service = build_agent_service(settings(tavily_api_key="fixture-key"),
                generator_factory=lambda **_: SimpleNamespace(close=lambda: calls.append("gen")),
                retriever_factory=lambda **_: SimpleNamespace(close=lambda: calls.append("ret")),
                web_search_factory=lambda **_: SimpleNamespace(close=bad_close),
                agent_factory=lambda *a, **k: Mock())
        self.assertTrue(service.web_search_available)
        with self.assertRaises(ResourceCleanupError):
            service.close()
        self.assertEqual(calls, ["web", "ret", "gen"])

    def test_missing_model_or_key_fails_before_building_components(self):
        builder = Mock()
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ConfigurationError):
            build_agent_service(Settings(generator_model=None), generator_factory=builder)
        builder.assert_not_called()

    def test_actual_graph_without_web_returns_insufficient_evidence(self):
        class Retriever:
            def get_relevant_chunks(self, *a, **k): return []
        with patch.dict(os.environ, {}, clear=True):
            service = build_agent_service(settings(), config=AgentConfig(max_retrieval_queries=1),
                generator_factory=lambda **_: SimpleNamespace(generate=Mock()),
                retriever_factory=lambda **_: Retriever())
        with service:
            result = service.ask("fixture question")
        self.assertEqual(result.answer_status, "insufficient_evidence")
        self.assertEqual(result.status, "completed")


class ChatbotCliTests(unittest.TestCase):
    def test_cli_uses_shared_factory_without_provider_overrides(self):
        service = AgentService(SimpleNamespace(invoke=lambda query: state(query)))
        configured = settings()
        with patch("Sources.agentic_rag.example.load_settings", return_value=configured) as load, \
                patch("Sources.agentic_rag.example.build_agent_service", return_value=service) as factory, \
                redirect_stdout(StringIO()) as output:
            self.assertEqual(cli_main(["question", "--env-file", "fixture.env"]), 0)
        load.assert_called_once_with(env_file="fixture.env")
        factory.assert_called_once_with(configured)
        self.assertEqual(json.loads(output.getvalue())["status"], "completed")
        self.assertNotIn("fixture-private", output.getvalue())

    def test_removed_model_flags_are_rejected_before_initialization(self):
        for option in ("--provider", "--model", "--max-tokens", "--reasoning-effort"):
            with patch("Sources.agentic_rag.example.build_agent_service") as factory, \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                cli_main(["question", option, "fixture"])
            self.assertEqual(error.exception.code, 2)
            factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
