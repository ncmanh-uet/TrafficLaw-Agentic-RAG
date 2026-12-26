"""Offline checks for owned SDK transports and narrow retrieval locking."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from Sources.rag_core.generator import LegalAnswerGenerator


class GeneratorResourceTests(unittest.TestCase):
    def test_provider_timeouts_and_web_timeouts_are_forwarded_without_network(self):
        with patch("langchain_anthropic.ChatAnthropic") as chat:
            LegalAnswerGenerator(provider="anthropic", model="claude-fixture", api_key="fixture-key", request_timeout=17)
        self.assertEqual(chat.call_args.kwargs["timeout"], 17)
        from Sources.agentic_rag.web_search import TavilySearchTool
        client = Mock()
        client.search.return_value = {"results": []}
        self.assertEqual(TavilySearchTool(client=client, request_timeout=13).search("fixture"), [])
        self.assertEqual(client.search.call_args.kwargs["timeout"], 13)

    def test_anthropic_service_clients_are_independent_and_close_without_network(self):
        first = LegalAnswerGenerator(provider="anthropic", model="claude-fixture", api_key="fixture-key", own_clients=True)
        second = LegalAnswerGenerator(provider="anthropic", model="claude-fixture", api_key="fixture-key", own_clients=True)
        first_sdk, second_sdk = first.llm._client, second.llm._client
        try:
            self.assertIsNot(first_sdk._client, second_sdk._client)
            asyncio.run(first.aclose())
            self.assertTrue(first_sdk.is_closed())
            self.assertFalse(second_sdk.is_closed())
            asyncio.run(first.aclose())
        finally:
            asyncio.run(second.aclose())
        self.assertTrue(second_sdk.is_closed())

    def test_openai_owns_sync_and_async_transports(self):
        generator = LegalAnswerGenerator(provider="openai", model="gpt-fixture", api_key="fixture-key", own_clients=True)
        sync_http = generator.llm.http_client
        async_http = generator.llm.http_async_client
        asyncio.run(generator.aclose())
        self.assertTrue(sync_http.is_closed)
        self.assertTrue(async_http.is_closed)

    def test_openai_failed_initialization_closes_both_transports(self):
        sync_http = SimpleNamespace(close=Mock())
        async_http = SimpleNamespace(aclose=AsyncMock())
        with patch("openai.DefaultHttpxClient", return_value=sync_http), \
                patch("openai.DefaultAsyncHttpxClient", return_value=async_http), \
                patch("langchain_openai.ChatOpenAI", side_effect=ValueError("fixture-error")), \
                self.assertRaises(ValueError):
            LegalAnswerGenerator(provider="openai", model="gpt-fixture", api_key="fixture-key", own_clients=True)
        sync_http.close.assert_called_once()
        async_http.aclose.assert_awaited_once()


class RetrieverResourceTests(unittest.TestCase):
    def test_failed_initialization_closes_qdrant(self):
        from Sources.rag_core.retriever import TrafficHybridRetriever
        client = Mock()
        with patch("Sources.rag_core.retriever.QdrantClient", return_value=client), \
                patch("Sources.rag_core.retriever.SentenceTransformer", side_effect=ValueError("fixture-error")), \
                self.assertRaises(ValueError):
            TrafficHybridRetriever()
        client.close.assert_called_once()

    def test_model_steps_are_locked_but_qdrant_calls_can_overlap(self):
        from Sources.rag_core.retriever import TrafficHybridRetriever
        model_entered, release_model, second_attempted, second_encoded = Event(), Event(), Event(), Event()
        network_barrier = Barrier(2)
        counters_lock = Lock()
        active = maximum = count = 0
        class Model:
            def encode(inner, *args, **kwargs):
                nonlocal active, maximum, count
                with counters_lock:
                    call = count; count += 1; active += 1; maximum = max(active, maximum)
                if call == 0:
                    model_entered.set()
                    if not release_model.wait(5): raise AssertionError("Model not released")
                else:
                    second_encoded.set()
                with counters_lock: active -= 1
                return SimpleNamespace(tolist=lambda: [0.0, 1.0])
        client = Mock()
        def query(**kwargs):
            network_barrier.wait(timeout=5)
            return SimpleNamespace(points=[])
        client.query_points.side_effect = query
        with patch("Sources.rag_core.retriever.QdrantClient", return_value=client) as make_client, \
                patch("Sources.rag_core.retriever.SentenceTransformer", return_value=Model()) as make_model, \
                patch.object(TrafficHybridRetriever, "_build_bm25_corpus"):
            retriever = TrafficHybridRetriever(qdrant_timeout=17)
        retriever._bm25_index = SimpleNamespace(get_scores=lambda _: [])
        def second_query():
            second_attempted.set()
            return retriever.get_relevant_chunks("second")
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(retriever.get_relevant_chunks, "first")
                self.assertTrue(model_entered.wait(5))
                second = pool.submit(second_query)
                self.assertTrue(second_attempted.wait(5))
                self.assertFalse(second_encoded.wait(0.05))
                release_model.set()
                self.assertEqual(first.result(timeout=5), [])
                self.assertEqual(second.result(timeout=5), [])
            self.assertEqual(maximum, 1)
            make_model.assert_called_once()
            self.assertEqual(make_client.call_args.kwargs["timeout"], 17)
        finally:
            release_model.set()
            retriever.close()
        client.close.assert_called_once()
        self.assertIsNone(retriever.model)

    def test_tavily_does_not_close_borrowed_clients(self):
        from Sources.agentic_rag.web_search import TavilySearchTool
        borrowed = Mock()
        TavilySearchTool(client=borrowed).close()
        borrowed.close.assert_not_called()


if __name__ == "__main__":
    unittest.main()
