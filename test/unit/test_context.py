import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from Sources.application.context import QueryRewriter, history_window


class ContextTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.rewriter = QueryRewriter("fixture", timeout=.05)
        self.history = [("Ô tô vượt đèn đỏ?", "Câu trả lời", "answered")]

    async def test_first_and_change_of_topic(self):
        self.rewriter._request = AsyncMock(side_effect=AssertionError)
        first = await self.rewriter.resolve("Còn xe máy thì sao?", [])
        self.assertEqual(first.result.answer_status, "clarification_required")
        query = "Bao nhiêu tuổi được thi bằng lái xe máy?"
        self.assertEqual((await self.rewriter.resolve(query, self.history)).query, query)
        self.rewriter._request.assert_not_called()
        from Sources.application.context import independent
        self.assertFalse(independent("Bao nhiêu tuổi được thi bằng lái xe đó?"))

    async def test_year_preserves_original_intent(self):
        question = "Ô tô vượt đèn đỏ bị phạt bao nhiêu?"
        result = await self.rewriter.resolve("Năm 2023 thì sao?", [(question, "x", "answered")])
        self.assertEqual(result.query, "Ô tô vượt đèn đỏ bị phạt bao nhiêu nếu vi phạm xảy ra năm 2023?")

    async def test_timeout_and_invalid_answer(self):
        self.rewriter._request = AsyncMock(side_effect=asyncio.TimeoutError)
        result = await self.rewriter.resolve("Còn xe máy?", self.history)
        self.assertTrue(result.result.error.retryable)
        self.assertIsNone(result.query)
        self.assertEqual(result.usage["measurement"], "unknown")

    async def test_correction_and_usage(self):
        self.rewriter._request = AsyncMock(return_value=SimpleNamespace(
            stop_reason="end_turn", usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            content=[SimpleNamespace(type="text", text='{"action":"rewrite","text":"Xe máy vượt đèn đỏ năm 2023?"}')]))
        result = await self.rewriter.resolve("Còn xe máy năm 2023?", self.history)
        self.assertEqual(result.query, "Xe máy vượt đèn đỏ năm 2023?")
        self.assertAlmostEqual(result.usage["estimated_cost_usd"], .00002)
        invalid = await self.rewriter.resolve("Còn xe máy năm 2024?", self.history)
        self.assertIsNone(invalid.query)
        self.assertTrue(invalid.result.error.retryable)

    def test_long_chat_and_clarification(self):
        history = [(str(i), "x", "answered") for i in range(100)]
        history[-1] = ("99", "Bạn đi xe gì?", "clarification_required")
        window = history_window(history)
        self.assertEqual([x["user"] for x in window], list(map(str, range(94, 100))))
        self.assertEqual(window[-1]["clarification"], "Bạn đi xe gì?")
        self.assertEqual(history_window([("x"*4000, "x", "answered")]), [])
