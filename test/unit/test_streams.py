from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from Sources.api.streams import EventStream, StreamLimits
from Sources.application.run_models import EventPage, RunOperationError


class StreamTests(IsolatedAsyncioTestCase):
    def test_instance_capacity_and_reuse(self):
        limits = StreamLimits()
        for i in range(10):
            limits.acquire(str(i))
        with self.assertRaises(RunOperationError) as error:
            limits.acquire("new")
        self.assertEqual(error.exception.code, "STREAM_LIMIT")
        limits.release("0")
        limits.acquire("new")

    async def test_observer_deadline(self):
        repo = AsyncMock()
        stream = EventStream(repo, StreamLimits(), "owner", "run", EventPage((), False), 0)
        with patch("Sources.api.streams.monotonic", side_effect=[0, 0, 300]):
            self.assertEqual([item async for item in stream.frames()], [])
        repo.read_events.assert_not_awaited()

    async def test_read_error_has_no_cursor_or_private_details(self):
        repo = AsyncMock()
        repo.read_events.side_effect = RuntimeError("private detail")
        stream = EventStream(repo, StreamLimits(), "owner", "run", EventPage((), False), 0)
        with patch("Sources.api.streams.POLL_SECONDS", 0):
            frames = [item async for item in stream.frames()]
        self.assertEqual(len(frames), 1)
        self.assertIn("event: stream.error", frames[0])
        self.assertNotIn("private detail", frames[0])
        self.assertNotIn("id:", frames[0])
