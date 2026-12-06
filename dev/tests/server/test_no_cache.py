import io
import json

from PIL import Image

from dev.tests.server_fixtures import (
    FakeRuntime,
    Harness,
    HarnessTestCase,
    chat_body,
    responses_body,
)
from server import images as image_input
from server import protocol as wire


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(12, 34, 56)).save(buf, format="PNG")
    return buf.getvalue()


class NoCacheTests(HarnessTestCase):
    def test_chat_no_cache_sets_wire_flag_and_skips_tokenizer_cache(self):
        rt = FakeRuntime()
        harness = Harness(rt)
        self.addCleanup(harness.close)

        long_text = "Confidential paragraph. " * 40
        status, _, raw = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(
                messages=[{"role": "user", "content": long_text}],
                no_cache=True,
            ),
        )
        self.assertEqual(status, 200, raw)
        self.assertEqual(len(rt.requests), 1)
        self.assertTrue(rt.requests[0].frame.flags & wire.RequestFlag.NO_CACHE)
        self.assertEqual(harness.app.prompt_tokenizer.stats()["entries"], 0)

    def test_image_cache_no_cache_bypasses_lru_entries(self):
        cache = image_input.ImageCache()
        payload = _png_bytes()
        prepared = cache.prepare(payload, image_input.MAX_PIXELS, no_cache=True)
        self.assertGreater(len(prepared.pixels), 0)
        self.assertEqual(cache.stats()["entries"], 0)
        self.assertEqual(cache.stats()["bytes"], 0)

    def test_responses_no_cache_disables_store_and_rejects_store_true(self):
        rt = FakeRuntime()
        harness = Harness(rt)
        self.addCleanup(harness.close)

        status, _, raw = harness.request(
            "POST",
            "/v1/responses",
            responses_body(input="Sensitive document", no_cache=True),
        )
        body = json.loads(raw)
        self.assertEqual(status, 200, body)
        self.assertIs(body["store"], False)
        self.assertTrue(rt.requests[0].frame.flags & wire.RequestFlag.NO_CACHE)
        self.assertEqual(harness.app.response_store.stats()["entries"], 0)

        bad_status, _, _ = harness.request(
            "POST",
            "/v1/responses",
            responses_body(input="Sensitive document", no_cache=True, store=True),
        )
        self.assertEqual(bad_status, 400)

    def test_invalid_no_cache_rejected_with_400(self):
        harness = Harness(FakeRuntime())
        self.addCleanup(harness.close)
        status, _, _ = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(no_cache="yes"),
        )
        self.assertEqual(status, 400)

    def test_messages_no_cache_sets_wire_flag(self):
        rt = FakeRuntime()
        harness = Harness(rt)
        self.addCleanup(harness.close)
        status, _, raw = harness.request(
            "POST",
            "/v1/messages",
            {
                "model": "test-model",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Private note"}],
                "no_cache": True,
            },
        )
        self.assertEqual(status, 200, raw)
        self.assertTrue(rt.requests[0].frame.flags & wire.RequestFlag.NO_CACHE)
