import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from main import main
from src.cache import ResultCache
from src.http_client import ProviderApiError
from src.providers import ModelSpec, ProviderSettings, create_translate_provider
from src.providers.background import BackgroundPendingError, BackgroundRequests
from src.translate import SubtitleTranslator


class TestBackgroundTranslation(unittest.TestCase):
    def test_openai_retries_retrieval_without_resubmitting(self):
        post = Mock(return_value={"id": "resp_1", "status": "queued"})
        get = Mock(side_effect=[
            ProviderApiError("network_error", "timed out", http_status=503),
            {"id": "resp_1", "status": "in_progress"},
            {"id": "resp_1", "status": "completed", "output_text": '{"keep": []}', "usage": {"input_tokens": 11}},
        ])
        provider = create_translate_provider(
            ProviderSettings("openai", "openai", "test", "https://api.example/v1"),
            post_fn=post, background=BackgroundRequests(get_fn=get, sleep_fn=lambda _: None),
        )
        result = provider.generate_json(ModelSpec("openai", "gpt-6.2-sol"), system_prompt="system", user_prompt="input")
        self.assertEqual(result.parsed, {"keep": []})
        self.assertEqual(result.input_tokens, 11)
        post.assert_called_once()
        self.assertTrue(post.call_args.args[1]["background"])
        self.assertEqual([call.args[0] for call in get.call_args_list], ["https://api.example/v1/responses/resp_1"] * 3)
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer test")

    def test_restarting_uses_the_saved_id(self):
        settings = ProviderSettings("openai", "openai", "test", "https://api.example/v1")
        spec = ModelSpec("openai", "gpt-6.2-sol")
        post = Mock(return_value={"id": "resp_1", "status": "queued"})
        response = Mock(return_value={"id": "resp_1", "status": "completed", "output_text": '{"keep": []}'})
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.db"
            interrupted = create_translate_provider(
                settings, post_fn=post,
                background=BackgroundRequests(cache=ResultCache(db), get_fn=Mock(side_effect=KeyboardInterrupt)),
            )
            with self.assertRaises(KeyboardInterrupt):
                interrupted.generate_json(spec, system_prompt="system", user_prompt="input")
            resumed = create_translate_provider(
                settings, post_fn=post, background=BackgroundRequests(cache=ResultCache(db), get_fn=response),
            )
            result = resumed.generate_json(spec, system_prompt="system", user_prompt="input")
            self.assertEqual(result.parsed, {"keep": []})
            self.assertNotIn("background", ResultCache(db).stats()["by_namespace"])
        post.assert_called_once()
        self.assertTrue(response.call_args.args[0].endswith("/resp_1"))

    def test_poll_timeouts_retry_until_the_total_wait_expires(self):
        settings = ProviderSettings("openai", "openai", "test", "https://api.example/v1")
        spec = ModelSpec("openai", "gpt-6.2-sol")
        post = Mock(return_value={"id": "resp_1", "status": "queued"})
        get = Mock(side_effect=ProviderApiError("network_error", "timed out", http_status=503))
        elapsed = 0

        def advance(seconds):
            nonlocal elapsed
            elapsed += seconds

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.db"
            waiting = create_translate_provider(
                settings,
                post_fn=post,
                background=BackgroundRequests(
                    wait_seconds=8, poll_interval_seconds=3, cache=ResultCache(db), get_fn=get, sleep_fn=advance,
                ),
            )
            with (
                patch("src.providers.background.time.monotonic", side_effect=lambda: elapsed),
                self.assertRaisesRegex(BackgroundPendingError, "resp_1.*8 秒"),
            ):
                waiting.generate_json(spec, system_prompt="system", user_prompt="input")
            self.assertEqual(elapsed, 8)
            self.assertEqual([call.kwargs["timeout"] for call in get.call_args_list], [8, 5, 2])
            self.assertEqual(ResultCache(db).stats()["by_namespace"]["background"], 1)
        post.assert_called_once()

    def test_pending_job_does_not_trigger_the_model_fallback_chain(self):
        post = Mock(return_value={"id": "resp_1", "status": "queued"})
        with patch("src.providers.background.get_json", side_effect=ProviderApiError("forbidden", "denied", http_status=403)):
            translator = SubtitleTranslator(
                models=["openai/gpt-6.2-sol", "gemini/gemini-4-hydrogen"],
                providers_map={
                    "openai": ProviderSettings("openai", "openai", "openai-test", ""),
                    "gemini": ProviderSettings("gemini", "gemini", "gemini-test", ""),
                },
                post_fn=post, background=True,
            )
        with self.assertRaisesRegex(BackgroundPendingError, "resp_1"):
            translator._call_json_with_fallback(
                system_prompt="system", user_prompt="input", task_label="test", action_desc="翻译",
            )
        post.assert_called_once()

    def test_gemini_interactions_result_and_json_format(self):
        post = Mock(return_value={"id": "int_1", "status": "in_progress"})
        get = Mock(return_value={
            "id": "int_1", "status": "completed",
            "steps": [
                {"type": "thought", "content": [{"type": "text", "text": "not output"}]},
                {"type": "model_output", "content": [{"type": "text", "text": '{"keep": []}'}]},
            ],
            "usage": {"total_output_tokens": 7},
        })
        provider = create_translate_provider(
            ProviderSettings("gemini", "gemini", "test", "https://api.example/v1beta"),
            post_fn=post, background=BackgroundRequests(get_fn=get),
        )
        result = provider.generate_json(
            ModelSpec("gemini", "gemini-4-hydrogen", thinking_level="HIGH"), system_prompt="system", user_prompt="input"
        )
        self.assertEqual(result.parsed, {"keep": []})
        self.assertEqual(result.output_tokens, 7)
        self.assertEqual(post.call_args.args[0], "https://api.example/v1beta/interactions")
        self.assertEqual(post.call_args.args[1]["generation_config"]["thinking_level"], "high")
        self.assertEqual(post.call_args.args[1]["response_format"]["mime_type"], "application/json")
        self.assertEqual(get.call_args.kwargs["headers"]["x-goog-api-key"], "test")

    def test_gemini_legacy_model_keeps_the_generate_content_path(self):
        post = Mock(side_effect=[
            ProviderApiError("NOT_FOUND", "Model is not available through Interactions", http_status=404),
            {"candidates": [{"content": {"parts": [{"text": '{"keep": []}'}]}}]},
        ])
        provider = create_translate_provider(
            ProviderSettings("gemini", "gemini", "test", "https://api.example/v1beta"),
            post_fn=post, background=BackgroundRequests(),
        )
        result = provider.generate_json(ModelSpec("gemini", "legacy"), system_prompt="system", user_prompt="input")
        self.assertEqual(result.parsed, {"keep": []})
        self.assertEqual(post.call_args.args[0], "https://api.example/v1beta/models/legacy:generateContent")
        self.assertNotIn("background", post.call_args.args[1])

    def test_compatible_responses_reverts_to_sync_only_when_unsupported(self):
        post = Mock(side_effect=[
            ProviderApiError("unsupported_parameter", "Unknown parameter: background", http_status=400),
            {"output_text": '{"keep": []}'},
            {"output_text": '{"keep": []}'},
        ])
        provider = create_translate_provider(
            ProviderSettings("gateway", "openai_compatible", "test", "https://api.example/v1", api_mode="responses"),
            post_fn=post, background=BackgroundRequests(),
        )
        spec = ModelSpec("gateway", "model")
        provider.generate_json(spec, system_prompt="system", user_prompt="first")
        provider.generate_json(spec, system_prompt="system", user_prompt="second")
        self.assertEqual(["background" in call.args[1] for call in post.call_args_list], [True, False, False])

    def test_cli_flag_passes_through_to_real_srt_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.yaml"
            cfg.write_text(
                'providers:\n  openai:\n    api_key: "test"\n'
                'translate:\n  models: ["openai/gpt-6.2-sol"]\n  resegment: false\n'
                'cache:\n  enabled: false\n',
                encoding="utf-8",
            )
            source = root / "source.srt"
            source.write_text("1\n00:00:00,100 --> 00:00:02,000\nHello.\n\n", encoding="utf-8")
            output = root / "out.srt"
            with (
                patch("src.translate.post_json", return_value={"id": "resp_1", "status": "queued"}) as post,
                patch("src.providers.background.get_json", return_value={
                    "id": "resp_1", "status": "completed", "output_text": '{"keep": [[1, "你好。"]]}',
                }),
            ):
                self.assertEqual(main([
                    "--config", str(cfg), "translate", str(source), "--background", "--bilingual", "-o", str(output)
                ]), 0)
                self.assertTrue(post.call_args.args[1]["background"])
            self.assertIn("你好。\nHello.", output.read_text(encoding="utf-8"))

    def test_failed_openai_job_with_overload_error_clears_cache_and_retries_fresh_job(self):
        import json

        class FakeHttpResp:
            def __init__(self, payload):
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        post = Mock(side_effect=[
            {"id": "resp_failed", "status": "queued"},
            {"id": "resp_ok", "status": "queued"},
        ])
        fake_opener = Mock()
        fake_opener.open.side_effect = [
            FakeHttpResp({
                "id": "resp_failed",
                "status": "failed",
                "error": {
                    "type": "service_unavailable_error",
                    "code": "server_is_overloaded",
                    "headers": {"retry-after": "6"},
                    "message": "Our servers are currently overloaded. Please try again later.",
                },
            }),
            FakeHttpResp({
                "id": "resp_ok",
                "status": "completed",
                "output_text": '{"keep": [[1, "你好。"]]}',
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cache.db"
            cache = ResultCache(db)
            translator = SubtitleTranslator(
                models=["openai/gpt-6.2-sol"],
                retry_503=3,
                providers_map={"openai": ProviderSettings("openai", "openai", "openai-test", "https://api.example/v1")},
                post_fn=post,
                sleep_fn=lambda _: None,
                cache=cache,
                background=True,
                background_timeout_seconds=60,
                background_poll_interval_seconds=1,
            )
            with patch("src.http_client._build_opener", return_value=fake_opener):
                res, _spec, _elapsed = translator._call_json_with_fallback(
                    system_prompt="system",
                    user_prompt="input",
                    task_label="test",
                    action_desc="翻译",
                )

            self.assertEqual(res.parsed, {"keep": [[1, "你好。"]]})
            self.assertEqual(post.call_count, 2)
            self.assertEqual(fake_opener.open.call_count, 2)
            self.assertNotIn("background", cache.stats()["by_namespace"])
