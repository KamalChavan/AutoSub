"""OpenAI provider adapters: Responses API & Chat Completions translation + Whisper / gpt-transcribe STT."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from src.http_client import ProviderApiError, post_json, post_multipart
from src.providers.background import BackgroundRequests, is_background_unsupported
from src.providers.base import (
    ModelSpec,
    ProviderSettings,
    TranscribeChunkResult,
    TranscribedWord,
    TranscribeProvider,
    TranslateBatchResult,
    TranslateProvider,
    parse_json_response_text,
)

DEFAULT_OPENAI_REF_TRANSCRIBE_MODEL = "gpt-transcribe"

_UNTIMESTAMPED_STT_MODELS = (
    "gpt-transcribe",
    "gpt-live-transcribe",
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
)
_GPT_TRANSCRIBE_PREFIXES = (
    "gpt-transcribe",
    "gpt-live-transcribe",
)
_ISO639_3_TO_1: dict[str, str] = {
    "afr": "af", "alb": "sq", "sqi": "sq", "ara": "ar", "arm": "hy", "hye": "hy",
    "aze": "az", "bel": "be", "ben": "bn", "bos": "bs", "bul": "bg", "bur": "my",
    "mya": "my", "cat": "ca", "ces": "cs", "cze": "cs", "chi": "zh", "cmn": "zh",
    "zho": "zh", "yue": "zh", "dan": "da", "deu": "de", "ger": "de", "dut": "nl",
    "nld": "nl", "ell": "el", "gre": "el", "eng": "en", "est": "et", "fas": "fa",
    "per": "fa", "fil": "tl", "tgl": "tl", "fin": "fi", "fra": "fr", "fre": "fr",
    "geo": "ka", "kat": "ka", "guj": "gu", "heb": "he", "hin": "hi", "hrv": "hr",
    "hun": "hu", "ice": "is", "isl": "is", "ind": "id", "ita": "it", "jpn": "ja",
    "kan": "kn", "kaz": "kk", "khm": "km", "kor": "ko", "lav": "lv", "lit": "lt",
    "mac": "mk", "mkd": "mk", "mal": "ml", "mar": "mr", "may": "ms", "msa": "ms",
    "mon": "mn", "nep": "ne", "nor": "no", "nob": "nb", "nno": "nn", "pan": "pa",
    "pol": "pl", "por": "pt", "ron": "ro", "rum": "ro", "rus": "ru", "sin": "si",
    "slk": "sk", "slo": "sk", "slv": "sl", "spa": "es", "srp": "sr", "swa": "sw",
    "swe": "sv", "tam": "ta", "tel": "te", "tha": "th", "tur": "tr", "ukr": "uk",
    "urd": "ur", "uzb": "uz", "vie": "vi",
}
_FORBIDDEN_KEYWORD_CHARS_RE = re.compile(r"[<>\r\n]+")
_NO_NONE_REASONING_PREFIXES = (
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6.1-sol",
    "gpt-6-astra",
)
_NO_FLEX_TIER_PREFIXES = (
    "gpt-6.2-sol",
    "gpt-6.2-astra",
)


def _bare_model_id(model: str) -> str:
    cleaned = model.strip().lower()
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    return cleaned


def is_openai_reasoning_model(model: str) -> bool:
    """Return True if the model belongs to an OpenAI reasoning family (GPT-6 / GPT-5 / o-series)."""
    bare = _bare_model_id(model)
    return bare.startswith(("gpt-6", "gpt-5", "o1", "o3", "o4"))


def _resolve_reasoning_effort(model: str, configured_effort: str) -> str:
    bare = _bare_model_id(model)
    effort = (configured_effort or "").strip().lower()
    if effort:
        if effort == "none" and any(bare.startswith(p) for p in _NO_NONE_REASONING_PREFIXES):
            raise ValueError(f"{model} 不支持 reasoning_effort='none'，请改用 low / medium / high")
        return effort
    if is_openai_reasoning_model(model):
        return "low"
    return ""


def extract_responses_text(resp: dict[str, Any], *, provider_name: str = "OpenAI") -> str:
    """Extract assistant output text from an OpenAI `/v1/responses` JSON payload."""
    direct = resp.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    chunks: list[str] = []
    for item in resp.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") not in (None, "message"):
            continue
        for part in item.get("content") or []:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "refusal":
                raise ProviderApiError(
                    "refusal",
                    str(part.get("refusal") or "模型拒绝输出"),
                    http_status=400,
                    provider=provider_name,
                )
            if ptype in ("output_text", "text"):
                txt = part.get("text")
                if isinstance(txt, str):
                    chunks.append(txt)
    return "".join(chunks).strip()


def extract_chat_completions_text(resp: dict[str, Any], *, provider_name: str = "OpenAI") -> str:
    """Extract assistant output text from a `/v1/chat/completions` JSON payload."""
    choices = resp.get("choices") or []
    if not choices:
        raise ProviderApiError("empty_choices", "未返回有效候选结果", http_status=503, provider=provider_name)
    msg = choices[0].get("message") or {}
    if msg.get("refusal"):
        raise ProviderApiError("refusal", str(msg["refusal"]), http_status=400, provider=provider_name)
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [str(p.get("text") or "") for p in content if isinstance(p, dict)]
        return "".join(parts).strip()
    return ""


class OpenAITranslateProvider(TranslateProvider):
    """OpenAI translator supporting `/v1/responses` (recommended for GPT-6.2) and `/v1/chat/completions`."""

    def __init__(
        self,
        settings: ProviderSettings,
        *,
        post_fn: Callable[..., dict[str, Any]] | None = None,
        background: BackgroundRequests | None = None,
    ) -> None:
        super().__init__(settings)
        self.post_fn = post_fn or post_json
        self.background = background
        self._sync_models: set[str] = set()

    def _auth_headers(self) -> dict[str, str]:
        headers = dict(self.settings.extra_headers)
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def _generate_via_responses(
        self,
        spec: ModelSpec,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> TranslateBatchResult:
        api_base = (self.settings.api_base or "https://api.openai.com/v1").rstrip("/")
        url = f"{api_base}/responses"
        reasoning_effort = _resolve_reasoning_effort(spec.model, spec.reasoning_effort)
        bare = _bare_model_id(spec.model)

        # GPT-6.2 appends top-level `instructions` after `input`; placing reusable system_prompt as
        # the first `developer` message in `input` keeps the prefix cacheable across subtitle batches.
        payload: dict[str, Any] = {
            "model": spec.model,
            "input": [
                {"role": "developer", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "text": {"format": {"type": "json_object"}},
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        elif spec.temperature is not None:
            payload["temperature"] = spec.temperature
        elif not is_openai_reasoning_model(spec.model):
            payload["temperature"] = 0.2

        tier = (spec.service_tier or "").strip().lower()
        if tier and tier not in ("standard", "default", "auto"):
            if tier == "flex" and any(bare.startswith(p) for p in _NO_FLEX_TIER_PREFIXES):
                pass
            else:
                payload["service_tier"] = tier

        options = {
            "headers": self._auth_headers(),
            "proxy": self.settings.proxy,
            "timeout": self.settings.timeout_seconds,
            "provider_name": self.settings.name,
        }
        resp = None
        if self.background is not None and spec.model not in self._sync_models:
            try:
                resp = self.background.run(url, payload, post_fn=self.post_fn, **options)
            except ProviderApiError as exc:
                if not is_background_unsupported(exc):
                    raise
                self._sync_models.add(spec.model)
                self.background.emit(f"  [{spec.display_label}] 接口不支持原生后台模式，改用同步 Responses。")
        if resp is None:
            resp = self.post_fn(url, payload, **options)
        raw_text = extract_responses_text(resp, provider_name=self.settings.name)
        if not raw_text:
            raise ProviderApiError("empty_output", "未返回有效文本内容", http_status=503, provider=self.settings.name)
        parsed = parse_json_response_text(raw_text, provider_name=self.settings.name)
        usage = resp.get("usage") or {}
        in_details = usage.get("input_tokens_details") or {}
        return TranslateBatchResult(
            parsed=parsed,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cached_tokens=int(in_details.get("cached_tokens") or 0),
            service_tier=str(resp.get("service_tier") or spec.service_tier or "standard"),
        )

    def _generate_via_chat_completions(
        self,
        spec: ModelSpec,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> TranslateBatchResult:
        api_base = (self.settings.api_base or "https://api.openai.com/v1").rstrip("/")
        url = f"{api_base}/chat/completions"
        reasoning_effort = _resolve_reasoning_effort(spec.model, spec.reasoning_effort)
        bare = _bare_model_id(spec.model)

        payload: dict[str, Any] = {
            "model": spec.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        else:
            payload["temperature"] = 0.2 if spec.temperature is None else spec.temperature

        tier = (spec.service_tier or "").strip().lower()
        if tier and tier not in ("standard", "default", "auto"):
            if not (tier == "flex" and any(bare.startswith(p) for p in _NO_FLEX_TIER_PREFIXES)):
                payload["service_tier"] = tier

        resp = self.post_fn(
            url,
            payload,
            headers=self._auth_headers(),
            proxy=self.settings.proxy,
            timeout=self.settings.timeout_seconds,
            provider_name=self.settings.name,
        )
        raw_text = extract_chat_completions_text(resp, provider_name=self.settings.name)
        if not raw_text:
            raise ProviderApiError("empty_output", "未返回有效文本内容", http_status=503, provider=self.settings.name)
        parsed = parse_json_response_text(raw_text, provider_name=self.settings.name)
        usage = resp.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        return TranslateBatchResult(
            parsed=parsed,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=int(prompt_details.get("cached_tokens") or 0),
            service_tier=str(resp.get("service_tier") or spec.service_tier or "standard"),
        )

    def generate_json(
        self,
        spec: ModelSpec,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> TranslateBatchResult:
        mode = (self.settings.api_mode or "responses").strip().lower()
        if mode == "chat_completions":
            if self.background is not None and spec.model not in self._sync_models:
                self._sync_models.add(spec.model)
                self.background.emit(f"  [{spec.display_label}] Chat Completions 无原生后台模式，继续同步调用。")
            return self._generate_via_chat_completions(spec, system_prompt=system_prompt, user_prompt=user_prompt)
        return self._generate_via_responses(spec, system_prompt=system_prompt, user_prompt=user_prompt)


def extract_whisper_verbose_words(resp: dict[str, Any]) -> list[TranscribedWord]:
    """Extract chunk-local word (or fallback segment) timestamps from `verbose_json` responses."""
    raw_words = resp.get("words") or []
    words: list[TranscribedWord] = []
    if raw_words:
        for item in raw_words:
            if not isinstance(item, dict):
                continue
            txt = str(item.get("word") or item.get("text") or "").strip()
            if not txt:
                continue
            start = float(item.get("start") or 0.0)
            end = float(item.get("end") or start)
            words.append(TranscribedWord(start=start, end=end, text=txt, space_before=True))
        if words:
            return words

    for seg in resp.get("segments") or []:
        if not isinstance(seg, dict):
            continue
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        words.append(TranscribedWord(start=start, end=end, text=txt, space_before=True))
    return words


def is_untimestamped_stt_model(model: str) -> bool:
    """Return True if the OpenAI STT model returns text only without word/segment timestamps."""
    bare = _bare_model_id(model)
    return any(bare == m or bare.startswith(f"{m}-") for m in _UNTIMESTAMPED_STT_MODELS)


def is_gpt_transcribe_model(model: str) -> bool:
    """Return True if the model belongs to OpenAI's `gpt-transcribe` family (`languages[]` + free `keywords[]`)."""
    bare = _bare_model_id(model)
    return any(bare == m or bare.startswith(f"{m}-") for m in _GPT_TRANSCRIBE_PREFIXES)


def normalize_openai_language_code(code: str) -> str:
    """Normalize ISO-639-3 / BCP-47 language codes (e.g. `rus`, `eng`, `zh_CN`) for OpenAI STT APIs."""
    raw = (code or "").strip().lower().replace("_", "-")
    if not raw:
        return ""
    if raw in _ISO639_3_TO_1:
        return _ISO639_3_TO_1[raw]
    if "-" in raw:
        prefix, rest = raw.split("-", 1)
        mapped = _ISO639_3_TO_1.get(prefix, prefix)
        # Keep short regional tags like zh-cn / zh-tw / pt-br; collapse redundant 3-letter prefix
        if len(mapped) == 2 and rest and len(rest) <= 4 and rest.isalnum():
            return f"{mapped}-{rest}" if mapped in ("zh", "pt", "es", "en", "fr") else mapped
        return mapped
    return raw


def sanitize_openai_keywords(keywords: Sequence[str], *, max_terms: int = 300) -> list[str]:
    """Sanitize `keywords[]` for OpenAI `gpt-transcribe` (single-line, no `<`, `>`, CR, or LF; deduplicated)."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in keywords:
        cleaned = _FORBIDDEN_KEYWORD_CHARS_RE.sub(" ", str(raw or ""))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if max_terms > 0 and len(out) >= max_terms:
            break
    return out


def sanitize_openai_prompt(prompt: str, *, max_chars: int = 800) -> str:
    """Sanitize and length-cap an OpenAI STT prompt string so the request is never rejected."""
    cleaned = re.sub(r"[\r\n\t]+", " ", str(prompt or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        cut = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
        cleaned = cut or cleaned[:max_chars].strip()
    return cleaned


def _extract_detected_languages(resp: dict[str, Any]) -> str:
    langs_raw = resp.get("languages")
    codes: list[str] = []
    if isinstance(langs_raw, list):
        for item in langs_raw:
            if isinstance(item, dict):
                code = str(item.get("code") or item.get("language") or "").strip()
            else:
                code = str(item or "").strip()
            if code and code not in codes:
                codes.append(code)
    if codes:
        return ",".join(codes)
    single = str(resp.get("language") or "").strip()
    return single or "auto"


class OpenAICompatTranscribeProvider(TranscribeProvider):
    """OpenAI-compatible `/v1/audio/transcriptions` adapter.

    - Primary mode (default): requires native `verbose_json` word/segment timestamps (rejects untimestamped models).
    - Reference mode (`options={"allow_untimestamped": True}`): supports `gpt-transcribe` (with `languages[]`,
      free `keywords[]`, and `prompt`) and `gpt-4o-transcribe` as untimestamped reference tracks without mutating
      the primary SRT timeline.
    """

    max_chunk_bytes = 24 * 1024 * 1024  # 24 MB headroom below OpenAI/Groq 25 MB upload limit

    def __init__(
        self,
        settings: ProviderSettings,
        *,
        multipart_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(settings)
        self.multipart_fn = multipart_fn or post_multipart

    def supports_word_timestamps(self, model: str) -> bool:
        return not is_untimestamped_stt_model(model)

    def supports_free_keywords(self, model: str) -> bool:
        return is_gpt_transcribe_model(model)

    def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        model: str,
        options: dict[str, Any] | None = None,
        max_retries: int = 6,
        sleep_fn: Callable[[float], None] = time.sleep,
        progress_fn: Callable[[str], None] | None = None,
    ) -> TranscribeChunkResult:
        opts = options or {}
        untimestamped = is_untimestamped_stt_model(model)
        allow_untimestamped = bool(opts.get("allow_untimestamped", False))

        if untimestamped and not allow_untimestamped:
            raise ValueError(
                f"模型 `{model}` 不提供原生词级/段级时间戳，暂不适用于主轨字幕转录；"
                "请继续使用 `elevenlabs/scribe_v3`、`gemini/gemini-3.5-transcribe` 或支持 `verbose_json` 时间戳的 Whisper 兼容模型作为主轨，"
                f"并将 `{model}` 用作双 ASR 参考纠错轨（`--ref-model openai/{model}`）。"
            )

        api_base = (self.settings.api_base or "https://api.openai.com/v1").rstrip("/")
        url = f"{api_base}/audio/transcriptions"

        if untimestamped:
            fields: list[tuple[str, str]] = [
                ("model", model),
                ("response_format", "json"),
            ]
            if is_gpt_transcribe_model(model):
                raw_langs: list[str] = []
                primary_lang = str(opts.get("language_code") or "").strip()
                if primary_lang:
                    raw_langs.append(primary_lang)
                for sec in opts.get("secondary_language_codes") or []:
                    if str(sec).strip():
                        raw_langs.append(str(sec).strip())
                seen_langs: set[str] = set()
                for raw_code in raw_langs:
                    norm = normalize_openai_language_code(raw_code)
                    if norm and norm not in seen_langs:
                        seen_langs.add(norm)
                        fields.append(("languages[]", norm))
                keywords = sanitize_openai_keywords(opts.get("keywords") or [])
                for kw in keywords:
                    fields.append(("keywords[]", kw))
            else:
                lang_code = normalize_openai_language_code(str(opts.get("language_code") or ""))
                if lang_code:
                    fields.append(("language", lang_code))
            prompt = sanitize_openai_prompt(str(opts.get("prompt") or ""))
            if prompt:
                fields.append(("prompt", prompt))
        else:
            fields = [
                ("model", model),
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "word"),
                ("timestamp_granularities[]", "segment"),
            ]
            lang_code = normalize_openai_language_code(str(opts.get("language_code") or ""))
            if lang_code:
                fields.append(("language", lang_code))
            prompt = sanitize_openai_prompt(str(opts.get("prompt") or ""))
            if prompt:
                fields.append(("prompt", prompt))

        headers = dict(self.settings.extra_headers)
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"

        timeout = max(360, int(self.settings.timeout_seconds or 360))
        last_err: Exception | None = None

        for attempt in range(1, max(1, max_retries) + 1):
            try:
                resp = self.multipart_fn(
                    url,
                    fields=fields,
                    files=[("file", audio_path, "audio/mpeg")],
                    headers=headers,
                    proxy=self.settings.proxy,
                    timeout=timeout,
                    provider_name=self.settings.name,
                )
                if untimestamped:
                    text = str(resp.get("text") or "").strip()
                    lang = _extract_detected_languages(resp)
                    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
                    dur = usage.get("seconds") if usage.get("seconds") is not None else resp.get("duration")
                    summary = f"语种: {lang}" + (f" | 时长: {float(dur):.1f}s" if dur is not None else "")
                    return TranscribeChunkResult(words=[], text=text, usage_summary=summary, raw_response=resp)
                words = extract_whisper_verbose_words(resp)
                lang = str(resp.get("language") or "auto")
                dur = resp.get("duration")
                summary = f"语种: {lang}" + (f" | 时长: {float(dur):.1f}s" if dur is not None else "")
                return TranscribeChunkResult(words=words, usage_summary=summary, raw_response=resp)
            except ProviderApiError as api_err:
                last_err = api_err
                if api_err.is_billing_or_quota_exhausted:
                    raise
                if api_err.is_429_rate_limit and attempt < max_retries:
                    wait_s = (api_err.retry_after_seconds + 2) if api_err.retry_after_seconds else min(30, 5 * attempt)
                    if progress_fn:
                        progress_fn(f"    [{self.settings.name} 限流 {attempt}/{max_retries}] 触发 429，等待 {wait_s}s 后重试...")
                    sleep_fn(wait_s)
                    continue
                if api_err.is_503_transient and attempt < max_retries:
                    wait_s = min(30, 8 * attempt)
                    if progress_fn:
                        progress_fn(f"    [{self.settings.name} 高负载 {attempt}/{max_retries}] 遇到 {api_err.code}，{wait_s}s 后重试...")
                    sleep_fn(wait_s)
                    continue
                raise
            except Exception as exc:
                last_err = exc
                if attempt < max_retries:
                    wait_s = min(30, 8 * attempt)
                    if progress_fn:
                        progress_fn(f"    [{self.settings.name} 重试 {attempt}/{max_retries}] 网络/异常 ({type(exc).__name__})，{wait_s}s 后重试...")
                    sleep_fn(wait_s)
                    continue
                raise

        raise RuntimeError(f"{self.settings.name} {model} 调用失败: {last_err}")
