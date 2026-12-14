"""Multi-provider speech-to-text transcription pipeline (`autosub transcript`).

Decodes media to 16kHz mono PCM, runs local VAD compaction (`silero_onnx` / `silencedetect` / `none`),
dispatches compact chunks to the configured `TranscribeProvider` (ElevenLabs `scribe_v3`,
Gemini `gemini-3.5-transcribe`, or timestamped OpenAI-compatible Whisper endpoints), optionally runs
a parallel dual-ASR reference track (timestamped like `gemini-3.5-transcribe` or silence-windowed
untimestamped reference models like OpenAI `gpt-transcribe`), remaps native word-level timestamps
back to the original timeline, and writes `.srt` incrementally after each chunk.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from src.cache import ResultCache, build_result_cache, make_cache_key, sha256_file
from src.config import (
    DEFAULT_CONFIG_PATH,
    get_providers_config,
    load_engine_config,
    resolve_binary,
)
from src.http_client import delete_url, upload_resumable_file
from src.profile import (
    ProfileConfig,
    build_reference_stt_prompt,
    extract_glossary_keywords,
    load_profile,
    merge_glossaries,
    parse_var_overrides,
)
from src.providers import (
    ModelSpec,
    TranscribeChunkResult,
    TranscribedWord,
    TranscribeProvider,
    build_provider_settings,
    create_transcribe_provider,
    parse_model_spec,
)
from src.providers.elevenlabs import DEFAULT_ELEVENLABS_TRANSCRIBE_MODEL
from src.providers.gemini import (
    DEFAULT_GEMINI_TRANSCRIBE_MODEL,
    call_gemini_interactions_transcribe,
    extract_gemini_words,
)
from src.providers.openai import DEFAULT_OPENAI_REF_TRANSCRIBE_MODEL
from src.srt import (
    append_srt_cues,
    default_words_json_path,
    group_words_to_cues,
    map_word_to_original,
    save_words_json,
)
from src.vad import (
    SR,
    detect_speech_segments_silencedetect,
    detect_speech_segments_silero,
    pack_segments_into_chunks,
    probe_silero_vad_runtime,
    render_chunk_mp3,
)

DEFAULT_TRANSCRIBE_PROVIDER = "elevenlabs"
DEFAULT_TRANSCRIBE_MODEL = DEFAULT_ELEVENLABS_TRANSCRIBE_MODEL
DEFAULT_REF_MAX_CHUNK_SECONDS = 300.0
_MAX_UNTIMESTAMPED_REF_CHUNK_SECONDS = 540.0
_DEFAULT_REF_CONCURRENCY = 4
_MP3_48K_BYTES_PER_SEC_ESTIMATE = 6400.0  # 48 kbps = 6000 B/s + container overhead


def upload_audio_to_files_api(
    audio_path: Path,
    *,
    api_key: str,
    api_base: str = "https://generativelanguage.googleapis.com/v1beta",
    proxy: str = "",
) -> dict[str, Any]:
    return upload_resumable_file(
        audio_path,
        mime_type="audio/mp3",
        api_key=api_key,
        api_base=api_base,
        proxy=proxy,
        timeout=300,
    )


def delete_remote_file(
    file_name: str,
    *,
    api_key: str,
    api_base: str = "https://generativelanguage.googleapis.com/v1beta",
    proxy: str = "",
) -> None:
    if not file_name:
        return
    delete_url(
        f"{api_base.rstrip('/')}/{file_name}",
        api_key=api_key,
        proxy=proxy,
        timeout=30,
    )


def call_gemini_transcribe(
    file_uri: str,
    *,
    api_key: str,
    model: str = DEFAULT_GEMINI_TRANSCRIBE_MODEL,
    api_base: str = "https://generativelanguage.googleapis.com/v1beta",
    proxy: str = "",
    max_retries: int = 6,
    sleep_fn: Callable[[float], None] = time.sleep,
    post_fn: Callable[..., dict[str, Any]] | None = None,
    progress_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Call Gemini `/v1beta/interactions` with verbatim mode + word-level timestamps."""
    return call_gemini_interactions_transcribe(
        file_uri,
        api_key=api_key,
        model=model,
        api_base=api_base,
        proxy=proxy,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
        post_fn=post_fn,
        progress_fn=progress_fn,
    )


def map_transcribed_words_to_original(
    words: Sequence[TranscribedWord],
    seg_map: list[dict[str, float | int]],
) -> list[dict[str, Any]]:
    """Map provider-returned chunk-local `TranscribedWord` objects back to original media timeline."""
    mapped: list[dict[str, Any]] = []
    for w in words:
        seg_idx, os_, oe_ = map_word_to_original(w.start, w.end, seg_map)
        entry: dict[str, Any] = {
            "seg": seg_idx,
            "start": os_,
            "end": oe_,
            "text": w.text,
            "space_before": w.space_before,
        }
        if w.speaker_id:
            entry["speaker"] = w.speaker_id
        mapped.append(entry)
    return mapped


def extract_words_from_interaction(
    resp: dict[str, Any],
    seg_map: list[dict[str, float | int]],
) -> list[dict[str, Any]]:
    """Extract and remap words from a Gemini `/v1beta/interactions` payload."""
    words = extract_gemini_words(resp)
    return map_transcribed_words_to_original(words, seg_map)


def _default_model_for_provider(provider_name: str, protocol: str) -> str:
    if protocol == "elevenlabs":
        return DEFAULT_ELEVENLABS_TRANSCRIBE_MODEL
    if protocol == "gemini":
        return DEFAULT_GEMINI_TRANSCRIBE_MODEL
    if protocol == "openai":
        return "whisper-1"
    return DEFAULT_TRANSCRIBE_MODEL


def _default_ref_model_for_provider(provider_name: str, protocol: str) -> str:
    if protocol == "openai":
        return DEFAULT_OPENAI_REF_TRANSCRIBE_MODEL
    return _default_model_for_provider(provider_name, protocol)


def resolve_dual_asr_spec(
    tr_cfg: dict[str, Any],
    providers_cfg: dict[str, dict[str, Any]],
    *,
    primary_spec: ModelSpec,
    ref_enabled_override: bool | None = None,
    ref_provider_override: str | None = None,
    ref_model_override: str | None = None,
) -> ModelSpec | None:
    """Resolve optional reference ASR `ModelSpec` from YAML (`transcript.ref_*`) and CLI overrides."""
    if ref_enabled_override is False:
        return None
    enabled = (
        True
        if (ref_enabled_override is True or ref_model_override or ref_provider_override)
        else bool(tr_cfg.get("ref_enabled", False))
    )
    if not enabled:
        return None

    cfg_ref_provider = str(tr_cfg.get("ref_provider") or "").strip().lower()
    raw_ref_model = str(ref_model_override or tr_cfg.get("ref_model") or "").strip()
    eff_ref_provider = (ref_provider_override or cfg_ref_provider).strip().lower()

    if not raw_ref_model and eff_ref_provider:
        proto = str((providers_cfg.get(eff_ref_provider) or {}).get("protocol") or eff_ref_provider).strip().lower()
        raw_ref_model = _default_ref_model_for_provider(eff_ref_provider, proto)

    if not raw_ref_model:
        raise ValueError(
            "已启用双 ASR (transcript.ref_enabled=true)，但未配置参考模型；"
            "请在 config/defaults.yaml 中填写 `transcript.ref_model`（例如 `gpt-transcribe` 或 `gemini-3.5-transcribe`）"
            "或通过 `--ref-model` 指定"
        )

    ref_spec = parse_model_spec(
        raw_ref_model,
        default_provider=eff_ref_provider or "gemini",
        known_providers=providers_cfg,
        provider_override=ref_provider_override or (cfg_ref_provider or None),
    )
    if ref_spec.provider == primary_spec.provider and ref_spec.model == primary_spec.model:
        print(
            f"[提示] 双 ASR 参考轨 ({ref_spec.provider}/{ref_spec.model}) 与主转录模型相同，本轮自动跳过重复转录。",
            flush=True,
        )
        return None
    return ref_spec


def _asr_chunk_cache_key(
    audio_sha256: str,
    spec: ModelSpec,
    stt_options: dict[str, Any],
) -> str:
    return make_cache_key(
        "asr",
        {
            "v": "asr_v1",
            "audio_sha256": audio_sha256,
            "provider": spec.provider,
            "model": spec.model,
            "options": stt_options,
        },
    )


def _serialize_chunk_result(res: TranscribeChunkResult) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "usage_summary": res.usage_summary,
        "words": [
            {
                "start": float(w.start),
                "end": float(w.end),
                "text": str(w.text),
                "space_before": bool(w.space_before),
                "speaker_id": w.speaker_id,
            }
            for w in res.words
        ],
    }
    if res.text:
        payload["text"] = str(res.text)
    return payload


def _deserialize_chunk_result(data: dict[str, Any]) -> TranscribeChunkResult | None:
    raw_words = data.get("words")
    raw_text = str(data.get("text") or "")
    if not isinstance(raw_words, list) and not raw_text:
        return None
    words: list[TranscribedWord] = []
    for item in (raw_words or []):
        if not isinstance(item, dict):
            continue
        txt = str(item.get("text") or "")
        if not txt:
            continue
        words.append(
            TranscribedWord(
                start=float(item.get("start", 0.0)),
                end=float(item.get("end", 0.0)),
                text=txt,
                space_before=bool(item.get("space_before", True)),
                speaker_id=str(item["speaker_id"]) if item.get("speaker_id") else None,
            )
        )
    return TranscribeChunkResult(
        words=words,
        usage_summary=str(data.get("usage_summary") or ""),
        text=raw_text,
    )


def _build_ref_stt_options(
    *,
    tr_cfg: dict[str, Any],
    primary_stt_options: dict[str, Any],
    ref_provider: TranscribeProvider,
    ref_spec: ModelSpec,
    ref_is_untimestamped: bool,
    profile: ProfileConfig | None,
    vars_list: list[str] | None = None,
    extra_glossaries: list[str] | None = None,
) -> dict[str, Any]:
    """Construct reference-provider STT options without leaking glossary keywords to ElevenLabs."""
    if not ref_is_untimestamped and not ref_provider.supports_free_keywords(ref_spec.model):
        return dict(primary_stt_options)

    vars_override = parse_var_overrides(vars_list)
    explicit_ref_prompt = str(tr_cfg.get("ref_prompt") or "").strip()
    fallback_prompt = str(tr_cfg.get("prompt") or "").strip()
    ref_prompt = explicit_ref_prompt or fallback_prompt or build_reference_stt_prompt(
        profile, vars_override=vars_override,
    )

    ref_opts: dict[str, Any] = {
        "allow_untimestamped": bool(ref_is_untimestamped),
        "language_code": str(primary_stt_options.get("language_code") or "").strip(),
        "secondary_language_codes": list(primary_stt_options.get("secondary_language_codes") or []),
        "prompt": ref_prompt,
    }

    if ref_provider.supports_free_keywords(ref_spec.model):
        cfg_ref_kt = tr_cfg.get("ref_keyterms") or []
        if isinstance(cfg_ref_kt, str):
            cfg_ref_kt = [k.strip() for k in cfg_ref_kt.split(",") if k.strip()]
        explicit_terms = list(cfg_ref_kt) + list(primary_stt_options.get("keyterms") or [])
        use_glossary_kw = bool(tr_cfg.get("ref_glossary_keywords", True))
        max_kw = int(tr_cfg.get("ref_max_keywords", 300))

        merged_glossary: dict[str, dict[str, list[str]]] = {}
        if use_glossary_kw:
            g_paths: list[Path] = list(profile.glossaries) if profile is not None else []
            for extra in extra_glossaries or []:
                g_paths.append(Path(extra).resolve())
            existing_paths = [p for p in g_paths if p.is_file()]
            if existing_paths:
                merged_glossary = merge_glossaries(existing_paths)

        audio_langs = [ref_opts["language_code"], *ref_opts["secondary_language_codes"]]
        ref_opts["keywords"] = extract_glossary_keywords(
            merged_glossary,
            vars_override=vars_override,
            extra_terms=explicit_terms,
            audio_languages=audio_langs,
            max_terms=max_kw,
        )

    return ref_opts


def _transcribe_untimestamped_ref_windows(
    win_jobs: list[tuple[int, list[dict[str, float | int]], Path]],
    *,
    ref_provider: TranscribeProvider,
    ref_spec: ModelSpec,
    ref_stt_options: dict[str, Any],
    max_retries: int,
    effective_cache: ResultCache | None,
) -> list[tuple[int, list[dict[str, float | int]], TranscribeChunkResult | None, bool, float, Exception | None]]:
    """Run untimestamped reference windows concurrently with per-window SQLite caching."""
    total = len(win_jobs)
    results: list[
        tuple[int, list[dict[str, float | int]], TranscribeChunkResult | None, bool, float, Exception | None] | None
    ] = [None] * total
    pending: list[tuple[int, int, list[dict[str, float | int]], Path, str]] = []

    for pos, (w_idx, w_map, w_mp3) in enumerate(win_jobs):
        cache_key = ""
        cached_res: TranscribeChunkResult | None = None
        if effective_cache is not None:
            audio_hash = sha256_file(w_mp3)
            cache_key = _asr_chunk_cache_key(audio_hash, ref_spec, ref_stt_options)
            cached_raw = effective_cache.get("asr", cache_key)
            if cached_raw is not None:
                cached_res = _deserialize_chunk_result(cached_raw)
        if cached_res is not None and cached_res.text.strip():
            results[pos] = (w_idx, w_map, cached_res, True, 0.0, None)
        else:
            pending.append((pos, w_idx, w_map, w_mp3, cache_key))

    def _run_one(
        item: tuple[int, int, list[dict[str, float | int]], Path, str],
    ) -> tuple[int, int, list[dict[str, float | int]], TranscribeChunkResult | None, float, Exception | None]:
        pos, w_idx, w_map, w_mp3, cache_key = item
        t0 = time.perf_counter()
        try:
            res = ref_provider.transcribe_chunk(
                w_mp3,
                model=ref_spec.model,
                options=ref_stt_options,
                max_retries=max_retries,
                progress_fn=lambda msg: print(msg, flush=True),
            )
            elapsed = round(time.perf_counter() - t0, 2)
            if effective_cache is not None and cache_key and res.text.strip():
                effective_cache.set(
                    "asr",
                    cache_key,
                    _serialize_chunk_result(res),
                    meta={"provider": ref_spec.provider, "model": ref_spec.model, "mode": "window_ref"},
                )
            return pos, w_idx, w_map, res, elapsed, None
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            return pos, w_idx, w_map, None, elapsed, exc

    if pending:
        max_workers = min(_DEFAULT_REF_CONCURRENCY, len(pending))
        if max_workers <= 1:
            for item in pending:
                pos, w_idx, w_map, res, elapsed, err = _run_one(item)
                results[pos] = (w_idx, w_map, res, False, elapsed, err)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for pos, w_idx, w_map, res, elapsed, err in pool.map(_run_one, pending):
                    results[pos] = (w_idx, w_map, res, False, elapsed, err)

    return [r for r in results if r is not None]


def _fmt_mmss(seconds: float) -> str:
    total_s = max(0, int(round(seconds)))
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def transcribe_media_pair(
    input_path: Path,
    *,
    defaults_path: Path = DEFAULT_CONFIG_PATH,
    profile_name: str | None = None,
    vars_list: list[str] | None = None,
    extra_glossaries: list[str] | None = None,
    output_path: Path | None = None,
    ref_output_path: Path | None = None,
    words_output_path: Path | None = None,
    save_words_json_override: bool | None = None,
    vad_override: str | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    ref_enabled_override: bool | None = None,
    ref_provider_override: str | None = None,
    ref_model_override: str | None = None,
    ref_max_chunk_seconds_override: float | None = None,
    max_chunk_seconds_override: float | None = None,
    language_override: str | None = None,
    secondary_languages_override: list[str] | None = None,
    keyterms_override: list[str] | None = None,
    diarize_override: bool | None = None,
    no_verbatim_override: bool | None = None,
    numbers_format_override: str | None = None,
    use_cache_override: bool | None = None,
    cache: ResultCache | None = None,
) -> tuple[Path | None, Path | None]:
    """Transcribe media to primary SRT (plus optional `.words.json` sidecar and reference ASR SRT).

    Runs FFmpeg decode and Silero VAD ONCE, then dispatches primary + reference providers concurrently
    (sharing chunks for timestamped ref models, or packing independent silence-bounded 5-min windows
    for untimestamped reference models like OpenAI `gpt-transcribe` so timestamps are never mutated).
    Returns `(primary_srt_path, ref_srt_path_or_None)`.
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"找不到输入媒体文件: {input_path}")

    defaults = load_engine_config(defaults_path)
    tools_cfg = defaults.get("tools") or {}
    providers_cfg = get_providers_config(defaults)
    tr_cfg = dict(defaults.get("transcript") or {})
    effective_cache = cache if cache is not None else build_result_cache(defaults, use_cache_override=use_cache_override)

    profile: ProfileConfig | None = None
    if profile_name:
        profile = load_profile(profile_name)
        tr_cfg.update(profile.transcript)

    save_words = (
        True
        if words_output_path is not None
        else (
            bool(save_words_json_override)
            if save_words_json_override is not None
            else bool(tr_cfg.get("save_words_json", True))
        )
    )

    cfg_provider = str(tr_cfg.get("provider") or DEFAULT_TRANSCRIBE_PROVIDER).strip().lower()
    raw_model = str(model_override or tr_cfg.get("model") or "").strip()
    if provider_override and not model_override:
        ov_key = provider_override.strip().lower()
        ov_proto = str((providers_cfg.get(ov_key) or {}).get("protocol") or ov_key).strip().lower()
        if ov_key != cfg_provider:
            raw_model = _default_model_for_provider(ov_key, ov_proto)
    if not raw_model:
        eff_key = (provider_override or cfg_provider).strip().lower()
        eff_proto = str((providers_cfg.get(eff_key) or {}).get("protocol") or eff_key).strip().lower()
        raw_model = _default_model_for_provider(eff_key, eff_proto)

    spec = parse_model_spec(
        raw_model,
        default_provider=cfg_provider,
        known_providers=providers_cfg,
        provider_override=provider_override,
    )
    settings = build_provider_settings(spec.provider, defaults, require_api_key=True)
    provider = create_transcribe_provider(settings)
    if not provider.supports_word_timestamps(spec.model):
        raise ValueError(
            f"模型 `{spec.provider}/{spec.model}` 不提供原生词级/段级时间戳，不能作为主转录轨（避免时间轴漂移）；"
            "请继续使用 `elevenlabs/scribe_v3` 或 `gemini/gemini-3.5-transcribe` 作为主轨，"
            f"并通过 `--ref-model {spec.provider}/{spec.model}`（或 config/defaults.yaml 的 `transcript.ref_model`）将其启用为双 ASR 参考纠错轨。"
        )

    ref_spec = resolve_dual_asr_spec(
        tr_cfg,
        providers_cfg,
        primary_spec=spec,
        ref_enabled_override=ref_enabled_override,
        ref_provider_override=ref_provider_override,
        ref_model_override=ref_model_override,
    )
    ref_provider: TranscribeProvider | None = None
    if ref_spec is not None:
        ref_settings = build_provider_settings(ref_spec.provider, defaults, require_api_key=True)
        ref_provider = create_transcribe_provider(ref_settings)

    ref_is_untimestamped = bool(
        ref_provider is not None
        and ref_spec is not None
        and not ref_provider.supports_word_timestamps(ref_spec.model)
    )

    ffmpeg_bin = resolve_binary(str(tools_cfg.get("ffmpeg_bin") or ""), ["ffmpeg", "ffmpeg.exe"])
    vad_mode = str(vad_override or tr_cfg.get("vad_mode") or "silero_onnx").strip().lower()
    max_chunk_s = float(max_chunk_seconds_override or tr_cfg.get("max_chunk_seconds", 1680))
    if provider.max_chunk_bytes is not None:
        max_by_size = max(30.0, provider.max_chunk_bytes / _MP3_48K_BYTES_PER_SEC_ESTIMATE)
        max_chunk_s = min(max_chunk_s, max_by_size)
    if ref_provider is not None and not ref_is_untimestamped and ref_provider.max_chunk_bytes is not None:
        max_by_size = max(30.0, ref_provider.max_chunk_bytes / _MP3_48K_BYTES_PER_SEC_ESTIMATE)
        max_chunk_s = min(max_chunk_s, max_by_size)

    ref_max_chunk_s = float(
        ref_max_chunk_seconds_override
        or tr_cfg.get("ref_max_chunk_seconds", DEFAULT_REF_MAX_CHUNK_SECONDS)
    )
    ref_max_chunk_s = max(30.0, min(ref_max_chunk_s, _MAX_UNTIMESTAMPED_REF_CHUNK_SECONDS))
    if ref_provider is not None and ref_provider.max_chunk_bytes is not None:
        max_by_size = max(30.0, ref_provider.max_chunk_bytes / _MP3_48K_BYTES_PER_SEC_ESTIMATE)
        ref_max_chunk_s = min(ref_max_chunk_s, max_by_size)

    silence_gap_s = float(tr_cfg.get("vad_silence_gap_s", 0.50))
    max_retries = int(tr_cfg.get("max_retries", 6))

    # Build primary provider transcription options (defaults -> profile -> CLI overrides)
    cfg_secondary = tr_cfg.get("secondary_language_codes") or []
    if isinstance(cfg_secondary, str):
        cfg_secondary = [c.strip() for c in cfg_secondary.split(",") if c.strip()]
    effective_secondary = list(secondary_languages_override) if secondary_languages_override else list(cfg_secondary)

    cfg_keyterms = tr_cfg.get("keyterms") or []
    if isinstance(cfg_keyterms, str):
        cfg_keyterms = [k.strip() for k in cfg_keyterms.split(",") if k.strip()]
    effective_keyterms = list(cfg_keyterms) + list(keyterms_override or [])

    stt_options: dict[str, Any] = {
        "language_code": str(language_override if language_override is not None else tr_cfg.get("language_code") or "").strip(),
        "secondary_language_codes": effective_secondary,
        "keyterms": effective_keyterms,
        "tag_audio_events": bool(tr_cfg.get("tag_audio_events", False)),
        "diarize": bool(tr_cfg.get("diarize", False)) if diarize_override is None else bool(diarize_override),
        "num_speakers": tr_cfg.get("num_speakers"),
        "no_verbatim": bool(tr_cfg.get("no_verbatim", False)) if no_verbatim_override is None else bool(no_verbatim_override),
        "numbers_format": str(
            numbers_format_override if numbers_format_override is not None else tr_cfg.get("numbers_format") or ""
        ).strip(),
        "prompt": str(tr_cfg.get("prompt") or "").strip(),
    }

    ref_stt_options: dict[str, Any] = (
        _build_ref_stt_options(
            tr_cfg=tr_cfg,
            primary_stt_options=stt_options,
            ref_provider=ref_provider,
            ref_spec=ref_spec,
            ref_is_untimestamped=ref_is_untimestamped,
            profile=profile,
            vars_list=vars_list,
            extra_glossaries=extra_glossaries,
        )
        if (ref_provider is not None and ref_spec is not None)
        else dict(stt_options)
    )

    with tempfile.TemporaryDirectory(prefix="autosub_transcript_") as tmp:
        tmp_dir = Path(tmp)
        pcm_path = tmp_dir / "audio_16k.f32"
        print(f"[1/4] 正在抽取 16kHz 单声道音频: {input_path.name} ...", flush=True)
        subprocess.run(
            [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(input_path), "-vn",
                "-af", "aresample=async=1:min_hard_comp=0.001:first_pts=0",
                "-ac", "1", "-ar", str(SR), "-f", "f32le", str(pcm_path),
            ],
            check=True,
        )
        total_dur = (pcm_path.stat().st_size // 4) / SR

        effective_vad = vad_mode
        silero_ok, silero_backend, onnx_path, ort_lib = (
            probe_silero_vad_runtime() if effective_vad == "silero_onnx" else (False, "", None, None)
        )
        if effective_vad == "silero_onnx" and not silero_ok:
            print("[提示] 未检测到 ONNX Runtime 或 silero_vad.onnx，自动降级为 ffmpeg silencedetect", flush=True)
            effective_vad = "silencedetect"

        if effective_vad == "silero_onnx":
            assert onnx_path is not None
            print(f"[2/4] 正在运行本地 Silero VAD (ONNX / {silero_backend}) 裁剪无人声片段...", flush=True)
            segments, total_dur = detect_speech_segments_silero(
                pcm_path,
                onnx_path=onnx_path,
                ort_lib_path=ort_lib,
                threshold=float(tr_cfg.get("vad_threshold", 0.35)),
                neg_threshold=float(tr_cfg.get("vad_neg_threshold", 0.20)),
                speech_pad_ms=int(tr_cfg.get("vad_speech_pad_ms", 500)),
            )
        elif effective_vad == "silencedetect":
            print("[2/4] 正在运行 ffmpeg silencedetect 裁剪静音片段...", flush=True)
            segments, total_dur = detect_speech_segments_silencedetect(
                pcm_path,
                ffmpeg_bin=ffmpeg_bin,
                noise_db=float(tr_cfg.get("silence_noise_db", -30)),
                min_silence_s=float(tr_cfg.get("silence_min_duration_s", 1.5)),
                speech_pad_s=int(tr_cfg.get("vad_speech_pad_ms", 500)) / 1000.0,
            )
        else:
            print("[2/4] 已跳过 VAD（全量音频模式）", flush=True)
            segments = [(0.0, total_dur)]

        if not segments:
            print("[警告] 未检测到有效语音片段，跳过转写。", flush=True)
            return None, None

        chunks = pack_segments_into_chunks(segments, max_chunk_seconds=max_chunk_s, silence_gap_s=silence_gap_s)
        compact_total = sum(float(ch[-1]["compact_end"]) for ch in chunks)
        ref_window_chunks = (
            pack_segments_into_chunks(segments, max_chunk_seconds=ref_max_chunk_s, silence_gap_s=silence_gap_s)
            if ref_is_untimestamped
            else []
        )

        model_label = f"{spec.provider}/{spec.model}"
        if ref_spec is not None and ref_provider is not None:
            if ref_is_untimestamped:
                kw_count = len(ref_stt_options.get("keywords") or [])
                kw_hint = f"，热词 {kw_count} 个" if kw_count else ""
                dual_desc = (
                    f" + 无时间轴纠错参考轨 {ref_spec.provider}/{ref_spec.model}"
                    f"（静音对齐 {len(ref_window_chunks)} 窗口并行{kw_hint}）"
                )
            else:
                dual_desc = f" + 参考轨 {ref_spec.provider}/{ref_spec.model}（双 ASR 并行）"
        else:
            dual_desc = ""
        print(
            f"[3/4] 原始时长 {total_dur/60:.1f} 分钟 -> 压缩后 {compact_total/60:.1f} 分钟 "
            f"(节省 {max(0.0, 1 - compact_total/max(1.0, total_dur)):.1%})，共分 {len(chunks)} 段调用 {model_label}{dual_desc}...",
            flush=True,
        )

        out_srt = output_path or input_path.with_suffix(".srt")
        out_srt.parent.mkdir(parents=True, exist_ok=True)
        out_srt.write_text("", encoding="utf-8")

        ref_out_srt: Path | None = None
        if ref_spec is not None and ref_provider is not None:
            ref_out_srt = ref_output_path or out_srt.with_name(f"{out_srt.stem}_ref.srt")
            ref_out_srt.parent.mkdir(parents=True, exist_ok=True)
            ref_out_srt.write_text("", encoding="utf-8")

        words_out_path: Path | None = (
            (words_output_path or default_words_json_path(out_srt)) if save_words else None
        )
        all_primary_words: list[dict[str, Any]] = []
        total_words = 0
        written_cues = 0
        ref_total_words = 0
        ref_total_chars = 0
        ref_written_cues = 0
        ref_timed_active = bool(
            ref_provider is not None and ref_spec is not None and ref_out_srt is not None and not ref_is_untimestamped
        )
        ref_window_active = bool(
            ref_provider is not None and ref_spec is not None and ref_out_srt is not None and ref_is_untimestamped
        )

        # Pre-render untimestamped reference window MP3s and dispatch concurrently with primary track
        ref_bg_pool: ThreadPoolExecutor | None = None
        ref_bg_future = None
        if ref_window_active and ref_provider is not None and ref_spec is not None:
            win_jobs: list[tuple[int, list[dict[str, float | int]], Path]] = []
            for w_idx, w_map in enumerate(ref_window_chunks, 1):
                w_mp3 = tmp_dir / f"ref_win_{w_idx:02d}.mp3"
                render_chunk_mp3(pcm_path, w_map, w_mp3, ffmpeg_bin=ffmpeg_bin, silence_gap_s=silence_gap_s)
                win_jobs.append((w_idx, w_map, w_mp3))
            ref_bg_pool = ThreadPoolExecutor(max_workers=1)
            ref_bg_future = ref_bg_pool.submit(
                _transcribe_untimestamped_ref_windows,
                win_jobs,
                ref_provider=ref_provider,
                ref_spec=ref_spec,
                ref_stt_options=ref_stt_options,
                max_retries=max_retries,
                effective_cache=effective_cache,
            )

        try:
            for idx, ch_map in enumerate(chunks, 1):
                mp3_path = tmp_dir / f"chunk_{idx:02d}.mp3"
                render_chunk_mp3(pcm_path, ch_map, mp3_path, ffmpeg_bin=ffmpeg_bin, silence_gap_s=silence_gap_s)

                audio_hash = sha256_file(mp3_path) if effective_cache is not None else ""
                primary_cache_key = (
                    _asr_chunk_cache_key(audio_hash, spec, stt_options) if effective_cache is not None else ""
                )
                ref_cache_key = (
                    _asr_chunk_cache_key(audio_hash, ref_spec, ref_stt_options)
                    if (effective_cache is not None and ref_timed_active and ref_spec is not None)
                    else ""
                )

                res: TranscribeChunkResult | None = None
                ref_res: TranscribeChunkResult | None = None
                primary_hit = False
                ref_hit = False

                if effective_cache is not None:
                    cached_primary = effective_cache.get("asr", primary_cache_key)
                    if cached_primary is not None:
                        res = _deserialize_chunk_result(cached_primary)
                        primary_hit = res is not None
                    if ref_timed_active and ref_cache_key:
                        cached_ref = effective_cache.get("asr", ref_cache_key)
                        if cached_ref is not None:
                            ref_res = _deserialize_chunk_result(cached_ref)
                            ref_hit = ref_res is not None

                need_primary = res is None
                need_ref = bool(ref_timed_active and ref_provider is not None and ref_spec is not None and ref_res is None)

                if need_primary or need_ref:
                    upload_targets: list[str] = []
                    if need_primary:
                        upload_targets.append(f"{spec.provider} ({spec.model})")
                    if need_ref and ref_spec is not None:
                        upload_targets.append(f"{ref_spec.provider} ({ref_spec.model})")
                    print(
                        f"  -> [分段 {idx}/{len(chunks)}] 正在上传音频至 {' + '.join(upload_targets)}...",
                        flush=True,
                    )

                t0 = time.perf_counter()
                if need_primary and need_ref and ref_provider is not None and ref_spec is not None:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        fut_primary = pool.submit(
                            provider.transcribe_chunk,
                            mp3_path,
                            model=spec.model,
                            options=stt_options,
                            max_retries=max_retries,
                            progress_fn=lambda msg: print(msg, flush=True),
                        )
                        fut_ref = pool.submit(
                            ref_provider.transcribe_chunk,
                            mp3_path,
                            model=ref_spec.model,
                            options=ref_stt_options,
                            max_retries=max_retries,
                            progress_fn=lambda msg: print(msg, flush=True),
                        )
                        res = fut_primary.result()
                        try:
                            ref_res = fut_ref.result()
                        except Exception as ref_exc:
                            print(
                                f"  -> [警告] 参考 ASR ({ref_spec.provider}/{ref_spec.model}) 分段 {idx} 失败，"
                                f"本轮后续分段降级为单轨: {ref_exc}",
                                flush=True,
                            )
                            ref_timed_active = False
                else:
                    if need_primary:
                        res = provider.transcribe_chunk(
                            mp3_path,
                            model=spec.model,
                            options=stt_options,
                            max_retries=max_retries,
                            progress_fn=lambda msg: print(msg, flush=True),
                        )
                    if need_ref and ref_provider is not None and ref_spec is not None:
                        try:
                            ref_res = ref_provider.transcribe_chunk(
                                mp3_path,
                                model=ref_spec.model,
                                options=ref_stt_options,
                                max_retries=max_retries,
                                progress_fn=lambda msg: print(msg, flush=True),
                            )
                        except Exception as ref_exc:
                            print(
                                f"  -> [警告] 参考 ASR ({ref_spec.provider}/{ref_spec.model}) 分段 {idx} 失败，"
                                f"本轮后续分段降级为单轨: {ref_exc}",
                                flush=True,
                            )
                            ref_timed_active = False

                assert res is not None
                elapsed = round(time.perf_counter() - t0, 2)

                if effective_cache is not None and not primary_hit and res.words:
                    effective_cache.set(
                        "asr",
                        primary_cache_key,
                        _serialize_chunk_result(res),
                        meta={"provider": spec.provider, "model": spec.model},
                    )
                if (
                    effective_cache is not None
                    and ref_res is not None
                    and not ref_hit
                    and ref_res.words
                    and ref_spec is not None
                ):
                    effective_cache.set(
                        "asr",
                        ref_cache_key,
                        _serialize_chunk_result(ref_res),
                        meta={"provider": ref_spec.provider, "model": ref_spec.model},
                    )

                words = map_transcribed_words_to_original(res.words, ch_map)
                total_words += len(words)
                if words_out_path is not None and words:
                    all_primary_words.extend(words)
                    save_words_json(
                        all_primary_words,
                        words_out_path,
                        provider=spec.provider,
                        model=spec.model,
                        source_media=input_path.name,
                    )
                chunk_cues = group_words_to_cues(words)
                if chunk_cues:
                    written_cues = append_srt_cues(
                        [(c.start, c.end, [c.text]) for c in chunk_cues],
                        out_srt,
                        start_index=written_cues + 1,
                        truncate=(written_cues == 0),
                    )
                usage_part = f" | {res.usage_summary}" if res.usage_summary else ""
                if primary_hit:
                    print(
                        f"  -> [分段 {idx}/{len(chunks)} 主轨缓存命中] 词数 {len(words)} | "
                        f"已实时写入 {out_srt.name} (累计 {written_cues} 条) [cache]",
                        flush=True,
                    )
                else:
                    print(
                        f"  -> [分段 {idx}/{len(chunks)} 主轨完成] 耗时 {elapsed}s | 词数 {len(words)} | "
                        f"已实时写入 {out_srt.name} (累计 {written_cues} 条){usage_part}",
                        flush=True,
                    )

                if ref_res is not None and ref_out_srt is not None:
                    ref_words = map_transcribed_words_to_original(ref_res.words, ch_map)
                    ref_total_words += len(ref_words)
                    ref_chunk_cues = group_words_to_cues(ref_words)
                    if ref_chunk_cues:
                        ref_written_cues = append_srt_cues(
                            [(c.start, c.end, [c.text]) for c in ref_chunk_cues],
                            ref_out_srt,
                            start_index=ref_written_cues + 1,
                            truncate=(ref_written_cues == 0),
                        )
                    ref_usage = f" | {ref_res.usage_summary}" if ref_res.usage_summary else ""
                    if ref_hit:
                        print(
                            f"  -> [分段 {idx}/{len(chunks)} 参考轨缓存命中] 词数 {len(ref_words)} | "
                            f"已实时写入 {ref_out_srt.name} (累计 {ref_written_cues} 条) [cache]",
                            flush=True,
                        )
                    else:
                        print(
                            f"  -> [分段 {idx}/{len(chunks)} 参考轨完成] 词数 {len(ref_words)} | "
                            f"已实时写入 {ref_out_srt.name} (累计 {ref_written_cues} 条){ref_usage}",
                            flush=True,
                        )

            if ref_bg_future is not None and ref_out_srt is not None and ref_spec is not None:
                win_results = ref_bg_future.result()
                prev_end = 0.0
                n_win = len(win_results)
                for w_idx, w_map, w_res, w_hit, w_elapsed, w_err in win_results:
                    win_start = max(prev_end, float(w_map[0]["orig_start"]))
                    win_end = max(win_start + 0.15, float(w_map[-1]["orig_end"]))
                    span_label = f"{_fmt_mmss(win_start)}-{_fmt_mmss(win_end)}"
                    if w_err is not None or w_res is None:
                        print(
                            f"  -> [警告] 参考 ASR ({ref_spec.provider}/{ref_spec.model}) 窗口 {w_idx}/{n_win} ({span_label}) 失败: {w_err}",
                            flush=True,
                        )
                        continue
                    cleaned_text = re.sub(r"\s+", " ", w_res.text or "").strip()
                    if not cleaned_text:
                        continue
                    prev_end = win_end
                    ref_total_chars += len(cleaned_text)
                    ref_written_cues = append_srt_cues(
                        [(win_start, win_end, [cleaned_text])],
                        ref_out_srt,
                        start_index=ref_written_cues + 1,
                        truncate=(ref_written_cues == 0),
                    )
                    w_usage = f" | {w_res.usage_summary}" if w_res.usage_summary else ""
                    if w_hit:
                        print(
                            f"  -> [参考窗口 {w_idx}/{n_win} 缓存命中] {span_label} | {len(cleaned_text)} 字 | "
                            f"已写入 {ref_out_srt.name} [cache]",
                            flush=True,
                        )
                    else:
                        print(
                            f"  -> [参考窗口 {w_idx}/{n_win} 完成] {span_label} | 耗时 {w_elapsed}s | {len(cleaned_text)} 字{w_usage}",
                            flush=True,
                        )
        finally:
            if ref_bg_pool is not None:
                ref_bg_pool.shutdown(wait=True, cancel_futures=True)

        print(f"[4/4] 原语字幕已生成: {out_srt}（共 {total_words} 词 / {written_cues} 条 SRT）", flush=True)
        if words_out_path is not None and all_primary_words:
            print(f"[4/4] 词级时间戳已保存: {words_out_path}（共 {len(all_primary_words)} 词）", flush=True)
        final_ref_srt: Path | None = None
        if ref_out_srt is not None:
            if ref_written_cues > 0:
                final_ref_srt = ref_out_srt
                if ref_is_untimestamped:
                    print(
                        f"[4/4] 双 ASR 无时间轴参考轨已生成: {ref_out_srt}（共 {ref_written_cues} 窗口 / {ref_total_chars} 字）",
                        flush=True,
                    )
                else:
                    print(
                        f"[4/4] 双 ASR 参考轨已生成: {ref_out_srt}（共 {ref_total_words} 词 / {ref_written_cues} 条 SRT）",
                        flush=True,
                    )
            else:
                try:
                    ref_out_srt.unlink(missing_ok=True)
                except OSError:
                    pass
        return out_srt, final_ref_srt


def transcribe_media(
    input_path: Path,
    *,
    defaults_path: Path = DEFAULT_CONFIG_PATH,
    profile_name: str | None = None,
    output_path: Path | None = None,
    words_output_path: Path | None = None,
    save_words_json_override: bool | None = None,
    vad_override: str | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    max_chunk_seconds_override: float | None = None,
    language_override: str | None = None,
    secondary_languages_override: list[str] | None = None,
    keyterms_override: list[str] | None = None,
    diarize_override: bool | None = None,
    no_verbatim_override: bool | None = None,
    numbers_format_override: str | None = None,
    use_cache_override: bool | None = None,
    cache: ResultCache | None = None,
) -> Path | None:
    """Transcribe a video/audio file to an original-language SRT file; returns output path or None if silent."""
    primary_srt, _ = transcribe_media_pair(
        input_path,
        defaults_path=defaults_path,
        profile_name=profile_name,
        output_path=output_path,
        words_output_path=words_output_path,
        save_words_json_override=save_words_json_override,
        vad_override=vad_override,
        provider_override=provider_override,
        model_override=model_override,
        max_chunk_seconds_override=max_chunk_seconds_override,
        language_override=language_override,
        secondary_languages_override=secondary_languages_override,
        keyterms_override=keyterms_override,
        diarize_override=diarize_override,
        no_verbatim_override=no_verbatim_override,
        numbers_format_override=numbers_format_override,
        use_cache_override=use_cache_override,
        cache=cache,
    )
    return primary_srt


def run_transcript_cli(
    input_path: Path,
    *,
    defaults_path: Path = DEFAULT_CONFIG_PATH,
    profile_name: str | None = None,
    vars_list: list[str] | None = None,
    extra_glossaries: list[str] | None = None,
    output_path: Path | None = None,
    ref_output_path: Path | None = None,
    words_output_path: Path | None = None,
    save_words_json_override: bool | None = None,
    vad_override: str | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    ref_enabled_override: bool | None = None,
    ref_provider_override: str | None = None,
    ref_model_override: str | None = None,
    ref_max_chunk_seconds_override: float | None = None,
    max_chunk_seconds_override: float | None = None,
    language_override: str | None = None,
    secondary_languages_override: list[str] | None = None,
    keyterms_override: list[str] | None = None,
    diarize_override: bool | None = None,
    no_verbatim_override: bool | None = None,
    numbers_format_override: str | None = None,
    use_cache_override: bool | None = None,
) -> int:
    try:
        transcribe_media_pair(
            input_path,
            defaults_path=defaults_path,
            profile_name=profile_name,
            vars_list=vars_list,
            extra_glossaries=extra_glossaries,
            output_path=output_path,
            ref_output_path=ref_output_path,
            words_output_path=words_output_path,
            save_words_json_override=save_words_json_override,
            vad_override=vad_override,
            provider_override=provider_override,
            model_override=model_override,
            ref_enabled_override=ref_enabled_override,
            ref_provider_override=ref_provider_override,
            ref_model_override=ref_model_override,
            ref_max_chunk_seconds_override=ref_max_chunk_seconds_override,
            max_chunk_seconds_override=max_chunk_seconds_override,
            language_override=language_override,
            secondary_languages_override=secondary_languages_override,
            keyterms_override=keyterms_override,
            diarize_override=diarize_override,
            no_verbatim_override=no_verbatim_override,
            numbers_format_override=numbers_format_override,
            use_cache_override=use_cache_override,
        )
        return 0
    except Exception as exc:
        print(f"[错误] {exc}", flush=True)
        return 1
