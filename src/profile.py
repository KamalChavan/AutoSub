"""Profile and domain glossary loader + prompt template renderer (100% domain-agnostic)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.config import PROFILES_DIR, PROJECT_ROOT, load_yaml


@dataclass
class ProfileConfig:
    name: str
    description: str
    source_language_hint: str
    target_language: str
    bilingual: bool
    bilingual_order: list[str]
    transcript: dict[str, Any] = field(default_factory=dict)
    translate: dict[str, Any] = field(default_factory=dict)
    glossaries: list[Path] = field(default_factory=list)
    default_vars: dict[str, str] = field(default_factory=dict)
    prompt_template: str = ""
    source_path: Path = Path()


class _SafeFormatDict(dict[str, str]):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def list_profiles(profiles_dir: Path = PROFILES_DIR) -> list[tuple[str, str, dict[str, str]]]:
    """Return sorted list of (name, description, default_vars) for built-in profiles."""
    if not profiles_dir.is_dir():
        return []
    items: list[tuple[str, str, dict[str, str]]] = []
    for path in sorted(profiles_dir.glob("*.yaml")):
        data = load_yaml(path)
        name = str(data.get("name") or path.stem)
        desc = str(data.get("description") or "").strip()
        tr = data.get("translate") or {}
        dvars = {str(k): str(v) for k, v in (tr.get("default_vars") or {}).items()}
        items.append((name, desc, dvars))
    return items


def resolve_profile_path(
    name_or_path: str | Path,
    *,
    profiles_dir: Path = PROFILES_DIR,
) -> Path:
    raw = Path(name_or_path)
    if raw.is_file():
        return raw.resolve()
    text = str(name_or_path).strip()
    candidates = [
        profiles_dir / text,
        profiles_dir / f"{text}.yaml",
        profiles_dir / f"{text}.yml",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    available = ", ".join(name for name, _, _ in list_profiles(profiles_dir)) or "(none)"
    raise FileNotFoundError(
        f"找不到 Profile: {name_or_path}（可用内置 Profile: {available}，或传入任意外部 .yaml 文件路径）"
    )


def _resolve_glossary_path(raw: str | Path, *, profile_dir: Path, project_root: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    for base in (profile_dir, project_root, Path.cwd()):
        cand = (base / p).resolve()
        if cand.is_file():
            return cand
    return (project_root / p).resolve()


def _normalize_bilingual_order(raw_order: Any) -> list[str]:
    if not isinstance(raw_order, (list, tuple)):
        return ["target", "source"]
    cleaned = [str(x).strip().lower() for x in raw_order if str(x).strip().lower() in ("target", "source")]
    if not cleaned:
        return ["target", "source"]
    deduped: list[str] = []
    for item in cleaned:
        if item not in deduped:
            deduped.append(item)
    return deduped


def load_profile(
    name_or_path: str | Path = "default",
    *,
    profiles_dir: Path = PROFILES_DIR,
    project_root: Path = PROJECT_ROOT,
) -> ProfileConfig:
    path = resolve_profile_path(name_or_path, profiles_dir=profiles_dir)
    data = load_yaml(path)
    tr_cfg = dict(data.get("transcript") or {})
    tl_cfg = dict(data.get("translate") or {})

    raw_glossaries = tl_cfg.get("glossaries") or []
    if isinstance(raw_glossaries, str):
        raw_glossaries = [raw_glossaries]
    glossaries = [
        _resolve_glossary_path(g, profile_dir=path.parent, project_root=project_root)
        for g in raw_glossaries
        if str(g).strip()
    ]

    default_vars = {
        str(k): str(v)
        for k, v in (tl_cfg.get("default_vars") or {}).items()
    }
    prompt_template = str(tl_cfg.get("prompt_template") or "").strip()
    if not prompt_template:
        raise ValueError(f"Profile {path} 缺少 translate.prompt_template")

    return ProfileConfig(
        name=str(data.get("name") or path.stem),
        description=str(data.get("description") or "").strip(),
        source_language_hint=str(data.get("source_language_hint") or "Auto-detected spoken language").strip(),
        target_language=str(data.get("target_language") or "Simplified Chinese").strip(),
        bilingual=bool(data.get("bilingual", True)),
        bilingual_order=_normalize_bilingual_order(data.get("bilingual_order")),
        transcript=tr_cfg,
        translate=tl_cfg,
        glossaries=glossaries,
        default_vars=default_vars,
        prompt_template=prompt_template,
        source_path=path,
    )


def load_glossary(path: Path) -> dict[str, dict[str, list[str]]]:
    """Load any domain glossary YAML (`section_name -> {target_term: [aliases...]}`)."""
    if not path.is_file():
        raise FileNotFoundError(f"找不到术语表文件: {path}")
    data = load_yaml(path)
    out: dict[str, dict[str, list[str]]] = {}
    for section, raw_sec in data.items():
        if not isinstance(raw_sec, dict):
            continue
        sec_map: dict[str, list[str]] = {}
        for target_term, raw_aliases in raw_sec.items():
            if isinstance(raw_aliases, (list, tuple)):
                aliases = [str(a).strip() for a in raw_aliases if str(a).strip()]
            elif raw_aliases is not None and str(raw_aliases).strip():
                aliases = [str(raw_aliases).strip()]
            else:
                aliases = []
            if aliases:
                sec_map[str(target_term)] = aliases
        if sec_map:
            out[str(section)] = sec_map
    return out


def merge_glossaries(paths: list[Path]) -> dict[str, dict[str, list[str]]]:
    """Merge multiple glossary YAML files in order, deduplicating aliases."""
    merged: dict[str, dict[str, list[str]]] = {}
    for path in paths:
        loaded = load_glossary(path)
        for section, mapping in loaded.items():
            target_sec = merged.setdefault(section, {})
            for target_term, aliases in mapping.items():
                existing = target_sec.setdefault(target_term, [])
                for alias in aliases:
                    if alias not in existing:
                        existing.append(alias)
    return merged


def _format_section_heading(section_key: str) -> str:
    pretty = section_key.replace("_", " ").strip()
    return pretty.title() if pretty.islower() else pretty


def render_glossary_section(glossary: dict[str, dict[str, list[str]]]) -> str:
    """Render merged glossary into a compact prompt section; returns empty string when empty."""
    lines: list[str] = []
    for section_key, mapping in glossary.items():
        entries = [f"{'/'.join(aliases)}={target}" for target, aliases in mapping.items() if aliases]
        if entries:
            lines.append(f"- {_format_section_heading(section_key)}: " + "; ".join(entries))
    if not lines:
        return ""
    return (
        "\n### Terminology Glossary\n"
        "Follow this domain terminology glossary strictly:\n"
        + "\n".join(lines)
    )


def parse_var_overrides(raw_vars: list[str] | None) -> dict[str, str]:
    """Parse repeatable CLI `--var key=value` arguments."""
    out: dict[str, str] = {}
    for item in raw_vars or []:
        if "=" not in item:
            raise ValueError(f"--var 参数格式必须为 key=value，收到: {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--var 参数的 key 不能为空: {item!r}")
        out[key] = value.strip()
    return out


def render_prompt(
    profile: ProfileConfig,
    *,
    vars_override: dict[str, str] | None = None,
    glossary_text: str = "",
) -> str:
    """Render profile prompt_template with default_vars, runtime --var overrides, and glossary."""
    ctx = _SafeFormatDict(profile.default_vars)
    ctx["source_language_hint"] = profile.source_language_hint
    ctx["target_language"] = profile.target_language
    ctx["glossary_section"] = glossary_text
    if vars_override:
        for k, v in vars_override.items():
            ctx[str(k)] = str(v)
    return profile.prompt_template.format_map(ctx).strip() + "\n"


_PAREN_NOTE_RE = re.compile(r"\([^)]*\)")
_KW_FORBIDDEN_RE = re.compile(r"[<>\r\n]+")
_VAR_SPLIT_RE = re.compile(r"[/,;|]+")
_GENERIC_VAR_SUBSTRINGS = (
    "unknown",
    "infer from context",
    "general video",
    "auto-detect",
)


def _clean_stt_keyword(raw: str) -> str:
    cleaned = _PAREN_NOTE_RE.sub("", str(raw or ""))
    cleaned = _KW_FORBIDDEN_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_CJK_LANG_PREFIXES = ("zh", "zho", "chi", "cmn", "yue", "ja", "jpn", "ko", "kor")


def _audio_allows_cjk(audio_languages: Sequence[str] | None) -> bool:
    langs = [str(c or "").strip().lower() for c in (audio_languages or ()) if str(c or "").strip()]
    if not langs:
        return True
    return any(code.startswith(_CJK_LANG_PREFIXES) for code in langs)


def extract_glossary_keywords(
    glossary: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    vars_override: Mapping[str, str] | None = None,
    extra_terms: Sequence[str] | None = None,
    audio_languages: Sequence[str] | None = None,
    max_terms: int = 300,
    min_len: int = 3,
) -> list[str]:
    """Extract clean, deduplicated STT hint keywords from explicit terms, runtime `--var` values, and glossaries.

    Intended ONLY for reference STT models with free keyword biasing (e.g. OpenAI `gpt-transcribe`);
    never inject auto-extracted glossary lists into surcharged providers like ElevenLabs.
    """
    out: list[str] = []
    seen: set[str] = set()
    allow_cjk = _audio_allows_cjk(audio_languages)

    def _add(raw: str, *, allow_short: bool = False, check_script: bool = False) -> bool:
        if max_terms > 0 and len(out) >= max_terms:
            return False
        term = _clean_stt_keyword(raw)
        if not term:
            return True
        if check_script and not allow_cjk and _CJK_RE.search(term):
            return True
        if not allow_short and len(term) < min_len:
            return True
        key = term.lower()
        if key in seen:
            return True
        seen.add(key)
        out.append(term)
        return max_terms <= 0 or len(out) < max_terms

    # 1. Explicit user/config keywords first
    for term in extra_terms or ():
        if not _add(term, allow_short=True):
            return out

    # 2. Runtime --var tokens + matched glossary entries (e.g. hero="Huskar / 神灵武士" -> хускар, хусик, huskar)
    var_tokens: list[str] = []
    for _k, val in (vars_override or {}).items():
        low = str(val or "").strip().lower()
        if not low or any(g in low for g in _GENERIC_VAR_SUBSTRINGS):
            continue
        for piece in _VAR_SPLIT_RE.split(str(val)):
            tok = _clean_stt_keyword(piece)
            if tok:
                var_tokens.append(tok)
                if not _add(tok, allow_short=True, check_script=True):
                    return out

    if var_tokens and glossary:
        var_lows = [t.lower() for t in var_tokens]
        for mapping in glossary.values():
            for target_term, aliases in mapping.items():
                t_low = _clean_stt_keyword(target_term).lower()
                a_lows = [_clean_stt_keyword(a).lower() for a in aliases]
                matched = False
                for vl in var_lows:
                    if len(vl) < 2:
                        continue
                    if (t_low and (vl == t_low or (len(t_low) >= 2 and t_low in vl) or vl in t_low)) or any(
                        al and (vl == al or (len(al) >= 3 and al in vl)) for al in a_lows
                    ):
                        matched = True
                        break
                if matched:
                    for alias in aliases:
                        if not _add(alias, allow_short=False):
                            return out

    # 3. Round-robin across glossary sections so all categories (items, slang, roles, heroes) are represented
    if glossary:
        primary_queues: list[list[str]] = []
        secondary_queues: list[list[str]] = []
        for mapping in glossary.values():
            p_list: list[str] = []
            s_list: list[str] = []
            for aliases in mapping.values():
                cleaned_aliases = [_clean_stt_keyword(a) for a in aliases]
                eligible = [a for a in cleaned_aliases if len(a) >= min_len]
                if not eligible:
                    continue
                p_list.append(eligible[0])
                for extra in eligible[1:]:
                    if len(extra) >= max(min_len, 4):
                        s_list.append(extra)
            if p_list:
                primary_queues.append(p_list)
            if s_list:
                secondary_queues.append(s_list)

        for queues in (primary_queues, secondary_queues):
            idx = 0
            while queues:
                progressed = False
                for q in queues:
                    if idx < len(q):
                        progressed = True
                        if not _add(q[idx], allow_short=False):
                            return out
                if not progressed:
                    break
                idx += 1

    return out


def build_reference_stt_prompt(
    profile: ProfileConfig | None,
    *,
    vars_override: Mapping[str, str] | None = None,
    explicit_prompt: str = "",
    max_chars: int = 600,
) -> str:
    """Assemble a concise domain-context prompt for reference STT models (e.g. `gpt-transcribe`)."""
    raw_explicit = re.sub(r"\s+", " ", str(explicit_prompt or "")).strip()
    if raw_explicit:
        return raw_explicit[:max_chars].strip()
    if profile is None:
        return ""

    parts: list[str] = []
    if profile.description:
        parts.append(profile.description.strip())

    merged_vars = dict(profile.default_vars)
    if vars_override:
        for k, v in vars_override.items():
            if str(v).strip():
                merged_vars[str(k)] = str(v).strip()

    meta_items: list[str] = []
    for k, v in merged_vars.items():
        val = str(v or "").strip()
        if not val or any(g in val.lower() for g in _GENERIC_VAR_SUBSTRINGS):
            continue
        meta_items.append(f"{k}: {val}")
    if meta_items:
        parts.append("; ".join(meta_items))

    joined = ". ".join(p.rstrip(".") for p in parts if p).strip()
    if joined and not joined.endswith("."):
        joined += "."
    if max_chars > 0 and len(joined) > max_chars:
        cut = joined[:max_chars].rsplit(" ", 1)[0].strip()
        joined = cut or joined[:max_chars].strip()
    return joined

