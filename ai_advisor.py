"""Optional, non-blocking AI reconstruction advisor (Gemini / Groq).

Reads ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY`` and ``GROQ_API_KEY`` from the
environment. Missing keys, missing SDKs, or API errors always return a clean
``AIReviewResult`` status instead of raising or blocking reconstruction/export.
Never mutates raw SVG output directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any

PROVIDERS = ("auto", "gemini", "groq", "off")
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
_REPO_ROOT = Path(__file__).resolve().parent
_DEFAULT_ENV_PATH = _REPO_ROOT / ".env"

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def load_local_env(env_path: str | Path | None = None, *, override: bool = False) -> bool:
    """Load key=value pairs from ``.env`` without raising.

    Uses ``python-dotenv`` when installed; otherwise falls back to a minimal
    pure-Python parser. Existing environment variables are preserved unless
    ``override=True``.
    """
    path = Path(env_path) if env_path is not None else _DEFAULT_ENV_PATH
    if not path.is_file():
        return False

    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]
    except ImportError:
        load_dotenv = None

    if load_dotenv is not None:
        try:
            return bool(load_dotenv(dotenv_path=path, override=override))
        except Exception:
            return False

    try:
        loaded = False
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
                if "=" not in line:
                    continue
            key, value = line.split("=", 1)
            key = key.strip()
            if not key or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            if override or key not in os.environ:
                os.environ[key] = value
                loaded = True
        return loaded
    except OSError:
        return False


load_local_env()


@dataclass(frozen=True)
class AIReviewResult:
    """Structured result returned by ``advise_reconstruction``."""

    status: str  # "ok" | "disabled" | "error"
    provider: str  # "gemini" | "groq" | "off" | "none"
    model: str = ""
    summary: str = ""
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    raw_text: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "provider": self.provider,
            "model": self.model,
            "summary": self.summary,
            "issues": list(self.issues),
            "suggestions": list(self.suggestions),
            "error": self.error,
        }

    def format_note(self) -> str:
        """Compact single-line note suitable for CSV/TXT/HTML triage reports."""
        if self.status != "ok":
            return ""
        parts: list[str] = []
        if self.summary:
            parts.append(self.summary.strip())
        if self.suggestions:
            parts.append("Suggestions: " + "; ".join(s.strip() for s in self.suggestions[:3] if s.strip()))
        prefix = f"[{self.provider}] " if self.provider else ""
        return (prefix + " | ".join(parts)).replace("\n", " ").strip()


def get_gemini_api_key() -> str | None:
    """Return ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY`` from the environment, if set."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def get_groq_api_key() -> str | None:
    """Return ``GROQ_API_KEY`` from the environment, if set."""
    value = os.environ.get("GROQ_API_KEY", "").strip()
    return value or None


def get_gemini_model() -> str:
    """Return ``VECTOR_GEMINI_MODEL`` override if set, else ``DEFAULT_GEMINI_MODEL``."""
    return os.environ.get("VECTOR_GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL


def get_groq_model() -> str:
    """Return ``VECTOR_GROQ_MODEL`` override if set, else ``DEFAULT_GROQ_MODEL``."""
    return os.environ.get("VECTOR_GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL


def _import_gemini_sdk() -> Any | None:
    try:
        from google import genai  # type: ignore[import-not-found]
        return genai
    except ImportError:
        return None


def _import_groq_sdk() -> Any | None:
    try:
        from groq import Groq  # type: ignore[import-not-found]
        return Groq
    except ImportError:
        return None


def resolve_provider(provider: str = "auto") -> tuple[str | None, str]:
    """Resolve requested provider into ``('gemini' | 'groq', '')`` or ``(None, reason)``."""
    requested = (provider or "auto").strip().lower()
    if requested == "off":
        return None, "AI review disabled (provider=off)."
    if requested not in PROVIDERS:
        return None, f"Unsupported AI provider '{provider}'. Choose one of: {', '.join(PROVIDERS)}."

    gemini_key = get_gemini_api_key()
    groq_key = get_groq_api_key()

    if requested == "gemini":
        if not gemini_key:
            return None, "Gemini disabled: GEMINI_API_KEY / GOOGLE_API_KEY is not set."
        if _import_gemini_sdk() is None:
            return None, "Gemini disabled: optional package 'google-genai' is not installed."
        return "gemini", ""

    if requested == "groq":
        if not groq_key:
            return None, "Groq disabled: GROQ_API_KEY is not set."
        if _import_groq_sdk() is None:
            return None, "Groq disabled: optional package 'groq' is not installed."
        return "groq", ""

    # Auto mode: prefer Gemini if key+SDK available, then Groq.
    if gemini_key and _import_gemini_sdk() is not None:
        return "gemini", ""
    if groq_key and _import_groq_sdk() is not None:
        return "groq", ""

    reasons: list[str] = []
    if not gemini_key and not groq_key:
        reasons.append("no API key set (GEMINI_API_KEY/GOOGLE_API_KEY or GROQ_API_KEY)")
    else:
        if gemini_key and _import_gemini_sdk() is None:
            reasons.append("google-genai SDK not installed")
        if groq_key and _import_groq_sdk() is None:
            reasons.append("groq SDK not installed")
    return None, "AI review disabled: " + "; ".join(reasons) + "."


def build_review_prompt(
    metrics: dict[str, Any],
    *,
    image_name: str = "",
    context: str = "",
) -> str:
    """Build a concise prompt asking for vector reconstruction critique and parameter tweaks."""
    safe_metrics = {
        k: v for k, v in metrics.items()
        if not str(k).startswith("_") and isinstance(v, (str, int, float, bool, list, dict, type(None)))
    }
    header = f"Image: {image_name}\n" if image_name else ""
    extra = f"Context: {context}\n" if context else ""
    return (
        "You are an expert reviewer for VectorMind AI, an image-to-editable-vector "
        "reconstruction system (pure SVG paths; no raster embedding). "
        "Critique why this reconstruction may look off based on its telemetry/metrics and "
        "suggest concrete parameter tweaks (such as strategy selection, geometry detail level, "
        "curve simplification tolerance, layer budget, or ink/fill separation). "
        "Do NOT output raw SVG XML.\n\n"
        f"{header}{extra}"
        f"Metrics JSON:\n{json.dumps(safe_metrics, indent=2, default=str)}\n\n"
        "Respond strictly as JSON with this shape:\n"
        '{"summary": "<1-2 sentence diagnosis>", "issues": ["..."], "suggestions": ["..."]}'
    )


def _coerce_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            out.append(text)
    return out


def parse_advisor_response(text: str) -> tuple[str, list[str], list[str]]:
    """Parse JSON (raw or fenced) advisor output with safe plain-text fallback."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "", [], []

    candidates: list[str] = [cleaned]
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())
    elif "{" in cleaned and "}" in cleaned:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if end > start:
            candidates.append(cleaned[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            summary = str(parsed.get("summary") or "").strip()
            issues = _coerce_str_list(parsed.get("issues"))
            suggestions = _coerce_str_list(parsed.get("suggestions"))
            if not summary and (issues or suggestions):
                summary = issues[0] if issues else suggestions[0]
            return summary, issues, suggestions

    # Plain-text fallback when the model does not emit valid JSON.
    return cleaned, [], []


def _call_gemini(prompt: str, api_key: str, model: str, timeout: float) -> str:
    genai = _import_gemini_sdk()
    if genai is None:
        raise ImportError("google-genai SDK is not installed.")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model, contents=prompt)
    text = getattr(response, "text", None)
    return str(text) if text is not None else str(response)


def _call_groq(prompt: str, api_key: str, model: str, timeout: float) -> str:
    groq_cls = _import_groq_sdk()
    if groq_cls is None:
        raise ImportError("groq SDK is not installed.")
    client = groq_cls(api_key=api_key, timeout=timeout)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Respond strictly with JSON containing summary, issues, and suggestions.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None) if message is not None else None
    return str(content) if content is not None else ""


def advise_reconstruction(
    metrics: dict[str, Any],
    *,
    provider: str = "auto",
    image_name: str = "",
    context: str = "",
    model: str | None = None,
    timeout: float = 20.0,
) -> AIReviewResult:
    """Request an optional, non-blocking AI critique for a reconstruction.

    Never raises and never modifies ``metrics`` or raw SVG output.
    """
    resolved, disabled_reason = resolve_provider(provider)
    if resolved is None:
        req = (provider or "auto").strip().lower()
        return AIReviewResult(
            status="disabled",
            provider=req if req in ("off", "gemini", "groq") else "none",
            summary=disabled_reason,
            error=disabled_reason,
        )

    prompt = build_review_prompt(metrics, image_name=image_name, context=context)
    chosen_model = model or (get_gemini_model() if resolved == "gemini" else get_groq_model())

    try:
        if resolved == "gemini":
            api_key = get_gemini_api_key()
            if not api_key:
                return AIReviewResult(
                    status="disabled",
                    provider="gemini",
                    summary="Gemini disabled: API key not set.",
                    error="Gemini disabled: API key not set.",
                )
            raw_text = _call_gemini(prompt, api_key, chosen_model, timeout)
        else:
            api_key = get_groq_api_key()
            if not api_key:
                return AIReviewResult(
                    status="disabled",
                    provider="groq",
                    summary="Groq disabled: API key not set.",
                    error="Groq disabled: API key not set.",
                )
            raw_text = _call_groq(prompt, api_key, chosen_model, timeout)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}".replace("\n", " ")
        return AIReviewResult(
            status="error",
            provider=resolved,
            model=chosen_model,
            summary=f"AI review unavailable ({err}).",
            error=err,
        )

    summary, issues, suggestions = parse_advisor_response(raw_text)
    return AIReviewResult(
        status="ok",
        provider=resolved,
        model=chosen_model,
        summary=summary,
        issues=issues,
        suggestions=suggestions,
        raw_text=raw_text,
    )


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    candidates: list[str] = [cleaned]
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())
    elif "{" in cleaned and "}" in cleaned:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if end > start:
            candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def build_repair_prompt(svg_stats: dict[str, Any], review_notes: str = "") -> str:
    """Build a strict-schema prompt requesting up to 3 allowlisted repair operations."""
    safe_stats = {
        k: v for k, v in svg_stats.items()
        if not str(k).startswith("_") and isinstance(v, (str, int, float, bool, list, dict, type(None)))
    }
    return (
        "You are proposing a bounded post-SVG repair plan for VectorMind AI. "
        "Do NOT output raw SVG XML. Only use actions from this strict allowlist:\n"
        '1. {"action": "stroke_bleed", "width": <number in (0, 2.5]>, "layer": "fills" (optional)}\n'
        '2. {"action": "close_subpaths", "tolerance": <number in (0, 1.5]>}\n'
        '3. {"action": "promote_ink_order", "luma_threshold": <number in (0, 180]>}\n\n'
        "Return AT MOST 3 operations. If no safe repair is needed, return an empty list.\n\n"
        f"SVG Stats JSON:\n{json.dumps(safe_stats, indent=2, default=str)}\n\n"
        f"Review Notes:\n{review_notes or '(none)'}\n\n"
        "Respond strictly as JSON:\n"
        '{"summary": "<short rationale>", "operations": []}'
    )


def propose_repair_plan(
    svg_stats: dict[str, Any],
    review_notes: str = "",
    provider: str = "auto",
    *,
    model: str | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Propose a strict, validated repair plan (max 3 operations).

    Cleanly falls back to ``{"operations": [], ...}`` when keys/SDKs are missing,
    APIs error, or the returned JSON fails allowlist validation.
    """
    from svg_repair import validate_repair_plan

    resolved, disabled_reason = resolve_provider(provider)
    if resolved is None:
        req = (provider or "auto").strip().lower()
        return {
            "status": "disabled",
            "provider": req if req in ("off", "gemini", "groq") else "none",
            "model": "",
            "summary": disabled_reason,
            "operations": [],
            "error": disabled_reason,
        }

    prompt = build_repair_prompt(svg_stats, review_notes=review_notes)
    chosen_model = model or (get_gemini_model() if resolved == "gemini" else get_groq_model())

    try:
        if resolved == "gemini":
            api_key = get_gemini_api_key()
            if not api_key:
                return {
                    "status": "disabled",
                    "provider": "gemini",
                    "model": "",
                    "summary": "Gemini disabled: API key not set.",
                    "operations": [],
                    "error": "Gemini disabled: API key not set.",
                }
            raw_text = _call_gemini(prompt, api_key, chosen_model, timeout)
        else:
            api_key = get_groq_api_key()
            if not api_key:
                return {
                    "status": "disabled",
                    "provider": "groq",
                    "model": "",
                    "summary": "Groq disabled: API key not set.",
                    "operations": [],
                    "error": "Groq disabled: API key not set.",
                }
            raw_text = _call_groq(prompt, api_key, chosen_model, timeout)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}".replace("\n", " ")
        return {
            "status": "error",
            "provider": resolved,
            "model": chosen_model,
            "summary": f"Repair proposal unavailable ({err}).",
            "operations": [],
            "error": err,
        }

    parsed = _extract_json_dict(raw_text)
    if parsed is None:
        return {
            "status": "error",
            "provider": resolved,
            "model": chosen_model,
            "summary": "AI did not return a valid JSON repair plan; falling back to empty plan.",
            "operations": [],
            "error": "invalid_json_plan",
        }

    try:
        operations = validate_repair_plan(parsed)
    except ValueError as exc:
        return {
            "status": "error",
            "provider": resolved,
            "model": chosen_model,
            "summary": f"AI repair plan rejected by validator ({exc}); falling back to empty plan.",
            "operations": [],
            "error": str(exc),
        }

    return {
        "status": "ok",
        "provider": resolved,
        "model": chosen_model,
        "summary": str(parsed.get("summary") or "").strip(),
        "operations": operations,
        "error": "",
    }
