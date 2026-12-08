"""VLM ham yanıtları için JSON ayrıştırıcı, şema doğrulama ve regex yedeği (M10–M13, K1, K5)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from src.vlm.prompts import normalize_question_type

COUNT_KEYS = ("sayi", "sayı", "count", "crater_count", "total")

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_COUNT_KV_RE = re.compile(
    r'["\']?(?:sayi|sayı|count|crater_count|total)["\']?\s*[:=]\s*(\d+)',
    re.IGNORECASE,
)
_COUNT_TEXT_RE = re.compile(
    r"(?:toplam\s+|total\s+)?(\d+)\s*(?:adet\s+)?(?:krater|craters?)\b",
    re.IGNORECASE,
)
_BARE_INT_RE = re.compile(r"^\s*(\d+)\s*\.?\s*$")

_CRATER_KV_RE = re.compile(
    r'["\']?x["\']?\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*[,;\s]+'
    r'["\']?y["\']?\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)'
    r'(?:\s*[,;\s]+["\']?r["\']?\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?))?',
    re.IGNORECASE,
)
_EMPTY_CRATERS_RE = re.compile(
    r'("craters"\s*:\s*\[\s*\]|\bkrater\s+yok\b|\bno\s+craters?\b|\b0\s+craters?\b|\b0\s+krater\b)',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParseResult:
    """Ayrıştırma çıktısı; ``parse_status == 'ok'`` ise ``run_evaluation.py`` ile uyumludur."""

    parsed_response: dict[str, Any] | str | None
    parse_status: str
    method: str  # "json" | "regex" | "text" | "failed"
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.parse_status == "ok"


def _extract_json_candidates(text: str) -> list[str]:
    """Metin içindeki olası JSON bloklarını öncelik sırasıyla çıkarır."""
    candidates: list[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
    for match in _FENCED_JSON_RE.finditer(text):
        block = match.group(1).strip()
        if block:
            candidates.append(block)
    # İlk dengeli {...} veya [...] parçasını bul
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        while start != -1:
            depth = 0
            in_str = False
            escape = False
            for idx in range(start, len(text)):
                ch = text[idx]
                if escape:
                    escape = False
                    continue
                if ch == "\\" and in_str:
                    escape = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        candidates.append(text[start : idx + 1])
                        break
            start = text.find(open_ch, start + 1)
    # Tekrarları sırayı koruyarak temizle
    seen: set[str] = set()
    unique: list[str] = []
    for item in candidates:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _try_load_json(text: str) -> list[Any]:
    loaded: list[Any] = []
    for candidate in _extract_json_candidates(text):
        try:
            loaded.append(json.loads(candidate))
        except json.JSONDecodeError:
            continue
    return loaded


def _validate_count_obj(obj: Any) -> dict[str, int] | None:
    if isinstance(obj, bool):
        return None
    if isinstance(obj, (int, float)) and math.isfinite(obj) and obj >= 0 and float(obj).is_integer():
        return {"sayi": int(obj)}
    if not isinstance(obj, dict):
        return None
    for key in COUNT_KEYS:
        if key in obj:
            val = obj[key]
            if isinstance(val, bool) or val is None:
                return None
            try:
                num = float(val)
            except (TypeError, ValueError):
                return None
            if math.isfinite(num) and num >= 0 and num.is_integer():
                return {"sayi": int(num)}
            return None
    return None


def _validate_crater_item(item: Any, require_r: bool) -> dict[str, float] | None:
    if not isinstance(item, dict):
        return None
    if "x" not in item or "y" not in item:
        return None
    try:
        x = float(item["x"])
        y = float(item["y"])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None

    r_raw = item.get("r")
    if r_raw is None:
        if require_r:
            return None
        return {"x": x, "y": y}

    try:
        r = float(r_raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(r) or not (0.0 < r <= 1.5):
        return None
    return {"x": x, "y": y, "r": r}


def _validate_craters_obj(obj: Any, require_r: bool) -> dict[str, list[dict[str, float]]] | None:
    if isinstance(obj, dict):
        if "craters" not in obj or not isinstance(obj["craters"], list):
            return None
        items = obj["craters"]
    elif isinstance(obj, list):
        items = obj
    else:
        return None

    validated: list[dict[str, float]] = []
    for item in items:
        crater = _validate_crater_item(item, require_r=require_r)
        if crater is None:
            return None
        validated.append(crater)
    return {"craters": validated}


def _parse_count(raw_response: str) -> ParseResult:
    json_objs = _try_load_json(raw_response)
    for obj in json_objs:
        validated = _validate_count_obj(obj)
        if validated is not None:
            return ParseResult(validated, "ok", "json")

    for pattern in (_COUNT_KV_RE, _COUNT_TEXT_RE, _BARE_INT_RE):
        match = pattern.search(raw_response)
        if match:
            val = int(match.group(1))
            if val >= 0:
                return ParseResult({"sayi": val}, "ok", "regex")

    status = "schema_error" if json_objs else "json_error"
    return ParseResult(None, status, "failed", error="Geçerli krater sayısı ayrıştırılamadı.")


def _parse_craters(raw_response: str, require_r: bool) -> ParseResult:
    json_objs = _try_load_json(raw_response)
    for obj in json_objs:
        validated = _validate_craters_obj(obj, require_r=require_r)
        if validated is not None:
            return ParseResult(validated, "ok", "json")

    # Regex yedeği: x, y [, r] çiftlerini çıkar
    matches = list(_CRATER_KV_RE.finditer(raw_response))
    if matches:
        craters: list[dict[str, float]] = []
        valid_all = True
        for m in matches:
            item: dict[str, Any] = {"x": m.group(1), "y": m.group(2)}
            if m.group(3) is not None:
                item["r"] = m.group(3)
            crater = _validate_crater_item(item, require_r=require_r)
            if crater is None:
                valid_all = False
                break
            craters.append(crater)
        if valid_all and craters:
            return ParseResult({"craters": craters}, "ok", "regex")

    if _EMPTY_CRATERS_RE.search(raw_response):
        return ParseResult({"craters": []}, "ok", "regex")

    status = "schema_error" if json_objs else "json_error"
    return ParseResult(None, status, "failed", error="Geçerli krater listesi ayrıştırılamadı.")


def _parse_morphology(raw_response: str) -> ParseResult:
    text = raw_response.strip()
    if len(text) < 3:
        return ParseResult(None, "empty_response", "failed", error="Morfoloji yanıtı boş veya çok kısa.")
    return ParseResult(text, "ok", "text")


def parse_response(raw_response: str | None, question_type: str) -> ParseResult:
    """Ham model yanıtını soru türüne göre ayrıştırır ve şema doğrulaması yapar.

    Sıra: (1) JSON ayrıştırma + şema doğrulama, (2) regex yedeği, (3) hata kodu.
    K1 gereği ``location`` sorusunda ``r`` alanı yoksa ``(x, y)`` ikincil merkez
    değerlendirmesi için kabul edilir; ``size`` sorusunda ``r`` zorunludur.
    """
    canonical_q = normalize_question_type(question_type)
    if raw_response is None or not str(raw_response).strip():
        return ParseResult(None, "empty_response", "failed", error="Boş model yanıtı.")

    raw_text = str(raw_response)
    if canonical_q == "count":
        return _parse_count(raw_text)
    if canonical_q == "location":
        return _parse_craters(raw_text, require_r=False)
    if canonical_q == "size":
        return _parse_craters(raw_text, require_r=True)
    return _parse_morphology(raw_text)
