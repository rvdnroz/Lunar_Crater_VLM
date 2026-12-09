"""Dört sabit soru şablonu ve deney koşullarına göre prompt oluşturma (M07–M08, K1–K3)."""

from __future__ import annotations

PROMPT_VERSION = "v3.0"

QUESTION_TYPES = ("count", "location", "size", "morphology")
CONDITIONS = ("B0", "B1", "B2", "B3", "B3-T", "K2")

TEXT_GEOMETRY_CONDITIONS = frozenset({"B2", "B3", "B3-T", "K2"})
NO_TEXT_GEOMETRY_CONDITIONS = frozenset({"B0", "B1"})

QUESTION_ALIASES: dict[str, str] = {
    "count": "count",
    "sayim": "count",
    "sayım": "count",
    "location": "location",
    "konum": "location",
    "size": "size",
    "boyut": "size",
    "morphology": "morphology",
    "morfoloji": "morphology",
}

SYSTEM_ROLE = (
    "You are a planetary geology expert analyzing impact craters in lunar surface images. "
    "Base your answer strictly on the provided image and/or geometric evidence; do not invent unsupported craters or features."
)

CONDITION_CONTEXT: dict[str, str] = {
    "B0": (
        "Input: Raw lunar surface image. No external geometric candidate list is provided."
    ),
    "B1": (
        "Input: Lunar surface image with candidate craters marked by circles, centers, and IDs. "
        "Markers are candidate proposals; verify each candidate against actual surface features in the image."
    ),
    "B2": (
        "Input: Raw lunar surface image and the structured geometric candidate list below. "
        "Evaluate the geometric candidates together with visual evidence; reject false candidates or add missed craters."
    ),
    "B3": (
        "Input: A mosaic image with the full raw lunar surface image on the left panel and two-scale marked crops of the largest candidates on the right panels, "
        "plus the full geometric candidate list below. Report all coordinates in the original full-image coordinate space of the left panel."
    ),
    "B3-T": (
        "Input: Full lunar surface image with candidate craters marked and the Hough geometric candidate list below. "
        "Use both the visual markers and the text coordinates to verify real craters."
    ),
    "K2": (
        "Input: No lunar surface image is provided (ignore any neutral gray placeholder image). "
        "Base your answer solely on the structured geometric candidate list below."
    ),
}

COORDINATE_SPEC = (
    "Coordinate convention: Origin is the top-left corner; x increases right, y increases down. "
    "All values must be normalized floats between 0 and 1: x = x_px / width, y = y_px / height, r = r_px / width."
)

QUESTION_TEMPLATES: dict[str, str] = {
    "count": (
        "Task (Count): Determine the total number of detectable impact craters in this lunar surface image.\n"
        "Output format: Return ONLY a single valid JSON object. Replace <integer> with the actual crater count. Do not repeat the instructions or add any explanation.\n"
        'Format: {"count": <integer>}'
    ),
    "location": (
        "Task (Location and Radius): List the normalized center coordinates (x, y) and normalized radius (r) of all craters in the image.\n"
        f"{COORDINATE_SPEC}\n"
        'If there are no craters, return {"craters": []}.\n'
        "Output format: Return ONLY a single valid JSON object. Replace each <float> with actual normalized values between 0 and 1. Do not repeat the instructions or add any explanation.\n"
        'Format: {"craters": [{"x": <float>, "y": <float>, "r": <float>}]}'
    ),
    "size": (
        "Task (Size): List the 3 largest craters (or all craters if fewer than 3) ordered from largest to smallest with normalized center coordinates (x, y) and normalized radius (r).\n"
        f"{COORDINATE_SPEC}\n"
        'If there are no craters, return {"craters": []}.\n'
        "Output format: Return ONLY a single valid JSON object. Replace each <float> with actual normalized values between 0 and 1. Do not repeat the instructions or add any explanation.\n"
        'Format: {"craters": [{"x": <float>, "y": <float>, "r": <float>}]}'
    ),
    "morphology": (
        "Task (Morphological Description): Briefly and scientifically describe the morphological characteristics of the craters in the image. "
        "Mention only observable features or features consistent with the provided evidence (crater density, size distribution, rim sharpness or degradation, "
        "overlapping/nested craters, shadows and illumination direction); do not add unverified geological ages or claims.\n"
        "Output format: Plain English text; JSON is not required."
    ),
}

_GEOMETRY_TEXT_HEADER_EN: tuple[tuple[str, str], ...] = (
    ("Aday sayısı:", "Candidate count:"),
    (
        "Normalize koordinatlar: x = x_px / genişlik, y = y_px / yükseklik, r = r_px / genişlik.",
        "Normalized coordinates: x = x_px / width, y = y_px / height, r = r_px / width.",
    ),
    ("Orijin sol üst köşedir.", "Origin is the top-left corner."),
)


def format_geometry_text_en(geometry_text: str) -> str:
    """Türkçe geometri başlık satırlarını İngilizce v2 prompt uyumu için dönüştürür."""
    text = geometry_text.strip()
    for src_prefix, dst_prefix in _GEOMETRY_TEXT_HEADER_EN:
        text = text.replace(src_prefix, dst_prefix)
    return text


def normalize_question_type(question_type: str) -> str:
    """Soru türünü kanonik İngilizce adına çevirir (count, location, size, morphology)."""
    key = question_type.strip().lower()
    if key not in QUESTION_ALIASES:
        raise ValueError(
            f"Geçersiz soru türü: {question_type!r}. Desteklenenler: {QUESTION_TYPES}"
        )
    return QUESTION_ALIASES[key]


def build_prompt(
    condition: str,
    question_type: str,
    geometry_text: str | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Deney koşulu ve soru türü için sabit protokol promptunu oluşturur.

    K3 (P02) kuralı gereği B0 ve B1 koşullarında metinsel geometri kabul edilmez;
    B2, B3, B3-T ve K2 koşullarında ise metinsel geometri zorunludur.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Desteklenmeyen koşul: {condition!r}. Desteklenenler: {CONDITIONS}")
    canonical_q = normalize_question_type(question_type)

    if condition in NO_TEXT_GEOMETRY_CONDITIONS and geometry_text is not None:
        raise ValueError(f"{condition} koşulunda metinsel geometri kullanılamaz (K3).")
    if condition in TEXT_GEOMETRY_CONDITIONS and geometry_text is None:
        raise ValueError(f"{condition} koşulu için metinsel geometri gereklidir.")

    parts = [
        SYSTEM_ROLE,
        CONDITION_CONTEXT[condition],
    ]
    if geometry_text is not None:
        parts.append("Geometric Candidate Evidence:\n" + format_geometry_text_en(geometry_text))
    parts.append(QUESTION_TEMPLATES[canonical_q])
    _ = prompt_version  # Sürüm izlenebilirliği için imzada korunur.
    return "\n\n".join(parts)
