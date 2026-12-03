"""Intent Classification and Entity Extraction (NER + Travel Regex) for user requests."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

TRAVEL_INTENTS: Dict[str, str] = {
    "Hotel & Accommodation Booking": "hotel booking",
    "Flight & Transport Inquiry": "flight booking",
    "Itinerary & Trip Planning": "trip itinerary",
    "Food & Restaurant Recommendation": "restaurant recommendation",
    "Attractions & Activities": "tourist attractions",
    "Budget & Price Inquiry": "travel budget",
    "Complaint & Customer Support": "customer complaint",
}

REGEX_ENTITY_PATTERNS: List[tuple[str, re.Pattern[str]]] = [
    (
        "DURATION",
        re.compile(
            r"\b(?:\d+\s*ngày\s*\d+\s*đêm|\d+\s*[nN]\s*\d+\s*[đĐdD]|"
            r"\d+\s*days?\s*\d+\s*nights?|"
            r"\d+\s*(?:days?|nights?|weeks?|ngày|đêm|tuần))\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "DATE",
        re.compile(
            r"\b(?:ngày\s+\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
            r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
            r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
            r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?|"
            r"ngày\s+\d{1,2}\s+tháng\s+\d{1,2}|tháng\s+\d{1,2}|"
            r"cuối tuần(?:\s+này|\s+sau)?|tuần sau|ngày mai|next weekend|next week|tomorrow)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "BUDGET",
        re.compile(
            r"(?:(?:\$|USD|EUR)\s?\d[\d,]*(?:\.\d+)?|"
            r"\b\d[\d.,]*\s*(?:USD|VND|VNĐ|EUR|triệu|tr|k|nghìn|đồng|dollars?)\b)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "GUESTS",
        re.compile(
            r"\b(?:\d+\s*(?:người lớn|trẻ em|người|khách|phòng|"
            r"adults?|children|kids?|people|persons?|guests?|rooms?))\b",
            flags=re.IGNORECASE,
        ),
    ),
]


def classify_intent(
    text: str,
    zero_shot_pipe: Any,
    intents: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Classify the primary intent of a user's travel request."""
    cleaned = text.strip()
    if not cleaned:
        return {"top_intent": "Unknown", "confidence": 0.0, "all_intents": []}

    intent_map = intents or TRAVEL_INTENTS
    desc_to_name = {desc: name for name, desc in intent_map.items()}
    candidate_labels = list(intent_map.values())

    res = zero_shot_pipe(
        cleaned,
        candidate_labels=candidate_labels,
        multi_label=False,
    )
    ranked = [
        {"intent": desc_to_name[lbl], "score": round(float(score), 4)}
        for lbl, score in zip(res["labels"], res["scores"])
    ]
    return {
        "top_intent": ranked[0]["intent"],
        "confidence": ranked[0]["score"],
        "all_intents": ranked,
    }


def extract_regex_entities(text: str) -> List[Dict[str, Any]]:
    """Extract travel-domain structured entities (dates, duration, budget, guests)."""
    found: List[Dict[str, Any]] = []
    for label, pattern in REGEX_ENTITY_PATTERNS:
        for match in pattern.finditer(text):
            found.append(
                {
                    "text": match.group(0).strip(),
                    "label": label,
                    "score": 1.0,
                    "source": "Travel Regex",
                    "start": match.start(),
                    "end": match.end(),
                }
            )
    return found


def extract_entities(
    text: str,
    ner_pipe: Any,
    min_score: float = 0.50,
) -> List[Dict[str, Any]]:
    """Extract entities using both the Hugging Face NER model and travel regex rules."""
    cleaned = text.strip()
    if not cleaned:
        return []

    entities: List[Dict[str, Any]] = []

    raw_ner = ner_pipe(cleaned)
    for ent in raw_ner:
        score = float(ent.get("score", 0.0))
        word = str(ent.get("word", "")).strip()
        if score < min_score or len(word) < 2:
            continue
        entities.append(
            {
                "text": word,
                "label": str(ent.get("entity_group", ent.get("entity", "MISC"))).upper(),
                "score": round(score, 4),
                "source": "HF NER Model",
                "start": int(ent.get("start", 0)),
                "end": int(ent.get("end", 0)),
            }
        )

    entities.extend(extract_regex_entities(cleaned))

    # Sort by start index, preferring longer spans, and drop overlapping duplicates
    entities.sort(key=lambda e: (e["start"], -(e["end"] - e["start"]), -e["score"]))
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for ent in entities:
        key = (ent["text"].lower(), ent["label"])
        if key in seen:
            continue
        overlaps = any(
            ent["start"] < prev["end"] and ent["end"] > prev["start"]
            for prev in deduped
        )
        if overlaps:
            continue
        seen.add(key)
        deduped.append(ent)
    return deduped


def generate_assistant_hint(
    intent_result: Dict[str, Any],
    entities: List[Dict[str, Any]],
) -> str:
    """Create a concise action summary showing how MyTravelHelper understands the request."""
    intent = intent_result.get("top_intent", "General Inquiry")
    by_label: Dict[str, List[str]] = {}
    for ent in entities:
        by_label.setdefault(ent["label"], []).append(ent["text"])

    parts = [f"Detected Intent: **{intent}**."]
    if "LOC" in by_label:
        parts.append(f"Destination(s): **{', '.join(by_label['LOC'])}**.")
    if "DATE" in by_label:
        parts.append(f"Travel Date(s): **{', '.join(by_label['DATE'])}**.")
    if "DURATION" in by_label:
        parts.append(f"Duration: **{', '.join(by_label['DURATION'])}**.")
    if "GUESTS" in by_label:
        parts.append(f"Party / Rooms: **{', '.join(by_label['GUESTS'])}**.")
    if "BUDGET" in by_label:
        parts.append(f"Budget: **{', '.join(by_label['BUDGET'])}**.")
    if "ORG" in by_label:
        parts.append(f"Brand / Organization: **{', '.join(by_label['ORG'])}**.")

    return " ".join(parts)
