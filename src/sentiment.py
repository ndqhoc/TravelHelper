"""Overall and Aspect-Based Sentiment Analysis for travel reviews."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

# Map display aspect names -> descriptive zero-shot labels for better multilingual matching
DEFAULT_ASPECTS: Dict[str, str] = {
    "Price": "price and cost",
    "Service": "staff and customer service",
    "Rooms": "hotel room and bed",
    "Food": "food and breakfast",
    "Location": "location and beach",
    "Cleanliness": "cleanliness and hygiene",
}

CLAUSE_SPLIT_PATTERN = re.compile(
    r"(?:[.!?;,\n]+|\b(?:but|however|although|though|yet|while|"
    r"nhưng|tuy nhiên|mặc dù|chỉ có điều)\b)",
    flags=re.IGNORECASE,
)


def _normalize_sentiment_output(raw_output: Any) -> Dict[str, Any]:
    """Normalize Hugging Face text-classification output into a consistent dict."""
    items = raw_output[0] if raw_output and isinstance(raw_output[0], list) else raw_output
    scores: Dict[str, float] = {}
    for item in items:
        label = str(item["label"]).lower()
        scores[label] = round(float(item["score"]), 4)

    top_label = max(scores, key=scores.get)
    return {
        "label": top_label,
        "confidence": scores[top_label],
        "scores": scores,
    }


def analyze_overall_sentiment(text: str, sentiment_pipe: Any) -> Dict[str, Any]:
    """Compute overall sentiment (positive / neutral / negative) for a travel review."""
    cleaned = text.strip()
    if not cleaned:
        return {"label": "neutral", "confidence": 0.0, "scores": {}}

    raw = sentiment_pipe(cleaned, top_k=None, truncation=True, max_length=512)
    return _normalize_sentiment_output(raw)


def split_into_clauses(text: str) -> List[str]:
    """Split a review into shorter clauses to isolate mixed-sentiment aspects."""
    parts = [p.strip(" -–—:\t") for p in CLAUSE_SPLIT_PATTERN.split(text)]
    clauses = [p for p in parts if len(p) >= 6]
    return clauses if clauses else [text.strip()]


def analyze_aspect_sentiment(
    text: str,
    zero_shot_pipe: Any,
    sentiment_pipe: Any,
    aspects: Optional[Dict[str, str]] = None,
    aspect_threshold: float = 0.65,
    max_aspects_per_clause: int = 2,
) -> List[Dict[str, Any]]:
    """Detect mentioned travel aspects and evaluate sentiment per aspect."""
    cleaned = text.strip()
    if not cleaned:
        return []

    aspect_map = aspects or DEFAULT_ASPECTS
    label_to_name = {desc: name for name, desc in aspect_map.items()}
    candidate_labels = list(aspect_map.values())

    clauses = split_into_clauses(cleaned)
    aspect_buckets: Dict[str, Dict[str, Any]] = {}

    for clause in clauses:
        zs_res = zero_shot_pipe(
            clause,
            candidate_labels=candidate_labels,
            multi_label=True,
        )
        matched_aspects = [
            (label_to_name[lbl], float(score))
            for lbl, score in zip(zs_res["labels"], zs_res["scores"])
            if float(score) >= aspect_threshold
        ][:max_aspects_per_clause]
        if not matched_aspects:
            continue

        sent_res = analyze_overall_sentiment(clause, sentiment_pipe)

        for aspect_name, aspect_score in matched_aspects:
            if aspect_name not in aspect_buckets:
                aspect_buckets[aspect_name] = {
                    "aspect": aspect_name,
                    "aspect_scores": [],
                    "sentiment_scores": {"positive": [], "neutral": [], "negative": []},
                    "evidence": [],
                }
            bucket = aspect_buckets[aspect_name]
            bucket["aspect_scores"].append(aspect_score)
            bucket["evidence"].append(clause)
            for k in ("positive", "neutral", "negative"):
                if k in sent_res["scores"]:
                    bucket["sentiment_scores"][k].append(sent_res["scores"][k])

    results: List[Dict[str, Any]] = []
    for aspect_name, bucket in aspect_buckets.items():
        avg_scores = {
            k: round(sum(v) / len(v), 4)
            for k, v in bucket["sentiment_scores"].items()
            if v
        }
        top_sent = max(avg_scores, key=avg_scores.get) if avg_scores else "neutral"
        results.append(
            {
                "aspect": aspect_name,
                "relevance": round(max(bucket["aspect_scores"]), 4),
                "sentiment": top_sent,
                "confidence": avg_scores.get(top_sent, 0.0),
                "scores": avg_scores,
                "evidence": " | ".join(dict.fromkeys(bucket["evidence"])),
            }
        )

    results.sort(key=lambda x: x["relevance"], reverse=True)
    return results
