"""Multi-label Topic Detection for travel reviews using Zero-Shot Classification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

TRAVEL_TOPICS: Dict[str, str] = {
    "Accommodation & Rooms": "hotel rooms, resort facilities, bed comfort, check-in",
    "Food & Culinary Experience": "local cuisine, breakfast buffet, restaurants, street food",
    "Customer Service & Hospitality": "friendly staff, customer service, tour guide, reception",
    "Pricing & Value for Money": "affordable price, expensive cost, good value, hidden fees",
    "Location & Transportation": "central location, beach access, airport shuttle, transport",
    "Cleanliness & Hygiene": "clean room, spotless bathroom, hygiene, housekeeping",
    "Sightseeing & Activities": "tourist attractions, tours, nightlife, swimming pool, activities",
    "Safety & Atmosphere": "quiet environment, family friendly, safe neighborhood, ambiance",
}


def detect_topics(
    text: str,
    zero_shot_pipe: Any,
    topics: Optional[Dict[str, str]] = None,
    threshold: float = 0.45,
) -> Dict[str, Any]:
    """Detect one or more topics mentioned in a travel review."""
    cleaned = text.strip()
    if not cleaned:
        return {"detected_topics": [], "all_topics": [], "threshold": threshold}

    topic_map = topics or TRAVEL_TOPICS
    desc_to_name = {desc: name for name, desc in topic_map.items()}
    candidate_labels = list(topic_map.values())

    res = zero_shot_pipe(
        cleaned,
        candidate_labels=candidate_labels,
        multi_label=True,
    )

    all_topics: List[Dict[str, Any]] = [
        {"topic": desc_to_name[lbl], "score": round(float(score), 4)}
        for lbl, score in zip(res["labels"], res["scores"])
    ]
    detected = [t for t in all_topics if t["score"] >= threshold]

    # Always return at least the highest scoring topic if none pass threshold
    if not detected and all_topics:
        detected = [all_topics[0]]

    return {
        "detected_topics": detected,
        "all_topics": all_topics,
        "threshold": threshold,
    }
