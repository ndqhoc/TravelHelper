"""Model registry, Hugging Face Hub search helpers, and CPU pipeline loaders."""

from __future__ import annotations

from typing import Any, Dict, List

from huggingface_hub import HfApi
from transformers import pipeline

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "zero_shot": {
        "model_id": "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
        "task": "zero-shot-classification",
        "languages": "100+ languages (including English & Vietnamese)",
        "params": "~107M parameters (~430 MB RAM)",
        "role": "Intent Classification, Topic Detection, and Aspect Detection",
        "reason": (
            "6-layer distilled Multilingual MiniLM fine-tuned on MNLI + XNLI. "
            "Fast on CPU, supports Vietnamese & English, and stays well within "
            "Streamlit Community Cloud's ~2.7 GB RAM limit."
        ),
    },
    "sentiment": {
        "model_id": "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        "task": "text-classification",
        "languages": "104 languages (including English & Vietnamese)",
        "params": "~135M parameters (~540 MB RAM)",
        "role": "Overall & Aspect-Based Sentiment Analysis",
        "reason": (
            "Distilled Multilingual DistilBERT specialized in sentiment classification "
            "(positive, neutral, negative) with low CPU latency."
        ),
    },
    "ner": {
        "model_id": "Davlan/distilbert-base-multilingual-cased-ner-hrl",
        "task": "token-classification",
        "languages": "Multilingual (DistilBERT cased; cross-lingual transfer for EN & VI)",
        "params": "~135M parameters (~540 MB RAM)",
        "role": "Named Entity Recognition (LOC, ORG, PER) paired with travel regex",
        "reason": (
            "Lightweight Multilingual DistilBERT NER model that recognizes locations, "
            "organizations, and persons on CPU without exceeding memory limits."
        ),
    },
}


def search_hf_models(
    task: str,
    search_query: str = "multilingual",
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """Search public Hugging Face models for a given task without an access token."""
    api = HfApi()
    models = api.list_models(
        filter=task,
        search=search_query,
        sort="downloads",
        limit=limit,
    )
    results: List[Dict[str, Any]] = []
    for m in models:
        results.append(
            {
                "model_id": m.id,
                "downloads": getattr(m, "downloads", 0),
                "likes": getattr(m, "likes", 0),
                "pipeline_tag": getattr(m, "pipeline_tag", task),
            }
        )
    return results


def load_zero_shot_pipeline():
    """Load the multilingual zero-shot classification pipeline on CPU."""
    cfg = MODEL_REGISTRY["zero_shot"]
    return pipeline(
        task=cfg["task"],
        model=cfg["model_id"],
        device=-1,
    )


def load_sentiment_pipeline():
    """Load the multilingual sentiment classification pipeline on CPU."""
    cfg = MODEL_REGISTRY["sentiment"]
    return pipeline(
        task=cfg["task"],
        model=cfg["model_id"],
        device=-1,
    )


def load_ner_pipeline():
    """Load the multilingual NER pipeline on CPU with simple subword aggregation."""
    cfg = MODEL_REGISTRY["ner"]
    return pipeline(
        task=cfg["task"],
        model=cfg["model_id"],
        aggregation_strategy="simple",
        device=-1,
    )
