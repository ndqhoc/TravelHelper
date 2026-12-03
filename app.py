"""MyTravelHelper — Local Hugging Face Travel Assistant built with Streamlit."""

from __future__ import annotations

import html
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.intent_ner import (
    classify_intent,
    extract_entities,
    generate_assistant_hint,
)
from src.models import (
    MODEL_REGISTRY,
    load_ner_pipeline,
    load_sentiment_pipeline,
    load_zero_shot_pipeline,
)
from src.sentiment import (
    DEFAULT_ASPECTS,
    analyze_aspect_sentiment,
    analyze_overall_sentiment,
)
from src.topics import detect_topics

st.set_page_config(
    page_title="MyTravelHelper — AI Travel Assistant",
    page_icon="✈️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Cached model loaders (@st.cache_resource ensures each model loads once)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading Zero-Shot model (multilingual MiniLMv2)...")
def get_zero_shot_model():
    return load_zero_shot_pipeline()


@st.cache_resource(show_spinner="Loading Sentiment model (multilingual DistilBERT)...")
def get_sentiment_model():
    return load_sentiment_pipeline()


@st.cache_resource(show_spinner="Loading NER model (multilingual DistilBERT NER)...")
def get_ner_model():
    return load_ner_pipeline()


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------

SENTIMENT_COLORS = {
    "positive": "#16a34a",
    "neutral": "#ca8a04",
    "negative": "#dc2626",
}

ENTITY_COLORS = {
    "LOC": "#2563eb",
    "ORG": "#7c3aed",
    "PER": "#db2777",
    "DATE": "#0891b2",
    "DURATION": "#0d9488",
    "BUDGET": "#d97706",
    "GUESTS": "#4f46e5",
}

SAMPLE_REVIEWS = {
    "English — Mixed Hotel Review": (
        "The hotel room was spacious, spotless, and had an amazing ocean view, "
        "and the breakfast buffet was delicious. However, the price was quite expensive "
        "and the front desk staff were slow during check-in."
    ),
    "Vietnamese — Mixed Resort Review": (
        "Phòng ốc ở resort rất sạch sẽ, rộng rãi và gần biển, đồ ăn sáng buffet cực kỳ ngon. "
        "Tuy nhiên giá phòng hơi đắt và nhân viên lễ tân phục vụ còn hơi chậm."
    ),
    "English — Positive Tour Review": (
        "Wonderful 3-day trip in Hoi An! Our tour guide was super friendly, "
        "the local street food tour was unforgettable, and the price was very reasonable."
    ),
    "Vietnamese — Negative Hotel Review": (
        "Khách sạn khá ồn ào và phòng chưa được dọn sạch kỹ. "
        "Dịch vụ chăm sóc khách hàng kém nhưng vị trí gần trung tâm nên đi lại cũng tiện."
    ),
}

SAMPLE_REQUESTS = {
    "English — Hotel & Itinerary": (
        "I want to book a beachfront hotel in Da Nang for 2 adults from August 15 "
        "for 3 days 2 nights with a budget under $300."
    ),
    "Vietnamese — Đặt phòng & Lịch trình": (
        "Mình muốn đặt khách sạn gần biển ở Đà Nẵng cho 2 người lớn vào ngày 15/08, "
        "đi 3 ngày 2 đêm với ngân sách khoảng 5 triệu."
    ),
    "English — Food & Attractions": (
        "Can you recommend the best local street food restaurants and sightseeing spots "
        "in Hanoi for a family of 4 guests next weekend?"
    ),
    "Vietnamese — Vé máy bay & Khiếu nại": (
        "Tôi cần hỗ trợ đổi vé máy bay của Vietnam Airlines đi Phú Quốc ngày 20/09 "
        "do chuyến bay bị hoãn."
    ),
}


def render_sentiment_badge(label: str, confidence: float) -> str:
    color = SENTIMENT_COLORS.get(label.lower(), "#475569")
    return (
        f'<span style="background-color:{color};color:white;padding:4px 10px;'
        f'border-radius:999px;font-weight:600;font-size:0.85rem;">'
        f"{label.upper()} ({confidence:.1%})</span>"
    )


def render_highlighted_entities(text: str, entities: List[Dict[str, Any]]) -> str:
    """Render entity badges cleanly below/alongside the text."""
    if not entities:
        return "<em>No entities detected.</em>"
    badges = []
    for ent in entities:
        color = ENTITY_COLORS.get(ent["label"], "#475569")
        safe_text = html.escape(ent["text"])
        safe_label = html.escape(ent["label"])
        badges.append(
            f'<span style="display:inline-block;margin:3px 6px 3px 0;padding:4px 10px;'
            f'border-radius:8px;background-color:{color}22;border:1px solid {color};'
            f'color:{color};font-weight:600;font-size:0.88rem;">'
            f"{safe_text} <small style='opacity:0.85'>[{safe_label}]</small></span>"
        )
    return "".join(badges)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("✈️ MyTravelHelper")
    st.caption("Local Hugging Face NLP Travel Assistant (CPU • EN & VI)")

    st.divider()
    st.subheader("Analysis Settings")
    aspect_threshold = st.slider(
        "Aspect Detection Threshold",
        min_value=0.30,
        max_value=0.90,
        value=0.65,
        step=0.05,
        help="Minimum Zero-Shot score to assign a clause to a travel aspect.",
    )
    topic_threshold = st.slider(
        "Topic Detection Threshold",
        min_value=0.20,
        max_value=0.80,
        value=0.45,
        step=0.05,
        help="Minimum Zero-Shot score to flag a topic in a travel review.",
    )
    ner_threshold = st.slider(
        "NER Confidence Threshold",
        min_value=0.30,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Minimum confidence for Hugging Face NER entities.",
    )

    st.divider()
    st.subheader("Active Models (Local CPU)")
    for key, cfg in MODEL_REGISTRY.items():
        st.markdown(f"**{key.replace('_', ' ').title()}**: `{cfg['model_id']}`")
    st.info(
        "All models run locally on CPU using free Hugging Face checkpoints "
        "cached with `@st.cache_resource`."
    )


# ---------------------------------------------------------------------------
# Main Header & Tabs
# ---------------------------------------------------------------------------

st.title("✈️ MyTravelHelper — AI Travel Text Analyzer")
st.markdown(
    "Analyze **English & Vietnamese** travel reviews and user requests using "
    "lightweight local Hugging Face models (`transformers` on CPU)."
)

tab_review, tab_request, tab_info = st.tabs(
    [
        "📝 Travel Review Analyzer",
        "🧭 Travel Request Assistant",
        "ℹ️ Architecture & Models",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Travel Review Analyzer (Overall Sentiment + ABSA + Topic Detection)
# ---------------------------------------------------------------------------
with tab_review:
    st.subheader("Sentiment, Aspect-Based Analysis & Topic Detection")

    sample_choice = st.selectbox(
        "Choose a sample review (or type your own below):",
        options=["(Custom Input)"] + list(SAMPLE_REVIEWS.keys()),
        key="review_sample_select",
    )
    default_review = (
        SAMPLE_REVIEWS[sample_choice]
        if sample_choice in SAMPLE_REVIEWS
        else SAMPLE_REVIEWS["English — Mixed Hotel Review"]
    )

    review_text = st.text_area(
        "Enter a travel review (English or Vietnamese):",
        value=default_review,
        height=130,
        key="review_input_area",
    )

    selected_aspects = st.multiselect(
        "Aspects to evaluate:",
        options=list(DEFAULT_ASPECTS.keys()),
        default=["Price", "Service", "Rooms", "Food", "Location", "Cleanliness"],
    )

    if st.button("Analyze Travel Review", type="primary", width="stretch"):
        if not review_text.strip():
            st.warning("Please enter a travel review to analyze.")
        else:
            with st.spinner("Running local NLP pipelines on CPU..."):
                sent_pipe = get_sentiment_model()
                zs_pipe = get_zero_shot_model()

                overall = analyze_overall_sentiment(review_text, sent_pipe)
                active_aspects = {
                    k: DEFAULT_ASPECTS[k] for k in selected_aspects if k in DEFAULT_ASPECTS
                }
                aspect_results = analyze_aspect_sentiment(
                    review_text,
                    zs_pipe,
                    sent_pipe,
                    aspects=active_aspects or DEFAULT_ASPECTS,
                    aspect_threshold=aspect_threshold,
                )
                topic_results = detect_topics(
                    review_text,
                    zs_pipe,
                    threshold=topic_threshold,
                )

            # Row 1: Overall Sentiment & Detected Topics
            col1, col2 = st.columns([1, 1])

            with col1:
                st.markdown("### 1. Overall Sentiment")
                st.markdown(
                    render_sentiment_badge(overall["label"], overall["confidence"]),
                    unsafe_allow_html=True,
                )
                if overall["scores"]:
                    score_df = pd.DataFrame(
                        {
                            "Sentiment": [k.title() for k in overall["scores"].keys()],
                            "Score": list(overall["scores"].values()),
                        }
                    ).set_index("Sentiment")
                    st.bar_chart(score_df)

            with col2:
                st.markdown("### 2. Detected Review Topics")
                detected = topic_results["detected_topics"]
                for t in detected:
                    st.markdown(f"- **{t['topic']}** — `{t['score']:.1%}`")

                topic_df = pd.DataFrame(topic_results["all_topics"]).set_index("topic")
                st.bar_chart(topic_df)

            # Row 2: Aspect-Based Sentiment Analysis
            st.divider()
            st.markdown("### 3. Aspect-Based Sentiment Analysis (ABSA)")
            if not aspect_results:
                st.info(
                    "No specific aspects crossed the detection threshold. "
                    "Try lowering the Aspect Detection Threshold in the sidebar."
                )
            else:
                cols = st.columns(min(len(aspect_results), 3))
                for idx, item in enumerate(aspect_results):
                    with cols[idx % len(cols)]:
                        st.markdown(f"**{item['aspect']}**")
                        st.markdown(
                            render_sentiment_badge(item["sentiment"], item["confidence"]),
                            unsafe_allow_html=True,
                        )
                        st.caption(f"Relevance: {item['relevance']:.1%}")
                        st.caption(f"Evidence: *\"{item['evidence']}\"*")

                absa_table = pd.DataFrame(
                    [
                        {
                            "Aspect": r["aspect"],
                            "Sentiment": r["sentiment"].title(),
                            "Confidence": f"{r['confidence']:.1%}",
                            "Aspect Relevance": f"{r['relevance']:.1%}",
                            "Evidence Clause": r["evidence"],
                        }
                        for r in aspect_results
                    ]
                )
                st.dataframe(absa_table, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 2: Travel Request Assistant (Intent Classification + NER)
# ---------------------------------------------------------------------------
with tab_request:
    st.subheader("Intent Classification & Entity Extraction")

    req_sample_choice = st.selectbox(
        "Choose a sample user request (or type your own below):",
        options=["(Custom Input)"] + list(SAMPLE_REQUESTS.keys()),
        key="request_sample_select",
    )
    default_req = (
        SAMPLE_REQUESTS[req_sample_choice]
        if req_sample_choice in SAMPLE_REQUESTS
        else SAMPLE_REQUESTS["English — Hotel & Itinerary"]
    )

    request_text = st.text_area(
        "Enter a travel request (English or Vietnamese):",
        value=default_req,
        height=120,
        key="request_input_area",
    )

    if st.button("Analyze User Request", type="primary", width="stretch"):
        if not request_text.strip():
            st.warning("Please enter a user request to analyze.")
        else:
            with st.spinner("Classifying intent and extracting travel entities..."):
                zs_pipe = get_zero_shot_model()
                ner_pipe = get_ner_model()

                intent_res = classify_intent(request_text, zs_pipe)
                entities = extract_entities(
                    request_text,
                    ner_pipe,
                    min_score=ner_threshold,
                )
                summary_hint = generate_assistant_hint(intent_res, entities)

            st.success(summary_hint)

            col_i, col_e = st.columns([1, 1])

            with col_i:
                st.markdown("### 1. Intent Classification")
                st.metric(
                    label="Primary Intent",
                    value=intent_res["top_intent"],
                    delta=f"{intent_res['confidence']:.1%} confidence",
                )
                intent_df = pd.DataFrame(intent_res["all_intents"]).set_index("intent")
                st.bar_chart(intent_df)

            with col_e:
                st.markdown("### 2. Extracted Entities")
                st.markdown(
                    render_highlighted_entities(request_text, entities),
                    unsafe_allow_html=True,
                )
                if entities:
                    ent_df = pd.DataFrame(
                        [
                            {
                                "Entity": e["text"],
                                "Type": e["label"],
                                "Confidence": f"{e['score']:.1%}",
                                "Extractor": e["source"],
                            }
                            for e in entities
                        ]
                    )
                    st.dataframe(ent_df, width="stretch", hide_index=True)
                else:
                    st.info("No entities found for this request.")

# ---------------------------------------------------------------------------
# TAB 3: Architecture & Model Info
# ---------------------------------------------------------------------------
with tab_info:
    st.subheader("System Architecture & Selected Hugging Face Models")
    st.markdown(
        """
        **MyTravelHelper** runs 100% locally on CPU using three compact, multilingual
        Hugging Face models cached via `@st.cache_resource`:
        1. **Input Text** (English or Vietnamese travel review / user request)
        2. **Preprocessing** (Clause segmentation for mixed-sentiment reviews & travel regex rules)
        3. **Local Transformers Pipelines (CPU)**:
           - Zero-Shot Classification → *Intent Classification, Topic Detection, Aspect Detection*
           - Sentiment Classification → *Overall & Aspect-Based Sentiment*
           - Token Classification (NER) → *Locations, Organizations, Persons* (+ Regex for *Dates, Duration, Budget, Guests*)
        4. **Streamlit Dashboard** → Interactive visualization of scores, aspects, topics, and entities.
        """
    )

    model_rows = []
    for key, cfg in MODEL_REGISTRY.items():
        model_rows.append(
            {
                "Component": key.replace("_", " ").title(),
                "Model ID": cfg["model_id"],
                "Task": cfg["task"],
                "Languages": cfg["languages"],
                "Size / RAM": cfg["params"],
                "Role": cfg["role"],
            }
        )
    st.dataframe(pd.DataFrame(model_rows), width="stretch", hide_index=True)
