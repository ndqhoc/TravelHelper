# ✈️ MyTravelHelper

**MyTravelHelper** is a free, local-CPU travel assistant web application built with **Hugging Face `transformers`** and **Streamlit**. It analyzes both **English and Vietnamese** travel reviews and user requests without requiring paid APIs or Hugging Face Inference credits.

## Features
- **Overall & Aspect-Based Sentiment Analysis (ABSA):** Evaluates overall review sentiment and breaks down opinions by travel aspects (`Price`, `Service`, `Rooms`, `Food`, `Location`, `Cleanliness`).
- **Intent Classification & Entity Extraction (NER):** Identifies user travel intent and extracts locations, organizations, people, dates, trip duration, budget, and guest counts.
- **Topic Detection:** Multi-label topic detection for travel reviews.
- **Lightweight Local CPU Architecture:** Uses 3 compact multilingual models cached with `@st.cache_resource` so total memory stays within Streamlit Community Cloud's ~2.7 GB RAM limit.

## Models Used
1. `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli` — Zero-Shot Classification (Intent, Topic, Aspect Detection)
2. `lxyuan/distilbert-base-multilingual-cased-sentiments-student` — Sentiment Analysis
3. `Davlan/distilbert-base-multilingual-cased-ner-hrl` — Named Entity Recognition (paired with travel regex)

## Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Push this repository to GitHub (excluding `.venv/` and model caches).
2. Go to [share.streamlit.io](https://share.streamlit.io), select the repository and `app.py`, and deploy.
