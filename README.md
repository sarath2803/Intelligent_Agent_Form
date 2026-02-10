# Intelligent Form Agent

An AI-powered agent that processes forms, extracts information, generates summaries, and answers questions on single or multiple forms using NLP models.

## Features
- **Entity Extraction**: Uses RoBERTa NER to pull entities from structured/unstructured text.
- **Summarization**: Generates concise summaries with BART.
- **QA**: Answers questions using FLAN-T5, with vector retrieval for multi-form insights.
- **UI**: Streamlit app for easy interaction (optional).

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Ensure [data](http://_vscodecontentref_/15) has sample forms (e.g., `form1.txt`, `form2.txt`).

## Running
- **CLI Demo**: `python src/main.py` (shows extraction, summary, single QA, multi QA).
- **UI**: [streamlit run src/app.py](http://_vscodecontentref_/16) (upload forms, ask questions).

## Examples
- **Single Form Summary**: "The vehicle was hit from behind, causing bumper damage. No injuries; repair estimated at Rs. 48,500."
- **Single Form QA**: Q: "What is the claim amount?" A: "Rs. 48,500"
- **Multi-Form Holistic**: Q: "What common themes in claims?" A: "Incidents involve vehicle damage or theft, with repair/claim processes."

## Architecture
Load → Extract Entities → Embed (Vector Store) → Summarize/QA.

## Creative Extensions
- Vector-based retrieval for cross-form queries.
- NER for advanced extraction.