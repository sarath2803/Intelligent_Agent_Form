import pytest
from src.loader import load_document
from src.extractor import extract_entities
from src.summarizer import summarize_text
from src.qa_agent import answer_question

def test_load_document():
    # Assuming form1.txt exists
    text = load_document("data/form1.txt")
    assert isinstance(text, str) and len(text) > 0

def test_extract_entities():
    text = "John Doe claimed Rs. 48,500 for vehicle damage."
    entities = extract_entities(text)
    assert "PERSON" in entities or "MONEY" in entities  # Basic check

def test_summarize_text():
    text = "The car was hit. Damage to bumper."
    summary = summarize_text(text)
    assert isinstance(summary, str) and len(summary) > 0

def test_answer_question():
    question = "What happened?"
    context = ["The car was hit from behind."]
    answer = answer_question(question, context)
    assert isinstance(answer, str)