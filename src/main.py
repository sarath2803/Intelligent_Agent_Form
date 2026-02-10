import os
from loader import load_document
from extractor import extract_entities
from embedder import VectorStore
from qa_agent import answer_question
from summarizer import summarize_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

def main():
    documents = []
    filenames = []

    for file in os.listdir(DATA_DIR):
        if file.endswith('.txt'):  # Only process .txt files
            text = load_document(os.path.join(DATA_DIR, file))
            documents.append(text)
            filenames.append(file)

    if not documents:
        print("No documents found in data/ directory.")
        return

    vector_store = VectorStore()
    vector_store.add_documents(documents)

    print("\n--- ENTITY EXTRACTION (All Forms) ---")
    for name, doc in zip(filenames, documents):
        print(f"\n{name}")
        print(extract_entities(doc))

    print("\n--- FORM SUMMARY (Single Form: First Document) ---")
    print(summarize_text(documents[0]))

    print("\n--- SINGLE FORM QUESTION (First Document) ---")
    q1 = "What are the damages?"
    print(f"Question: {q1}")
    print(answer_question(q1, [documents[0]]))

    print("\n--- MULTI FORM QUESTION (Holistic Across All Forms) ---")
    q2 = "What common themes are there in the claims?"
    print(f"Question: {q2}")
    context = vector_store.search(q2, k=len(documents))  # Retrieve from all
    print(answer_question(q2, context))

if __name__ == "__main__":
    main()