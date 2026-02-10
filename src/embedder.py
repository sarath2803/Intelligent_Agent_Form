from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.texts = []
        self.index = None

    def add_documents(self, texts):
        embeddings = self.model.encode(texts)
        self.texts.extend(texts)

        if self.index is None:
            self.index = faiss.IndexFlatL2(embeddings.shape[1])

        self.index.add(np.array(embeddings))

    def search(self, query, k=3):
        q_emb = self.model.encode([query])
        _, idx = self.index.search(q_emb, k)
        return [self.texts[i] for i in idx[0]]
