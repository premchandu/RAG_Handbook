# phase2_embeddings.py

from langchain_ollama import OllamaEmbeddings

# OllamaEmbeddings uses a dedicated embedding model.
# nomic-embed-text is purpose-built for this — it's NOT a chat model.
# Its only job is to convert text → vector of numbers.
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# .embed_query() converts a single string into a vector (list of floats)
vector = embeddings.embed_query("What is the refund policy?")

# Let's see what an embedding actually looks like
print(f"Type: {type(vector)}")           # <class 'list'>
print(f"Dimensions: {len(vector)}")      # 768 numbers
print(f"First 5 values: {vector[:5]}")  # [0.021, -0.043, 0.091, ...]

# Now embed two sentences and compare similarity manually
import numpy as np

def cosine_similarity(a, b):
    # Standard cosine similarity formula
    # Returns 1.0 = identical meaning, 0 = unrelated, -1 = opposite
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

vec1 = embeddings.embed_query("How do I return a product?")
vec2 = embeddings.embed_query("What is the refund and return policy?")
vec3 = embeddings.embed_query("What is the capital of France?")

print(cosine_similarity(vec1, vec2))  # HIGH ~0.92 — same meaning
print(cosine_similarity(vec1, vec3))  # LOW  ~0.45 — unrelated