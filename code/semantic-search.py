from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

query = "How do I get my money back?"
documents = [
    "Our refund policy allows returns within 30 days.",
    "You can request a reimbursement for eligible expenses.",
    "The cat sat on the mat."
]

query_embedding = model.encode(query, convert_to_tensor=True)
doc_embeddings = model.encode(documents, convert_to_tensor=True)

similarities = cosine_similarity(query_embedding.reshape(1, -1), doc_embeddings)

print(f"Query: '{query}'")
for i, doc in enumerate(documents):
    print(f"Doc '{doc}' Similarity: {similarities[0][i]:.4f}")
