from sentence_transformers import SentenceTransformer
import torch

# Load a pre-trained embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

words = ["cat", "kitten", "dog", "wolf", "car", "toaster"]
embeddings = model.encode(words, convert_to_tensor=True)

print("Embeddings for words:")
for i, word in enumerate(words):
    print(f"{word}: {embeddings[i][:5]}...") # Print first 5 dimensions
