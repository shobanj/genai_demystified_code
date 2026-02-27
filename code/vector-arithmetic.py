from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

# Define a list of candidate words to search through
candidate_words = ["king", "man", "woman", "queen",
                   "prince", "princess", "duke",
                   "duchess", "royal", "throne",
                   "cat", "dog", "monarch", "ruler"]

candidate_embeddings = model.encode(candidate_words, convert_to_tensor=True)

king = candidate_embeddings[0]
man = candidate_embeddings[1]
woman = candidate_embeddings[2]
queen = candidate_embeddings[3]

# King - Man + Woman
result_vector = king - man + woman

# Find the nearest word to the result_vector
max_similarity = -1
nearest_word = ""

print("\nSimilarities to 'King - Man + Woman':")
for i, candidate_embedding in enumerate(candidate_embeddings):
    current_similarity = cosine_similarity(result_vector.reshape(1, -1), candidate_embedding.reshape(1, -1))[0][0]
    print(f"  - {candidate_words[i]}: {current_similarity:.4f}")
    if current_similarity > max_similarity:
        max_similarity = current_similarity
        nearest_word = candidate_words[i]

print(f"\nSimilarity (King - Man + Woman) to Queen: {cosine_similarity(result_vector.reshape(1, -1), queen.reshape(1, -1))[0][0]:.4f}")
print(f"The nearest word to 'King - Man + Woman' is '{nearest_word}' with similarity: {max_similarity:.4f}")
