from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load a pre-trained embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Define the list of words
candidate_words = ["king", "man", "woman", "queen", "prince", "princess", "duke", "duchess", "royal", "throne", "cat", "dog", "monarch", "ruler"]

# Generate embeddings for all words
word_embeddings = model.encode(candidate_words, convert_to_tensor=True)

# Calculate pairwise cosine similarities
# cosine_similarity returns a matrix where element (i, j) is the similarity between word_embeddings[i] and word_embeddings[j]
similarity_matrix = cosine_similarity(word_embeddings)

# Print the similarity matrix
print("Pairwise Cosine Similarity Matrix:")
# Print header row
header = "        " + " ".join([f"{word:<8}" for word in candidate_words])
print(header)
print("-" * len(header))

for i, word1 in enumerate(candidate_words):
    row = f"{word1:<8}"
    for j, word2 in enumerate(candidate_words):
        row += f"{similarity_matrix[i][j]:<8.4f}"
    print(row)
