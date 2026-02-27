import chromadb

# For this simple example, we'll use an in-memory ChromaDB instance.
# ChromaDB will automatically download and use a default embedding model.
client = chromadb.Client()

# 1. Create a new collection to store the documents.
# If the collection already exists, you can get it directly.
try:
    collection = client.create_collection("my_document_collection")
except Exception:
    collection = client.get_collection("my_document_collection")


# 2. Define 5 different documents.
documents = [
    "The sky is blue and the sun is bright today.",
    "I love to eat pepperoni pizza with extra cheese.",
    "Python is a versatile and powerful programming language for data science.",
    "My fluffy orange cat is peacefully sleeping on the warm mat.",
    "Listening to classical music helps me relax and focus on my work.",
]

# 3. Add the documents to the collection.
# Each document needs a unique ID.
collection.add(
    documents=documents,
    ids=["doc1", "doc2", "doc3", "doc4", "doc5"]
)

# 4. Define a query to search for.
# Notice the query is not identical to any document.
query_text = "What is a good food to eat?"

# 5. Perform the similarity search (query).
# n_results=2 asks for the top 2 most similar documents.
results = collection.query(
    query_texts=[query_text],
    n_results=2
)

# 6. Print the results.
# The 'distances' indicate how similar the results are (lower is better).
print(f"Query: '{query_text}'")
print("Found results:")
for i, doc_id in enumerate(results['ids'][0]):
    distance = results['distances'][0][i]
    document_text = results['documents'][0][i]
    print(f"  - Result {i+1} (ID: {doc_id}):")
    print(f"    Distance: {distance:.2f}")
    print(f"    Document: '{document_text}'")
