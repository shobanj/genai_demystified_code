# To run this, you'll need to install the required libraries:
# pip install langchain langchain-text-splitters nltk tiktoken

import nltk
from langchain_text_splitters import RecursiveCharacterTextSplitter, NLTKTextSplitter

# Download necessary NLTK data if not already present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading 'punkt' for NLTK sentence splitting...")
    nltk.download('punkt', quiet=True)
try:
    # The NLTKTextSplitter may require this additional resource as well
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    print("Downloading 'punkt_tab' for NLTK sentence splitting...")
    nltk.download('punkt_tab', quiet=True)
    print("Download complete.")


# A shorter sample text for clearer, book-friendly examples.
sample_text = """AI is transforming our world. It excels at complex tasks like translation and summarization.

There are many ways to use it. Sentence splitting is one. Recursive splitting is another. Each has its own strengths."""


if __name__ == "__main__":
    print("--- Sample Text ---")
    print(sample_text)
    print("\n" + "="*50 + "\n")

    # --- 1. Fixed-Size Chunking ---
    # This is a naive approach. We'll use a small chunk size to show how it can break words.
    print("1. Fixed-Size Chunking (size=80, overlap=10)")
    print("-" * 40)
    fixed_splitter = RecursiveCharacterTextSplitter(
        chunk_size=80,
        chunk_overlap=10,
        separators=[""] # Force it to split by character
    )
    fixed_chunks = fixed_splitter.split_text(sample_text)
    for i, chunk in enumerate(fixed_chunks):
        print(f"Chunk {i+1}: \"{chunk}\" (Length: {len(chunk)})")
    print("\n" + "="*50 + "\n")

    # --- 2. Sentence Chunking (using NLTK) ---
    # This respects sentence boundaries.
    print("2. Sentence-Based Chunking (using NLTK)")
    print("-" * 40)
    sentence_splitter = NLTKTextSplitter()
    sentence_chunks = sentence_splitter.split_text(sample_text)
    for i, chunk in enumerate(sentence_chunks):
        print(f"Chunk {i+1}: '{chunk}' (Length: {len(chunk)})")
    print("\n" + "="*50 + "\n")

    # --- 3. Recursive Chunking ---
    # This is the most recommended method. It tries to split by paragraphs first, then sentences.
    print("3. Recursive Chunking (chunk_size=80, overlap=10)")
    print("-" * 40)
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=80,
        chunk_overlap=10,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    recursive_chunks = recursive_splitter.split_text(sample_text)
    for i, chunk in enumerate(recursive_chunks):
        print(f"Chunk {i+1}: \"{chunk}\" (Length: {len(chunk)})")