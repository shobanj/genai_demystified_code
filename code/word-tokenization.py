vocab = {
    'genai' : 100,
    'tokenization' : 101,
    'is' : 102,
    'useful' : 103,
    '!' : 99,
    'demistified' : 104
}

import re

def word_tokenizer(text, vocab):
    # Split by spaces and punctuation, keeping punctuation as tokens
    tokens = re.findall(r'\b\w+\b|[^ \w]', text.lower())
    return [vocab[word] for word in tokens]

text = "Tokenization is useful!"

print(f"Vocabulary: {vocab}")

token_ids = word_tokenizer(text, vocab)

print(f"Text: {text}")
print(f"Token IDs: {token_ids}")
