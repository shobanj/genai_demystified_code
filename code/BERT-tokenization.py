from transformers import AutoTokenizer

# Load a pre-trained tokenizer (e.g., BERT's tokenizer)
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

text = "Tokenization is unbelievably useful!"
tokens = tokenizer.tokenize(text)
token_ids = tokenizer.convert_tokens_to_ids(tokens)

print(f"Text: {text}")
print(f"Tokens: {tokens}")
print(f"Token IDs: {token_ids}")
