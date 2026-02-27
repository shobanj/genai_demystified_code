from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
sentence = "Hello, world!"
encoded_input = tokenizer(sentence, return_tensors='pt')

print(f"Input IDs: {encoded_input['input_ids']}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(encoded_input['input_ids'][0])}")
