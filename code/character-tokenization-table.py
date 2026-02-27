def char_tokenizer(text):
    chars = sorted(list(set(text.lower())))
    vocab = {char: i for i, char in enumerate(chars)}
    return [vocab[char] for char in text.lower()], vocab

text = "Tokenization is useful!"
token_ids, vocab = char_tokenizer(text)
print(f"Text: {text}")
print(f"Token IDs: {token_ids}")
print(f"Vocabulary: {vocab}")

ncols = 3
col = 0
for key in vocab.keys():
    if col == ncols:
        col = 0
        print('\n')

    if col != 0:
        print(' & ', end='')
        
    print(f'{key} & {vocab[key]}', end='')

    col = col + 1
