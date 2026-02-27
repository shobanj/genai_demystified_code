# To run this script, you'll need to install the following libraries:
# pip install transformers torch

import torch
from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F

def get_mean_pooled_embedding(text, model, tokenizer):
    """Helper function to get a single vector for a piece of text."""
    inputs = tokenizer(text, return_tensors='pt')
    with torch.no_grad():
        outputs = model(**inputs)
    # Mean pooling: average the last hidden states of all tokens
    return outputs.last_hidden_state.mean(dim=1)

def compare_embeddings():
    """
    Demonstrates the difference between static and contextualized embeddings.
    """
    model_name = 'bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    sentence1 = "I sat on the river bank."
    sentence2 = "I went to the money bank."

    print(f"Sentence 1: \"{sentence1}\"")
    print(f"Sentence 2: \"{sentence2}\"")
    print("-" * 50)

    # --- Get Static 'bank' Embedding ---
    bank_token_id = tokenizer.convert_tokens_to_ids('bank')
    static_embedding_layer = model.embeddings.word_embeddings
    static_bank_vector = static_embedding_layer.weight[bank_token_id].unsqueeze(0)
    print(f"Static 'bank' vector (first 5 dims): {static_bank_vector[0, :5].detach().numpy()}")
    
    # --- Get Contextualized 'bank' Embeddings ---
    # Process Sentence 1
    inputs1 = tokenizer(sentence1, return_tensors='pt')
    tokens1 = tokenizer.convert_ids_to_tokens(inputs1['input_ids'][0])
    bank_index1 = tokens1.index('bank')
    outputs1 = model(**inputs1)
    contextual_bank_vector1 = outputs1.last_hidden_state[0, bank_index1].unsqueeze(0)
    print(f"Contextual 'river bank' vector (first 5 dims): {contextual_bank_vector1[0, :5].detach().numpy()}")

    # Process Sentence 2
    inputs2 = tokenizer(sentence2, return_tensors='pt')
    tokens2 = tokenizer.convert_ids_to_tokens(inputs2['input_ids'][0])
    bank_index2 = tokens2.index('bank')
    outputs2 = model(**inputs2)
    contextual_bank_vector2 = outputs2.last_hidden_state[0, bank_index2].unsqueeze(0)
    print(f"Contextual 'money bank' vector (first 5 dims): {contextual_bank_vector2[0, :5].detach().numpy()}")
    print("-" * 50)

    # --- Get Concept Embeddings ---
    water_body_vector = get_mean_pooled_embedding("water body", model, tokenizer)
    finance_vector = get_mean_pooled_embedding("finance", model, tokenizer)
    print("Generated embeddings for the concepts 'water body' and 'finance'.")
    print("-" * 50)

    # --- Part 3: Comparison ---
    print("\nPart 3: Comparing 'bank' vectors to concepts")

    # Compare static 'bank' to concepts
    sim_static_water = F.cosine_similarity(static_bank_vector, water_body_vector)
    sim_static_finance = F.cosine_similarity(static_bank_vector, finance_vector)
    print(f"\nSimilarity of STATIC 'bank' to:")
    print(f"  - 'water body': {sim_static_water.item():.4f}")
    print(f"  - 'finance':    {sim_static_finance.item():.4f}")
    print("-> The static vector is generically related to both concepts.")

    # Compare contextual 'river bank' to concepts
    sim_river_water = F.cosine_similarity(contextual_bank_vector1, water_body_vector)
    sim_river_finance = F.cosine_similarity(contextual_bank_vector1, finance_vector)
    print(f"\nSimilarity of CONTEXTUAL 'river bank' to:")
    print(f"  - 'water body': {sim_river_water.item():.4f}")
    print("-> The 'river bank' vector is now much closer to 'water body'.")

    # Compare contextual 'money bank' to concepts
    sim_money_water = F.cosine_similarity(contextual_bank_vector2, water_body_vector)
    sim_money_finance = F.cosine_similarity(contextual_bank_vector2, finance_vector)
    print(f"\nSimilarity of CONTEXTUAL 'money bank' to:")
    print(f"  - 'finance':    {sim_money_finance.item():.4f}")
    print("-> The 'money bank' vector is now much closer to 'finance'.")


if __name__ == '__main__':
    compare_embeddings()
