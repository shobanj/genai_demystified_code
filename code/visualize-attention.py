# To run this script, you'll need to install the following libraries:
# pip install transformers torch matplotlib seaborn

import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModel

def visualize_attention(model_name, sentence, layer_num=0, output_path="self-attention-visualization.png"):
    """
    Visualizes the self-attention scores from a specific layer of a transformer model.

    Args:
        model_name (str): The name of the pre-trained model (e.g., 'bert-base-uncased').
        sentence (str): The input sentence to visualize attention for.
        layer_num (int): The layer number to visualize (0-indexed).
        output_path (str): The path to save the output heatmap image.
    """
    # 1. Load Model and Tokenizer
    # We use a BERT model, a classic encoder-only architecture.
    # `output_attentions=True` is crucial to make the model return attention scores.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_attentions=True)

    # 2. Prepare Inputs
    # Tokenize the sentence and add the special [CLS] and [SEP] tokens.
    inputs = tokenizer(sentence, return_tensors='pt')
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    # 3. Get Attention Scores
    # Pass the inputs through the model.
    with torch.no_grad():
        outputs = model(**inputs)
        
    # `outputs.attentions` is a tuple of tensors, one for each layer.
    # Each tensor has the shape: (batch_size, num_heads, sequence_length, sequence_length)
    attention = outputs.attentions[layer_num] # Shape: (1, 12, seq_len, seq_len) for BERT-base

    # 4. Process Attention for Visualization
    # We'll average the attention scores across all 12 heads to get a general view.
    attention_heads_avg = attention.squeeze(0).mean(axis=0) # Shape: (seq_len, seq_len)

    # 5. Create the Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(attention_heads_avg, 
                xticklabels=tokens, 
                yticklabels=tokens, 
                cmap='viridis',
                linewidths=.5)
    
    plt.title(f'Self-Attention Scores (Layer {layer_num + 1}) for: "{sentence}"')
    plt.xlabel("Key")
    plt.ylabel("Query")
    plt.tight_layout()

    # 6. Save the Figure
    plt.savefig(output_path)
    print(f"Attention visualization saved to: {output_path}")

if __name__ == '__main__':
    # Let's use a sentence where attention patterns should be interesting.
    # The model should learn that "it" refers to the "animal".
    sentence = "The animal didn't cross the street because it was too tired."
    model_name = 'bert-base-uncased'
    
    # The output path should be in the images directory as per the project structure
    output_file = "self-attention-visualization.pdf"

    visualize_attention(model_name, sentence, layer_num=0, output_path=output_file)
