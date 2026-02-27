# To run this script, you'll need to install the following libraries:
# pip install transformers torch matplotlib seaborn

import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModel
import os
import argparse

def visualize_individual_heads(model_name, sentence, layer_num, num_heads_to_visualize, output_dir):
    """
    Visualizes the self-attention scores for individual heads from a specific layer.

    Args:
        model_name (str): The name of the pre-trained model.
        sentence (str): The input sentence.
        layer_num (int): The layer number to visualize (0-indexed).
        num_heads_to_visualize (int): The number of heads to visualize from that layer.
        output_dir (str): The directory to save the output images.
    """
    # 1. Load Model and Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_attentions=True)

    # 2. Prepare Inputs
    inputs = tokenizer(sentence, return_tensors='pt')
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    # 3. Get Attention Scores
    with torch.no_grad():
        outputs = model(**inputs)
    
    # `outputs.attentions` is a tuple of tensors, one for each layer.
    attention = outputs.attentions[layer_num] # Shape: (1, 12, seq_len, seq_len)

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # 4. Loop through and visualize each specified head
    for head_num in range(num_heads_to_visualize):
        attention_head = attention.squeeze(0)[head_num]

        plt.figure(figsize=(10, 8))
        sns.heatmap(attention_head, 
                    xticklabels=tokens, 
                    yticklabels=tokens, 
                    cmap='viridis',
                    linewidths=.5)
        
        plt.title(f'Self-Attention: Layer {layer_num + 1}, Head {head_num + 1}\n"{sentence}"')
        plt.xlabel("Key (Word being attended to)")
        plt.ylabel("Query (Word doing the attending)")
        plt.tight_layout()

        output_path = os.path.join(output_dir, f"self-attention-layer-{layer_num+1}-head-{head_num+1}.png")
        plt.savefig(output_path)
        plt.close() # Close the figure to free up memory
        print(f"Attention visualization for layer {layer_num + 1}, head {head_num + 1} saved to: {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize individual self-attention heads from a BERT model.")
    parser.add_argument("--sentence", type=str, default="The animal didn't cross the street because it was too tired.", help="Input sentence.")
    parser.add_argument("--layer", type=int, default=11, help="Layer number to visualize (0-indexed). BERT-base has 12 layers (0-11).")
    parser.add_argument("--heads", type=int, default=4, help="Number of heads to visualize from the start of the layer.")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory to save the output images.")
    
    args = parser.parse_args()

    model_name = 'bert-base-uncased'
    
    visualize_individual_heads(model_name, args.sentence, args.layer, args.heads, args.output_dir)
