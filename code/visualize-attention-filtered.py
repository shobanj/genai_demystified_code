# To run this script, you'll need to install the following libraries:
# pip install transformers torch matplotlib seaborn numpy

import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModel
import os
import argparse
import numpy as np

def visualize_filtered_attention(model_name, sentence, layer_num, num_heads_to_visualize, output_dir):
    """
    Visualizes self-attention scores for individual heads, filtering out specified tokens.
    """
    # 1. Load Model and Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_attentions=True)

    # 2. Prepare Inputs
    inputs = tokenizer(sentence, return_tensors='pt')
    all_tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    # 3. Get Attention Scores
    with torch.no_grad():
        outputs = model(**inputs)
    
    attention = outputs.attentions[layer_num]

    # --- Filtering Logic ---
    tokens_to_ignore = ['[CLS]', '[SEP]', '.', '\'']
    
    # Find indices of tokens to keep
    indices_to_keep = [i for i, token in enumerate(all_tokens) if token not in tokens_to_ignore]
    
    # Filter the tokens for labeling the heatmap
    filtered_tokens = [all_tokens[i] for i in indices_to_keep]

    # 4. Loop through and visualize each specified head
    for head_num in range(num_heads_to_visualize):
        # Extract the attention for the current head
        attention_head = attention.squeeze(0)[head_num].numpy()

        # Filter the attention matrix using the indices to keep
        filtered_attention = attention_head[np.ix_(indices_to_keep, indices_to_keep)]

        # 5. Create the Heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(filtered_attention, 
                    xticklabels=filtered_tokens, 
                    yticklabels=filtered_tokens, 
                    cmap='viridis',
                    linewidths=.5)
        
        plt.title(f'Filtered Self-Attention (Layer {layer_num + 1}, Head {head_num + 1})\n"""{sentence}"""')
        plt.xlabel("Key (Word being attended to)")
        plt.ylabel("Query (Word doing the attending)")
        plt.tight_layout()

        # 6. Save the Figure
        output_path = os.path.join(output_dir, f"filtered-attention-layer-{layer_num+1}-head-{head_num+1}.pdf")
        plt.savefig(output_path)
        plt.close() # Close the figure to free up memory
        print(f"Filtered attention visualization for layer {layer_num + 1}, head {head_num + 1} saved to: {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize filtered self-attention from a BERT model.")
    parser.add_argument("--sentence", type=str, default="The animal didn't cross the street because it was too tired.", help="Input sentence.")
    parser.add_argument("--layer", type=int, default=11, help="Layer number to visualize (0-indexed). BERT-base has 12 layers (0-11).")
    parser.add_argument("--heads", type=int, default=4, help="Number of heads to visualize from the start of the layer.")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory to save the output images.")
    
    args = parser.parse_args()

    model_name = 'bert-base-uncased'
    
    visualize_filtered_attention(model_name, args.sentence, args.layer, args.heads, args.output_dir)
