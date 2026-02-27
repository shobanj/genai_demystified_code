# To run this script, you'll need to install the following libraries:
# pip install transformers torch

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys
import codecs

def decode_demo():
    """
    Demonstrates text generation with a decoder-only model (GPT-2)
    using different sampling strategies.
    """
    # Use a smaller model for faster execution, e.g., 'distilgpt2'
    model_name = 'gpt2-medium'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Use pad_token_id to suppress a warning during generation
    model = AutoModelForCausalLM.from_pretrained(model_name, pad_token_id=tokenizer.eos_token_id)

    prompt = "The best thing about AI is"
    inputs = tokenizer(prompt, return_tensors='pt')

    print(f"Prompt: \"{prompt}\"")
    print("=" * 40)

    # --- 1. Greedy Search (Deterministic) ---
    print("\n1. Greedy Search (Always picks the most likely token)")
    greedy_output = model.generate(
        **inputs, 
        max_new_tokens=50,
        num_beams=1, # Equivalent to greedy search
        do_sample=False
    )
    print("   Output:", tokenizer.decode(greedy_output[0], skip_special_tokens=True))
    print("-" * 40)

    # --- 2. Beam Search ---
    print("\n2. Beam Search (Explores multiple 'beams' or possibilities)")
    beam_output = model.generate(
        **inputs,
        max_new_tokens=50,
        num_beams=5, # Use 5 beams
        do_sample=False,
        early_stopping=True
    )
    print("   Output:", tokenizer.decode(beam_output[0], skip_special_tokens=True))
    print("-" * 40)

    # --- 3. Sampling with Temperature (Adds randomness) ---
    print("\n3. Sampling with Temperature (temperature=0.7)")
    # Run it twice to show it produces different results
    for i in range(2):
        temp_output = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=True,
            temperature=0.7,
            top_k=50 # top_k is often used with temperature
        )
        print(f"   Run {i+1}:", tokenizer.decode(temp_output[0], skip_special_tokens=True))
    print("-" * 40)

    # --- 4. Top-p (Nucleus) Sampling ---
    print("\n4. Top-p (Nucleus) Sampling (p=0.9)")
    top_p_output = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        top_p=0.9,
        top_k=0 # Deactivate top_k when using top_p
    )
    print("   Output:", tokenizer.decode(top_p_output[0], skip_special_tokens=True))
    print("-" * 40)


if __name__ == '__main__':
    decode_demo()
