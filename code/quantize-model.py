# content/01-the-foundations/code/quantize-model.py

# To run this script, you'll need to install the following libraries:
# pip install transformers torch bitsandbytes accelerate

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import os

def get_model_memory_usage(model):
    """Calculates the memory usage of a PyTorch model in MB."""
    mem_params = sum(
        p.numel() * p.element_size() for p in model.parameters() if p.requires_grad
    )
    mem_buffers = sum(
        b.numel() * b.element_size() for b in model.buffers()
    )
    mem_total = mem_params + mem_buffers
    return mem_total / (1024**2) # Convert bytes to MB

if __name__ == "__main__":
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0" # A small model for demonstration
    
    print(f"--- Demonstrating Quantization for {model_id} ---")

    # --- 1. Load model without quantization (for comparison) ---
    print("\nLoading model without quantization (float32)...")
    model_fp32 = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    mem_fp32 = get_model_memory_usage(model_fp32)
    print(f"Memory usage (float32): {mem_fp32:.2f} MB")
    del model_fp32 # Free up memory

    # --- 2. Load model with 4-bit quantization ---
    print("\nLoading model with 4-bit quantization (NF4)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4", # NormalFloat 4-bit
        bnb_4bit_compute_dtype=torch.float16, # Compute in float16 for speed
    )
    model_quantized = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    mem_quantized = get_model_memory_usage(model_quantized)
    print(f"Memory usage (4-bit quantized): {mem_quantized:.2f} MB")
    
    # --- 3. Demonstrate inference (optional, but good to show it works) ---
    print("\nPerforming a quick inference with the quantized model...")
    prompt = "What is the capital of France?"
    inputs = tokenizer(prompt, return_tensors="pt").to(model_quantized.device)
    
    with torch.no_grad():
        outputs = model_quantized.generate(**inputs, max_new_tokens=20, num_return_sequences=1)

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Prompt: {prompt}")
    print(f"Response: {response}")
    
    print("\n--- Quantization demonstration complete ---")
