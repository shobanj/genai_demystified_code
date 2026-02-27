# To run this script, you'll need to install the following libraries:
# pip install transformers peft bitsandbytes torch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# --- Configuration (should match fine-tuning script) ---
model_name = "meta-llama/Llama-2-7b-chat-hf" # The base model used for fine-tuning
lora_adapter_path = "./lora_adapter" # Path where the LoRA adapter was saved

# --- 1. Configure Quantization (same as during fine-tuning) ---
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# --- 2. Load the Base Model ---
print(f"Loading base model: {model_name}...")
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    trust_remote_code=True,
    device_map="auto" # Load model across available devices
)
base_model.config.use_cache = True # Enable cache for inference

# --- 3. Load the Tokenizer ---
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# --- 4. Load the LoRA Adapter ---
print(f"Loading LoRA adapter from: {lora_adapter_path}...")
model = PeftModel.from_pretrained(base_model, lora_adapter_path)
print("LoRA adapter loaded successfully.")

# --- 5. (Optional) Merge LoRA weights into the base model ---
# This is useful for deployment as it creates a single, merged model
# that can be saved and loaded without needing the original base model separately.
print("Merging LoRA weights into the base model...")
model = model.merge_and_unload()
print("LoRA weights merged.")

# --- 6. Inference with the fine-tuned model ---
print("\n--- Performing Inference with the fine-tuned model ---")
prompt = "What is the capital of France?" # Example prompt from fine-tuning
inputs = tokenizer(prompt, return_tensors="pt").to("cuda") # Ensure input is on GPU

# Generate response
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=50, num_return_sequences=1)

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"Prompt: {prompt}")
print(f"Response: {response}")

print("\n--- Inference complete ---")
