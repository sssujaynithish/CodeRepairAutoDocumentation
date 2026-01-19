import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ==== SETUP ====
MODEL_REPO = "deepseek-ai/deepseek-coder-1.3b-instruct"
MODEL_PATH = "./models/DeepSeek-Coder-1.3B-Instruct"

print("🔄 Checking model directory...")

# If model not downloaded, pull it once and store locally
if not os.path.exists(MODEL_PATH):
    print("⬇️  Model not found locally — downloading from Hugging Face...")
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=MODEL_PATH,
        local_dir_use_symlinks=False,
        revision="main",
        resume_download=True
    )
    print("✅ Model downloaded successfully!")

# ==== GPU SAFETY SETTINGS ====
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

# ==== LOAD MODEL IN 4-BIT ====
print("🔧 Loading DeepSeek-Coder 1.3B Instruct model...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
    local_files_only=True
)

print(f"✅ Model loaded successfully on: {model.device if hasattr(model, 'device') else 'Mixed GPU+CPU'}\n")

# ==== CODE REPAIR FUNCTION ====
def repair_code(code: str, lang: str = "Python"):
    prompt = f"""### Language: {lang}
### Buggy Code:
{code}

### Task:
Analyze and fix all syntax and logical bugs in the above code.
Provide the corrected code and explain the fixes clearly.
### Response:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=600,
            temperature=0.3,
            top_p=0.9
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = result.split("### Response:")[-1].strip()
    return response


# ==== MAIN TEST ====
if __name__ == "__main__":
    buggy_code = """def add_numbers(a, b
    return a - b
print(add_numbers(3, 5))"""

    print("🧠 Running DeepSeek model inference...\n")
    output = repair_code(buggy_code)
    print("=== MODEL OUTPUT ===\n")
    print(output)
