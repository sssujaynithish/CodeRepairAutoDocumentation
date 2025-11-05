import json
import time
import torch
from transformers import RobertaTokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from datasets import Dataset
from evaluate import load

# -------------------------------
# ⚙️ Device Check (GPU or CPU)
# -------------------------------
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("⚠️ No GPU found. Using CPU (training will be slower).")

# -------------------------------
# 📂 Load Dataset
# -------------------------------
with open(r"C:\Users\ADMIN\Desktop\final_project\dataset\dataset_bugfix_pairs.json", "r") as f:
    data = json.load(f)

# -------------------------------
# 🧩 Format Dataset
# -------------------------------
def format_input(entry):
    return (
        f"Language: {entry['language']}\n"
        f"Bug Type: {entry['bug_type']}\n"
        f"Explanation: {entry['explanation']}\n"
        f"Code:\n{entry['buggy_code']}"
    )

inputs = [format_input(item) for item in data]
targets = [item["fixed_code"] for item in data]
dataset = Dataset.from_dict({"input_text": inputs, "target_text": targets})

# -------------------------------
# ✂️ Train-Test Split
# -------------------------------
split_dataset = dataset.train_test_split(test_size=0.1, seed=42)

# -------------------------------
# 🧠 Load Model and Tokenizer
# -------------------------------
model_name = "Salesforce/codet5-base"
tokenizer = RobertaTokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)

# -------------------------------
# 🧮 Preprocess Function
# -------------------------------
def preprocess(example):
    model_inputs = tokenizer(
        example["input_text"],
        max_length=512,
        truncation=True,
        padding="max_length"
    )
    labels = tokenizer(
        example["target_text"],
        max_length=512,
        truncation=True,
        padding="max_length"
    )["input_ids"]
    model_inputs["labels"] = labels
    return model_inputs

tokenized_train = split_dataset["train"].map(preprocess, batched=False)
tokenized_test = split_dataset["test"].map(preprocess, batched=False)

# -------------------------------
# 📊 Evaluation Metric (BLEU)
# -------------------------------
bleu = load("bleu")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    result = bleu.compute(predictions=decoded_preds, references=decoded_labels)
    return {"bleu": result["bleu"]}

# -------------------------------
# ⚙️ Training Configuration
# -------------------------------
training_args = TrainingArguments(
    output_dir="./coderepair_model",
    per_device_train_batch_size=2,
    num_train_epochs=3,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    warmup_steps=100,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=20,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="bleu"
)

# -------------------------------
# 🏋️ Trainer Setup
# -------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics
)

# -------------------------------
# 🚀 Train and Time It
# -------------------------------
start_time = time.time()
trainer.train()
end_time = time.time()

# -------------------------------
# 🧪 Evaluate Final Model
# -------------------------------
eval_results = trainer.evaluate()
print("\n📊 Final Evaluation Results:")
for k, v in eval_results.items():
    print(f"{k}: {v:.4f}" if isinstance(v, (float, int)) else f"{k}: {v}")

# -------------------------------
# 🧠 Show Sample Predictions
# -------------------------------
print("\n🔍 Sample Buggy → Fixed Code Predictions:\n")

for i in range(3):  # show first 3 samples
    input_text = split_dataset["test"][i]["input_text"]
    target_text = split_dataset["test"][i]["target_text"]

    input_ids = tokenizer.encode(input_text, return_tensors="pt", truncation=True, max_length=512).to(device)
    outputs = model.generate(input_ids, max_length=512, num_beams=5, early_stopping=True)
    prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(f"🧩 Example {i+1}:")
    print("-----------------------------------------------------")
    print("🔸 Input (buggy):\n", input_text)
    print("\n🔹 Expected fix:\n", target_text)
    print("\n✅ Model prediction:\n", prediction)
    print("=====================================================\n")

# -------------------------------
# 💾 Save Model
# -------------------------------
model.save_pretrained("./coderepair_model")
tokenizer.save_pretrained("./coderepair_model")

print("✅ Training complete! Model saved in './coderepair_model'")
print(f"⏱️ Total training time: {(end_time - start_time)/60:.2f} minutes")
print(f"🖥️ Device used: {'GPU' if torch.cuda.is_available() else 'CPU'}")