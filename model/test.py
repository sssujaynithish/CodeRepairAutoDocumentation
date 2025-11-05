from transformers import T5ForConditionalGeneration, RobertaTokenizer

model = T5ForConditionalGeneration.from_pretrained("./coderepair_model")
tokenizer = RobertaTokenizer.from_pretrained("./coderepair_model")

input_text = """Language: java
Bug Type: missing_return
Explanation: Missing return keyword.
Code:
int square(int n) { n * n; }
"""

inputs = tokenizer(input_text, return_tensors="pt")
outputs = model.generate(**inputs, max_length=256)

print("🔧 AI Suggested Fix:\n", tokenizer.decode(outputs[0], skip_special_tokens=True))
