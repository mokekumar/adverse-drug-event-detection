import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_path = "models/qwen_ade_adapter"
threshold = 0.30  # Hospital safety-first threshold (0.87 Recall)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading Qwen + LoRA adapter on {device}...")

tokenizer = AutoTokenizer.from_pretrained(adapter_path)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)

model = PeftModel.from_pretrained(base_model, adapter_path).to(device)
model.eval()

related_id = tokenizer.encode(" Related", add_special_tokens=False)[0]
not_related_id = tokenizer.encode(" Not", add_special_tokens=False)[0]

while True:
    text = input("\nEnter a medical sentence (type 'quit' to stop): ")
    if text.lower() == "quit":
        print("Exited.")
        break

    prompt = (
        "Classify whether the medical sentence describes an adverse drug event "
        "as Related or Not-Related.\n\n"
        f"Sentence: {text}\n"
        "Answer:"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[:, -1, :]
        pair_logits = torch.stack([logits[:, not_related_id], logits[:, related_id]], dim=1)
        rel_prob = torch.softmax(pair_logits, dim=1)[0, 1].item()

    label = "Related (ADE)" if rel_prob > threshold else "Not-Related"
    print(f"Related probability: {rel_prob * 100:.2f}% | Prediction: {label}")
