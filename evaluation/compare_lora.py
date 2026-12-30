import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.paths import MODEL
from pathlib import Path
import random
import json

ADAPTERS = Path(__file__).parent.parent / "adapters"
PROJECT = Path(__file__).parent.parent
VAL_FILE = PROJECT / "data" / "val.jsonl"


# Load the tokenizer (turns text into tokens and back)
tokenizer = AutoTokenizer.from_pretrained(MODEL)

# Load the original Qwen model on the CPU
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, device_map="cpu")

# Add your trained adapter on top of it from adapters folder
model = PeftModel.from_pretrained(base, ADAPTERS)

# Switch to answering mode (turns off dropout)
model.eval()

# Ask one question and return the answer
def ask(question):
    # Put the question in chat format
    chat = [{"role": "user", "content": question}]

    # Turn the chat into tokens and move them to the GPU
    inputs = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)

    # Let the model write the answer
    output = model.generate(**inputs, max_new_tokens=200, do_sample=False)

    # Remove the question and turn the answer back into text
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# Read all validation rows
rows = []
with open(VAL_FILE, encoding="utf-8") as file:
    for line in file:
        rows.append(json.loads(line))

# Pick 5 random rows (same 5 every time)
random.seed(42)
samples = random.sample(rows, 5)

# Compare the answers
for number, row in enumerate(samples, start=1):
    question = row["instruction"] + "\n" + row["input"]

    print("=" * 50)
    print("QUESTION", number, ":", question)
    print("\nCORRECT:", row["output"])

    with model.disable_adapter():
        print("\nBEFORE:", ask(question))
    print("\nAFTER:", ask(question))