import json
import pandas as pd
from transformers import AutoTokenizer

from utils.paths import *


# Tokenizer of the model we will fine-tune
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

def load_data():
    rows = []
    with open(RAW_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print("Broken line skipped")
    return pd.DataFrame(rows)

# Removes rows with an empty instruction or output
def remove_empty(data):
    # A missing value becomes empty text
    data = data.fillna("")
    data = data[data["instruction"].str.strip() != ""]
    data = data[data["output"].str.strip() != ""]
    return data

# Counts the tokens of one sample in chat format
def count_tokens(row):
    question = row["instruction"] + "\n" + row["input"]
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": row["output"]},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return len(tokenizer.encode(text))


# Removes samples that are longer than MAX_TOKENS
def remove_long(data):
    # Count the tokens of each row
    data["tokens"] = data.apply(count_tokens, axis=1)

    # Keep only the rows within the limit
    data = data[data["tokens"] <= MAX_TOKENS]
    return data


if __name__ == "__main__":
    # Step 1: load
    data = load_data()
    print("Raw rows:", len(data))

    # Step 2A: remove empty rows
    data = remove_empty(data)
    print("After removing empty rows:", len(data))
    
    # Step 2B: remove Long rows
    data = remove_long(data)
    print("After removing long rows:", len(data))


    # Step 3: remove duplicates, same instruction and same input
    data = data.drop_duplicates(subset=["instruction", "input"])
    print("After removing duplicates:", len(data))

    # Step 4: count tokens
    data["tokens"] = data.apply(count_tokens, axis=1)
    print(data["tokens"])
    print("Average tokens per line:", round(data["tokens"].mean()))
    print("Median tokens:", round(data["tokens"].median()))
    print("95% of samples are under:", round(data["tokens"].quantile(0.95)))
    print("Shortest sample:", data["tokens"].min())
    print("Longest sample:", data["tokens"].max())

    # Step 6: split by the original row number, without shuffling
    train = data[data.index < TRAIN_ROWS]
    val = data[data.index >= TRAIN_ROWS]


    # Step 7: keep only the three columns we need and save
    columns = ["instruction", "input", "output"]
    train[columns].to_json(TRAIN_FILE, orient="records", lines=True, force_ascii=False)
    val[columns].to_json(VAL_FILE, orient="records", lines=True, force_ascii=False)
    print("Train rows:", len(train))
    print("Val rows:", len(val))


