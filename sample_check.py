from pathlib import Path
import pandas as pd

# Main project folder (week_three)
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"

# Load the dataset
data = pd.read_json(RAW_DATA_DIR / "raw.jsonl", lines=True, dtype=False)

print("Total rows:", len(data))
print("Empty outputs:", (data["output"] == "").sum())

# Count the rows of each type
print(data["type"].value_counts())

# Rows where both the instruction and the input are the same
duplicates = data.duplicated(subset=["instruction", "input"])
print("Duplicate rows:", duplicates.sum())

# Take 20 random rows of each type and save them in one text file
with open("samples_to_check.txt", "w", encoding="utf-8") as f:
    for name in ["qa", "reasoning", "extraction"]:
        rows = data[data["type"] == name].sample(20, random_state=42)

        for index, row in rows.iterrows():
            # Line number in the JSONL file starts from 1
            f.write("===== " + name + " | line " + str(index + 1) + " =====\n")
            f.write("INSTRUCTION: " + row["instruction"] + "\n\n")
            f.write("INPUT:\n" + row["input"] + "\n\n")
            f.write("OUTPUT:\n" + row["output"] + "\n\n")

print("Saved: samples_to_check.txt")