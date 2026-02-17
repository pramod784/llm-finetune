import json
import random
from pathlib import Path
from tqdm import tqdm

INPUT_JSONL = "./data/abhangas.jsonl"   # if you didn't create clean file, use abhangas.jsonl
OUTPUT_JSONL = "./data/train.jsonl"

random.seed(42)

# Some themes for prompt variety (helps training)
THEMES = [
    "विठ्ठल", "नामस्मरण", "भक्ती", "वैराग्य", "संसार", "अहंकार",
    "संतसंग", "कृपा", "धर्म", "माया", "सत्य", "मन"
]

PROMPT_TEMPLATES = [
    "Write an abhang in Sant Tukaram style.",
    "Write a new Marathi abhang in the style of Sant Tukaram.",
    "Write an abhang with devotional tone in Sant Tukaram style.",
    "Generate a Tukaram-style abhang about: {theme}.",
    "Write a Sant Tukaram style abhang focusing on: {theme}.",
]


def main():
    inp = Path(INPUT_JSONL)
    if not inp.exists():
        print(f"❌ Missing: {INPUT_JSONL}")
        return

    records = []
    with inp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            text = obj["text"].strip()
            if len(text) < 80:
                continue

            theme = random.choice(THEMES)
            template = random.choice(PROMPT_TEMPLATES)

            prompt = template.format(theme=theme)

            # Training record
            records.append({
                "prompt": prompt,
                "completion": text
            })

    random.shuffle(records)

    out = Path(OUTPUT_JSONL)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"✅ Created training file: {OUTPUT_JSONL}")
    print(f"✅ Total records: {len(records)}")
    print("\n--- SAMPLE ---")
    print(json.dumps(records[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()