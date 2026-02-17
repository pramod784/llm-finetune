import json
from random import random
import subprocess
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE = "./data/abhangas.jsonl"   # or abhangas_clean.jsonl
MODEL_NAME = "mistral"         # change to llama3 if you have it
TOP_K = 4                      # how many similar abhangas to give as examples
OUTPUT_abhangas = f"./data/generated_abhangas_{random()}.txt"

def ollama_generate(prompt: str, model: str = MODEL_NAME) -> str:
    """
    Calls Ollama locally: `ollama run mistral`
    """
    result = subprocess.run(
        ["ollama", "run", model],
        input=prompt,
        text=True,
        capture_output=True
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return result.stdout.strip()


def load_abhangas(path: str):
    p = Path(path)
    abhangas = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            abhangas.append(obj)
    return abhangas


def build_search_index(abhangas):
    texts = [a["text"] for a in abhangas]

    # TF-IDF works surprisingly well for Marathi too
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
    X = vectorizer.fit_transform(texts)

    return vectorizer, X


def find_similar(query: str, abhangas, vectorizer, X, top_k=TOP_K):
    q = vectorizer.transform([query])
    sims = cosine_similarity(q, X)[0]
    top_idx = sims.argsort()[-top_k:][::-1]
    return [abhangas[i] for i in top_idx]


def main():
    print("✅ Loading dataset...")
    abhangas = load_abhangas(DATA_FILE)
    print(f"✅ Loaded {len(abhangas)} abhangas")

    print("✅ Building search index (1 time, may take 30-60 sec)...")
    vectorizer, X = build_search_index(abhangas)
    print("✅ Ready.\n")

    while True:
        topic = input("Enter topic (Marathi/English) or 'exit': ").strip()
        if topic.lower() == "exit" or topic.lower() == "exit;":
            break

        examples = find_similar(topic, abhangas, vectorizer, X, top_k=TOP_K)

        # Build prompt
        example_block = ""
        for i, ex in enumerate(examples, 1):
            example_block += f"\n--- Example {i} (Abhang ID {ex['id']}) ---\n{ex['text']}\n"

        prompt = f"""
            You are a Marathi poet writing a NEW abhang in the style of Sant Tukaram.

            Rules:
            - Write in Marathi (Devanagari).
            - Keep devotional/philosophical tone.
            - DO NOT copy the examples line-by-line.
            - Create something original but similar in style.
            - Use 4 to 8 lines.
            - End with a final line like "तुका म्हणे ..." (or similar).

            Topic: {topic}

            Here are some reference abhangas for style (do not copy them):
            {example_block}

            Now write ONE new abhang:
            """.strip()

        print("\n🧠 Generating with Ollama...\n")
        out = ollama_generate(prompt, MODEL_NAME)

        print("\n================ NEW ABHANG ================\n")
        print(out)
        abhanga = Path(OUTPUT_abhangas.format(timestamp="20241201"))  # Example timestamp
        with abhanga.open("w", encoding="utf-8") as f:
            f.write(out + "\n")
        print(f"\n✅ Saved to: {abhanga}")
        print("\n===========================================\n")


if __name__ == "__main__":
    main()