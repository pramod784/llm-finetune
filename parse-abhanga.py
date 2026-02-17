import re
import json
from pathlib import Path
from tqdm import tqdm

# -----------------------------
# CONFIG
# -----------------------------
INPUT_FILE = "./data/abhangas.txt"
OUTPUT_JSONL = "./data/abhangas.jsonl"

# Matches lines that contain ONLY Marathi digits (abhang id)
# Example: "१", "१५१", "४५८५"
MARATHI_NUMBER_LINE_RE = re.compile(r"^\s*[०-९]+\s*$")

# Matches lines like:
# "लखोटा - अभंग १"
# "हमामा - अभंग २"
# "हुंबरी - अभंग १"
TITLE_LINE_RE = re.compile(
    r"^\s*(?P<title>.+?)\s*-\s*अभंग\s*(?P<section_no>[०-९]+)\s*$"
)

# Matches separator-only lines like:
# "॥१॥", "॥२॥"
SEPARATOR_ONLY_RE = re.compile(r"^\s*॥\s*[०-९]+\s*॥\s*$")


def marathi_to_int(marathi_digits: str) -> int:
    """
    Convert Marathi digits like '१५२' to int 152
    """
    trans = str.maketrans("०१२३४५६७८९", "0123456789")
    return int(marathi_digits.translate(trans))


def clean_lines(lines):
    """
    Basic cleanup:
    - strip
    - remove empty extra lines at start/end
    """
    cleaned = [ln.rstrip() for ln in lines]
    # remove leading/trailing empty
    while cleaned and cleaned[0].strip() == "":
        cleaned.pop(0)
    while cleaned and cleaned[-1].strip() == "":
        cleaned.pop()
    return cleaned


def parse_abhangas(text: str):
    """
    Parses the full file into a list of dict objects:
    {
      "id": 152,
      "title": "लखोटा",
      "section_abhang_no": 1,
      "text": "...."
    }
    """
    lines = text.splitlines()

    abhangas = []

    current_id = None
    current_title = None
    current_section_no = None
    current_lines = []

    # A small buffer: sometimes title comes AFTER separator line
    pending_title = None
    pending_section_no = None

    def flush_current():
        nonlocal current_id, current_title, current_section_no, current_lines

        if current_id is None:
            return

        cleaned = clean_lines(current_lines)

        # if empty, skip
        if not cleaned:
            current_id = None
            current_title = None
            current_section_no = None
            current_lines = []
            return

        abhangas.append(
            {
                "id": current_id,
                "title": current_title,
                "section_abhang_no": current_section_no,
                "text": "\n".join(cleaned).strip(),
            }
        )

        # reset
        current_id = None
        current_title = None
        current_section_no = None
        current_lines = []

    for raw in tqdm(lines, desc="Parsing lines"):
        line = raw.strip()

        # Skip fully empty lines (we keep some spacing inside abhang via \n anyway)
        if line == "":
            # Keep empty line inside abhang if already started (optional)
            if current_id is not None:
                current_lines.append("")
            continue

        # Ignore separator-only lines like "॥१॥"
        if SEPARATOR_ONLY_RE.match(line):
            continue

        # Title line (like "लखोटा - अभंग १")
        m_title = TITLE_LINE_RE.match(line)
        if m_title:
            pending_title = m_title.group("title").strip()
            pending_section_no = marathi_to_int(m_title.group("section_no"))
            continue

        # New abhang starts when line is ONLY Marathi digits
        if MARATHI_NUMBER_LINE_RE.match(line):
            # flush previous abhang
            flush_current()

            # start new
            current_id = marathi_to_int(line)

            # apply pending title if present
            current_title = pending_title
            current_section_no = pending_section_no

            pending_title = None
            pending_section_no = None

            continue

        # Otherwise, it's part of the abhang text
        if current_id is not None:
            current_lines.append(raw.rstrip())
        else:
            # If text comes before first id, ignore or collect
            # We'll ignore it to keep dataset clean
            continue

    # flush last
    flush_current()

    return abhangas


def main():
    inp = Path(INPUT_FILE)
    if not inp.exists():
        print(f"❌ File not found: {INPUT_FILE}")
        print("Put your abhangas file in the same folder as this script.")
        return

    text = inp.read_text(encoding="utf-8", errors="ignore")

    abhangas = parse_abhangas(text)

    print(f"\n✅ Total abhangas parsed: {len(abhangas)}")

    out = Path(OUTPUT_JSONL)
    with out.open("w", encoding="utf-8") as f:
        for obj in abhangas:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"✅ Saved: {OUTPUT_JSONL}")

    # Print a sample
    if abhangas:
        print("\n--- SAMPLE OUTPUT (first abhang) ---")
        print(json.dumps(abhangas[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()