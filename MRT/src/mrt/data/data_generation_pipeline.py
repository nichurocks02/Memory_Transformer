import re
import json
import random
import gc
from argparse import ArgumentParser
import os

import torch
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from datasets import load_dataset
from tqdm.auto import tqdm

# ───────── Config ─────────
OPENAI_MODEL = "gpt-4-turbo"
EMBEDDER = "paraphrase-MiniLM-L6-v2"
DTYPE = torch.bfloat16
MAX_GEN = 512 
# ─────────────────────────

def _load_dataset(n: int, seed=42) -> list:
    ds = load_dataset("gsm8k", "main")["train"].shuffle(seed=seed).select(range(n))
    return [row["question"].strip() for row in ds]

def _load_models():
    """Initializes the OpenAI client and the sentence embedder."""
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY environment variable not set. Please set it before running.")
    
    client = OpenAI()
    embedder = SentenceTransformer(EMBEDDER, device="cpu")
    return client, embedder

def _g(client: OpenAI, model: str, system_prompt: str, user_prompt: str, temperature: float) -> str:
    """Generates text using the OpenAI API."""
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=MAX_GEN,
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"An error occurred with the OpenAI API: {e}")
        return ""

def _clean(txt: str) -> str:
    # A simplified cleaner, primarily to strip non-numeric characters for final answers
    txt = txt.strip()
    # Forcibly remove common conversational filler if it slips through
    if txt.lower().startswith("the answer is"):
        txt = txt[13:].strip()
    # Remove ``` and other markdown
    txt = re.sub(r'```[\w\s]*', '', txt).strip()
    return txt

def _is_critique_positive(critique: str) -> bool:
    # In this new format, a positive critique should be very simple.
    return "correct" in critique.lower() and len(critique) < 20

def _is_data_point_valid(row: dict) -> bool:
    critique = row['critique']
    fix = row['fix']
    needs_improvement = row['needs_improvement']

    if _is_critique_positive(critique) and needs_improvement:
        return False
    
    if not _is_critique_positive(critique) and not needs_improvement:
        return False

    if needs_improvement and (not fix or len(fix) < 1):
        return False

    return True

# ───── build one row ──────────────────────────────────────────
# CHANGED: This function is heavily modified for the new, simpler format.
def _make_row(client: OpenAI, embedder: SentenceTransformer, prompt: str, force_wrong: bool):
    # Step 1: Generate Initial Answer (Draft) - Just the number
    if force_wrong:
        draft_system_prompt = (
            "You are a student who makes plausible mistakes. Solve the math problem and provide ONLY the final numerical answer. "
            "Introduce a single calculation or reasoning error. Do not show your work. Just output the final, incorrect number."
        )
    else:
        draft_system_prompt = "You are a math expert. Solve the math problem and provide ONLY the final numerical answer. Do not show your work. Do not include units or words."
    
    user_prompt = f"## Problem\n{prompt}"
    draft = _g(client, OPENAI_MODEL, draft_system_prompt, user_prompt, temperature=0.5)
    draft = _clean(draft)

    # Step 2: Generate Critique
    # The critique's behavior depends on whether the draft was correct or not.
    if force_wrong:
        # If the answer was wrong, the critique should explain the real solution.
        critique_system_prompt = (
            "You are a math teacher. A student has provided an incorrect answer to a math problem. "
            "Your task is to first state the correct final answer, then provide a concise, step-by-step explanation of how to arrive at it. "
            "For example: 'The correct answer is 15. Here's why: ...'"
        )
    else:
        # If the answer was correct, the critique is just a confirmation.
        critique_system_prompt = (
            "You are a math teacher reviewing a student's answer. The student has provided the correct answer. "
            "Your ONLY response should be the single word: Correct."
        )
    
    critique_user_prompt = f"## Problem\n{prompt}\n\n## Student's Answer\n{draft}"
    critique = _g(client, OPENAI_MODEL, critique_system_prompt, critique_user_prompt, temperature=0.1)
    # The critique doesn't need aggressive cleaning as it's either "Correct." or a full explanation.
    critique = critique.strip()

    # Step 3: Generate the Final Corrected Answer (Fix) - Just the number
    fix_system_prompt = (
        "You are a data extraction robot. A text contains a math problem solution. "
        "Find the final correct answer in the text and output ONLY that number. "
        "For example, if the text is 'The correct answer is 35 apples', you must output only '35'."
    )
    # If the original was correct, the critique is just "Correct.", so we use the draft as the source.
    # If the original was wrong, the critique contains the correct answer and explanation.
    fix_source_text = critique if force_wrong else draft
    fix_user_prompt = f"## Source Text\n{fix_source_text}"
    fix = _g(client, OPENAI_MODEL, fix_system_prompt, fix_user_prompt, temperature=0.0)
    fix = _clean(fix)

    needs_improvement = force_wrong

    return dict(
        domain="math", prompt=prompt, draft=draft, critique=critique,
        fix=fix, needs_improvement=needs_improvement
    )

# ───── main driver ───────────────────────────────────────────
def main(args):
    if int(os.getenv("LOCAL_RANK", "0")) != 0:
        return
    if args.test:
        random.seed(123)

    print("Loading models and OpenAI client...")
    client, embedder = _load_models()

    print("Loading dataset...")
    prompts = _load_dataset(args.n if not args.test else 5)

    iterator = prompts if args.test else tqdm(prompts, desc="generating")
    fout = None if args.test else open(args.out, "w", encoding="utf-8")

    num_total = len(prompts)
    num_wrong = int(args.pct_wrong * num_total)
    wrong_indices = set(random.sample(range(num_total), num_wrong))

    valid_count = 0
    discarded_count = 0

    for idx, prompt in enumerate(iterator):
        force_wrong = idx in wrong_indices
        row = _make_row(client, embedder, prompt, force_wrong)

        if _is_data_point_valid(row):
            if args.test:
                print("="*40 + " [VALID] " + "="*40)
                print(json.dumps(row, ensure_ascii=False, indent=2))
            else:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
            valid_count += 1
        else:
            if args.test:
                print("="*38 + " [DISCARDED] " + "="*38)
                print(json.dumps(row, ensure_ascii=False, indent=2))
            discarded_count += 1

    if fout: fout.close()
    del embedder; gc.collect(); torch.cuda.empty_cache()

    print("\nDone.")
    print(f"✅ Generated {valid_count} valid data points.")
    print(f"🗑️ Discarded {discarded_count} invalid data points.")

# ───── CLI ───────────────────────────────────────────────────
if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--out", default="mrt_simple_dataset.jsonl", help="Output JSONL path")
    ap.add_argument("--n", type=int, default=100, help="#examples to generate")
    ap.add_argument("--test", action="store_true", help="Generate 5 rows and print to stdout")
    ap.add_argument("--pct_wrong", type=float, default=0.5, help="Percentage of intentionally wrong drafts (0.0 to 1.0)")
    args = ap.parse_args()
    main(args)