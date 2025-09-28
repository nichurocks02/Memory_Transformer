# test_mrt_pipeline.py

from mrt.data.data_generation_pipeline import load_model, load_gsm8k, generate_mrt_sample

print("🔍 Loading model...")
tokenizer, model = load_model()

print("📦 Loading 5 GSM8K test samples...")
samples = load_gsm8k(n=5)

for idx, item in enumerate(samples):
    print(f"\n=== Sample {idx + 1} ===")
    prompt = item["prompt"]
    print(f"🧠 Prompt:\n{prompt}")

    result = generate_mrt_sample(model, tokenizer, prompt)

    print(f"\n❌ Draft:\n{result['draft']}")
    print(f"\n🧾 Critique:\n{result['critique']}")
    print(f"\n✅ Fix:\n{result['fix']}")
    print(f"\n🔄 Needs Improvement: {result['needs_improvement']}")
