import sys
import time
from collections import defaultdict

sys.path.insert(0, './src')

from mrt.data.prompt_pool import iter_prompts

def test_prompt_pool():
    print("🚀 Starting prompt pool test...")
    start_time = time.time()
    
    domain_counts = defaultdict(int)
    total_prompts = 0

    try:
        for domain, prompt in iter_prompts():
            if not isinstance(prompt, str) or not prompt.strip():
                print(f"⚠️ Warning: Invalid prompt for domain '{domain}': {prompt}")
                continue
            total_prompts += 1
            domain_counts[domain] += 1

            if total_prompts % 500 == 0:
                print(f"Loaded {total_prompts} prompts so far...")

    except Exception as e:
        print(f"❌ Error during prompt loading: {e}")
        return
    
    duration = time.time() - start_time
    print("\n✅ Prompt pool test completed!")
    print(f"⏱️ Time taken: {duration:.2f} seconds")
    print(f"📈 Total prompts loaded: {total_prompts}\n")
    
    print("📊 Prompts per domain:")
    for domain, count in sorted(domain_counts.items()):
        print(f" - {domain:<10}: {count}")

if __name__ == "__main__":
    test_prompt_pool()
