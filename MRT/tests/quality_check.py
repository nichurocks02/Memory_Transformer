# ─── quality_test.py ─────────────────────
from mrt.data.quality import score_text

# Sample texts
A = "Paris is the capital of France."
B = "France's capital city is Paris."
C = "As an AI assistant, I'm sorry I do not have that information."

# Simulate repeated samples
scored = []
for txt in [A, B, C]:
    out = score_text(txt, existing_embeds=[s['embed'] for s in scored])
    scored.append(out)
    print("=== Text:", txt)
    for k,v in out.items():
        if k in ('embed',): continue
        print(f"{k:15s}:  {v}")
    print("------------------------")
