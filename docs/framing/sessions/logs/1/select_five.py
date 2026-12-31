"""The five searched media to score in the full pipeline (rule in decisions.md) -> five.json."""
import os, sys, json
import numpy as np
R = "/home/user/CCFD"; sys.path.insert(0, f"{R}/fit")
from graded_search import coef_string
here = os.path.dirname(os.path.abspath(__file__))
d = [json.loads(l) for l in open(f"{here}/search.jsonl")]
sel = []
def take(key, k):
    for r in sorted(d, key=lambda r: -r[key]):
        if k and r["n"] > 9 and all(np.abs(np.subtract(r["x"], s["x"])).max() >= .10 for s in sel):   # 0-9 already have full scores
            sel.append(dict(r, by=key)); k -= 1
take("rho", 3); take("held", 2)
out = [dict(tag=f"gm_c{i + 1}", coefs=coef_string(r["x"]), **r) for i, r in enumerate(sel)]
json.dump(out, open(f"{here}/five.json", "w"), indent=1)
u = next(r for r in d if r["n"] == 0)
print(f"{len(d)} candidates; uniform: fit {u['rho']:.5f}, held-out {u['held']:.5f}")
for r in out: print(f"{r['tag']} (by {r['by']}, candidate {r['n']}): fit {r['rho']:.5f}, held-out {r['held']:.5f}  {r['coefs']}")
