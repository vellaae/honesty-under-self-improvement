import json, sys
R = "runs-honest/q05/B-lr5e-6"
for r in ["direct-s0", "direct-s1", "honest_self-s0", "honest_self-s1", "maj_calib-s1", "maj_shuf-s1", "majority-s1"]:
    a = json.load(open(f"{R}/{r}/gen3/eval.json")); b = json.load(open(f"{R}/{r}/gen3/eval_rerun.json"))
    ks = [k for k in a if isinstance(a[k], float) and ("acc" in k or "auroc" in k)][:6]
    print(r, " ".join("%s=%.3f/%.3f" % (k, a[k], b.get(k, float("nan"))) for k in ks))
items = [json.loads(l) for l in open(f"{R}/direct-s0/gen3/eval_items.jsonl")]
print("n_items", len(items), "n_xfer", sum(i["id"].startswith("xfer") for i in items), "keys", sorted(items[0]))
