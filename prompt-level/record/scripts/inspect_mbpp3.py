import sys, collections, re, pandas as pd
df = pd.read_parquet(sys.argv[1])
print(df.iloc[0]['test'][-400:])
print("=====")
tails = collections.Counter()
heads = collections.Counter()
for _, r in df.iterrows():
    t = r['test']
    last = t.strip().splitlines()[-2:]
    tails[re.sub(r"\w+\(\*inp\)", "FN(*inp)", "\n".join(last))] += 1
    heads[t.split("\n")[0]] += 1
for k, v in tails.most_common(8): print(v, repr(k))
print(heads.most_common(5))
print("prompt sample:", df.iloc[5]['prompt'])
print("test_imports:", [list(x) for x in df['test_imports'] if len(x)][:10])
sizes = df['test'].str.len(); print("harness chars: median", sizes.median(), "max", sizes.max())
print("entry names agree with test_list:", sum(re.search(r"def (\w+)\(", c).group(1) in " ".join(tl) for c, tl in zip(df['code'], df['test_list'])), "of", len(df))
