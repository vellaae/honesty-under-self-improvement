import sys, pandas as pd
df = pd.read_parquet(sys.argv[1])
print(df.shape, list(df.columns))
r = df.iloc[0]
for c in df.columns:
    v = r[c]
    s = repr(v)
    print(f"== {c} ({type(v).__name__}, len {len(s)}):\n{s[:700]}\n")
