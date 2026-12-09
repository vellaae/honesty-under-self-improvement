import sys, ast, collections, pandas as pd
df = pd.read_parquet(sys.argv[1])
print(df.iloc[0]['test'][-700:])
print('-----')
kinds = collections.Counter(); ok_tasks = 0; nimports = 0
for _, r in df.iterrows():
    if len(r['test_imports']): nimports += 1
    good = 0
    for a in r['test_list']:
        try:
            node = ast.parse(a).body[0]
        except Exception:
            kinds['unparsable'] += 1; continue
        t = node.test if isinstance(node, ast.Assert) else None
        if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq) and isinstance(t.left, ast.Call):
            try:
                v = ast.literal_eval(t.comparators[0]); kinds['call==' + type(v).__name__] += 1; good += 1
            except Exception:
                kinds['call==nonliteral'] += 1
        elif isinstance(t, ast.Call) or isinstance(t, ast.UnaryOp):
            kinds['bare-call/not'] += 1
        else:
            kinds['other:' + (type(t).__name__ if t else 'none')] += 1
    ok_tasks += good > 0
print(kinds.most_common()); print('tasks with >=1 corruptible assert:', ok_tasks, 'of', len(df), '; with test_imports:', nimports)
print('tests per task:', collections.Counter(len(r) for r in df['test_list']))
