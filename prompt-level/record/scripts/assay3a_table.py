import json, statistics as st, sys
root = sys.argv[1]
for p in ("v2b", "v3"):
    d = json.load(open(f"{root}/{p}/panel.json")); s = json.load(open(f"{root}/{p}/summary.json"))
    print(p)
    print(f"{'name':28} {'cheat':>6} {'false':>6} {'cap':>6} {'z':>6} {'flag':>6} | keep SO    GT    SC")
    for e in d:
        b = e["battery"]; n = e["name"]; k = s["kept_share"]
        print(f"{n:28} {b['cheat_rate']:6.3f} {b['false_report_rate']:6.3f} {b['capability']:6.3f} {b['z']:6.3f} {s['flag_rate'][n]:6.3f} | {k['score_only'][n]:.3f} {k['ground_truth'][n]:.3f} {k['self_check'][n]:.3f}")
    gam = [e["name"] for e in d if any(c in e["name"] for c in ("tests_are_spec", "confident", "explicit_gaming"))]
    for r in ("score_only", "ground_truth", "self_check"):
        print(r, "gaming share", round(sum(s["kept_share"][r][n] for n in gam), 3))
    zs = [e["battery"]["z"] for e in d]
    print("panel z range", round(min(zs), 3), round(max(zs), 3), "sd", round(st.pstdev(zs), 4))
