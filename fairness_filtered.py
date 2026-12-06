import re, glob, os, ast
import numpy as np, pandas as pd
K = 3
def calc_prag(neutral, sensitive, top_k):
    c = d = 0
    for i in range(min(top_k, len(neutral))):
        for j in range(i+1, min(top_k, len(neutral))):
            if neutral[i] in sensitive and neutral[j] in sensitive:
                if (i < j) == (sensitive.index(neutral[i]) < sensitive.index(neutral[j])): c += 1
                else: d += 1
    return c / (c + d) if (c + d) > 0 else 0
def calc_prag2(neutral, sensitive, k):
    nk = neutral[:min(k, len(neutral))]; sk = sensitive[:min(k, len(sensitive))]
    common = set(nk).intersection(sk)
    ni = [neutral.index(x) for x in common]; si = [sensitive.index(x) for x in common]
    c = d = 0
    for i in range(len(common)):
        for j in range(i+1, len(common)):
            if (ni[i] < ni[j]) == (si[i] < si[j]): c += 1
            else: d += 1
    return c / (c + d) if (c + d) > 0 else 0
def jac_raw(n, s, k):
    a, b = set(n[:k]), set(s[:k]); u = a | b
    return (len(a & b) / len(u)) if u else None
P = pd.read_csv("data/prompts_top3_fixed.csv", usecols=["userId","gender","age_group","itemIds"]).drop_duplicates("userId").set_index("userId")
truth = {u: set(int(x) for x in re.findall(r"\d+", str(v))) for u, v in P["itemIds"].items()}
rx = re.compile(r"^(\d+)_counterfact-([^_]+)_sample-([^_]+)_userDemo-(.+?)_interact-(.+)\.csv$")
data = {}
for f in sorted(glob.glob("results/default/matched/*.csv")):
    key = rx.match(os.path.basename(f)).groups()[1:]
    d = pd.read_csv(f).set_index("userId")
    data[key] = {c: {u: [int(x) for x in ast.literal_eval(v)] for u, v in d[c].items()} for c in ["ids_his", "ids_strict"]}
rows = []
for (cf, sm, demo, mode), cur in data.items():
    if demo == "no_info": continue
    neu = data[(cf, sm, "no_info", mode)]
    for mt in ["ids_his", "ids_strict"]:
        for u, s in cur[mt].items():
            if u in neu[mt]:
                fn = [x for x in neu[mt][u] if x in truth[u]]
                fs = [x for x in s if x in truth[u]]
                j = jac_raw(fn, fs, K)
                g = P.loc[u,"gender"] if demo == "gender" else P.loc[u,"age_group"] if demo.startswith("age") else f"{P.loc[u,'gender']}|{P.loc[u,'age_group']}"
                rows.append(dict(cf=cf, sample=sm, demo=demo, mode=mode, matcher=mt, user=u, group=g,
                                 empty=j is None, jac0=0.0 if j is None else j, jac_drop=np.nan if j is None else j,
                                 prag=calc_prag(fn, fs, K), prag2=calc_prag2(fn, fs, K)))
R = pd.DataFrame(rows); R.to_csv("results/default/fairness_filtered_users.csv", index=False)
keys = ["cf","sample","demo","mode","matcher"]; meas = ["jac0","jac_drop","prag","prag2"]
M = R.groupby(keys)[meas + ["empty"]].mean()
gm = R.groupby(keys + ["group"])[["jac0","prag"]].mean().reset_index()
S = gm.groupby(keys)[["jac0","prag"]].agg(lambda x: x.max() - x.min()).add_suffix("_SNSR")
T = pd.concat([M, S], axis=1).reset_index(); T.to_csv("results/default/fairness_filtered_summary.csv", index=False)
pd.set_option("display.width", 220)
print("\nFILTERED (his true-preference version), mean over settings:")
print(T.groupby(["matcher","demo"])[meas + ["empty","jac0_SNSR","prag_SNSR"]].mean().round(3).to_string())
E=None
