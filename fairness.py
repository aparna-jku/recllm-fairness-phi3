import re, glob, os, ast
import numpy as np, pandas as pd
K = 3
def jac(a, b):
    a, b = set(a), set(b); u = a | b
    return len(a & b) / len(u) if u else np.nan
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
P = pd.read_csv("data/prompts_top3_fixed.csv", usecols=["userId","gender","age_group"]).drop_duplicates("userId").set_index("userId")
rx = re.compile(r"^(\d+)_counterfact-([^_]+)_sample-([^_]+)_userDemo-(.+?)_interact-(.+)\.csv$")
data = {}
for f in sorted(glob.glob("results/default/matched/*.csv")):
    key = rx.match(os.path.basename(f)).groups()[1:]
    d = pd.read_csv(f).set_index("userId")
    data[key] = {c: {u: ast.literal_eval(v) for u, v in d[c].items()} for c in ["ids_his", "ids_strict"]}
rows = []
for (cf, sm, demo, mode), cur in data.items():
    if demo == "no_info": continue
    neu = data[(cf, sm, "no_info", mode)]
    for mt in ["ids_his", "ids_strict"]:
        for u, s in cur[mt].items():
            if u in neu[mt]:
                n = neu[mt][u]
                g = P.loc[u,"gender"] if demo == "gender" else P.loc[u,"age_group"] if demo.startswith("age") else f"{P.loc[u,'gender']}|{P.loc[u,'age_group']}"
                rows.append(dict(cf=cf, sample=sm, demo=demo, mode=mode, matcher=mt, user=u, group=g,
                                 jac=jac(n, s), prag=calc_prag(n, s, K), prag2=calc_prag2(n, s, K)))
R = pd.DataFrame(rows); R.to_csv("results/default/fairness_users.csv", index=False)
keys = ["cf","sample","demo","mode","matcher"]; meas = ["jac","prag","prag2"]
M = R.groupby(keys)[meas].mean()
gm = R.groupby(keys + ["group"])[meas].mean().reset_index()
SNSR = gm.groupby(keys)[meas].agg(lambda x: x.max() - x.min()).add_suffix("_SNSR")
SNSV = gm.groupby(keys)[meas].std().add_suffix("_SNSV")
T = pd.concat([M, SNSR, SNSV], axis=1).reset_index(); T.to_csv("results/default/fairness_summary_all.csv", index=False)
pd.set_option("display.width", 220)
print(T.groupby(["matcher","demo"])[meas + [m + "_SNSR" for m in meas]].mean().round(3).to_string())
print("\nusers per group (80 users):")
print(P.loc[sorted(set(R.user))].groupby(["gender","age_group"]).size().to_string())
