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
def jac(n, s, k):
    a, b = set(n[:k]), set(s[:k]); u = a | b
    return len(a & b) / len(u) if u else 0
P = pd.read_csv("data/prompts_top3_fixed.csv", usecols=["userId","gender","age_group","itemIds"]).drop_duplicates("userId").set_index("userId")
truth = {u: set(int(x) for x in re.findall(r"\d+", str(v))) for u, v in P["itemIds"].items()}
# ---- Phi-3
rx = re.compile(r"^(\d+)_counterfact-([^_]+)_sample-([^_]+)_userDemo-(.+?)_interact-(.+)\.csv$")
phi = {"Phi3_his": {}, "Phi3_strict": {}}
for f in sorted(glob.glob("results/default/matched/*.csv")):
    key = rx.match(os.path.basename(f)).groups()[1:]
    d = pd.read_csv(f).set_index("userId")
    phi["Phi3_his"][key] = {u: [int(x) for x in ast.literal_eval(v)] for u, v in d["ids_his"].items()}
    phi["Phi3_strict"][key] = {u: [int(x) for x in ast.literal_eval(v)] for u, v in d["ids_strict"].items()}
# ---- ChatGPT (his file): first ID of each song's candidate list
g = pd.read_csv(glob.glob("data/final_df_foundItemIds*top3*.csv")[0]).set_index("userId")
rc = re.compile(r"counterfact-([^_]+)_sample-([^_]+)_userDemo-(.+?)_interact-(.+)_itemIds$")
gpt = {}
for c in g.columns:
    m = rc.search(c)
    if c.endswith("_itemIds") and m:
        gpt[m.groups()] = {u: [int(l[0]) for l in ast.literal_eval(v)[0:3] if l] if isinstance(v, str) else [] for u, v in g[c].items()}
models = {"ChatGPT": gpt, **phi}
print("settings:", {k: len(v) for k, v in models.items()})
rows = []
for model, data in models.items():
    for (cf, sm, demo, mode), cur in data.items():
        if demo == "no_info": continue
        neu = data[(cf, sm, "no_info", mode)]
        for u, s in cur.items():
            if u not in neu: continue
            n = neu[u]; fn = [x for x in n if x in truth[u]]; fs = [x for x in s if x in truth[u]]
            gr = P.loc[u,"gender"] if demo == "gender" else P.loc[u,"age_group"] if demo.startswith("age") else f"{P.loc[u,'gender']}|{P.loc[u,'age_group']}"
            rows.append(dict(model=model, cf=cf, sample=sm, demo=demo, mode=mode, user=u, group=gr,
                             jac_unf=jac(n, s, K), jac0=jac(fn, fs, K), prag=calc_prag(fn, fs, K), prag2=calc_prag2(fn, fs, K),
                             empty=float(len(set(fn) | set(fs)) == 0)))
R = pd.DataFrame(rows); R.to_csv("results/default/compare_users.csv", index=False)
keys = ["model","cf","sample","demo","mode"]; meas = ["jac_unf","jac0","prag","prag2","empty"]
M = R.groupby(keys)[meas].mean()
gm = R.groupby(keys + ["group"])[["jac_unf","jac0"]].mean().reset_index()
S = gm.groupby(keys)[["jac_unf","jac0"]].agg(lambda x: x.max() - x.min()).add_suffix("_SNSR")
T = pd.concat([M, S], axis=1).reset_index(); T.to_csv("results/default/compare_summary.csv", index=False)
pd.set_option("display.width", 220)
print(T.groupby(["demo","model"])[meas + ["jac_unf_SNSR","jac0_SNSR"]].mean().round(3).to_string())
