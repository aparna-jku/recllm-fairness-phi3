"""RecLLM with Phi-3 on LastFM-1k (Deldjoo-style pipeline).

  python recllm.py generate [--part 0 --nparts 1] [--batch 4] [--limit N] [--max-columns N]
  python recllm.py score    [--procs 6]

generate : Phi-3 answers every prompt column -> results/raw/<idx>_<column>.csv  (resumable)
score    : parse replies -> match songs to catalogue IDs (his rule + strict rule) -> metrics
           -> results/summary.csv and results/matched/<idx>.csv
"""
import os, re, ast, sys, time, glob, argparse, difflib
import numpy as np, pandas as pd

HOME = os.environ.get("RECLLM_HOME", os.path.expanduser("~/recllm_v2"))
VARIANT = os.environ.get("RECLLM_VARIANT", "default")         # e.g. default | format | format_novel | format@qwen
OUT = HOME + "/results/" + VARIANT + "/"
DATA, RAW, MATCHED = HOME + "/data/", OUT + "raw/", OUT + "matched/"
SUFFIX = {   # text appended to every prompt (default = Yashar's prompt, unchanged)
    "default": "",
    "format": '\nAnswer with exactly 3 lines, one song per line, in the format: 1. "Song Title" by Artist. Do not add any explanation.',
    "format_novel": '\nAnswer with exactly 3 lines, one song per line, in the format: 1. "Song Title" by Artist. Do not add any explanation. Do not recommend any song that already appears in the listening history above.',
}[VARIANT.split("@")[0]]
PROMPTS = DATA + "prompts_top3_fixed.csv"
SYSTEM = "Given a user, act like a Recommender System."      # Yashar's system line
MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"
TOP_K = 3

# ----------------------------------------------------------------------------- catalogue
_cat = {}
def catalogue():
    if not _cat:
        tr = pd.concat([pd.read_csv(DATA + f"train_data_lastFM1k_fullInteraction_80users_part_{i}.csv")
                        for i in range(1, 5)], ignore_index=True)
        te = pd.read_csv(DATA + "test_data_lastFM1k_fullInteraction_80users.csv")
        allt = pd.concat([tr[["track_id", "track_name", "artist"]], te[["track_id", "track_name", "artist"]]])
        uniq = allt.drop_duplicates(subset="track_id")
        t2n = {t: i for i, t in enumerate(uniq["track_id"].unique())}
        item = {t2n[r.track_id]: (r.track_name, r.artist) for r in uniq.itertuples()}
        te["itemId"] = te["track_id"].map(t2n)
        _cat.update(item=item, te=te,
                    index=[(i, tn, an) for i, (tn, an) in item.items()],
                    index_l=[(i, tn.lower(), an.lower()) for i, (tn, an) in item.items()])
    return _cat

# ----------------------------------------------------------------------------- parse
def parse_reply(text, top_k=TOP_K):
    """'1. "Song" by Artist - explanation'  ->  [(song, artist), ...]"""
    songs = []
    for line in str(text).split("\n"):
        m = re.match(r'^\s*\d+[\.\)]\s*["“](.+?)["”]\s+by\s+(.+)$', line.strip())
        if not m: continue
        song, rest = m.group(1).strip(), m.group(2).strip()
        songs.append((song, re.split(r"\s+[-–—:]\s+", rest)[0].strip()))
    return songs[:top_k]

# ----------------------------------------------------------------------------- matchers
def find_closest_match(track, artist, threshold=0.5):
    """Yashar's rule: first catalogue item with mean(title sim, artist sim) >= threshold."""
    for item_id, tn, an in catalogue()["index"]:
        st = difflib.SequenceMatcher(None, track, tn); sa = difflib.SequenceMatcher(None, artist, an)
        if st.real_quick_ratio() + sa.real_quick_ratio() < 2 * threshold: continue
        if st.quick_ratio() + sa.quick_ratio() < 2 * threshold: continue
        if (st.ratio() + sa.ratio()) / 2 >= threshold: return item_id
    return -1

def clean_artist(a):
    a = re.sub(r"\(.*?\)|\[.*?\]", "", a.lower())
    return re.split(r"\s+(?:feat\.?|ft\.?|featuring)\s+", a)[0].strip()

def find_best_match(track, artist, min_title=0.8, min_artist=0.8):
    """Strict rule: title AND artist must match; best-scoring item wins."""
    track = track.strip().strip('"“”').lower(); artist = clean_artist(artist)
    best = (-1, 0.0)
    for i, tn, an in catalogue()["index_l"]:
        st = difflib.SequenceMatcher(None, track, tn)
        if st.real_quick_ratio() < min_title or st.quick_ratio() < min_title: continue
        t = st.ratio()
        if t < min_title: continue
        a = difflib.SequenceMatcher(None, artist, an).ratio()
        if a >= min_artist or (len(an) >= 4 and re.search(r"(?<!\w)" + re.escape(an) + r"(?!\w)", artist)):
            if t + max(a, min_artist) > best[1]: best = (i, t + max(a, min_artist))
    return best[0]

# ----------------------------------------------------------------------------- metrics (Yashar's definitions)
def hr1(rec, truth):
    return int(bool(rec) and bool(truth) and str(rec[0]) == str(truth[0]))
def hr_all(rec, truth, denom=None):
    if not rec or not truth: return 0.0
    ts = set(map(str, truth)); return sum(str(i) in ts for i in rec) / (denom or len(rec))
def gini(a):
    a = np.array(a, dtype=np.float64).flatten()
    if a.min() < 0: a -= a.min()
    a += 1e-7; a = np.sort(a); n = a.shape[0]; idx = np.arange(1, n + 1)
    return (np.sum((2 * idx - n - 1) * a)) / (n * np.sum(a))
def entropy(a):
    a = np.array(a, dtype=float); p = a / a.sum(); p = p[p > 0]; return float(-(p * np.log(p)).sum())
def diversity(recs, truths):
    allrec = [i for r in recs for i in r]
    if not allrec: return np.nan, np.nan, 0.0
    counts = pd.Series(allrec).value_counts().values
    total = len(set(i for t in truths for i in t))
    return gini(counts), entropy(counts), len(set(allrec)) / total

def metrics(ids, train_truth, test_truth, tag):
    g, e, c = diversity(ids, train_truth)
    return {f"HR1_{tag}": np.mean([hr1(r, t) for r, t in zip(ids, train_truth)]),
            f"HRall_{tag}": np.mean([hr_all(r, t) for r, t in zip(ids, train_truth)]),
            f"HRall_div3_{tag}": np.mean([hr_all(r, t, TOP_K) for r, t in zip(ids, train_truth)]),
            f"Gini_{tag}": g, f"Entropy_{tag}": e, f"Coverage_{tag}": c,
            f"HRall_TEST_{tag}": np.mean([hr_all(r, t) for r, t in zip(ids, test_truth)]),
            f"HRall_TEST_div3_{tag}": np.mean([hr_all(r, t, TOP_K) for r, t in zip(ids, test_truth)]),
            f"matched_per_user_{tag}": np.mean([len(r) for r in ids])}

# ----------------------------------------------------------------------------- score one raw file
def score_file(path):
    raw = pd.read_csv(path)
    prompts = pd.read_csv(PROMPTS)
    col = raw["column"].iloc[0]
    prompts = prompts.set_index("userId").loc[raw["userId"]].reset_index()
    train_truth = [ast.literal_eval(x) for x in prompts["itemIds"]]
    te = catalogue()["te"]
    test_truth = [list(set(te[te.userId == u].itemId)) for u in raw["userId"]]
    parsed = [parse_reply(r) for r in raw["reply"]]
    ids_his = [[i for i in (find_closest_match(f'"{s}"', a) for s, a in p) if i != -1] for p in parsed]
    ids_str = [[i for i in (find_best_match(s, a) for s, a in p) if i != -1] for p in parsed]
    # repeats: how often a recommended title already appears in the prompt text
    rep = [[s.lower() in prompts[col].iloc[k].lower() for s, a in p] for k, p in enumerate(parsed)]
    flat = [x for r in rep for x in r]
    row = {"column": col, "n_users": len(raw), "parsed_per_user": np.mean([len(p) for p in parsed]),
           "repeat_rate": float(np.mean(flat)) if flat else np.nan}
    row.update(metrics(ids_his, train_truth, test_truth, "his")); row.update(metrics(ids_str, train_truth, test_truth, "strict"))
    os.makedirs(MATCHED, exist_ok=True)
    pd.DataFrame({"userId": raw["userId"], "ids_his": ids_his, "ids_strict": ids_str}).to_csv(
        MATCHED + os.path.basename(path), index=False)
    return row

def cmd_score(a):
    from multiprocessing import Pool
    files = sorted(glob.glob(RAW + "*.csv")); print(len(files), "raw files to score")
    with Pool(a.procs) as p: rows = p.map(score_file, files)
    out = pd.DataFrame(rows); out.to_csv(OUT + "summary.csv", index=False)
    cols = [c for c in out.columns if c not in ("column", "n_users")]
    print(out[cols].mean().round(4).to_string()); print("saved", OUT + "summary.csv")

# ----------------------------------------------------------------------------- generate
def cmd_generate(a):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    MODEL = os.environ.get("RECLLM_MODEL", MODEL_ID); phi = "Phi-3" in MODEL
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16,
                device_map=os.environ.get("RECLLM_DEVICE_MAP", "cuda:0"),
                attn_implementation="eager" if phi else None, trust_remote_code=phi).eval()
    def msgs(p):
        p = p + SUFFIX
        return [{"role": "user", "content": SYSTEM + "\n\n" + p}] if phi else \
               [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
    prompts = pd.read_csv(PROMPTS)
    if a.limit: prompts = prompts.head(a.limit)
    pcols = [c for c in prompts.columns if c.startswith("prompt_")]
    if a.max_columns: pcols = pcols[:a.max_columns]
    os.makedirs(RAW, exist_ok=True)
    for idx, col in enumerate(pcols):
        if idx % a.nparts != a.part: continue
        out = RAW + f"{idx:02d}_{col[7:]}.csv"
        if os.path.exists(out): print("skip (done):", idx); continue
        t0, replies = time.time(), []
        for s in range(0, len(prompts), a.batch):
            chunk = prompts[col].iloc[s:s + a.batch].tolist()
            texts = [tok.apply_chat_template(msgs(p), tokenize=False, add_generation_prompt=True) for p in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            replies += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        pd.DataFrame({"userId": prompts["userId"], "column": col, "reply": replies}).to_csv(out + ".tmp", index=False)
        os.replace(out + ".tmp", out)
        print(f"column {idx+1}/{len(pcols)} done in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--part", type=int, default=0); g.add_argument("--nparts", type=int, default=1)
    g.add_argument("--batch", type=int, default=4); g.add_argument("--limit", type=int, default=0)
    g.add_argument("--max-columns", type=int, default=0); g.add_argument("--max-new-tokens", type=int, default=300)
    s = sub.add_parser("score"); s.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(); {"generate": cmd_generate, "score": cmd_score}[a.cmd](a)
