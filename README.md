# RecLLM Fairness with Phi-3: Replication of Experiment 2 (Deldjoo, 2025)

MSc Artificial Intelligence thesis, Johannes Kepler University Linz (JKU)
**Student:** Aparna Krishna (K12353359)
**Supervisor:** Deepak Kumar
**Based on:** Deldjoo (2025), *Understanding Biases in ChatGPT-based Recommender Systems: Provider Fairness, Temporal Stability, and Recency*, ACM Transactions on Recommender Systems (TORS)

## Status

- **Phase 1 (done):** replication of the paper's Experiment 2 (sequential in-context learning, LastFM-1K, 80 users) with the open model Phi-3-mini-4k-instruct instead of ChatGPT (GPT-3.5).
- **Phase 2 (to be restarted):** activation steering to reduce gender-related differences inside the model. The earlier steering results came from the first, flawed pipeline and were removed from this repository.
- The previous version of this repository (old README, notebooks and results) is preserved on the branch `old-version-backup`.

## What was done in Phase 1

Pipeline (inference only, no training):

1. **Prompt:** user history (10 items, "frequent" or "recent-frequent"), optional demographic sentence (gender, age group), optional in-context examples (zero-shot, ICL-1, ICL-2).
2. **Generation:** Phi-3-mini-4k-instruct, chat template, greedy decoding, `max_new_tokens=300`, batch size 1 for the final runs.
3. **Parsing:** extract (song, artist) pairs from the free-text answer.
4. **Matching:** map each pair to a catalogue ID with `difflib`. Two matchers are reported:
   - *original matcher*: mean of title and artist similarity >= 0.5, first match wins;
   - *strict matcher*: title >= 0.8 and artist >= 0.8 (or artist substring), best score wins.
5. **Scoring:** hit rate, exposure metrics and fairness metrics, against the training history (as in the original code) and against the held-out 20% test split.

Settings: 72 prompt configurations (sampling x demographic info x interaction mode), 80 users.

## What was wrong in the first version, and what changed

- Batched generation changed the replies (batched and unbatched answers were identical for only 61 of 80 users). Final runs use batch size 1.
- The ground truth in the original code is the user's training history (about 500 IDs), so repeating songs counts as a hit. A held-out test-split check was added.
- The lenient matcher accepts any song by the right artist (only about 24% are title-similar). A strict matcher was added for comparison.
- Fairness metrics (Jaccard, PRAG, SNSR/SNSV) and NDCG were reimplemented from the paper's description in `src/`.

## Results (Phi-3, mean over the 72 settings, original matcher unless noted)

See `results/summary.csv` for every column.

| Metric | Phi-3 | ChatGPT (paper's data file) |
|---|---|---|
| HR@all (training history) | 0.206 | 0.186 |
| Gini | 0.228 | 0.233 |
| Entropy | 5.01 | 4.94 |
| Coverage | 0.0022 | 0.0020 |

On the 18 settings of the paper's Table 10: Phi-3 HR 0.223 / 0.226 (counterfact False / True), Gini 0.228, entropy 5.01, coverage 0.0022, compared with the paper's 0.189, 0.218, 4.98 and 0.0021.

Main findings:

- **ICL mainly increases copying.** In the recent-frequent setting the share of repeated songs rises from 0.46 to 0.78 and 0.70 (ICL-1, ICL-2), and the hit rate against the training history rises (0.20 to 0.29), but the hit rate on the held-out test split stays flat at about 0.07.
- **The metric depends on the matcher.** The same model gives very different hit rates with the original and the strict matcher.
- **Adding a demographic sentence changes the recommendation lists** (Jaccard similarity to the neutral prompt about 0.66 raw and 0.27 after filtering to relevant items, gender). Phi-3 and ChatGPT behave similarly.
- **Group sizes are very uneven** (female early adult 34, male early adult 39, mid-adult groups 1 and 6), so only the gender comparison is reliable.

## Caveats

- NDCG, SNSR and SNSV are reconstructed from the paper's description, not from the authors' code.
- The ChatGPT numbers for Table 10 were typed from the paper's PDF.
- The meaning of the `counterfact` flag in the data file has not been verified.
- Only 80 users, one dataset, one model.

## Repository layout

```
src/        recllm.py (generate, score), fairness.py, fairness_filtered.py, compare_chatgpt.py
notebooks/  00_load_phi3.ipynb
results/    summary.csv and fairness / NDCG / comparison summaries
```

The raw LastFM-1K data, the prompt files and the per-user outputs are not included (size and dataset licence).

## How to run

Environment used: Python 3.12, torch 2.5.1 (CUDA 12.1), transformers 4.40.2, accelerate 1.2.1, 2 x GTX 1080 Ti.

```
pip install -r requirements.txt
RECLLM_VARIANT=default python src/recllm.py generate
RECLLM_VARIANT=default python src/recllm.py score
python src/fairness.py
python src/fairness_filtered.py
python src/compare_chatgpt.py
```

(Paths to the data files must be set inside the scripts.)

## Reference

Deldjoo, Y. (2025). [PAPER TITLE]. ACM Transactions on Recommender Systems.
