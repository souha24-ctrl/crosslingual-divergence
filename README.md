# Cross-Lingual Divergence in Multilingual Question Answering

Where does cross-lingual divergence appear in a language model: in **retrieval**, in **generation**, or **inside the model's layers**? This project studies Arabic, French and English on parallel data, using [Belebele](https://huggingface.co/datasets/facebook/belebele) for the pipeline experiment and hand-written cloze prompts for the layer experiment.

## Summary

- **Retrieval:** at rank 1, retrieval is almost entirely same-language. Removing the same-language passage shows a large cross-lingual drop (22–30 points at Recall@1 for every pair involving Arabic with `multilingual-e5-small`). A larger embedder (`bge-m3`) recovers 10–19 points, though the comparison confounds model size with multilingual alignment.
- **Generation:** gaps persist even when the gold passage is supplied, and they are asymmetric around Arabic. Arabic questions lose about 5 points with an English or French passage. English and French questions lose 12–14 points with an Arabic passage.
- **Inside the model:** in `bloom-560m`, correct answers only become top-1 in the last 2–4 layers. For Arabic prompts, the English answer token is strongly preferred over the Arabic one in the middle layers, then the preference flips in the last two blocks. This is suggestive of an English pivot, not evidence of one (see Limitations).

| Stage | Main finding |
| --- | --- |
| Retrieval | Cross-lingual Recall@1 drops 22–30 points for Arabic pairs (e5-small); 10–19 points are recovered with bge-m3 |
| Generation | Gold-context accuracy: en–en 0.817, fr–fr 0.758, ar–ar 0.679; Arabic passages cost English and French questions 12–14 points |
| End to end | Retrieval costs 3.0 points (en), 4.7 (ar), 5.0 (fr) |
| Layers | Answer is resolved at layer 21 or later; Arabic prompts show a strong English-token preference in the middle layers |

## Research question

With the same content, does cross-lingual divergence appear in retrieval, in generation, or at a particular layer?

| Comparison | What it isolates |
| --- | --- |
| Gold-context accuracy across the 3 × 3 language grid | Generation |
| Gold-context minus end-to-end accuracy | Retrieval |
| Recall@k by question and passage language | Retrieval and the embedder |
| Logit lens across layers | Where the answer forms inside the model |

## Data

- **Part 1:** Belebele test split, configs `arb_Arab`, `fra_Latn` and `eng_Latn`. The same question IDs are used in all three languages. The main run uses all 900 questions per language; a 300-question run is kept as a robustness check. The retrieval tables and the bge-m3 comparison use the 300-question run.
- **Part 2:** 40 hand-written country–capital cloze prompts, translated into Arabic and French (120 prompts in total). The Arabic was checked by a native speaker.

## Models

| Role | Model |
| --- | --- |
| Embedder (main) | `intfloat/multilingual-e5-small` |
| Embedder (comparison) | `BAAI/bge-m3` |
| Generator | `Qwen/Qwen2.5-1.5B-Instruct` |
| Part 2 model | `bigscience/bloom-560m` |

Generation is scored by comparing the logits of the answer letters A, B, C and D: no free generation, no temperature. All accuracies use a percentile bootstrap (1,000 resamples, seed 42). Differences between cells use a paired bootstrap on the same questions.

## Part 1: Pipeline-level experiment

### Retrieval

All 1,464 passages (488 unique passages × 3 languages) are embedded and searched by exact cosine similarity, equivalent to a FAISS `IndexFlatIP` at this scale.

**Pooled-index results, e5-small, 300 questions per language:**

| Question language | Recall@1 | Recall@5 | Top-1 in own language |
| --- | --- | --- | --- |
| ar | 0.850 | 0.930 | 100% |
| fr | 0.860 | 0.953 | 98.7% |
| en | 0.923 | 0.973 | 100% |

The pooled index hides cross-lingual retrieval, because the same-language copy almost always ranks first. Searching one passage language at a time gives the cross-lingual picture.

**Recall@1 by question language (rows) and passage language (columns), e5-small:**

| q \ p | ar | en | fr |
| --- | --- | --- | --- |
| ar | 0.850 | 0.607 | 0.553 |
| en | 0.703 | 0.923 | 0.827 |
| fr | 0.610 | 0.797 | 0.857 |

![Recall@1 heatmap by question and passage language](results/recall_heatmap.png)

English and French are close neighbours, losing 6–10 points when crossing. Every pair involving Arabic loses 22–30 points, in both directions.

**Embedder comparison (bge-m3, same 300 questions):**

| q \ p | ar | en | fr |
| --- | --- | --- | --- |
| ar | 0.853 | 0.780 | 0.747 |
| en | 0.800 | 0.927 | 0.870 |
| fr | 0.797 | 0.893 | 0.920 |

Cross-lingual Recall@1 for Arabic pairs improves by 10–19 points, while same-language retrieval is about unchanged for Arabic and English. Pooled Recall@1 becomes ar 0.870, fr 0.913, en 0.920. bge-m3 is much larger than e5-small, so the gain cannot be attributed to multilingual alignment alone.

### Gold-context accuracy

Each question is paired with the gold passage in each language (900 questions per cell):

| q \ p | ar | en | fr |
| --- | --- | --- | --- |
| ar | 0.679 | 0.634 | 0.626 |
| en | 0.699 | 0.817 | 0.763 |
| fr | 0.614 | 0.726 | 0.758 |

![Gold-context accuracy by question and passage language](results/gold_accuracy_heatmap.png)

English questions are strongest on their own passage (0.817), ahead of French (0.758) and Arabic (0.679). The Arabic-passage penalty is asymmetric: Arabic questions lose 4.5–5.3 points when given an English or French passage, while English and French questions lose 11.8–14.4 points when given the Arabic passage.

### End-to-end accuracy

Top-1 retrieved passage from the e5-small pooled index:

| Question language | Accuracy | Retrieval hit rate | Gold minus end-to-end |
| --- | --- | --- | --- |
| ar | 0.632 | 0.829 | 4.7 pts |
| en | 0.787 | 0.908 | 3.0 pts |
| fr | 0.708 | 0.869 | 5.0 pts |

Retrieval costs little for English and about 5 points for Arabic and French. With bge-m3 at 300 questions, the Arabic retrieval cost drops to about 1 point and is no longer distinguishable from zero, while French keeps a reliable cost of about 4 points.

### No-passage baseline

The model answers from the question and options only. All scores are well above the 0.25 chance rate:

| Question language | No passage | Gain from gold passage |
| --- | --- | --- |
| ar | 0.379 | +30.0 pts |
| en | 0.467 | +35.0 pts |
| fr | 0.406 | +35.2 pts |

The passage does real work in every language. About 9 of the 14-point English-over-Arabic gap already exists without a passage, so most of that gap comes from question handling, with roughly 5 points from reading the English passage.

### Robustness checks

- **Question–passage shuffle.** Passages randomly mismatched within each language push accuracy below the no-passage baseline (ar 0.337, en 0.417, fr 0.354), so the model reads the passage and a mismatched passage actively misleads it.
- **Option order.** An earlier check, run before the code refactor, shuffled the four options with a seeded permutation. Only Arabic showed a reliable order effect (about 5.3 points); French and English intervals included zero, and the language ordering was unchanged.
- **Instruction language.** Writing the instruction and field labels in English instead of the question language changes gold accuracy by at most 1.5 points in any cell, with no consistent direction. Prompt wording is not driving the cross-language gaps.

## Part 2: Layer-level logit lens

The logit lens applies the final layer norm and the unembedding matrix to the last-token hidden state at every layer, giving a next-token distribution per layer. For each prompt we record the probability and rank of the first token of the answer in the target language and in English.

Only prompts the model answers correctly at the final layer enter the layer analysis (ar 18, en 24, fr 17 of 40). This conditioning means the three languages are not analysed on the same prompts.

### Final-layer accuracy

| Language | Correct | Accuracy |
| --- | --- | --- |
| ar | 18/40 | 0.450 |
| en | 24/40 | 0.600 |
| fr | 17/40 | 0.425 |

The intervals overlap heavily at 40 prompts, so there is no reliable language ranking.

### Where the answer becomes top-1

Among correct prompts, the correct token first becomes top-1 at layer 21 or later:

| Language | Count | Median first top-1 layer | Min |
| --- | --- | --- | --- |
| ar | 18 | 24 | 23 |
| en | 24 | 23 | 22 |
| fr | 17 | 24 | 21 |

The model does not commit to the answer in early or middle layers: `bloom-560m` resolves it in the last two to four layers.

### Correct-token probability by layer (mean over correct prompts)

| Layer | ar | en | fr |
| --- | --- | --- | --- |
| 18 | 0.000 | 0.000 | 0.000 |
| 21 | 0.000 | 0.022 | 0.072 |
| 22 | 0.000 | 0.139 | 0.048 |
| 23 | 0.104 | 0.185 | 0.069 |
| 24 | 0.349 | 0.335 | 0.282 |

![Probability of the correct answer token by layer](results/plot1_p_target_by_layer.png)

### English share in Arabic and French prompts

The English share is the probability of the English answer token divided by the sum of the English and target-language probabilities. It measures **relative preference** between those two tokens, not total probability mass.

| Layer | ar | fr |
| --- | --- | --- |
| 6 | 0.271 | 0.143 |
| 12 | 0.700 | 0.139 |
| 18 | 0.775 | 0.109 |
| 21 | 0.911 | 0.463 |
| 22 | 0.808 | 0.384 |
| 23 | 0.006 | 0.385 |
| 24 | 0.000 | 0.385 |

![English share by layer, Arabic and French prompts](results/plot2_en_share.png)

For Arabic prompts, the English answer token is strongly preferred over the Arabic one through the middle layers, peaking at 0.911 at layer 21. The share then collapses to 0.006 at layer 23 and 0.000 at layer 24, while the Arabic target's probability rises to 0.349. French prompts show a much weaker English preference, staying around 0.38 at the final layer.

This pattern is consistent with English acting as an internal pivot for Arabic, as reported for other models by [Wendler et al. (2024)](https://arxiv.org/abs/2402.10588), but it is not causal evidence. At layers 18–22 the Arabic target's mean probability is below 0.0005, so the share there compares two very small probabilities. It comes from one small model, one prompt set and a first-token metric.

## Discussion

1. **Retrieval divergence is sensitive to the embedder.** With the same-language passage removed, cross-lingual retrieval is uneven and Arabic is the weakest direction. A stronger embedder closes much of the gap, which points to the embedding model rather than the languages themselves, although model size is a confound.
2. **Generation divergence persists with the correct passage.** English questions do best, and Arabic passages are especially costly for English and French questions. Arabic questions handle English and French passages reasonably well, but the reverse is not true.
3. **Inside the model, Arabic prompts show a middle-layer English preference that flips to Arabic in the last two blocks.** French does not show the same clean switch. This is the clearest sign of divergence inside the model rather than only at the pipeline level, and it needs causal tests and more models before it can be called a mechanism.

## Limitations

- One generator (Qwen2.5-1.5B-Instruct) and one main embedder; a second generator was not run.
- The 900-question run uses e5-small retrieval only; the bge-m3 comparison remains at 300 questions.
- The embedder comparison confounds model size with multilingual alignment.
- Generation is scored by multiple-choice letter logits, not free generation.
- The no-passage baseline uses a different instruction from the passage runs, so its gap includes that wording change.
- Retrieval is exact brute-force cosine search, not an approximate index.
- The Arabic-passage penalty is confounded with general Arabic reading ability: the ar–ar cell is itself below en–en, so the results do not isolate a pure language-mismatch effect.
- Part 2 uses 40 prompts, first-token scoring only and one 560M model. The layer analysis is conditioned on correct final answers, with different n per language. Intermediate-layer distributions use the final layer norm as an approximation.
- No causal claims are made.

## Reproducing the results

```bash
pip install -r requirements.txt

# Smoke tests (10 questions / 5 cloze facts)
python -m src.retrieval --smoke
python -m src.generate --smoke
python -m src.logit_lens --smoke

# Full runs
python -m src.retrieval
python -m src.generate --n 900
python -m src.logit_lens
```

All settings live in `config.yaml`: languages, dataset configs, embedder, generator, seed, subset size and bootstrap resamples.

## Repository structure

```text
config.yaml          settings for data, models and statistics
requirements.txt     pinned dependencies
data/                Belebele cache and cloze.csv
src/data.py          data loading and parallel subset construction
src/retrieval.py     embedding, exact cosine search, Recall@k
src/generate.py      gold, end-to-end, no-passage, shuffle and ablation runs
src/logit_lens.py    per-layer logit-lens analysis
src/stats.py         bootstrap confidence intervals
results/             JSONL predictions, CSV summaries and figures
notebooks/           exploration and refactor notebooks
```

## Future work

- Add a second generator and run bge-m3 at 900 questions to separate model effects from embedder effects.
- Plot absolute English-token probability per layer and test the pivot hypothesis causally (for example, activation patching).
- Repeat the layer analysis on intermediate pretraining checkpoints, and before and after post-training, to see when the pattern forms.
- Replace letter-logit scoring with free generation and answer-level evaluation.

## Status

Part 1 and Part 2 are complete. The repository is reproducible from the pinned requirements.

## References

- Bandarkar et al., *The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants* (2023).
- Wendler et al., *Do Llamas Work in English? On the Latent Language of Multilingual Transformers* (2024).
- nostalgebraist, *interpreting GPT: the logit lens* (2020).
- Wang et al., *Text Embeddings by Weakly-Supervised Contrastive Pre-training* (multilingual-e5, 2022/2024).
- Chen et al., *BGE M3-Embedding* (2024).
- BigScience Workshop, *BLOOM: A 176B-Parameter Open-Access Multilingual Language Model* (2022).
- Qwen Team, *Qwen2.5 Technical Report* (2024).

## License and contact

Code released under the MIT License. Belebele is distributed under CC BY-SA 4.0; please cite the original authors.

Author: Souha Chriki. Contact: souhachriki@gmail.com
