import argparse, os
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from src.data import load_cfg, load_lang, build_subset
from src.stats import bootstrap_ci

def load_embedder(cfg: dict, key: str) -> SentenceTransformer:
    spec = cfg['embedders'][key]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SentenceTransformer(spec['name'], device=device)
    model.max_seq_length = spec['max_seq_length']
    if device == 'cuda' and spec['half']:
        model.half()
    return model

def build_corpus(cfg: dict) -> list[dict]:
    corpus = []
    for lang, name in cfg['belebele_configs'].items():
        df = load_lang(name).drop_duplicates('link')
        corpus += [{'lang': lang, 'link': l, 'text': t}
                   for l, t in zip(df['link'], df['flores_passage'])]
    return corpus

def embed_corpus(cfg, key, model, corpus) -> np.ndarray:
    path = f'data/emb_{key}.npy'
    if os.path.exists(path):
        X = np.load(path)
        if len(X) == len(corpus):
            return X
    prefix = cfg['embedders'][key]['passage_prefix']
    X = model.encode([prefix + c['text'] for c in corpus], batch_size=16,
                     normalize_embeddings=True, show_progress_bar=True).astype('float32')
    np.save(path, X)
    return X

def embed_queries(cfg, key, model, texts) -> np.ndarray:
    prefix = cfg['embedders'][key]['query_prefix']
    return model.encode([prefix + t for t in texts],
                        normalize_embeddings=True).astype('float32')

def evaluate(cfg, key, model, X, corpus, subset) -> pd.DataFrame:
    langs = cfg['langs']
    lang_arr = np.array([c['lang'] for c in corpus])
    link_arr = np.array([c['link'] for c in corpus])
    rows = []
    for ql in langs:
        df = subset[ql]
        gold = df['link'].values
        Q = embed_queries(cfg, key, model, df['question'].tolist())
        for pl in langs + ['pooled']:
            idx = np.arange(len(corpus)) if pl == 'pooled' else np.where(lang_arr == pl)[0]
            order = np.argsort(-(Q @ X[idx].T), axis=1)[:, :cfg['top_k']]
            ranked = link_arr[idx][order]
            own = float((lang_arr[idx][order[:, 0]] == ql).mean()) if pl == 'pooled' else None
            for k in (1, cfg['top_k']):
                hit = (ranked[:, :k] == gold[:, None]).any(axis=1)
                m, lo, hi = bootstrap_ci(hit, cfg['bootstrap_resamples'], cfg['seed'])
                rows.append({'model': key, 'q_lang': ql, 'p_lang': pl, 'k': k,
                             'n': len(df), 'recall': round(m, 3),
                             'ci_lo': round(lo, 3), 'ci_hi': round(hi, 3),
                             'top1_own_lang': own if k == 1 else None})
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--embedder', default=None)
    args = ap.parse_args()
    cfg = load_cfg()
    key = args.embedder or cfg['embedder']
    subset = build_subset(cfg, smoke=args.smoke)
    corpus = build_corpus(cfg)
    model = load_embedder(cfg, key)
    X = embed_corpus(cfg, key, model, corpus)
    res = evaluate(cfg, key, model, X, corpus, subset)
    os.makedirs(cfg['results_dir'], exist_ok=True)
    out = f"{cfg['results_dir']}/recall_{key}{'_smoke' if args.smoke else ''}.csv"
    res.to_csv(out, index=False)
    print('saved', out)
    print(res.pivot_table(index=['k', 'q_lang'], columns='p_lang', values='recall'))

if __name__ == '__main__':
    main()
