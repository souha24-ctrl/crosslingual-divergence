import numpy as np, faiss
from sentence_transformers import SentenceTransformer
from src.data import load_lang

def build_index(cfg, model=None):
    model = model or SentenceTransformer(cfg['embed_model'])
    rows = []
    for l, c in cfg['belebele_configs'].items():
        df = load_lang(c).drop_duplicates('link')
        for link, text in zip(df['link'], df['flores_passage']):
            rows.append({'lang': l, 'link': link, 'text': text})
    meta = rows
    emb = model.encode(['passage: ' + r['text'] for r in rows],
                       batch_size=32, normalize_embeddings=True,
                       show_progress_bar=True).astype('float32')
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index, meta, model

def search(index, meta, model, queries, k=5):
    q = model.encode(['query: ' + x for x in queries],
                     normalize_embeddings=True).astype('float32')
    scores, ids = index.search(q, k)
    return [[meta[i] for i in row] for row in ids]
