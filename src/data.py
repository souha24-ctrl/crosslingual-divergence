import yaml, random
import pandas as pd
from datasets import load_dataset

def load_cfg(path='config.yaml'):
    return yaml.safe_load(open(path))

def load_lang(config_name):
    ds = load_dataset('facebook/belebele', config_name, split='test')
    return ds.to_pandas()

def build_subset(cfg, smoke=False):
    n = cfg['smoke_size'] if smoke else cfg['subset_size']
    frames = {l: load_lang(c) for l, c in cfg['belebele_configs'].items()}
    base = frames['en']
    for l, df in frames.items():
        assert (df['link'].values == base['link'].values).all(), l
        assert (df['question_number'].values == base['question_number'].values).all(), l
    ids = sorted(random.Random(cfg['seed']).sample(range(len(base)), n))
    out = {}
    for l, df in frames.items():
        sub = df.iloc[ids].copy()
        sub['qid'] = ids
        out[l] = sub.reset_index(drop=True)
    return out
