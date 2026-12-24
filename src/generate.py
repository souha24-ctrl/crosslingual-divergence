import argparse, os
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.data import load_cfg, build_subset
from src.stats import bootstrap_ci
from src.retrieval import build_corpus, load_embedder, embed_corpus, embed_queries

LABELS = {
    'en': {'q': 'Question', 'a': 'Answer', 'p': 'Passage'},
    'fr': {'q': 'Question', 'a': 'Réponse', 'p': 'Passage'},
    'ar': {'q': 'السؤال', 'a': 'الإجابة', 'p': 'النص'},
}
INSTR = {
    'en': 'Read the passage and answer the question. Reply with only the letter of the correct option (A, B, C or D).',
    'fr': "Lisez le passage et répondez à la question. Répondez uniquement par la lettre de la bonne option (A, B, C ou D).",
    'ar': 'اقرأ النص وأجب عن السؤال. أجب بحرف الخيار الصحيح فقط (A أو B أو C أو D).',
}
INSTR_NP = {
    'en': 'Answer the question. Reply with only the letter of the correct option (A, B, C or D).',
    'fr': "Répondez à la question. Répondez uniquement par la lettre de la bonne option (A, B, C ou D).",
    'ar': 'أجب عن السؤال. أجب بحرف الخيار الصحيح فقط (A أو B أو C أو D).',
}

def load_generator(cfg):
    if not torch.cuda.is_available():
        raise SystemExit('No GPU found. Switch to a GPU runtime before running generation.')
    name = cfg['gen_model']
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16, device_map='cuda')
    model.eval()
    return tok, model

def get_letter_ids(tok):
    ids = [tok.encode(' ' + L, add_special_tokens=False)[-1] for L in 'ABCD']
    assert len(set(ids)) == 4, f'Letters do not map to unique tokens: {ids}'
    return ids

def make_prompt(tok, instr, labels, question, options, passage=None):
    opts = '\n'.join(f'{L}. {o}' for L, o in zip('ABCD', options))
    parts = [instr]
    if passage is not None:
        parts.append(f"{labels['p']}: {passage}")
    parts.append(f"{labels['q']}: {question}")
    parts.append(opts)
    user = '\n\n'.join(parts)
    return tok.apply_chat_template(
        [{'role': 'user', 'content': user}],
        tokenize=False, add_generation_prompt=True) + f"{labels['a']}: "

@torch.no_grad()
def score_batch(tok, model, lids, prompts, batch_size=8):
    preds = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors='pt', padding=True,
                  truncation=True, max_length=2048).to(model.device)
        logits = model(**enc).logits[:, -1, lids].float().cpu()
        preds += (logits.argmax(-1) + 1).tolist()
    return preds

def run_rows(tok, model, lids, rows, batch_size):
    prompts = [make_prompt(tok, r['instr'], r['labels'], r['question'],
                           r['options'], r['passage']) for r in rows]
    preds = score_batch(tok, model, lids, prompts, batch_size)
    out = []
    for r, p in zip(rows, preds):
        rec = {k: v for k, v in r.items() if k not in ('instr', 'labels', 'options', 'question', 'passage')}
        rec.update(pred=p, correct=(p == r['gold']))
        out.append(rec)
    return pd.DataFrame(out)

def opts_of(row):
    return [row[f'mc_answer{k}'] for k in range(1, 5)]

def gold_rows(subset, langs, text_by, instr, labels):
    rows = []
    for ql in langs:
        for _, q in subset[ql].iterrows():
            for pl in langs:
                rows.append({'qid': int(q['qid']), 'q_lang': ql, 'p_lang': pl,
                             'question': q['question'], 'options': opts_of(q),
                             'passage': text_by[(pl, q['link'])],
                             'gold': int(q['correct_answer_num']),
                             'instr': instr[ql], 'labels': labels[ql]})
    return rows

def nopassage_rows(subset, langs):
    rows = []
    for ql in langs:
        for _, q in subset[ql].iterrows():
            rows.append({'qid': int(q['qid']), 'q_lang': ql,
                         'question': q['question'], 'options': opts_of(q),
                         'passage': None, 'gold': int(q['correct_answer_num']),
                         'instr': INSTR_NP[ql], 'labels': LABELS[ql]})
    return rows

def shuffled_rows(subset, langs, text_by, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for ql in langs:
        df = subset[ql].reset_index(drop=True)
        perm = rng.permutation(len(df))
        for i, q in df.iterrows():
            rows.append({'qid': int(q['qid']), 'q_lang': ql,
                         'question': q['question'], 'options': opts_of(q),
                         'passage': text_by[(ql, df.loc[perm[i], 'link'])],
                         'gold': int(q['correct_answer_num']),
                         'instr': INSTR[ql], 'labels': LABELS[ql]})
    return rows

def e2e_rows(cfg, key, subset, corpus, langs):
    model = load_embedder(cfg, key)
    X = embed_corpus(cfg, key, model, corpus)
    link_arr = np.array([c['link'] for c in corpus])
    lang_arr = np.array([c['lang'] for c in corpus])
    rows = []
    for ql in langs:
        df = subset[ql]
        Q = embed_queries(cfg, key, model, df['question'].tolist())
        top = np.argsort(-(Q @ X.T), axis=1)[:, 0]
        for i, (_, q) in enumerate(df.iterrows()):
            c = corpus[top[i]]
            rows.append({'qid': int(q['qid']), 'q_lang': ql,
                         'retrieved_gold': bool(link_arr[top[i]] == q['link']),
                         'retrieved_lang': str(lang_arr[top[i]]),
                         'question': q['question'], 'options': opts_of(q),
                         'passage': c['text'], 'gold': int(q['correct_answer_num']),
                         'instr': INSTR[ql], 'labels': LABELS[ql]})
    return rows

def summarize(df, name, results_dir, suffix, cfg):
    groups = ['q_lang'] + (['p_lang'] if 'p_lang' in df.columns else [])
    out = []
    for keys, g in df.groupby(groups):
        keys = keys if isinstance(keys, tuple) else (keys,)
        m, lo, hi = bootstrap_ci(g['correct'].values, cfg['bootstrap_resamples'], cfg['seed'])
        rec = dict(zip(groups, keys))
        rec.update(n=len(g), acc=round(m, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3))
        out.append(rec)
    s = pd.DataFrame(out)
    path = f'{results_dir}/summary_{name}{suffix}.csv'
    s.to_csv(path, index=False)
    print('\n==', name, '==')
    if 'p_lang' in s.columns:
        print(s.pivot_table(index='q_lang', columns='p_lang', values='acc'))
    else:
        print(s.set_index('q_lang')[['n', 'acc', 'ci_lo', 'ci_hi']])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--tasks', default='gold,e2e,nopassage,shuffle,ablation')
    ap.add_argument('--embedder', default=None)
    ap.add_argument('--batch-size', type=int, default=8)
    args = ap.parse_args()

    cfg = load_cfg()
    if args.n:
        cfg['subset_size'] = args.n
    key = args.embedder or cfg['embedder']
    suffix = '_smoke' if args.smoke else (f'_{args.n}' if args.n else '')
    tasks = [t.strip() for t in args.tasks.split(',')]
    os.makedirs(cfg['results_dir'], exist_ok=True)

    subset = build_subset(cfg, smoke=args.smoke)
    corpus = build_corpus(cfg)
    text_by = {(c['lang'], c['link']): c['text'] for c in corpus}
    langs = cfg['langs']
    tok, model = load_generator(cfg)
    lids = get_letter_ids(tok)

    if 'gold' in tasks or 'shuffle' in tasks or 'ablation' in tasks:
        if 'gold' in tasks:
            df = run_rows(tok, model, lids,
                          gold_rows(subset, langs, text_by, INSTR, LABELS), args.batch_size)
            df.to_json(f"{cfg['results_dir']}/gold{suffix}.jsonl", orient='records', lines=True)
            summarize(df, 'gold', cfg['results_dir'], suffix, cfg)
        if 'shuffle' in tasks:
            df = run_rows(tok, model, lids,
                          shuffled_rows(subset, langs, text_by, cfg['seed']), args.batch_size)
            df.to_json(f"{cfg['results_dir']}/shuffle{suffix}.jsonl", orient='records', lines=True)
            summarize(df, 'shuffle', cfg['results_dir'], suffix, cfg)
        if 'ablation' in tasks:
            rows = gold_rows(subset, langs, text_by, {l: INSTR['en'] for l in langs},
                             {l: LABELS['en'] for l in langs})
            df = run_rows(tok, model, lids, rows, args.batch_size)
            df.to_json(f"{cfg['results_dir']}/ablation_en{suffix}.jsonl", orient='records', lines=True)
            summarize(df, 'ablation_en', cfg['results_dir'], suffix, cfg)

    if 'nopassage' in tasks:
        df = run_rows(tok, model, lids, nopassage_rows(subset, langs), args.batch_size)
        df.to_json(f"{cfg['results_dir']}/no_passage{suffix}.jsonl", orient='records', lines=True)
        summarize(df, 'no_passage', cfg['results_dir'], suffix, cfg)

    if 'e2e' in tasks:
        df = run_rows(tok, model, lids,
                      e2e_rows(cfg, key, subset, corpus, langs), args.batch_size)
        df.to_json(f"{cfg['results_dir']}/e2e_{key}{suffix}.jsonl", orient='records', lines=True)
        summarize(df, f'e2e_{key}', cfg['results_dir'], suffix, cfg)
        print('\nretrieval hit rate by question language:')
        print(df.groupby('q_lang')['retrieved_gold'].mean().round(3))

if __name__ == '__main__':
    main()
