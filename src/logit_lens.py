import argparse, os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.data import load_cfg

def load_model(cfg, model_name=None):
    name = model_name or cfg.get('part2_model', 'bigscience/bloom-560m')
    tok = AutoTokenizer.from_pretrained(name)
    use_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        device_map='cuda' if use_cuda else 'cpu')
    model.eval()
    return tok, model

def final_norm_and_head(model):
    if hasattr(model, 'transformer') and hasattr(model.transformer, 'ln_f'):
        return model.transformer.ln_f, model.lm_head
    if hasattr(model, 'model') and hasattr(model.model, 'norm'):
        return model.model.norm, model.lm_head
    raise ValueError('Unknown architecture; add its final norm and lm_head here.')

def first_token_id(tok, text):
    ids = tok.encode(' ' + text, add_special_tokens=False)
    if not ids:
        ids = tok.encode(text, add_special_tokens=False)
    return ids[0]

def script_of(token):
    for ch in token:
        o = ord(ch)
        if 0x0600 <= o <= 0x06FF:
            return 'ar'
        if ch.isalpha() and o < 0x250:
            return 'latin'
    return 'other'

@torch.no_grad()
def analyse_prompt(tok, model, ln_f, lm_head, row):
    device = next(model.parameters()).device
    enc = tok(row['prompt'], return_tensors='pt').to(device)
    out = model(**enc, output_hidden_states=True)
    t_id = first_token_id(tok, row['answer_target_lang'])
    e_id = first_token_id(tok, row['answer_en'])
    rows = []
    for layer, h in enumerate(out.hidden_states):
        last = h[:, -1, :].to(ln_f.weight.dtype)
        if layer < len(out.hidden_states) - 1:
            last = ln_f(last)
        logits = lm_head(last)[0].float()
        probs = torch.softmax(logits, dim=-1)
        p_t = probs[t_id].item()
        p_e = probs[e_id].item()
        rank_t = int((probs > p_t).sum().item()) + 1
        rank_e = int((probs > p_e).sum().item()) + 1
        top_id = int(probs.argmax().item())
        top_tok = tok.decode([top_id]).strip()
        rows.append({
            'id': int(row['id']), 'lang': row['lang'], 'layer': layer,
            'p_target': p_t, 'rank_target': rank_t,
            'p_en': p_e, 'rank_en': rank_e,
            'top1_token': top_tok, 'top1_script': script_of(top_tok),
        })
    correct = rows[-1]['rank_target'] == 1
    for r in rows:
        r['final_correct'] = correct
    return rows

def summarise(raw, results_dir, suffix):
    final = raw.groupby(['id', 'lang'])['final_correct'].first().reset_index()
    counts = final.groupby('lang')['final_correct'].agg(['sum', 'count']).reset_index()
    counts.columns = ['lang', 'correct', 'total']
    counts['accuracy'] = (counts['correct'] / counts['total']).round(3)
    counts.to_csv(f'{results_dir}/logit_lens_final_accuracy{suffix}.csv', index=False)

    ok = raw.merge(final[final.final_correct][['id', 'lang']], on=['id', 'lang'])
    ok['en_share'] = ok['p_en'] / (ok['p_en'] + ok['p_target'] + 1e-12)
    means = ok.groupby(['lang', 'layer'])[['p_target', 'en_share']].mean().reset_index()
    means.to_csv(f'{results_dir}/logit_lens_layer_means{suffix}.csv', index=False)

    hit = ok[ok['rank_target'] == 1].groupby(['id', 'lang'])['layer'].min().reset_index()
    hit.columns = ['id', 'lang', 'first_top1_layer']
    hit.to_csv(f'{results_dir}/logit_lens_first_top1{suffix}.csv', index=False)
    first = hit.groupby('lang')['first_top1_layer'].agg(['count', 'median', 'min']).reset_index()

    plt.figure(figsize=(7, 4.5))
    for lang in ['ar', 'fr', 'en']:
        d = means[means.lang == lang]
        if len(d):
            plt.plot(d.layer, d.p_target, marker='o', markersize=2, label=lang)
    plt.xlabel('Layer (0 = embeddings)')
    plt.ylabel('Mean probability of correct token')
    plt.title('Plot 1: correct-answer probability by layer')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{results_dir}/plot1_p_target_by_layer{suffix}.png', dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for lang in ['ar', 'fr']:
        d = means[means.lang == lang]
        if len(d):
            plt.plot(d.layer, d.en_share, marker='o', markersize=2, label=f'prompt {lang}')
    plt.xlabel('Layer (0 = embeddings)')
    plt.ylabel('English share of target+English mass')
    plt.title('Plot 2: English-token share in ar/fr prompts')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{results_dir}/plot2_en_share{suffix}.png', dpi=150)
    plt.close()

    print('\nFinal-layer first-token accuracy:')
    print(counts.to_string(index=False))
    print('\nFirst layer where correct token is top-1 (correct prompts only):')
    print(first.to_string(index=False))
    return counts, first

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--model', default=None)
    args = ap.parse_args()
    cfg = load_cfg()
    suffix = '_smoke' if args.smoke else ''
    df = pd.read_csv(cfg.get('cloze_path', 'data/cloze.csv'))
    if args.smoke:
        keep = sorted(df['id'].unique())[:5]
        df = df[df['id'].isin(keep)]
    print(f'{len(df)} prompts across {df.lang.nunique()} languages')

    tok, model = load_model(cfg, args.model)
    ln_f, lm_head = final_norm_and_head(model)
    rows = []
    for i, r in df.iterrows():
        rows += analyse_prompt(tok, model, ln_f, lm_head, r)
        if (i + 1) % 15 == 0:
            print(f'  {i + 1}/{len(df)}')

    raw = pd.DataFrame(rows)
    os.makedirs(cfg['results_dir'], exist_ok=True)
    raw.to_csv(f"{cfg['results_dir']}/logit_lens_raw{suffix}.csv", index=False)
    summarise(raw, cfg['results_dir'], suffix)
    print('saved', f"{cfg['results_dir']}/logit_lens_raw{suffix}.csv")

if __name__ == '__main__':
    main()
