import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

INSTR = {
    'en': 'Read the passage and answer the question. Reply with only the letter of the correct option (A, B, C or D).',
    'fr': "Lisez l'extrait et répondez à la question. Répondez uniquement par la lettre de la bonne option (A, B, C ou D).",
    'ar': 'اقرأ الفقرة وأجب عن السؤال. أجب بحرف الخيار الصحيح فقط (A أو B أو C أو D).',
}
LABELS = {'en': ('Passage', 'Question', 'Answer'),
          'fr': ('Extrait', 'Question', 'Réponse'),
          'ar': ('الفقرة', 'السؤال', 'الإجابة')}

def load_generator(cfg):
    tok = AutoTokenizer.from_pretrained(cfg['gen_model'])
    model = AutoModelForCausalLM.from_pretrained(
        cfg['gen_model'], dtype=torch.float16).to('cuda').eval()
    letter_ids = [tok.encode(x, add_special_tokens=False)[0] for x in 'ABCD']
    return tok, model, letter_ids

def build_prompt(tok, passage, question, options, instr_lang):
    p, q, a = LABELS[instr_lang]
    opts = '\n'.join(f'{l}. {o}' for l, o in zip('ABCD', options))
    user = f'{INSTR[instr_lang]}\n\n{p}: {passage}\n\n{q}: {question}\n{opts}'
    msgs = [{'role': 'user', 'content': user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text + f'{a}: '

@torch.no_grad()
def score(tok, model, letter_ids, passage, question, options, instr_lang):
    text = build_prompt(tok, passage, question, options, instr_lang)
    enc = tok(text, return_tensors='pt').to('cuda')
    logits = model(**enc).logits[0, -1, letter_ids].float()
    return int(logits.argmax()), logits.cpu().tolist()
