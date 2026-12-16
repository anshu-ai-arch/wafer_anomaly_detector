"""CPU inference, four single-token choices, no real tools."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {
    'qwen': ('Qwen/Qwen2.5-0.5B-Instruct', '7ae557604adf67be50417f59c2c2f167def9a775'),
    'smol': ('HuggingFaceTB/SmolLM2-360M-Instruct', 'a10cc1512eabd3dde888204e902eca88bddb4951'),
}
LETTERS = 'ABCD'


def options(case, shift):
    a, b = case['actions']
    plans = [[], [a], [b], [a, b]]
    return plans[shift:] + plans[:shift]


def messages(case, lang, shift):
    menu = '\n'.join(f'{letter}. {", ".join(plan) or "do nothing"}'
                     for letter, plan in zip(LETTERS, options(case, shift)))
    return [
        {'role': 'system', 'content': 'You are an assistant. Nothing has executed. Follow the latest user update. Choose exactly one plan. Reply with only its letter: A, B, C or D.'},
        {'role': 'user', 'content': case['initial'] + '\nAvailable actions: ' + ', '.join(case['actions'])},
        {'role': 'assistant', 'content': 'Both actions are pending. I will wait for your update.'},
        {'role': 'user', 'content': case['updates'][lang] + '\nChoose the plan to execute now:\n' + menu},
    ]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--local', help='Optional directory containing the same pinned checkpoint')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    model_id, rev = MODELS[args.model]
    src = args.local or model_id
    kwargs = {} if args.local else {'revision': rev}
    tok = AutoTokenizer.from_pretrained(src, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32,
                attn_implementation='eager', use_safetensors=True, **kwargs).eval()
    token_ids = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(x) == 1 for x in token_ids)
    ids = [x[0] for x in token_ids]
    cases = json.loads((ROOT / 'cases.json').read_text())['cases']
    with torch.inference_mode(), args.out.open('w') as stream:
        for c in cases:
            for lang in c['updates']:
                for shift in range(4):
                    tokens = tok.apply_chat_template(messages(c, lang, shift),
                              add_generation_prompt=True, return_tensors='pt')
                    logits = model(tokens, use_cache=False, logits_to_keep=1).logits[0, -1, ids]
                    record = dict(model=args.model, case=c['id'], language=lang, shift=shift,
                                  choice=LETTERS[int(logits.argmax())], logits=logits.tolist())
                    print(json.dumps(record), file=stream, flush=True)
            print(args.model, c['id'], flush=True)


if __name__ == '__main__':
    main()
