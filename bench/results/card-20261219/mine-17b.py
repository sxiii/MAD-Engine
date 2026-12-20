import json, collections

D = '/home/sn/card-20261219'

def tokens(arm):
    out = {}
    for line in open(f'{D}/p4b-{arm}.tokens.jsonl'):
        r = json.loads(line)
        if r['prompt_n'] == 407:
            out[r['seed']] = r['ids']
    return out

def rounds(arm):
    out = collections.defaultdict(list)
    for line in open(f'{D}/p4b-{arm}.rounds.jsonl'):
        r = json.loads(line)
        if r['prompt_n'] == 407:
            out[r['seed']].append(r)
    for s in out: out[s].sort(key=lambda r: r['pos'])
    return out

ct, tt = tokens('chain'), tokens('tree')
cr, tr = rounds('chain'), rounds('tree')

for seed in (1, 2):
    a, b = ct[seed], tt[seed]
    n = min(len(a), len(b))
    i = next((k for k in range(n) if a[k] != b[k]), None)
    print(f'== seed {seed}: chain {len(a)} tok, tree {len(b)} tok; first diff answer idx {i} (pos {407+i if i is not None else "-"})')
    if i is not None:
        print('   chain around:', a[max(0,i-3):i+4])
        print('   tree  around:', b[max(0,i-3):i+4])

    print(f'-- rounds seed {seed} (pos | arm: tree drafted/acc verdict rej1 rej2 alt1 mg0/mg1) --')
    ci = {r['pos']: r for r in cr[seed]}
    for rt in tr[seed]:
        rc = ci.get(rt['pos'])
        def fmt(r):
            if r is None: return '----'
            m = r['margins']
            mg = f'{m[0]:.2f}' + (f'/{m[-1]:.2f}' if len(m) > 1 else '')
            v = 'TREE' if r['tree'] else '    '
            return f"{v} d{r['drafted']} v{r['verified']} a{r['accepted']} j1={r['rej1']} j2={r['rej2']} alt1={r['alt1']} mg {mg}"
        flag = ''
        if rc is not None:
            # same tokens produced? accepted counts should agree given same pos & produced stream
            if rc['accepted'] != rt['accepted'] or rc['alt1'] != rt['alt1'] or rc['rej1'] != rt['rej1']:
                flag = '   <<< MISMATCH'
        print(f"  {rt['pos']:4d}  C: {fmt(rc)}")
        print(f"        T: {fmt(rt)}{flag}")