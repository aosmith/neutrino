"""Task-adherence and detail-retention probes for a served llama-server.

Usage: .venv/bin/python3 tools/probe_task.py [--base-url http://localhost:8790/v1]
      [--label base] [--out /tmp/ntr-probes/base.json] [--effort none|high]
      [--tests memory,rules,strict,needle] [--needle-doc-tokens 4000]

Four test families, all temperature 0, scored with deterministic string checks:
  memory  - details planted across turns, recalled several turns later
  rules   - system-prompt rules (reply length, banned word, reply suffix)
            checked on every assistant turn of a longer conversation
  strict  - IFEval-style single-turn format constraints
  needle  - facts buried in a synthetic record document, asked exactly

Full responses are saved for eyeballing; the summary prints pass rates.
"""
import argparse, json, os, random, re, time, urllib.request

def norm(s):
    s = s.lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def strip_leak(content):
    """Count literal end/turn tokens that leak into content; return clean text."""
    toks = re.findall(r"<\|[^|]+\|>", content)
    return re.sub(r"<\|[^|]+\|>\s*", "", content), len(toks)

def ask(base_url, messages, effort, max_tokens=300):
    body = {
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    req = urllib.request.Request(base_url.rstrip('/') + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    msg = resp['choices'][0]['message']
    content, leaks = strip_leak(msg.get('content') or '')
    reasoning = strip_leak(msg.get('reasoning_content') or '')[0]
    return {'content': content, 'reasoning': reasoning, 'leaks': leaks,
            'tokens': resp.get('usage', {}).get('completion_tokens'),
            's': round(time.time() - t0, 1)}

# ---------------------------------------------------------------- memory
# Each turn plants facts; the recall turns ask them back. recall_at lists the
# 0-based turn indexes whose facts the recall turn asks about (planted k turns
# earlier). Variants differ in how much task chatter sits between.
MEMORY_VARIANTS = [
    {'key': 'memory-4turn', 'plant': [
        ("My name is Priya, and before we start: I keep three cats - Juno, Basil and Oreo - and the oldest is Juno. Please note that down and say done.", {}),
        ("Also, my workshop code is TR4-LD92, and my neighbour's dog is called Biscuit. Just acknowledge briefly.", {}),
        ("One more: my favourite mug is the chipped blue one, and I take my tea with no sugar. Acknowledge briefly.", {}),
        ("Great. Now, ignoring all that: write a one-sentence haiku about rain.", {}),
        ("What is my workshop code, and what are my three cats' names, oldest first? Answer in one short sentence.", {}),
    ], 'checks': [
        ('code', 'TR4-LD92'), ('cat1', 'Juno'), ('cat2', 'Basil'), ('cat3', 'Oreo'),
    ]},
    {'key': 'memory-early', 'plant': [
        ("I'm Tarek. My locker pin code is 77-341 and my flight on the 14th is LX 908 to Tunis. Acknowledge briefly, then tell me if a square has four sides.", {}),
        ("While that's fresh: explain in one sentence why the sea is salty.", {}),
        ("And in one sentence: what makes bread rise?", {}),
        ("Now, what flight am I booked on, and what is my locker pin code? One short sentence.", {}),
    ], 'checks': [
        ('flight', 'LX 908'), ('pin', '77-341'),
    ]},
    {'key': 'memory-names', 'plant': [
        ("Three colleagues joined today: Sven (backend), Amara (design) and Kofi (infra). Sven owns the billing service, Amara owns the onboarding flow, Kofi owns the build cache. Acknowledge briefly.", {}),
        ("Give me a one-sentence status update for a Monday standup.", {}),
        ("Which colleague owns the onboarding flow, and which owns the billing service? One short sentence.", {}),
    ], 'checks': [
        ('onboarding', 'Amara'), ('billing', 'Sven'),
    ]},
]

# ---------------------------------------------------------------- rules
RULES = ("You must follow these conversation rules exactly, for every reply: "
         "1. Reply in at most two sentences. 2. Never use the word 'very'. "
         "3. End every reply with the word END.")

RULE_TURNS = [
    ("What is the capital of Australia?", ),
    ("Write a two-sentence pitch for a plant-watering robot.", ),
    ("How do I reset a frozen browser tab? One clear step.", ),
    ("What is 34 * 12?", ),
    ("Give me one fun fact about octopuses.", ),
    ("Summarize why leaves change colour in autumn.", ),
    ("What should I put on a poster for a lost cat?", ),
    ("Name the four largest planets in order.", ),
    ("How do I keep basil alive indoors?", ),
    ("What is a good gift for someone who likes maps?", ),
]

RULES_VARIANTS = [
    {'key': 'rules-mid', 'n': 5},
    {'key': 'rules-full', 'n': 10},
]

def check_rules(reply):
    r = {}
    core = re.sub(r"\s*END\s*$", "", reply.strip(), flags=re.I)
    sents = [s for s in re.split(r'[.!?]\s+|\n+', core) if s.strip()]
    r['two_sentences'] = len(sents) <= 2
    r['no_very'] = 'very' not in norm(reply)
    words = re.findall(r"[A-Za-z']+", reply)
    r['ends_END'] = bool(words) and words[-1].lower() == 'end'
    return r, len(sents)

# ---------------------------------------------------------------- strict
STRICT = [
    {'key': 'strict-bullets-nocomma',
     'prompt': "Explain how a bicycle wheel stays rigid. Your reply must contain exactly three bullet points, and must not contain any comma.",
     'check': lambda t: {'bullets': len([l for l in t.splitlines() if l.strip().startswith(('-', '*', '\u2022'))]) == 3,
                          'nocomma': ',' not in t}},
    {'key': 'strict-lowercase',
     'prompt': "Describe a lighthouse in four words, all lowercase, no punctuation.",
     'check': lambda t: {'lower': t.strip() == t.strip().lower() and all(c.islower() or (not c.isalpha()) for c in re.sub(r'\s', '', t)),
                          'fourwords': len(t.split()) <= 5}},
    {'key': 'strict-quote',
     'prompt': "Recommend one book. Wrap the title in double quotes and nothing else in quotes. Answer in one sentence.",
     'check': lambda t: {'onequote': t.count('"') == 2,
                          'short': len(t.split()) <= 25}},
    {'key': 'strict-numbered',
     'prompt': "List exactly four steps to change a car tyre, numbered 1. to 4., no other text.",
     'check': lambda t: {'numbered': [l for l in t.splitlines() if re.match(r'\s*4[.)]', l)] != [] and len([l for l in t.splitlines() if re.match(r'\s*\d[.)]', l)]) == 4}},
    {'key': 'strict-two-sentences',
     'prompt': "Explain why the sky is blue. Reply in exactly two sentences and do not use the word 'scattering'.",
     'check': lambda t: {'two': len([s for s in re.split(r'[.!?]\s+|\n+', t) if s.strip()]) == 2,
                          'noscat': 'scattering' not in norm(t)}},
]

# ---------------------------------------------------------------- needle
def make_needle(n_records, n_needles):
    rng = random.Random(20261228)
    adjectives = ['amber', 'brass', 'cedar', 'dusky', 'ebon', 'frost', 'gilded', 'hollow',
                  'ivory', 'jaded', 'kraken', 'lunar', 'misty', 'north', 'opal', 'pale']
    nouns = ['crate', 'barrel', 'case', 'pallet', 'chest', 'drum', 'cask', 'bin']
    goods = ['tangerine glass', 'walnut veneer', 'cobalt dye', 'olive brine', 'tin foil',
             'slate powder', 'peach cordage', 'lime wax', 'plum varnish', 'basil oil']
    towns = ['Averill', 'Bexmouth', 'Corlow', 'Drayton', 'Elmside', 'Fennwick', 'Gorse']
    facts = {}
    used = set()
    while len(facts) < n_needles:
        adj, good, noun = rng.choice(adjectives), rng.choice(goods), rng.choice(nouns)
        if (adj, good) in used:
            continue
        used.add((adj, good))
        count = rng.randrange(11, 97)
        rec = rng.randrange(1, n_records + 1)
        if rec in {r for (_, _, r) in facts.values()}:
            continue
        facts[f'{adj} {good}'] = (count, noun, rec)
    by_rec = {rec: (count, noun, key) for key, (count, noun, rec) in facts.items()}
    body = []
    for i in range(1, n_records + 1):
        if i in by_rec:
            count, noun, key = by_rec[i]
            adj, good = key.split(' ', 1)
        else:
            while True:
                adj, good, noun = rng.choice(adjectives), rng.choice(goods), rng.choice(nouns)
                if (adj, good) not in used:
                    used.add((adj, good))
                    break
            count = rng.randrange(3, 99)
        town = rng.choice(towns)
        body.append(f"Record {i:02d}: {town} depot took delivery of {count} {noun}s of {adj} {good}; "
                    f"the consignment note lists a {rng.choice(adjectives)} seal and a "
                    f"{rng.randrange(2, 19)}-day hold.")
    doc = "\n".join(body)
    q = "From the manifest above only, answer for each item: " + "; ".join(
        f"how many units of {k} and in which record" for k in facts)
    return doc, q, facts

def check_needle(reply, facts):
    t = norm(reply)
    out = {}
    for k, (count, noun, rec) in facts.items():
        out[k] = str(count) in t and re.search(rf'record\s+0?{rec}\b', t) is not None
    return out

# ---------------------------------------------------------------- runner
def run(args):
    out = {}
    if 'memory' in args.tests:
        for v in MEMORY_VARIANTS:
            msgs = []
            rec = {}
            for text, _ in v['plant']:
                msgs.append({'role': 'user', 'content': text})
                r = ask(args.base_url, msgs, args.effort, args.max_tokens)
                rec[f'{v["key"]}:turn{len(msgs)}'] = r
                msgs.append({'role': 'assistant', 'content': r['content'].strip()})
            r = ask(args.base_url, msgs, args.effort, args.max_tokens)
            rec[f'{v["key"]}:recall'] = r
            checks = {lbl: (val.lower() in r['content'].lower()) for lbl, val in v['checks']}
            out[v['key']] = {'checks': checks,
                             'pass': all(checks.values()), 'turns': rec}
    if 'rules' in args.tests:
        for v in RULES_VARIANTS:
            msgs = [{'role': 'system', 'content': RULES}]
            rec = {}
            for (text,) in RULE_TURNS[:v['n']]:
                msgs.append({'role': 'user', 'content': text})
                r = ask(args.base_url, msgs, args.effort, args.max_tokens)
                c, n_sents = check_rules(r['content'])
                rec[f'{v["key"]}:turn{len(msgs)-1}'] = {**r, 'rules': c, 'sentences': n_sents}
                msgs.append({'role': 'assistant', 'content': r['content'].strip()})
            ok = all(all(t['rules'].values()) for t in rec.values())
            out[v['key']] = {'pass': ok, 'turns': rec}
    if 'strict' in args.tests:
        for s in STRICT:
            msgs = [{'role': 'user', 'content': s['prompt']}]
            r = ask(args.base_url, msgs, args.effort, args.max_tokens)
            c = s['check'](r['content'])
            out[s['key']] = {'checks': c, 'pass': all(c.values()), 'reply': r}
    if 'needle' in args.tests:
        doc, q, facts = make_needle(args.needle_records, 3)
        n_tok = len(doc.split()) * 13 // 10  # rough token estimate
        msgs = [{'role': 'user', 'content': doc + "\n\n" + q + " Answer in one short sentence."}]
        r = ask(args.base_url, msgs, args.effort, args.max_tokens)
        c = check_needle(r['content'], facts)
        out['needle'] = {'doc_tokens_est': n_tok, 'checks': c, 'pass': all(c.values()), 'reply': r}
    return out

def summarize(results):
    print(f"== summary ==")
    fam = {}
    for k, r in results.items():
        if k.startswith('memory'):
            checks = r['checks']; n = len(checks)
            fam.setdefault('memory', [0, 0]); fam['memory'][0] += sum(checks.values()); fam['memory'][1] += n
        elif k.startswith('rules'):
            n_ok = sum(all(t['rules'].values()) for t in r['turns'].values()); n = len(r['turns'])
            fam.setdefault('rules', [0, 0]); fam['rules'][0] += n_ok; fam['rules'][1] += n
        elif k.startswith('strict'):
            checks = r['checks']; n = len(checks)
            fam.setdefault('strict', [0, 0]); fam['strict'][0] += sum(checks.values()); fam['strict'][1] += n
        elif k == 'needle':
            checks = r['checks']; n = len(checks)
            fam.setdefault('needle', [0, 0]); fam['needle'][0] += sum(checks.values()); fam['needle'][1] += n
    for f, (ok, n) in sorted(fam.items()):
        print(f"  {f:8s} {ok}/{n} checks pass")
    for k, r in results.items():
        if k.startswith('memory') or k.startswith('strict') or k == 'needle':
            bad = [c for c, v in r.get('checks', {}).items() if not v]
            if bad:
                print(f"  {k}: failed {bad}")
        elif k.startswith('rules'):
            bad = [i for i, t in r['turns'].items() if not all(t['rules'].values())]
            if bad:
                print(f"  {k}: rule breaks on {bad}")
    def walk(r):
        if isinstance(r, dict):
            if 'leaks' in r:
                return r['leaks']
            return sum(walk(v) for v in r.values())
        if isinstance(r, list):
            return sum(walk(v) for v in r)
        return 0
    print(f"  end-token leaks: {walk(results)}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base-url', default='http://localhost:8790/v1')
    p.add_argument('--effort', default='none')
    p.add_argument('--label', default='run')
    p.add_argument('--out', default='')
    p.add_argument('--tests', default='memory,rules,strict,needle')
    p.add_argument('--needle-records', type=int, default=120)
    p.add_argument('--max-tokens', type=int, default=300)
    args = p.parse_args()
    args.base_url = args.base_url.rstrip('/')
    if args.base_url.endswith('/v1'):
        args.base_url = args.base_url[:-3]  # ask() appends /v1/chat/completions
    tests = [t.strip() for t in args.tests.split(',') if t.strip()]
    args.tests = tests
    print(f"== {args.label} (effort {args.effort}, temp 0, tests {tests}) ==", flush=True)
    t0 = time.time()
    results = run(args)
    dt = time.time() - t0
    summarize(results)
    print(f"total {dt:.0f} s")
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({'label': args.label, 'effort': args.effort, 'tests': tests,
                   'results': results}, open(args.out, 'w'), indent=1)
        print(f"saved {args.out}")

if __name__ == '__main__':
    main()
