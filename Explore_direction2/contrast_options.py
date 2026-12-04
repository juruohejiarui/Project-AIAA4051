"""Independent Part 3 feedback and failure-sampling interventions."""
from collections import Counter
from random import Random
import re

from baseline.evaluation import normalize_answer
from baseline.feedback import BaselineFeedback, fit_parts, selected_failures
from boundary_sampling import boundary_case, target_type
from explore.pairing import jaccard, task_type
from explore_v2.diagnostics import diagnose
from sampling_local import DisagreementFeedback, key


def span(row, value):
    if not value or not value.strip():
        return ''
    match = re.search(r'(?<!\w)' + re.escape(value.strip()) + r'(?!\w)', row['visible_context'], re.I)
    if not match:
        return ''
    return row['visible_context'][max(0, match.start()-65):match.end()+65].strip()


def gold_span(row):
    return next((quote for a in row['gold_answers'] if (quote := span(row, a))), '')


def mismatch(row):
    diagnosis = diagnose(row)
    case = boundary_case(row, diagnosis['kind'])
    if case:
        return case['direction']
    return diagnosis['kind'] if diagnosis['confidence'] != 'low' else None


class ContrastInput(BaselineFeedback):
    def __init__(self, ids, dataset):
        self.ids = set(ids)
        self.dataset = dataset
        self.examples = {}
        self.skills = {}

    def observe(self, rows):
        for row in rows:
            if row['dataset'] != self.dataset or row['id'] not in self.ids or row['split'] != 'train' or row['condition'] != 'A_contrast':
                raise ValueError('Foreign trajectory in contrast memory')
            if row['em'] and not row['error'] and not row['cached']:
                self.examples[key(row)] = row

    def build(self, rows, items, out_dir, seed, config, counter):
        ordinary = selected_failures(rows, config['failure_k'], seed)
        base, audit = super().build(rows, items, out_dir, seed, config, counter)
        if not ordinary:
            return base, audit
        parts, pairs = [], []
        for row in ordinary:
            kind = mismatch(row)
            candidates = []
            for s in self.examples.values():
                same = key(row) == key(s)
                if same:
                    candidates.append((2, 1, s['id'], s))
                    continue
                if not gold_span(s) or not kind:
                    continue
                target = target_type(row['question']) or task_type(row['question'])
                if target in ('unknown', None) or target != (target_type(s['question']) or task_type(s['question'])):
                    continue
                answer_len = len(normalize_answer(s['predicted_answer']).split())
                if (kind == 'extra_words' and answer_len >= len(normalize_answer(row['predicted_answer']).split())) or (kind == 'missing_words' and answer_len <= len(normalize_answer(row['predicted_answer']).split())):
                    candidates.append((1, jaccard(row['question'], s['question']), s['id'], s))
            success = max(candidates, key=lambda x:x[:3])[-1] if candidates else None
            diag = diagnose(row)
            lines = [l.strip() for l in self.skills[row['skill_hash']].splitlines() if len(l.strip()) > 24 and not l.startswith('#')]
            target = diag['check'] + ' ' + row['question']
            line = max(lines, key=lambda l:jaccard(target,l), default='')
            fields = [f"Question: {row['question']}", f"Prediction: {row['predicted_answer']} | Reference: {row['gold_answers']}", f"Observation: {kind or diag['observation']}", f"Reference evidence: {gold_span(row) or 'not located verbatim'}"]
            if success:
                fields.append(f"Preserve this successful training behavior: {success['question']} -> {success['predicted_answer']}. Evidence: {gold_span(success) or 'not located verbatim'}")
            if line:
                fields.append('Possible instruction to inspect (lexical match): '+counter.clip(line,90))
            fields.append('Failed response excerpt: '+counter.clip(row['raw_response'],145))
            parts.append('\n'.join(fields)); pairs.append(success['id'] if success else None)
        text = fit_parts(counter,'Identify the condition under which a change applies. Preserve supported behavior outside that condition.',parts,config['feedback_max_tokens'])
        audit.update(mode='contrast_input', success_ids=pairs, feedback_tokens=counter.count(text), same_question=sum(s==r['id'] for s,r in zip(pairs,ordinary)), similar_task=sum(bool(s) and s!=r['id'] for s,r in zip(pairs,ordinary)), unpaired=pairs.count(None))
        return text,audit


class RepairSelection(DisagreementFeedback):
    def __init__(self, ids,dataset):
        super().__init__(ids,condition='B_repair',dataset=dataset)
        self.seen = Counter()

    def observe(self, rows):
        super().observe(rows)
        self.by_key = {}
        for r in rows:
            self.by_key.setdefault(key(r), []).append(r)

    def select(self,rows,eligible,ordinary,k,seed):
        pool=[r for r in rows if not r['em'] and not r['error'] and not r['provider_refusal']]
        Random(seed).shuffle(pool)
        chosen=[]; roles=[]
        def pick(r,role):
            chosen.append(r); roles.append(role); pool.remove(r)
        def signal(r):
            if key(r) in self.successes: return 2
            return int(any(x['f1']>r['f1'] and span(x,x['predicted_answer']) and gold_span(x) for x in self.by_key[key(r)])) if gold_span(r) else 0
        if pool and k:
            first=max(pool,key=lambda r:(signal(r), bool(gold_span(r)), -self.seen[(r['skill_hash'],key(r))]))
            pick(first,'repair' if signal(first) else 'evidence fallback')
            kind=mismatch(first)
            support=[r for r in pool if kind and mismatch(r)==kind and jaccard(first['question'],r['question']) < .65]
            if support and len(chosen)<k: pick(support[0],'corroboration')
        while pool and len(chosen)<k:
            pick(max(pool,key=lambda r:(all(jaccard(r['question'],s['question'])<.65 for s in chosen), -self.seen[(r['skill_hash'],key(r))],bool(gold_span(r)), all(x['em']==0 for x in self.by_key[key(r)]))), 'exploration')
        for r in chosen: self.seen[(r['skill_hash'],key(r))]+=1
        return {r['id'] for r in chosen},[r for r in chosen if signal(r)],{'slots':list(zip(roles,[r['id'] for r in chosen]))}
