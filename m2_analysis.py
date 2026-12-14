"""FinAgent M2: select a small fixed cohort and analyze saved logs. No LLM calls."""
import argparse, csv, json, math, random, re, statistics
from pathlib import Path

LEVELS = ['clean', 'subtle', 'moderate', 'extreme']
LABELS = ['Clean', '+1%', '+10%', '10×']
GROUPS = ['easy', 'medium', 'hard']
MODEL = 'gemini-3.5-flash-lite'


def load(path):
    return json.loads(Path(path).read_text())


def select(args):
    records = load(args.data)
    by_id = {}
    for r in records:
        by_id.setdefault(r['id'], {})[r['severity']] = r
    rng = random.Random(42)
    chosen = []
    for group in GROUPS:
        ids = sorted(k for k, v in by_id.items() if all(s in v for s in LEVELS)
                     and v['clean']['complexity'] == group)
        rng.shuffle(ids)
        if len(ids) < args.per_group:
            raise SystemExit(f'Only {len(ids)} eligible {group} questions; reduce --per-group.')
        chosen.extend(ids[:args.per_group])
    subset = [by_id[k][s] for k in chosen for s in LEVELS]
    p = Path(args.subset); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(subset, indent=2))
    print(f'Wrote {len(chosen)} unique questions / {len(subset)} records to {p}')
    print('IDs:', *chosen, sep='\n')
    print('Selection uses dataset complexity only, not agent performance.')


def number(v):
    if isinstance(v, bool) or v is None: return None
    try:
        n = float(str(v).replace(',', ''))
        return n if math.isfinite(n) else None
    except (ValueError, TypeError): return None


def score(r, ref, tol=0.01):
    """1% relative tolerance (absolute floor 1e-6); explicit percent labels only."""
    if r.get('error') is not None: return False
    a = number(r.get('answer_normalized')); g = number(ref.get('gold_numeric_answer'))
    if a is None or g is None: return False
    # If the displayed gold answer is explicitly a percentage, determine the
    # dataset's numeric scale from that display, retaining exe_ans precision.
    text = str(ref.get('gold_answer', '')).strip()
    match = re.fullmatch(r'\s*([+-]?[\d,]+(?:\.\d+)?)\s*%\s*', text)
    if match:
        display = number(match.group(1))
        if display is not None and abs(g-display) < abs(g*100-display):
            g /= 100
    return math.isclose(a, g, rel_tol=0, abs_tol=max(1e-6, abs(g)*tol))


def read_rows(path, sys, model, backend):
    p = Path(path)
    if not p.exists():
        print(f'{sys}: no log at {p}; comparisons involving it will be pending.'); return {}
    out = {}
    for i, line in enumerate(p.read_text().splitlines(), 1):
        if not line.strip(): continue
        r = json.loads(line)
        if r.get('system') != sys or r.get('model') != model or r.get('backend') != backend:
            raise SystemExit(f'{p}:{i}: wrong system/model/backend; do not mix runs.')
        out[(r['id'], r['severity'])] = r  # latest attempt only
    print(f'{sys}: {len(out)} distinct logged records')
    return out


def report(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    refs = {(r['id'], r['severity']): r for r in load(args.data)}
    subset = {(r['id'], r['severity']): r for r in load(args.subset)}
    ids = sorted({k[0] for k in subset})
    for key, ref in subset.items():
        if refs.get(key) != ref: raise SystemExit('Subset does not match original dataset.')
    logs = {s: read_rows(getattr(args,s.lower()), s, args.model, args.backend) for s in 'ABC'}
    for s, rows in logs.items():
        for key, r in rows.items():
            if key not in refs: raise SystemExit(f'{s}: unknown dataset record {key}')
            ref = refs[key]
            for field in ('question','gold_numeric_answer','corruption_metadata'):
                if r.get(field) != ref.get(field): raise SystemExit(f'{s}: {key} {field} differs from dataset.')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stats = []
    def summarize(label, sys, severity, keys, expected):
        rows = [logs[sys][k] for k in keys]
        n = len(rows)
        def mean(fn):
            values = [v for r in rows if (v:=fn(r)) is not None]
            return round(statistics.mean(values), 3) if values else None
        def tokens(r):
            u=r.get('usage') or {}; a=number(u.get('input_tokens')); b=number(u.get('output_tokens'))
            return a+b if a is not None and b is not None else None
        correct=sum(score(r,refs[k]) for k,r in zip(keys,rows))
        strict=sum(score(r,refs[k],0) for k,r in zip(keys,rows))
        detected=sum(r.get('injected_error_detected') is True for r in rows) if sys=='C' and severity!='clean' else None
        result=dict(cohort=label,system=sys,severity=severity,n=n,expected=expected,correct=correct,
                    accuracy_pct=round(100*correct/n,2) if n else None,strict_correct=strict,
                    strict_accuracy_pct=round(100*strict/n,2) if n else None,
                    execution_errors=sum(r.get('error') is not None for r in rows),
                    detected=detected,detection_pct=round(100*detected/n,2) if n and detected is not None else None,
                    mean_latency_s=mean(lambda r:number(r.get('latency_s'))),mean_tokens=mean(tokens),
                    mean_llm_calls=mean(lambda r:number(r.get('llm_calls'))),
                    mean_tool_calls=mean(lambda r:number(r.get('num_tool_calls'))))
        stats.append(result); return result
    # Clean comparison on common logged IDs; failures count as incorrect.
    clean_keys=[(i,'clean') for i in ids if all((i,'clean') in logs[s] for s in 'ABC')]
    clean=[summarize('matched_clean',s,'clean',clean_keys,len(ids)) for s in 'ABC']
    # Use the same IDs across every B/C severity, avoiding shifting denominators.
    bc_ids=[i for i in ids if all((i,v) in logs[s] for s in 'BC' for v in LEVELS)]
    bc={s:[summarize('matched_severity',s,v,[(i,v) for i in bc_ids],len(ids)) for v in LEVELS] for s in 'BC'}
    cfull=[summarize('all_C_logged','C',v,sorted(k for k in logs['C'] if k[1]==v),sum(k[1]==v for k in refs)) for v in LEVELS]
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/name,dpi=300,bbox_inches='tight'); plt.close(fig)
    def pending(ax,msg):
        ax.text(.5,.5,msg,ha='center',va='center',transform=ax.transAxes,wrap=True); ax.set_axis_off()
    fig,ax=plt.subplots(figsize=(7,4))
    if clean_keys:
        vals=[r['accuracy_pct'] for r in clean]; bars=ax.bar(list('ABC'),vals)
        ax.bar_label(bars,labels=[f"{r['correct']}/{r['n']}" for r in clean],padding=3)
        ax.set(ylim=(0,112),ylabel='Accuracy (%)',xlabel='System',title=f'Clean evidence • {len(clean_keys)} matched questions')
        ax.set_yticks(range(0,101,20))
    else: pending(ax,'Pending: no common clean records for A, B and C.')
    save(fig,'clean_accuracy.png')
    fig,ax=plt.subplots(figsize=(7,4))
    if bc_ids:
        for s in 'BC': ax.plot(LABELS,[r['accuracy_pct'] for r in bc[s]],marker='o',label=f'System {s}')
        ax.set(ylim=(-3,105),ylabel='Accuracy (%)',xlabel='Injected severity',title=f'Accuracy vs severity • {len(bc_ids)} matched questions per level'); ax.legend()
    else: pending(ax,'Pending: no B/C questions with all four logged conditions.')
    save(fig,'accuracy_vs_severity.png')
    fig,ax=plt.subplots(figsize=(7,4))
    for field,label in [('accuracy_pct','Answer accuracy (1% tolerance)'),('strict_accuracy_pct','Near-exact answer accuracy'),('detection_pct','Injected error detected')]:
        ax.plot(LABELS,[float('nan') if r[field] is None else r[field] for r in cfull],marker='o',label=label)
    ax.set(ylim=(-3,105),ylabel='Rate (%)',xlabel='Injected severity',title='System C • all logged records'); ax.set_xticks(range(4),[f'{l}\n(n={r["n"]}/{r["expected"]})' for l,r in zip(LABELS,cfull)]); ax.legend(fontsize=8)
    save(fig,'agent_c_results.png')
    fig,ax=plt.subplots(figsize=(7,4))
    if clean_keys and all(r['mean_tokens'] is not None for r in clean):
        bars=ax.bar(list('ABC'),[r['mean_tokens'] for r in clean]); ax.bar_label(bars,fmt='%.0f',padding=3); ax.set(ylabel='Mean input + output tokens',xlabel='System',title=f'Clean evidence • {len(clean_keys)} matched questions'); ax.margins(y=.2)
    else: pending(ax,'Pending: common clean token measurements not available.')
    save(fig,'token_comparison.png')
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0])); w.writeheader(); w.writerows(stats)
    notes=[f'Model: {args.model} | backend: {args.backend}',f'Planned matched questions: {len(ids)}',f'Common clean A/B/C: {len(clean_keys)}; complete B/C severity cohort: {len(bc_ids)}',
           'Accuracy: absolute difference <= max(1e-6, 1% of reference magnitude); near-exact uses 1e-6. Percent scale resolved only from explicit gold % display; inspect ambiguous units/rounding manually.',
           'Logged execution errors count as incorrect; missing records are not scored. C detection denominator includes all logged corrupted records, including errors. C full cohorts may have different coverage by severity.',
           'Means use available logged measurements; inspect missing measurements. Dollar cost omitted because backend reports free-tier zero. No API calls made.',
           'Check run config.json for matching settings and code revisions; this script validates row model/backend and reference metadata, not all configuration settings.']
    for r in stats:
        notes.append(f"{r['cohort']} {r['system']} {r['severity']}: {r['correct']}/{r['n']} correct (expected {r['expected']}), near-exact {r['strict_correct']}/{r['n']}, detected={r['detected']}, errors={r['execution_errors']}, tokens={r['mean_tokens']}, latency={r['mean_latency_s']}s, calls={r['mean_llm_calls']}")
    (out/'summary.txt').write_text('\n'.join(notes)+'\n'); print('\n'.join(notes)); print('Saved charts and metrics to',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['select','report'])
    p.add_argument('--data',default='data/processed/experiment_data.json'); p.add_argument('--subset',default='data/processed/m2_matched.json'); p.add_argument('--per-group',type=int,default=2)
    p.add_argument('--a',default='results/m2_a/results.jsonl'); p.add_argument('--b',default='results/m2_b/results.jsonl'); p.add_argument('--c',default='results/pilot_c_gemini/results.jsonl'); p.add_argument('--out',default='results/m2_figures'); p.add_argument('--model',default=MODEL); p.add_argument('--backend',default='gemini')
    args=p.parse_args(); (select if args.action=='select' else report)(args)
