import json,zipfile,math,re,collections,statistics as st,csv,sys
from pathlib import Path
Z=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data/zipfile.zip')
OUT=Path(__file__).parent
z=zipfile.ZipFile(Z)
def load(n):
 b=z.read('zipfile/'+n); return [json.loads(l) for l in b.splitlines() if l.strip()] if n.endswith('jsonl') else json.loads(b)
def num(v):
 if v is None or isinstance(v,bool):return None
 try:
  n=float(str(v).replace(',',''));return n if math.isfinite(n) else None
 except (ValueError,TypeError):return None
def score(r,tol=.01):
 if r.get('error') is not None:return False
 a=num(r.get('answer_normalized'));g=num(r.get('gold_numeric_answer'))
 if a is None or g is None:return False
 m=re.fullmatch(r'\s*([+-]?[\d,]+(?:\.\d+)?)\s*%\s*',str(r.get('gold_answer','')).strip())
 if m:
  d=num(m.group(1))
  if d is not None and abs(g-d)<abs(g*100-d):g/=100
 return math.isclose(a,g,rel_tol=0,abs_tol=max(1e-6,abs(g)*tol))
levels=['clean','subtle','moderate','extreme']; cohorts=['m2','m3-batch1','m3-batch2']; data=load('m3_experiment_data.json'); q=load('m3_questions.json'); refs={(r['id'],r['severity']):r for r in data}; qs={r['id']:r for r in q}; rows=[]; ids={}
for c in cohorts:
 logs={}
 for s in 'ABC':
  f=f'results-{("c" if s=="C" else "agent-"+s.lower())}-{c}.jsonl'; raw=load(f); logs[s]={(r['id'],r['severity']):r for r in raw}; assert len(raw)==len(logs[s])==(30 if s=='A' else 120)
  for r in raw:
   assert r['system']==s and r['backend']=='gemini' and r['model']=='gemini-3.5-flash-lite';r['cohort']=c;r['correct']=score(r);r['strict_correct']=score(r,0);rows.append(r)
 ids[c]={i for i,t in logs['A']}; assert len(ids[c])==30
 assert set(logs['A'])=={(i,'clean') for i in ids[c]};assert set(logs['B'])==set(logs['C'])=={(i,t) for i in ids[c] for t in levels}
 for k,r in logs['B'].items():
  sources=[r,logs['C'][k]]+([logs['A'][k]] if k[1]=='clean' else [])+([refs[k]] if c!='m2' else [])
  for field in ['question','complexity','num_operations','gold_answer','gold_numeric_answer','corruption_metadata']:
   assert all(x[field]==r[field] for x in sources),(c,k,field)
 if c!='m2':assert ids[c]=={i for i,x in qs.items() if x['batch']==int(c[-1])}
 print(c,collections.Counter(logs['A'][i,'clean']['complexity'] for i in ids[c]))
assert len(set.union(*ids.values()))==90
assert len(refs)==240 and len(qs)==60
print('Validated',len(rows),'rows; 90 distinct IDs')
def summary(rr):
 n=len(rr); ok=sum(r['correct'] for r in rr); errors=sum(r['error'] is not None for r in rr); api=sum(r['error'] is not None and r['error']!='max_turns' for r in rr); det=sum(r.get('injected_error_detected') is True for r in rr)
 return dict(n=n,correct=ok,accuracy=100*ok/n,strict=sum(r['strict_correct'] for r in rr),errors=errors,api_errors=api,max_turns=errors-api,detected=det,detected_correct=sum(r['correct'] and r.get('injected_error_detected') is True for r in rr),mean_tokens=st.mean(r['usage']['input_tokens']+r['usage']['output_tokens'] for r in rr if 'input_tokens' in r['usage'] and 'output_tokens' in r['usage']),mean_latency_s=st.mean(r['latency_s'] for r in rr),mean_llm_calls=st.mean(r['llm_calls'] for r in rr))
metrics=[]
for c in cohorts+['m3','all']:
 for s in 'ABC':
  for t in levels+['corrupted','all']:
   rr=[r for r in rows if r['system']==s and (c=='all' or c==r['cohort'] or c=='m3' and r['cohort']!='m2') and (t==r['severity'] or t=='all' or t=='corrupted' and r['severity']!='clean')]
   if rr:metrics.append(dict(cohort=c,system=s,severity=t,**summary(rr)))
for m in metrics:
 if m['cohort'] in ['m2','m3','all'] and m['severity']!='all': print(m['cohort'],m['system'],m['severity'],f"{m['correct']}/{m['n']} {m['accuracy']:.1f}%",'err',m['errors'],'det',m['detected'],'det&correct',m['detected_correct'],'lat',round(m['mean_latency_s'],1),'tokens',round(m['mean_tokens']),'calls',round(m['mean_llm_calls'],1))
def write(name,rr):
 with (OUT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
write('summary_metrics.csv',metrics)
complexity=[]
for c in ['all','m3']:
 for s in 'ABC':
  for t in ['clean','corrupted']:
   for g in ['easy','medium','hard']:
    rr=[r for r in rows if r['system']==s and (c=='all' or r['cohort']!='m2') and (r['severity']=='clean')==(t=='clean') and r['complexity']==g]
    if rr:complexity.append(dict(cohort=c,system=s,severity=t,complexity=g,**summary(rr)))
write('complexity_metrics.csv',complexity)
for x in complexity:print('complexity',x['cohort'],x['system'],x['severity'],x['complexity'],x['correct'],x['n'])
print('corruption metadata example',next(r['corruption_metadata'] for r in rows if r['severity']=='moderate'))
print('detection counts',collections.Counter((r['cohort'],r['severity'],r.get('injected_error_detected')) for r in rows if r['system']=='C'))
# numeric literal classification after matching verification; conservative exact equality, flag ambiguity
from decimal import Decimal,InvalidOperation
pattern=re.compile(r'(?<![\w.])(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')
def literals(expr):return {Decimal(m.group()) for m in pattern.finditer(expr)}
def dec(v):
 try:return abs(Decimal(str(v).replace(',','').replace('%','').replace('$','').strip()))
 except (InvalidOperation,ValueError):return None
# inspect first
for r in rows:
 if r['system']=='C' and r['severity']=='moderate' and r.get('injected_error_detected'):
  print('trace example',r['corruption_metadata'],r['verification_results'],[(t['name'],t['input']) for t in r['tool_calls']]);break
write('combined_results.csv',[{k:r.get(k) for k in ['cohort','system','id','severity','complexity','num_operations','question','answer_normalized','gold_answer','gold_numeric_answer','correct','strict_correct','error','injected_error_detected','num_mismatches','num_verifications','llm_calls','latency_s']}|{'input_tokens':r['usage'].get('input_tokens'),'output_tokens':r['usage'].get('output_tokens')} for r in rows])
# Trace review: literal presence after the first successful target mismatch.
trace=[]
for r in rows:
 if r['system']!='C' or r['severity']=='clean':continue
 m=r['corruption_metadata']; orig=dec(m['original_value']); bad=dec(m['corrupted_value']); after=False; ex=[]; got=False
 for t in r['tool_calls']:
  if t['name']=='verify_value' and not t.get('is_error'):
   try:v=json.loads(t['output'])
   except (KeyError,TypeError,ValueError):continue
   if v.get('source_id')==m['evidence_id'] and v.get('match') is False and dec(v.get('verified_value'))==orig and dec(v.get('claimed_value'))==bad:after=True;got=True
  if after and t['name']=='calculator' and not t.get('is_error'):
   ex.append(t['input']['expression'])
 vals=set().union(*(literals(e) for e in ex)) if ex else set()
 a=orig in vals;b=bad in vals
 tag=('no_matching_verification' if not got else 'no_successful_post_verification_calculation' if not ex else 'both_literals' if a and b else 'original_literal_only' if a else 'corrupted_literal_only' if b else 'neither_literal')
 trace.append(dict(cohort=r['cohort'],id=r['id'],severity=r['severity'],complexity=r['complexity'],question=r['question'],original=m['original_value'],corrupted=m['corrupted_value'],logged_detected=r['injected_error_detected'],matching_mismatch=got,trace_category=tag,post_verification_expressions=' | '.join(ex),answer=r['answer_normalized'],gold=r['gold_numeric_answer'],correct=r['correct'],error=r['error']))
write('verification_trace_review.csv',trace)
print('TRACE',collections.Counter(x['trace_category'] for x in trace));print('M3 TRACE',collections.Counter(x['trace_category'] for x in trace if x['cohort']!='m2')); print('logged vs trace',collections.Counter((x['logged_detected'],x['matching_mismatch']) for x in trace))
for t in trace:
 if t['trace_category']=='corrupted_literal_only' and t['cohort']!='m2' and not t['correct'] and t['error'] is None: print('CASE',t)
# paired bootstrap by question (fixed seed)
import random
rng=random.Random(42); paired=[]
for cohort in ['m2','m3','all']:
 rr=[r for r in rows if cohort=='all' or (cohort=='m3' and r['cohort']!='m2') or r['cohort']==cohort]; ix={(r['system'],r['id'],r['severity']):r for r in rr}; unique=sorted({r['id'] for r in rr})
 for s1,s2,ts in [('B','A',['clean']),('C','B',['clean']),('C','B',levels[1:])]:
  dif=[st.mean(int(ix[s1,i,t]['correct'])-int(ix[s2,i,t]['correct']) for t in ts) for i in unique];boot=sorted(st.mean(rng.choices(dif,k=len(dif)))*100 for _ in range(5000)); paired.append(dict(cohort=cohort,comparison=f'{s1}-{s2}',condition='clean' if ts==['clean'] else 'corrupted',questions=len(dif),difference_pp=100*st.mean(dif),bootstrap_lower_pp=boot[125],bootstrap_upper_pp=boot[4874]))
write('paired_bootstrap.csv',paired)
print('BOOT',paired)
print('USAGE MISSING',[(r['system'],r['id'],r['severity'],r['error']) for r in rows if 'input_tokens' not in r['usage'] or 'output_tokens' not in r['usage']])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
colors={'A':'#64748b','B':'#2878a8','C':'#75548f'}
def metric(c,s,t):return next(x for x in metrics if (x['cohort'],x['system'],x['severity'])==(c,s,t))
def save(fig,name):fig.tight_layout();fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(6.1,3.4));v=[metric('all',s,'clean')['accuracy'] for s in 'ABC'];b=ax.bar(list('ABC'),v,color=[colors[s] for s in 'ABC'],width=.55);ax.bar_label(b,labels=[f'{x:.1f}%' for x in v],padding=4);ax.set(ylim=(0,100),ylabel='Answer accuracy (%)',xlabel='System (90 clean questions each)');save(fig,'clean_accuracy')
fig,ax=plt.subplots(figsize=(6.6,3.6));
for s in 'BC':
 v=[metric('all',s,t)['accuracy'] for t in levels];ax.plot(['Clean','+1%','+10%','10×'],v,'o-',label=f'System {s}',color=colors[s],linewidth=2); 
 for i,y in enumerate(v):ax.annotate(f'{y:.1f}',(i,y),xytext=(0,8 if s=='B' and i==0 or s=='C' and i!=0 else -14),textcoords='offset points',ha='center',fontsize=9)
ax.set(ylim=(0,100),ylabel='Answer accuracy (%)',xlabel='Injected error severity');ax.legend(frameon=False,loc='upper right');save(fig,'accuracy_vs_severity')
fig,ax=plt.subplots(figsize=(6.5,3.7));
for j,s in enumerate('BC'):
 v=[next(x['accuracy'] for x in complexity if x['cohort']=='all' and x['system']==s and x['severity']=='corrupted' and x['complexity']==g) for g in ['easy','medium','hard']]; b=ax.bar([i+(j-.5)*.34 for i in range(3)],v,.34,label=f'System {s}',color=colors[s]);ax.bar_label(b,fmt='%.1f',padding=3,fontsize=9)
ax.set(xticks=range(3),xticklabels=['Easy','Medium','Hard'],ylabel='Answer accuracy (%)',ylim=(0,100),xlabel='Complexity (90 corrupted runs per system and group)');ax.legend(frameon=False);save(fig,'corrupted_accuracy_by_complexity')
fig,ax=plt.subplots(figsize=(6.4,3.6));
for j,kind in enumerate(['detected','correct']):
 v=[100*metric('all','C',t)[kind]/90 for t in levels[1:]];b=ax.bar([i+(j-.5)*.34 for i in range(3)],v,.34,label='Injected discrepancy detected' if j==0 else 'Correct final answer',color=['#258477',colors['C']][j]);ax.bar_label(b,fmt='%.1f',padding=3,fontsize=9)
ax.set(xticks=range(3),xticklabels=['+1%','+10%','10×'],ylabel='Share of runs (%)',ylim=(0,112),xlabel='Error severity (90 runs each)');ax.legend(frameon=False,loc='upper center',ncol=2,fontsize=9);save(fig,'detection_vs_accuracy')
fig,ax=plt.subplots(figsize=(7.2,3.8));cats=['original_literal_only','corrupted_literal_only','no_successful_post_verification_calculation','neither_literal','both_literals'];ct=collections.Counter(x['trace_category'] for x in trace); labs=['Original only','Corrupted only','No successful calculation','Neither literal','Both literals'];b=ax.barh(labs,[ct[k] for k in cats],color=['#258477','#a66343','#64748b','#64748b','#64748b']);ax.bar_label(b,padding=3);ax.invert_yaxis();ax.set(xlim=(0,185),xlabel='Runs with detected target mismatch (n=244)');save(fig,'verification_trace_patterns')
