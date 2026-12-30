"""Read-only audit by default. Use --run to launch the frozen SVM extension."""
import argparse, csv, sys, subprocess, statistics as st, math
from pathlib import Path
from collections import defaultdict
a=argparse.ArgumentParser()
a.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
a.add_argument('--run',action='store_true')
a.add_argument('--workers',type=int,default=3)
args=a.parse_args()
root=args.root.resolve()
out=Path(__file__).resolve().parent/'audit'
out.mkdir(exist_ok=True)
methods=['GA_a098','GA-SA-Ad_a098','GA-SA-Ad_a099']
def load():
 d={}
 for folder in ['results','results_opt']:
  paths=sorted((root/folder/'runs').glob('*.csv'))
  if not paths:raise ValueError('No results: '+folder)
  for path in paths:
   with path.open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
     key=r['classifier'],r['method'],int(r['seed'])
     if key[1] not in methods+['GA','GA-SA','GA-SA-Ad_candA','GA-SA-Ad_candB']:continue
     row=(float(r['accuracy']),float(r['n_features']),float(r['recall']),r['mask'],float(r.get('sa_triggers') or (100 if key[1]=='GA-SA' else 0)))
     if not(0<=row[0]<=1 and 0<=row[2]<=1 and len(row[3])==30 and set(row[3])<=set('01') and row[3].count('1')==row[1] and row[1]>0):raise ValueError(path)
     if key in d and row!=d[key]:raise ValueError('Conflicting result '+str(key))
     d[key]=row
 return d
def write(name,rows):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
def audit():
 d=load()
 missing=[]
 for m in methods:
  for i in range(10,30):
   if ('svm',m,i) not in d:missing.append([m,i])
 for m in ['GA','GA-SA']:
  for i in range(30):
   if ('svm',m,i) not in d:raise ValueError(('baseline missing',m,i))
 write('missing.csv',[['method','svm_seed']]+missing)
 print('Remaining SVM records:',len(missing))
 result=[['block','classifier','candidate','control','n','accuracy_pct','control_acc_pct','delta_pp','features','control_k','delta_k','recall_pct','control_recall_pct','delta_recall_pp','mean_calls','control_calls','win','tie','loss']]
 details=[['block','classifier','candidate','control','seed','delta_accuracy_pp','delta_features','delta_recall_pp','delta_calls']]
 for label,c,ids in [('pilot','svm',range(10)),('pilot','knn',range(10)),('pilot','rf',range(5)),('extension','svm',range(10,30)),('pooled','svm',range(30))]:
  for x,y in [(methods[1],methods[0]),(methods[2],'GA-SA'),(methods[2],'GA'),('GA-SA-Ad_candA','GA'),('GA-SA-Ad_candB','GA')]:
   if not all((c,m,i) in d for i in ids for m in (x,y)):continue
   u=[d[c,x,i] for i in ids];v=[d[c,y,i] for i in ids]
   dif=[[scale*(r[j]-s[j]) for j,scale in [(0,100),(1,1),(2,100),(4,1)]] for r,s in zip(u,v)]
   details.extend([[label,c,x,y,i]+z for i,z in zip(ids,dif)])
   row=[label,c,x,y,len(u)]
   for j,scale in [(0,100),(1,1),(2,100),(4,1)]:
    p,q=[scale*st.mean(r[j] for r in arr) for arr in (u,v)]
    row.extend(round(z,4) for z in ([p,q,p-q] if j!=4 else [p,q]))
   row.extend([sum(z[0]>0 for z in dif),sum(z[0]==0 for z in dif),sum(z[0]<0 for z in dif)])
   result.append(row)
 write('summary.csv',result);write('paired.csv',details)
 return missing
missing=audit()
if args.run and missing:
 if args.workers<1:raise ValueError('workers must be positive')
 for m,i in missing:
  if (root/'results_opt'/'runs'/f'{m}__svm_s{i}.csv').exists():raise ValueError('Inspect incomplete run '+str((m,i)))
 code=root/'src'
 subprocess.run([sys.executable,'run_opt_parallel.py','--clf','svm','--seeds','10-29','--group','weights','--only',*methods,'--workers',str(args.workers)],cwd=code,check=True)
 if audit():raise RuntimeError('Missing outputs. Check audit/missing.csv')
