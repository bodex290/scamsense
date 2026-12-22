"""Audit of the Assessment 001 baseline: which model was exported, and is there train/test leakage?
Usage: python baseline_audit.py "<path to Assessment 001/feasibility>"
Needs: scikit-learn pandas onnxruntime. AI-assisted (Claude), 22 Dec 2026."""
import sys,re,ast,numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support as prf, confusion_matrix
import onnxruntime as ort
A=sys.argv[1]
src=open(A+'/feasibility.py').read(); probe=ast.literal_eval(re.search(r'probe = (\{.*?\n\})',src,re.S).group(1))
for quote in (0,3):
  df=pd.read_csv(A+'/data/sms.tsv',sep='\t',header=None,names=['label','text'],quoting=quote); y=(df.label=='spam').astype(int)
  print('quoting',quote,'rows',len(df),'exact duplicates',int(df.text.duplicated().sum()))
  Xa,Xb,ya,yb=train_test_split(df.text,y,test_size=.2,stratify=y,random_state=42)
  print(' test msgs also in train',int(Xb.isin(set(Xa)).sum()),'of',len(Xb))
  if quote: continue
  mk={'char':lambda:Pipeline([('t',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2,sublinear_tf=True,max_features=30000)),('c',LogisticRegression(C=10,class_weight='balanced',max_iter=2000))]),
      'word':lambda:Pipeline([('t',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=20000)),('c',LogisticRegression(C=10,class_weight='balanced',max_iter=2000))])}
  for dd in (False,True):
    d=df.drop_duplicates('text') if dd else df
    yy=(d.label=='spam').astype(int)
    a,b,p,q=train_test_split(d.text,yy,test_size=.2,stratify=yy,random_state=42)
    for n,f in mk.items():
      m=f().fit(a,p); pr=m.predict(b)
      print(' dedup' if dd else ' raw',n,[round(float(v),3) for v in prf(q,pr,average='binary')[:3]],confusion_matrix(q,pr).tolist(),'probe',[round(float(v),2) for v in m.predict_proba(list(probe))[:,1]])
s=ort.InferenceSession(A+'/scamsense_word_baseline.onnx')
print('onnx file probe',[round(float(s.run(None,{'text':np.array([[k.lower()]])})[1][0][1]),2) for k in probe], 'labels',list(probe.values()))
