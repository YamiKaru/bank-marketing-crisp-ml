import numpy as np, pandas as pd, json, sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
sys.path.insert(0, r"C:/Users/frenc/Desktop/Evaluacion_Final/ml")
S=42; CSV=r"C:/Users/frenc/Desktop/Evaluacion_Final/data/bank/bank-full.csv"
df=pd.read_csv(CSV,sep=";")
NUM=["age","balance","day","campaign","pdays","previous"]; BIN=["default","housing","loan"]
NOM={"job":sorted(df.job.unique()),"marital":sorted(df.marital.unique()),
     "education":sorted(df.education.unique()),"contact":sorted(df.contact.unique()),
     "month":["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"],
     "poutcome":sorted(df.poutcome.unique())}
cols=[df[c].to_numpy(float) for c in NUM]+[(df[c].to_numpy()=="yes").astype(float) for c in BIN]
cols.append((df.pdays.to_numpy()!=-1).astype(float))
for c,cats in NOM.items():
    cols += [(df[c].to_numpy()==k).astype(float) for k in cats]
X=np.column_stack(cols); y=(df.y.to_numpy()=="yes").astype(int)
Xtr,Xt,ytr,yt=train_test_split(X,y,test_size=.30,random_state=S,stratify=y)
Xva,_,yva,_=train_test_split(Xt,yt,test_size=.50,random_state=S,stratify=yt)
def cob(yr,p,b=.20):
    k=max(1,int(round(len(p)*b))); o=np.argsort(-p,kind="stable")[:k]
    return float(yr[o].sum()/yr.sum())
def tam(m):  # bytes reales del JSON exportado
    ar=[]
    for e in m.estimators_:
        t=e.tree_; v=t.value[:,0,:]; s=v.sum(1); s[s==0]=1; p1=v[:,1]/s
        h=t.children_left==-1
        ar.append({"f":[int(x) if not h[i] else -1 for i,x in enumerate(t.feature)],
                   "t":[float(x) if not h[i] else 0.0 for i,x in enumerate(t.threshold)],
                   "l":[int(x) for x in t.children_left],"r":[int(x) for x in t.children_right],
                   "p":[round(float(p1[i]),12) if h[i] else 0.0 for i in range(t.node_count)]})
    return len(json.dumps({"arboles":ar},separators=(",",":")).encode())
print(f"{'n':>4} {'prof':>5} {'hoja':>5} {'nodos':>9} {'MB':>6} {'cob@20%':>8} {'AUC':>7}")
for n,d,l in [(100,8,30),(100,10,25),(120,12,20),(100,14,15),(120,14,25),(150,12,25),
              (100,16,12),(120,16,20),(100,None,20),(120,None,30),(200,10,25),(300,8,30)]:
    m=RandomForestClassifier(n_estimators=n,max_depth=d,min_samples_leaf=l,random_state=S,n_jobs=-1).fit(Xtr,ytr)
    p=m.predict_proba(Xva)[:,1]; nd=sum(t.tree_.node_count for t in m.estimators_)
    print(f"{n:>4} {str(d):>5} {l:>5} {nd:>9,} {tam(m)/1048576:>6.2f} {cob(yva,p)*100:>7.2f}% {roc_auc_score(yva,p):>7.4f}")
