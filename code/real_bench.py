"""Tiny REAL benchmarks (Iris/BreastCancer/Wine binary): does deff-tracks-gap hold on
non-synthetic data at fixed parameter count? Single-observable classifier + Fisher deff.
Run: python real_bench.py <kind> <dataset> <N> <seed>"""
import sys,json,numpy as np,torch,pennylane as qml,math
from sklearn import datasets as skd
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.decomposition import PCA
kind=sys.argv[1]; ds=sys.argv[2]; N=int(sys.argv[3]); seed=int(sys.argv[4]); depth=2; NQ=4
torch.manual_seed(seed); np.random.seed(seed)
def load(ds):
    if ds=="iris":
        d=skd.load_iris(); X,y=d.data,d.target; m=y>0; X,y=X[m],(y[m]==2).astype(int)  # versicolor vs virginica
    elif ds=="breast":
        d=skd.load_breast_cancer(); X,y=d.data,d.target
    elif ds=="wine":
        d=skd.load_wine(); X,y=d.data,d.target; m=y<2; X,y=X[m],y[m]
    X=StandardScaler().fit_transform(X)
    if X.shape[1]>NQ: X=PCA(n_components=NQ,random_state=0).fit_transform(X)
    X=MinMaxScaler((-1,1)).fit_transform(X); return X.astype(np.float32),(2*y-1).astype(np.float32)
X,Y=load(ds)
idx=np.random.permutation(len(X)); X,Y=X[idx],Y[idx]
Xtr,ytr=X[:N],Y[:N]; Xte,yte=X[N:],Y[N:]
dev=qml.device("default.qubit",wires=NQ)
def cn(k): return {"none":[],"linear":[(i,i+1) for i in range(NQ-1)],"full":[(i,j) for i in range(NQ) for j in range(i+1,NQ)]}[k]
@qml.qnode(dev,interface="torch",diff_method="backprop")
def qn(x,w):
    for i in range(NQ): qml.RY(x[:,i],wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(kind): qml.CNOT(wires=[a,b])
    return qml.expval(qml.PauliZ(0))
@qml.qnode(dev,interface="torch",diff_method="backprop")
def qn1(x,w):
    for i in range(NQ): qml.RY(x[i],wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(kind): qml.CNOT(wires=[a,b])
    return qml.expval(qml.PauliZ(0))
w=torch.nn.Parameter(0.1*torch.randn((depth,NQ,2))); sc=torch.nn.Parameter(torch.tensor(2.0))
opt=torch.optim.Adam([w,sc],lr=0.08); Xt=torch.tensor(Xtr*np.pi).float(); yt=torch.tensor((ytr+1)/2).float()
for it in range(600):
    p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype)); opt.zero_grad(); loss.backward(); opt.step()
def acc(X,y):
    with torch.no_grad(): z=qn(torch.tensor(X*np.pi).float(),w).numpy()
    pr=np.sign(z*float(sc)); pr[pr==0]=1; return float(np.mean(pr==y))
Xs=Xtr[np.random.randint(0,N,min(40,N))]*np.pi; d=w.numel(); F=np.zeros((d,d))
for i in range(len(Xs)):
    w2=w.detach().clone().requires_grad_(True); f=qn1(torch.tensor(Xs[i]).float(),w2); f.backward()
    g=w2.grad.reshape(-1).numpy(); fv=float(f.detach()); p=1/(1+math.exp(-float(sc)*fv)); F+=(float(sc)**2)*p*(1-p)*np.outer(g,g)
ev=np.clip(np.linalg.eigvalsh(F/len(Xs)),0,None); dld=float(np.sum(np.log(1+50*ev)))
res=dict(kind=kind,ds=ds,N=N,seed=seed,train=round(acc(Xtr,ytr),3),test=round(acc(Xte,yte),3),gap=round(acc(Xtr,ytr)-acc(Xte,yte),3),dld50=round(dld,2))
print("RB "+json.dumps(res),flush=True)
open("real_bench.jsonl","a").write(json.dumps(res)+"\n")
