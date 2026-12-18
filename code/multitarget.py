"""Multiple target distributions (kills synthetic-only): parity, random-Fourier, teacher-PQC.
Run: python multitarget.py <kind> <target> <N> <seed>"""
import sys,json,numpy as np,torch,pennylane as qml
kind=sys.argv[1]; target=sys.argv[2]; N=int(sys.argv[3]); seed=int(sys.argv[4]); depth=2; NQ=4
torch.manual_seed(seed); np.random.seed(seed)
dev=qml.device("default.qubit",wires=NQ)
def cn(k): return {"none":[],"linear":[(i,i+1) for i in range(NQ-1)],"full":[(i,j) for i in range(NQ) for j in range(i+1,NQ)]}[k]
@qml.qnode(dev,interface="torch",diff_method="backprop")
def qn(x,w):
    for i in range(NQ): qml.RY(x[:,i],wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(kind): qml.CNOT(wires=[a,b])
    return qml.expval(qml.PauliZ(0))
rng=np.random.default_rng(123)  # FIXED target params across all runs
Wf=rng.normal(size=(6,4))*1.5; bf=rng.uniform(0,2*np.pi,6)
tw=rng.normal(size=(2,4,3))*0.8  # teacher PQC weights (entangled teacher)
tdev=qml.device("default.qubit",wires=NQ)
@qml.qnode(tdev)
def teacher(x):
    for i in range(NQ): qml.RY(x[i]*np.pi,wires=i)
    qml.templates.StronglyEntanglingLayers(tw,wires=range(NQ))
    return qml.expval(qml.PauliZ(0))
def teach(X):
    if target=="parity": return np.sign(np.prod(np.sign(X),axis=1)).astype(np.float32)
    if target=="fourier": return np.sign(np.sum(np.cos(X@Wf.T+bf),axis=1)).astype(np.float32)
    if target=="teacher": return np.sign(np.array([float(teacher(x)) for x in X])).astype(np.float32)
Xtr=np.random.uniform(-1,1,(N,4)).astype(np.float32); ytr=teach(Xtr)
Xte=np.random.uniform(-1,1,(1000,4)).astype(np.float32); yte=teach(Xte)
w=torch.nn.Parameter(0.1*torch.randn((depth,NQ,2))); sc=torch.nn.Parameter(torch.tensor(2.0))
opt=torch.optim.Adam([w,sc],lr=0.08); Xt=torch.tensor(Xtr*np.pi).float(); yt=torch.tensor((ytr+1)/2).float()
for it in range(600):
    p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype)); opt.zero_grad(); loss.backward(); opt.step()
def acc(X,y):
    with torch.no_grad(): z=qn(torch.tensor(X*np.pi).float(),w).numpy()
    pr=np.sign(z*float(sc)); pr[pr==0]=1; return float(np.mean(pr==y))
tr=acc(Xtr,ytr); te=acc(Xte,yte)
res=dict(kind=kind,target=target,N=N,seed=seed,train=round(tr,3),test=round(te,3),gap=round(tr-te,3))
print("MT "+json.dumps(res),flush=True)
open("multitarget.jsonl","a").write(json.dumps(res)+"\n")
