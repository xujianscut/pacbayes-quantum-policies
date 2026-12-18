"""Controls (addresses 'gap may not be from entanglement'): show entangled>none persists under
(a) matched training accuracy via early stopping, (b) different readout observable Z1, (c) SGD.
Run: python robustness.py <kind> <ctrl> <seed>   ctrl in {match,readoutZ1,sgd,base}"""
import sys, json, numpy as np, torch, pennylane as qml
kind=sys.argv[1]; ctrl=sys.argv[2]; seed=int(sys.argv[3]); depth=2; NQ=4; N=64
torch.manual_seed(seed); np.random.seed(seed)
dev=qml.device("default.qubit",wires=NQ)
def cn(k): return {"none":[],"linear":[(i,i+1) for i in range(NQ-1)],"full":[(i,j) for i in range(NQ) for j in range(i+1,NQ)]}[k]
RO=1 if ctrl=="readoutZ1" else 0
@qml.qnode(dev,interface="torch",diff_method="backprop")
def qn(x,w):
    for i in range(NQ): qml.RY(x[:,i],wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(kind): qml.CNOT(wires=[a,b])
    return qml.expval(qml.PauliZ(RO))
def teach(X): return np.sign(X[:,0]*X[:,1]-X[:,2]*X[:,3]+0.5*X[:,0]).astype(np.float32)
Xtr=np.random.uniform(-1,1,(N,4)).astype(np.float32); ytr=teach(Xtr)
Xte=np.random.uniform(-1,1,(2000,4)).astype(np.float32); yte=teach(Xte)
w=torch.nn.Parameter(0.1*torch.randn((depth,NQ,2))); sc=torch.nn.Parameter(torch.tensor(2.0))
lr=0.5 if ctrl=="sgd" else 0.08
opt=(torch.optim.SGD if ctrl=="sgd" else torch.optim.Adam)([w,sc],lr=lr)
Xt=torch.tensor(Xtr*np.pi).float(); yt=torch.tensor((ytr+1)/2).float()
def acc(X,y):
    with torch.no_grad(): z=qn(torch.tensor(X*np.pi).float(),w).numpy()
    pr=np.sign(z*float(sc)); pr[pr==0]=1; return float(np.mean(pr==y))
TARGET=0.72
for it in range(1500):
    p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype))
    opt.zero_grad(); loss.backward(); opt.step()
    if ctrl=="match" and it%20==0 and acc(Xtr,ytr)>=TARGET: break
    if ctrl!="match" and it>=599: break
tr=acc(Xtr,ytr); te=acc(Xte,yte)
res=dict(kind=kind,ctrl=ctrl,seed=seed,train=round(tr,3),test=round(te,3),gap=round(tr-te,3))
print("ROB "+json.dumps(res),flush=True)
with open("robustness.jsonl","a") as f: f.write(json.dumps(res)+"\n")
