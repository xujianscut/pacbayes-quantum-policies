"""Single-observable contextual bandit (consistent with Prop 1). logit=scale*<Z0> -> P(a=1).
Run: python bandit_clean.py <kind> <N> <seed>"""
import sys, json, numpy as np, torch, pennylane as qml
kind=sys.argv[1]; N=int(sys.argv[2]); seed=int(sys.argv[3]); depth=2; NQ=4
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
def astar(X): return (X[:,0]*X[:,1]-X[:,2]*X[:,3]+0.5*X[:,0]>0).astype(np.int64)
Xtr=np.random.uniform(-1,1,(N,4)).astype(np.float32); atr=astar(Xtr)
Xte=np.random.uniform(-1,1,(2000,4)).astype(np.float32); ate=astar(Xte)
w=torch.nn.Parameter(0.1*torch.randn((depth,NQ,2))); sc=torch.nn.Parameter(torch.tensor(2.0))
opt=torch.optim.Adam([w,sc],lr=0.08)
def p1(X): return torch.sigmoid(sc*qn(torch.tensor((X*np.pi).astype(np.float32)),w))  # P(a=1)
base=0.5
for ep in range(600):
    p=p1(Xtr); a=torch.bernoulli(p).detach(); r=torch.tensor((a.numpy()==atr).astype(np.float32))
    logpa=torch.log(torch.where(a>0.5,p,1-p)+1e-8)
    base=0.95*base+0.05*float(r.mean())
    loss=-((r-base)*logpa).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([w,sc],5.0); opt.step()
def rew(X,ast):
    with torch.no_grad(): a=(p1(X).numpy()>0.5).astype(int)
    return float(np.mean(a==ast))
tr=rew(Xtr,atr); te=rew(Xte,ate)
res=dict(kind=kind,N=N,seed=seed,train_rew=round(tr,3),test_rew=round(te,3),gap=round(tr-te,3))
print("BC "+json.dumps(res),flush=True)
with open("bandit_clean.jsonl","a") as f: f.write(json.dumps(res)+"\n")
