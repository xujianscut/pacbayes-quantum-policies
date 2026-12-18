"""Ablation (reverse direction): fixed entangling pattern, vary depth L -> parameter count
varies. Show the gap tracks Fisher d_eff, and both param count and d_eff rise with depth, so
d_eff subsumes param count. Run: python depth_ablation.py <kind> <L> <seed>"""
import sys,json,numpy as np,torch,pennylane as qml,math
kind=sys.argv[1]; L=int(sys.argv[2]); seed=int(sys.argv[3]); NQ=4; N=64
torch.manual_seed(seed); np.random.seed(seed)
dev=qml.device("default.qubit",wires=NQ)
def cn(k): return {"none":[],"linear":[(i,i+1) for i in range(NQ-1)],"full":[(i,j) for i in range(NQ) for j in range(i+1,NQ)]}[k]
@qml.qnode(dev,interface="torch",diff_method="backprop")
def qn(x,w):
    for i in range(NQ): qml.RY(x[:,i],wires=i)
    for l in range(L):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(kind): qml.CNOT(wires=[a,b])
    return qml.expval(qml.PauliZ(0))
@qml.qnode(dev,interface="torch",diff_method="backprop")
def qn1(x,w):
    for i in range(NQ): qml.RY(x[i],wires=i)
    for l in range(L):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(kind): qml.CNOT(wires=[a,b])
    return qml.expval(qml.PauliZ(0))
def teach(X): return np.sign(X[:,0]*X[:,1]-X[:,2]*X[:,3]+0.5*X[:,0]).astype(np.float32)
Xtr=np.random.uniform(-1,1,(N,4)).astype(np.float32); ytr=teach(Xtr)
Xte=np.random.uniform(-1,1,(2000,4)).astype(np.float32); yte=teach(Xte)
w=torch.nn.Parameter(0.1*torch.randn((L,NQ,2))); sc=torch.nn.Parameter(torch.tensor(2.0))
opt=torch.optim.Adam([w,sc],lr=0.08); Xt=torch.tensor(Xtr*np.pi).float(); yt=torch.tensor((ytr+1)/2).float()
for it in range(600):
    p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype)); opt.zero_grad(); loss.backward(); opt.step()
def acc(X,y):
    with torch.no_grad(): z=qn(torch.tensor(X*np.pi).float(),w).numpy()
    pr=np.sign(z*float(sc)); pr[pr==0]=1; return float(np.mean(pr==y))
Xs=np.random.uniform(-1,1,(40,4)).astype(np.float32)*np.pi; d=w.numel(); F=np.zeros((d,d))
for i in range(len(Xs)):
    w2=w.detach().clone().requires_grad_(True); f=qn1(torch.tensor(Xs[i]).float(),w2); f.backward()
    g=w2.grad.reshape(-1).numpy(); fv=float(f.detach()); p=1/(1+math.exp(-float(sc)*fv)); F+=(float(sc)**2)*p*(1-p)*np.outer(g,g)
ev=np.clip(np.linalg.eigvalsh(F/len(Xs)),0,None); dld=float(np.sum(np.log(1+50*ev)))
res=dict(kind=kind,L=L,nparams=int(d),seed=seed,gap=round(acc(Xtr,ytr)-acc(Xte,yte),3),dld50=round(dld,2))
print("DA "+json.dumps(res),flush=True)
open("depth_ablation.jsonl","a").write(json.dumps(res)+"\n")
