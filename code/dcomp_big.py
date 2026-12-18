"""Large config sweep to test d_eff vs norm dominance with bootstrap CIs. Many depths x
connectivity patterns x N x seeds -> hundreds of (gap, d_eff, norm, Q, nparams) points that
dissociate d_eff from norm. Run: python dcomp_big.py <conn> <depth> <N> <seed>"""
import sys,json,numpy as np,torch,pennylane as qml,math
conn=sys.argv[1]; depth=int(sys.argv[2]); N=int(sys.argv[3]); seed=int(sys.argv[4]); NQ=4
torch.manual_seed(seed); np.random.seed(seed)
dev=qml.device("default.qubit",wires=NQ)
PATS={"none":[],"linear":[(0,1),(1,2),(2,3)],"ring":[(0,1),(1,2),(2,3),(3,0)],
      "alt":[(0,1),(2,3)],"full":[(i,j) for i in range(NQ) for j in range(i+1,NQ)]}
def cn(k): return PATS[k]
@qml.qnode(dev,interface="torch",diff_method="backprop")
def qn(x,w):
    for i in range(NQ): qml.RY(x[:,i],wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(conn): qml.CNOT(wires=[a,b])
    return qml.expval(qml.PauliZ(0))
@qml.qnode(dev,interface="torch",diff_method="backprop")
def qn1(x,w):
    for i in range(NQ): qml.RY(x[i],wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(conn): qml.CNOT(wires=[a,b])
    return qml.expval(qml.PauliZ(0))
@qml.qnode(qml.device("default.qubit",wires=NQ),interface="torch")
def qst(x,w):
    for i in range(NQ): qml.RY(x[i],wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(conn): qml.CNOT(wires=[a,b])
    return qml.state()
def mw(psi):
    p=psi.reshape([2]*NQ); t=0
    for kk in range(NQ):
        ax=[i for i in range(NQ) if i!=kk]; rho=np.tensordot(p,p.conj(),axes=(ax,ax)); t+=np.real(np.trace(rho@rho))
    return 2*(1-t/NQ)
def teach(X): return np.sign(X[:,0]*X[:,1]-X[:,2]*X[:,3]+0.5*X[:,0]).astype(np.float32)
Xtr=np.random.uniform(-1,1,(N,4)).astype(np.float32); ytr=teach(Xtr)
Xte=np.random.uniform(-1,1,(2000,4)).astype(np.float32); yte=teach(Xte)
w0=0.1*torch.randn((depth,NQ,2)); w=torch.nn.Parameter(w0.clone()); sc=torch.nn.Parameter(torch.tensor(2.0))
opt=torch.optim.Adam([w,sc],lr=0.08); Xt=torch.tensor(Xtr*np.pi).float(); yt=torch.tensor((ytr+1)/2).float()
for it in range(500):
    p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype)); opt.zero_grad(); loss.backward(); opt.step()
def acc(X,y):
    with torch.no_grad(): z=qn(torch.tensor(X*np.pi).float(),w).numpy()
    pr=np.sign(z*float(sc)); pr[pr==0]=1; return float(np.mean(pr==y))
gap=acc(Xtr,ytr)-acc(Xte,yte)
Xs=np.random.uniform(-1,1,(40,4)).astype(np.float32)*np.pi; d=w.numel(); F=np.zeros((d,d))
for i in range(len(Xs)):
    w2=w.detach().clone().requires_grad_(True); f=qn1(torch.tensor(Xs[i]).float(),w2); f.backward()
    g=w2.grad.reshape(-1).numpy(); fv=float(f.detach()); pp=1/(1+math.exp(-float(sc)*fv)); F+=(float(sc)**2)*pp*(1-pp)*np.outer(g,g)
ev=np.clip(np.linalg.eigvalsh(F/len(Xs)),0,None); dld=float(np.sum(np.log(1+50*ev)))
with torch.no_grad(): Q=float(np.mean([mw(qst(torch.tensor(Xs[i]/np.pi*np.pi).float(),w).numpy()) for i in range(15)]))
res=dict(conn=conn,depth=depth,N=N,seed=seed,gap=round(gap,4),dld50=round(dld,3),dth2=round(float(((w.detach()-w0)**2).sum()),3),mw=round(Q,3),nparams=int(d))
print("DC "+json.dumps(res),flush=True)
open("dcomp_big.jsonl","a").write(json.dumps(res)+"\n")
