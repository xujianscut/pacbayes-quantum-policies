"""Verify gamma-robustness: recompute d_eff at gamma in {10,25,50,100,200} for all 18 configs
(depth2,3 x none/linear/full x N16,64,128) and report rho(d_eff,gap) at each gamma."""
import numpy as np, torch, pennylane as qml, math, itertools
from scipy.stats import spearmanr
NQ=4; dev=qml.device("default.qubit",wires=NQ)
def cn(k): return {"none":[],"linear":[(i,i+1) for i in range(NQ-1)],"full":[(i,j) for i in range(NQ) for j in range(i+1,NQ)]}[k]
def teach(X): return np.sign(X[:,0]*X[:,1]-X[:,2]*X[:,3]+0.5*X[:,0]).astype(np.float32)
def make(kind,depth):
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
    return qn,qn1
GAMMAS=[10,25,50,100,200]; rows=[]
for kind,depth,N in itertools.product(["none","linear","full"],[2,3],[16,64,128]):
    evs=[]
    for seed in range(3):
        torch.manual_seed(seed); np.random.seed(seed)
        qn,qn1=make(kind,depth); w=torch.nn.Parameter(0.1*torch.randn((depth,NQ,2))); sc=torch.nn.Parameter(torch.tensor(2.0))
        Xtr=np.random.uniform(-1,1,(N,4)).astype(np.float32); ytr=teach(Xtr)
        opt=torch.optim.Adam([w,sc],lr=0.08); Xt=torch.tensor(Xtr*np.pi).float(); yt=torch.tensor((ytr+1)/2).float()
        for it in range(400):
            p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype)); opt.zero_grad(); loss.backward(); opt.step()
        Xte=np.random.uniform(-1,1,(1500,4)).astype(np.float32); yte=teach(Xte)
        def acc(X,y):
            with torch.no_grad(): z=qn(torch.tensor(X*np.pi).float(),w).numpy()
            pr=np.sign(z*float(sc)); pr[pr==0]=1; return float(np.mean(pr==y))
        gap=acc(Xtr,ytr)-acc(Xte,yte)
        Xs=np.random.uniform(-1,1,(40,4)).astype(np.float32)*np.pi; d=w.numel(); F=np.zeros((d,d))
        for i in range(len(Xs)):
            w2=w.detach().clone().requires_grad_(True); f=qn1(torch.tensor(Xs[i]).float(),w2); f.backward()
            g=w2.grad.reshape(-1).numpy(); fv=float(f.detach()); pp=1/(1+math.exp(-float(sc)*fv)); F+=(float(sc)**2)*pp*(1-pp)*np.outer(g,g)
        ev=np.clip(np.linalg.eigvalsh(F/len(Xs)),0,None); evs.append((ev,gap))
    rows.append((kind,depth,N,evs))
print("=== rho(d_eff,gap) at each gamma (across 18 configs) ===",flush=True)
for gm in GAMMAS:
    xs=[np.mean([np.sum(np.log(1+gm*ev)) for ev,_ in r[3]]) for r in rows]
    gs=[np.mean([g for _,g in r[3]]) for r in rows]
    print(f"  gamma={gm:4}: rho(d_eff,gap)={spearmanr(xs,gs).correlation:+.2f}",flush=True)
# ordering none<linear<full at each gamma (depth2 N16)
print("=== ordering d_eff none<linear<full (L2,N16) ===",flush=True)
for gm in GAMMAS:
    v={}
    for r in rows:
        if r[1]==2 and r[2]==16: v[r[0]]=np.mean([np.sum(np.log(1+gm*ev)) for ev,_ in r[3]])
    print(f"  gamma={gm:4}: none={v['none']:.1f} linear={v['linear']:.1f} full={v['full']:.1f}  ordered={v['none']<v['linear']<v['full']}",flush=True)
print("GAMMA_DONE",flush=True)
