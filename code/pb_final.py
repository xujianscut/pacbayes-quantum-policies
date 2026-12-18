"""
Experiment A: is the FISHER-information effective dimension the right entanglement-aware
complexity for the PAC-Bayes bound? Compute per config (fixed rotation params, CNOT
none/linear/full): gap, Fisher effective dim (Abbas 2021), Fisher participation ratio,
MW entanglement, ||dtheta||^2, nparams. Correlate each with gap; check Fisher_eff beats
param count AND is inflated by entanglement at fixed nominal param count.
"""
import numpy as np, torch, pennylane as qml, itertools, math
from scipy.stats import spearmanr
N_QUBITS=4
dev=qml.device("default.qubit",wires=N_QUBITS); sdev=qml.device("default.qubit",wires=N_QUBITS)
def teacher(X): return np.sign(X[:,0]*X[:,1]-X[:,2]*X[:,3]+0.5*X[:,0]).astype(np.float32)
def cnots(k):
    return {"none":[],"linear":[(i,i+1) for i in range(N_QUBITS-1)],
            "full":[(i,j) for i in range(N_QUBITS) for j in range(i+1,N_QUBITS)]}[k]
def ans(w,k,depth):
    for l in range(depth):
        for q in range(N_QUBITS): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cnots(k): qml.CNOT(wires=[a,b])
def qnodes(k,depth):
    @qml.qnode(dev,interface="torch",diff_method="backprop")
    def qn(x,w):
        for i in range(N_QUBITS): qml.RY(x[:,i],wires=i)
        ans(w,k,depth); return qml.expval(qml.PauliZ(0))
    @qml.qnode(dev,interface="torch",diff_method="backprop")
    def qn1(x,w):   # single-sample scalar for per-x gradient
        for i in range(N_QUBITS): qml.RY(x[i],wires=i)
        ans(w,k,depth); return qml.expval(qml.PauliZ(0))
    @qml.qnode(sdev,interface="torch")
    def qst(x,w):
        for i in range(N_QUBITS): qml.RY(x[i],wires=i)
        ans(w,k,depth); return qml.state()
    return qn,qn1,qst
def mw(psi):
    p=psi.reshape([2]*N_QUBITS); t=0
    for kk in range(N_QUBITS):
        ax=[i for i in range(N_QUBITS) if i!=kk]; rho=np.tensordot(p,p.conj(),axes=(ax,ax)); t+=np.real(np.trace(rho@rho))
    return 2*(1-t/N_QUBITS)
def fisher_eff(qn1,w,Xs,sc,n):
    # empirical Fisher of Bernoulli output p=sigmoid(sc*<Z0>): I = mean_x sc^2 p(1-p) g g^T, g=grad_w <Z0>
    d=w.numel(); F=np.zeros((d,d))
    for i in range(len(Xs)):
        xi=torch.tensor(Xs[i]); w2=w.detach().clone().requires_grad_(True)
        f=qn1(xi,w2); f.backward()
        g=w2.grad.reshape(-1).numpy(); fv=float(f.detach())
        p=1/(1+math.exp(-sc*fv)); F+=(sc**2)*p*(1-p)*np.outer(g,g)
    F/=len(Xs)
    ev=np.linalg.eigvalsh(F); ev=np.clip(ev,0,None)
    pr=(ev.sum()**2)/(np.sum(ev**2)+1e-12)                      # participation ratio (effective #directions)
    # log-det Fisher effective dimension D_eff(gamma)=sum log(1+gamma*lambda) -- the quantity in the bound
    gN=float(n); g50=50.0
    dld_N=float(np.sum(np.log(1+gN*ev))); dld_50=float(np.sum(np.log(1+g50*ev)))
    Fn=d*F/(np.trace(F)+1e-12)                                  # normalized (tr=d), Abbas
    evn=np.clip(np.linalg.eigvalsh(Fn),0,None)
    c=n/(2*math.pi*math.log(n)); logdet=np.sum(np.log(1+c*evn))
    deff_abbas=2*(0.5*logdet)/math.log(n/(2*math.pi*math.log(n)))
    return pr,deff_abbas,dld_N,dld_50
def run(k,depth,Ntr,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr=np.random.uniform(-1,1,(Ntr,4)).astype(np.float32); ytr=teacher(Xtr)
    Xte=np.random.uniform(-1,1,(400,4)).astype(np.float32); yte=teacher(Xte)
    qn,qn1,qst=qnodes(k,depth); wshape=(depth,N_QUBITS,2)
    w0=0.1*torch.randn(wshape); w=torch.nn.Parameter(w0.clone()); sc=torch.nn.Parameter(torch.tensor(2.0))
    opt=torch.optim.Adam([w,sc],lr=0.08)
    Xt=torch.tensor((Xtr*np.pi).astype(np.float32)); yt=torch.tensor(((ytr+1)/2).astype(np.float32))
    for it in range(600):
        p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype))
        opt.zero_grad(); loss.backward(); opt.step()
    def acc(X,y):
        with torch.no_grad(): z=qn(torch.tensor((X*np.pi).astype(np.float32)),w).numpy()
        pr=np.sign(z*float(sc)); pr[pr==0]=1; return float(np.mean(pr==y))
    tra=acc(Xtr,ytr); tea=acc(Xte,yte)
    Xs=(np.random.uniform(-1,1,(40,4)).astype(np.float32)*np.pi)
    fpr,fdeff,dldN,dld50=fisher_eff(qn1,w,Xs,float(sc),Ntr)
    with torch.no_grad(): mws=np.mean([mw(qst(torch.tensor(Xs[i]),w).numpy()) for i in range(20)])
    return dict(train=tra,test=tea,gap=tra-tea,fpr=fpr,dldN=dldN,dld50=dld50,mw=float(mws),dth2=float(((w.detach()-w0)**2).sum()),nparams=int(np.prod(wshape)))
rows=[]
for k,depth,Ntr in itertools.product(["none","linear","full"],[2,3],[16,64,128]):
    a=[run(k,depth,Ntr,s) for s in range(8)]
    r=dict(kind=k,depth=depth,N=Ntr)
    for kk in ["train","test","gap","fpr","dldN","dld50","mw","dth2","nparams"]: r[kk]=float(np.mean([x[kk] for x in a]))
    rows.append(r)
    import json as _j; print("CFG "+_j.dumps({"k":k,"depth":depth,"N":Ntr,**{x:round(r[x],3) for x in ["train","test","gap","dld50","dth2","mw","nparams"]}}),flush=True)
print("\n=== Spearman(complexity, gap) across configs ===",flush=True)
def rho(kk): return spearmanr([r[kk] for r in rows],[r["gap"] for r in rows]).correlation
for kk in ["nparams","dth2","mw","dld50"]: print(f"  rho({kk:7s},gap)={rho(kk):+.2f}",flush=True)
print("\n=== fixed depth (fixed nparams): does entanglement inflate Fisher_eff? ===",flush=True)
for depth in [2,3]:
    sub=[r for r in rows if r["depth"]==depth]
    for r in sub: print(f"  d{depth} {r['kind']:6s}: Fpr={r['fpr']:4.1f} Deff={r['dld50']:4.1f} gap={r['gap']:+.3f}",flush=True)
print("PBFISH_DONE",flush=True)
