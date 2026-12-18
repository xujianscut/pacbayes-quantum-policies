"""
BP erosion along the TRUE axis: qubit number n (barren plateaus decay grad-variance
~2^{-n}). Fix a moderately deep full ansatz (L=4), RANDOM params, scan n=4..12; measure
(i) grad-variance of <Z0> (BP signature, should fall ~exponentially in n) and (ii) the
Fisher effective dimension d_eff. This gives the preliminary evidence the reviewer asked
for: the mechanism's own substrate (the Fisher eigenvalues lambda_i, proportional to
grad-variance) is exponentially suppressed by BP, so that in the BP limit d_eff -> 0 even
as the nominal rank grows -- the regime our failure-mode analysis flags.
"""
import numpy as np, torch, pennylane as qml, math, json
def cnots_full(n): return [(i,j) for i in range(n) for j in range(i+1,n)]
def build(n,depth):
    dev=qml.device("lightning.qubit" if n>=10 else "default.qubit",wires=n)
    dm="adjoint" if n>=10 else "backprop"
    def ans(w):
        for l in range(depth):
            for q in range(n): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
            for (a,b) in cnots_full(n): qml.CNOT(wires=[a,b])
    @qml.qnode(dev,interface="torch",diff_method=dm)
    def qn1(x,w):
        for i in range(n): qml.RY(x[i],wires=i)
        ans(w); return qml.expval(qml.PauliZ(0))
    return qn1
def fisher_deff(qn1,w,Xs,sc,n):
    d=w.numel(); F=np.zeros((d,d))
    for i in range(len(Xs)):
        xi=torch.tensor(Xs[i]); w2=w.detach().clone().requires_grad_(True)
        f=qn1(xi,w2); f.backward()
        g=w2.grad.reshape(-1).numpy(); fv=float(f.detach())
        p=1/(1+math.exp(-sc*fv)); F+=(sc**2)*p*(1-p)*np.outer(g,g)
    F/=len(Xs); ev=np.clip(np.linalg.eigvalsh(F),0,None)
    return float(np.sum(np.log(1+50.0*ev))), float(ev.max())
if __name__=="__main__":
    depth=4; out=[]
    print(f"### BP vs qubit number: full ansatz, L={depth}, RANDOM params",flush=True)
    for n in [4,6,8,10,12]:
        deffs=[]; gvars=[]; lmaxs=[]
        S=12 if n<10 else 6
        for seed in range(S):
            torch.manual_seed(seed); np.random.seed(seed)
            qn1=build(n,depth); wshape=(depth,n,2)
            w=torch.tensor(np.random.uniform(0,2*math.pi,wshape).astype(np.float32),requires_grad=True)
            gs=[]
            for _ in range(30):
                x=torch.tensor(np.random.uniform(-1,1,n).astype(np.float32)*np.pi)
                w2=w.detach().clone().requires_grad_(True); f=qn1(x,w2); f.backward()
                gs.append(float(w2.grad.reshape(-1)[0]))
            gvars.append(float(np.var(gs)))
            Xs=(np.random.uniform(-1,1,(30,n)).astype(np.float32)*np.pi)
            de,lm=fisher_deff(qn1,w,Xs,2.0,n); deffs.append(de); lmaxs.append(lm)
        r=dict(n=n,gvar=float(np.mean(gvars)),deff=float(np.mean(deffs)),
               deff_se=float(np.std(deffs)/math.sqrt(len(deffs))),lmax=float(np.mean(lmaxs)),d=int(np.prod(wshape)))
        out.append(r)
        print(f"  n={n:2d}: grad-var={r['gvar']:.2e}  lambda_max={r['lmax']:.2e}  "
              f"d_eff={r['deff']:5.1f}±{r['deff_se']:.1f}  (nominal d={r['d']})",flush=True)
    # exponential-decay check on grad-var
    ns=[r['n'] for r in out]; lg=[math.log(r['gvar']) for r in out]
    slope=np.polyfit(ns,lg,1)[0]
    print(f"\n  log(grad-var) slope in n = {slope:+.3f}  (BP => negative, ~ -ln2={-math.log(2):.3f}/qubit)",flush=True)
    print("JSON "+json.dumps(out),flush=True)
    print("BP_NSCAN_DONE",flush=True)
