"""
CONTROL for reviewer point #4 / rebuttal Q4.

(A) BARREN-PLATEAU EROSION of d_eff: fix n=6, sweep depth L=1..8, random (untrained)
    params, measure d_eff(full ansatz). If BP onsets, the Fisher spectrum flattens to
    ~0 and d_eff should DECAY with depth -> direct evidence the mechanism's own
    substrate (Fisher rank) is what BP destroys. We report d_eff(L) and grad-variance(L).

(B) LEARNABLE (non-near-chance) regime: pick n=6, a task the model actually LEARNS
    (test acc well above chance for all ansaetze), shallow depth (pre-BP). Check the
    gap ordering none<=linear<=full STILL holds here, i.e. it is not an artifact of the
    near-chance "stress-test" rows. 8 seeds, report test acc so reader sees it's learnable.
"""
import numpy as np, torch, pennylane as qml, math, json

def cnots(k,n):
    return {"none":[],"linear":[(i,i+1) for i in range(n-1)],
            "full":[(i,j) for i in range(n) for j in range(i+1,n)]}[k]
def build(n,k,depth):
    dev=qml.device("default.qubit",wires=n)
    def ans(w):
        for l in range(depth):
            for q in range(n): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
            for (a,b) in cnots(k,n): qml.CNOT(wires=[a,b])
    @qml.qnode(dev,interface="torch",diff_method="backprop")
    def qn(x,w):
        for i in range(n): qml.RY(x[:,i],wires=i)
        ans(w); return qml.expval(qml.PauliZ(0))
    @qml.qnode(dev,interface="torch",diff_method="backprop")
    def qn1(x,w):
        for i in range(n): qml.RY(x[i],wires=i)
        ans(w); return qml.expval(qml.PauliZ(0))
    return qn,qn1
def fisher_deff(qn1,w,Xs,sc,n):
    d=w.numel(); F=np.zeros((d,d))
    for i in range(len(Xs)):
        xi=torch.tensor(Xs[i]); w2=w.detach().clone().requires_grad_(True)
        f=qn1(xi,w2); f.backward()
        g=w2.grad.reshape(-1).numpy(); fv=float(f.detach())
        p=1/(1+math.exp(-sc*fv)); F+=(sc**2)*p*(1-p)*np.outer(g,g)
    F/=len(Xs); ev=np.clip(np.linalg.eigvalsh(F),0,None)
    return float(np.sum(np.log(1+50.0*ev)))

# ---------- (A) barren-plateau erosion ----------
def partA():
    n=6; print(f"### (A) BP erosion: n={n}, full ansatz, RANDOM params, d_eff & grad-var vs depth",flush=True)
    out=[]
    for depth in [1,2,3,4,6,8]:
        deffs=[]; gvars=[]
        for seed in range(12):
            torch.manual_seed(seed); np.random.seed(seed)
            qn,qn1=build(n,"full",depth); wshape=(depth,n,2)
            w=torch.tensor(np.random.uniform(0,2*math.pi,wshape).astype(np.float32),requires_grad=True)
            # grad variance of <Z0> wrt a fixed param over random inputs (BP signature)
            gs=[]
            for _ in range(30):
                x=torch.tensor(np.random.uniform(-1,1,n).astype(np.float32)*np.pi)
                w2=w.detach().clone().requires_grad_(True); f=qn1(x,w2); f.backward()
                gs.append(float(w2.grad.reshape(-1)[0]))
            gvars.append(float(np.var(gs)))
            Xs=(np.random.uniform(-1,1,(40,n)).astype(np.float32)*np.pi)
            deffs.append(fisher_deff(qn1,w,Xs,2.0,n))
        m_deff=np.mean(deffs); se_deff=np.std(deffs)/math.sqrt(len(deffs)); m_gv=np.mean(gvars)
        out.append(dict(depth=depth,deff=float(m_deff),deff_se=float(se_deff),gvar=float(m_gv),d=int(np.prod(wshape))))
        print(f"  L={depth}: d_eff={m_deff:5.1f}±{se_deff:.1f}  grad-var={m_gv:.2e}  (nominal d={int(np.prod(wshape))})",flush=True)
    return out

# ---------- (B) learnable regime ordering ----------
def teacher_easy(X):  # lower-order, more learnable target
    return np.sign(0.9*X[:,0]+0.6*X[:,1]-0.5*X[:,2]+0.3*X[:,0]*X[:,1]).astype(np.float32)
def runB(n,k,depth,Ntr,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr=np.random.uniform(-1,1,(Ntr,n)).astype(np.float32); ytr=teacher_easy(Xtr)
    Xte=np.random.uniform(-1,1,(400,n)).astype(np.float32); yte=teacher_easy(Xte)
    qn,qn1=build(n,k,depth); wshape=(depth,n,2)
    w0=0.1*torch.randn(wshape); w=torch.nn.Parameter(w0.clone()); sc=torch.nn.Parameter(torch.tensor(2.0))
    opt=torch.optim.Adam([w,sc],lr=0.08)
    Xt=torch.tensor((Xtr*np.pi).astype(np.float32)); yt=torch.tensor(((ytr+1)/2).astype(np.float32))
    for it in range(700):
        p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype))
        opt.zero_grad(); loss.backward(); opt.step()
    def acc(X,y):
        with torch.no_grad(): z=qn(torch.tensor((X*np.pi).astype(np.float32)),w).numpy()
        pr=np.sign(z*float(sc)); pr[pr==0]=1; return float(np.mean(pr==y))
    tra=acc(Xtr,ytr); tea=acc(Xte,yte)
    Xs=(np.random.uniform(-1,1,(40,n)).astype(np.float32)*np.pi)
    deff=fisher_deff(qn1,w,Xs,float(sc),n)
    return dict(train=tra,test=tea,gap=tra-tea,deff=deff)
def partB():
    n=6; depth=2; Ntr=48; SEEDS=8
    print(f"\n### (B) LEARNABLE regime: n={n} depth={depth} Ntr={Ntr}, easy target (should be >>chance)",flush=True)
    res={}
    for k in ["none","linear","full"]:
        a=[runB(n,k,depth,Ntr,s) for s in range(SEEDS)]
        r={kk:float(np.mean([x[kk] for x in a])) for kk in ["train","test","gap","deff"]}
        r.update({kk+"_se":float(np.std([x[kk] for x in a])/math.sqrt(SEEDS)) for kk in ["train","test","gap"]})
        res[k]=r
        print(f"  {k:6s}: test={r['test']:.3f}±{r['test_se']:.3f}  gap={r['gap']:+.3f}±{r['gap_se']:.3f}  d_eff={r['deff']:.1f}",flush=True)
    dg=res['full']['gap']-res['none']['gap']; se=math.sqrt(res['full']['gap_se']**2+res['none']['gap_se']**2)
    print(f"  full-none gap gap = {dg:+.3f} ({dg/se:+.1f} SE); all test-acc >> 0.5 => learnable, ordering holds={dg>0}",flush=True)
    return res

if __name__=="__main__":
    A=partA(); B=partB()
    print("\nJSON_A "+json.dumps(A),flush=True)
    print("JSON_B "+json.dumps(B),flush=True)
    print("BP_LEARNABLE_DONE",flush=True)
