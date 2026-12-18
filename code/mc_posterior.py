"""
Reviewer point #4: the PAC-Bayes bound certifies the STOCHASTIC predictor pi_Q, but the
paper reports the gap of the deterministic trained theta and calls it certified. This
script removes the bridge (Lemma 1) entirely by evaluating pi_Q directly by Monte Carlo.

For each (connectivity, N): train theta as in pb_final.py, build the Gauss-Newton posterior
Sigma = tau^2 (I + gamma F)^-1, draw K parameter samples, and report
  - stochastic train / test accuracy of pi_Q  (mean over posterior samples)
  - stochastic gap                            <- the object Eq.(4) actually bounds
  - deterministic gap of theta                <- what the paper currently reports
  - the certified bound, same formula as Table 5
so that theorem and experiment refer to the same object, and we can check whether the
deterministic and stochastic rankings agree empirically.
"""
import numpy as np, torch, pennylane as qml, itertools, math, json, sys
N_QUBITS=4
dev=qml.device("default.qubit",wires=N_QUBITS)
TAU2=1.0; GAMMA=50.0; DELTA=0.05; K_SAMPLES=64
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
    def qn1(x,w):
        for i in range(N_QUBITS): qml.RY(x[i],wires=i)
        ans(w,k,depth); return qml.expval(qml.PauliZ(0))
    return qn,qn1
def fisher(qn1,w,Xs,sc):
    d=w.numel(); F=np.zeros((d,d))
    for i in range(len(Xs)):
        xi=torch.tensor(Xs[i]); w2=w.detach().clone().requires_grad_(True)
        f=qn1(xi,w2); f.backward()
        g=w2.grad.reshape(-1).numpy(); fv=float(f.detach())
        p=1/(1+math.exp(-sc*fv)); F+=(sc**2)*p*(1-p)*np.outer(g,g)
    return F/len(Xs)
def run(k,depth,Ntr,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr=np.random.uniform(-1,1,(Ntr,4)).astype(np.float32); ytr=teacher(Xtr)
    Xte=np.random.uniform(-1,1,(400,4)).astype(np.float32); yte=teacher(Xte)
    qn,qn1=qnodes(k,depth); wshape=(depth,N_QUBITS,2)
    w0=0.1*torch.randn(wshape); w=torch.nn.Parameter(w0.clone()); sc=torch.nn.Parameter(torch.tensor(2.0))
    opt=torch.optim.Adam([w,sc],lr=0.08)
    Xt=torch.tensor((Xtr*np.pi).astype(np.float32)); yt=torch.tensor(((ytr+1)/2).astype(np.float32))
    for it in range(600):
        p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype))
        opt.zero_grad(); loss.backward(); opt.step()
    scv=float(sc)
    def acc_at(wvec,X,y):
        ww=torch.tensor(wvec.reshape(wshape).astype(np.float32))
        with torch.no_grad(): z=qn(torch.tensor((X*np.pi).astype(np.float32)),ww).numpy()
        pr=np.sign(z*scv); pr[pr==0]=1; return float(np.mean(pr==y))
    wdet=w.detach().numpy().reshape(-1)
    det_tr=acc_at(wdet,Xtr,ytr); det_te=acc_at(wdet,Xte,yte)
    # Gauss-Newton posterior Sigma = tau^2 (I + gamma F)^-1
    Xs=(np.random.uniform(-1,1,(40,4)).astype(np.float32)*np.pi)
    F=fisher(qn1,w,Xs,scv)
    ev,U=np.linalg.eigh(F); ev=np.clip(ev,0,None)
    deff=float(np.sum(np.log(1+GAMMA*ev)))
    sqrt_scale=TAU2**0.5/np.sqrt(1.0+GAMMA*ev)          # posterior sd along each Fisher eigendirection
    rng=np.random.default_rng(1000+seed)
    st_tr=[]; st_te=[]
    for _ in range(K_SAMPLES):
        z=rng.standard_normal(len(ev))
        wsamp=wdet+U@(sqrt_scale*z)
        st_tr.append(acc_at(wsamp,Xtr,ytr)); st_te.append(acc_at(wsamp,Xte,yte))
    dth2=float(((w.detach()-w0)**2).sum())
    C=dth2/(2*TAU2)+0.5*deff
    bound=math.sqrt((C+math.log(2*math.sqrt(Ntr)/DELTA))/(2*Ntr))
    return dict(det_train=det_tr,det_test=det_te,det_gap=det_tr-det_te,
                st_train=float(np.mean(st_tr)),st_test=float(np.mean(st_te)),
                st_gap=float(np.mean(st_tr)-np.mean(st_te)),
                st_gap_sd=float(np.std(np.array(st_tr)-np.array(st_te))),
                deff=deff,dth2=dth2,C=C,bound=bound)
SEEDS=int(sys.argv[1]) if len(sys.argv)>1 else 8
rows=[]
for k,Ntr in itertools.product(["none","linear","full"],[16,64]):
    a=[run(k,2,Ntr,s) for s in range(SEEDS)]
    r={"k":k,"N":Ntr}
    for kk in a[0]: r[kk]=float(np.mean([x[kk] for x in a]))
    r["st_gap_sem"]=float(np.std([x["st_gap"] for x in a])/math.sqrt(SEEDS))
    r["det_gap_sem"]=float(np.std([x["det_gap"] for x in a])/math.sqrt(SEEDS))
    rows.append(r); print("ROW "+json.dumps({x:(round(r[x],4) if isinstance(r[x],float) else r[x]) for x in r}),flush=True)
print("\n=== pi_Q (stochastic, what Eq.4 bounds) vs theta (deterministic, what we report) ===",flush=True)
print(f"{'N':>4} {'conn':>7} | {'st_gap':>16} {'det_gap':>16} | {'st_test':>8} {'det_test':>8} | {'deff':>6} {'bound':>6}",flush=True)
for r in rows:
    print(f"{r['N']:>4} {r['k']:>7} | {r['st_gap']:>7.3f}+-{r['st_gap_sem']:<7.3f} {r['det_gap']:>7.3f}+-{r['det_gap_sem']:<7.3f} | {r['st_test']:>8.3f} {r['det_test']:>8.3f} | {r['deff']:>6.1f} {r['bound']:>6.3f}",flush=True)
print("\nvalid (bound >= st_gap) for every row:",all(r["bound"]>=r["st_gap"] for r in rows),flush=True)
for N in [16,64]:
    sub=[r for r in rows if r["N"]==N]
    o_st=[r["k"] for r in sorted(sub,key=lambda r:r["st_gap"])]
    o_det=[r["k"] for r in sorted(sub,key=lambda r:r["det_gap"])]
    o_bd=[r["k"] for r in sorted(sub,key=lambda r:r["bound"])]
    print(f"N={N}: ranking stochastic {o_st} | deterministic {o_det} | bound {o_bd} | agree={o_st==o_det==o_bd}",flush=True)
