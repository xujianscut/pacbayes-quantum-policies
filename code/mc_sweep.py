"""N-sweep version of mc_posterior.py: stochastic pi_Q gap + certified bound vs N,
so Figure 1 can plot the object the bound actually certifies instead of the
deterministic gap. Writes mc_sweep.jsonl."""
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
    det_gap=acc_at(wdet,Xtr,ytr)-acc_at(wdet,Xte,yte)
    Xs=(np.random.uniform(-1,1,(40,4)).astype(np.float32)*np.pi)
    F=fisher(qn1,w,Xs,scv); ev,U=np.linalg.eigh(F); ev=np.clip(ev,0,None)
    deff=float(np.sum(np.log(1+GAMMA*ev)))
    sd=TAU2**0.5/np.sqrt(1.0+GAMMA*ev)
    rng=np.random.default_rng(1000+seed); tr=[]; te=[]
    for _ in range(K_SAMPLES):
        ws=wdet+U@(sd*rng.standard_normal(len(ev)))
        tr.append(acc_at(ws,Xtr,ytr)); te.append(acc_at(ws,Xte,yte))
    dth2=float(((w.detach()-w0)**2).sum()); C=dth2/(2*TAU2)+0.5*deff
    bound=math.sqrt((C+math.log(2*math.sqrt(Ntr)/DELTA))/(2*Ntr))
    return dict(kind=k,N=Ntr,seed=seed,st_gap=float(np.mean(tr)-np.mean(te)),
                det_gap=det_gap,deff=deff,bound=bound)
SEEDS=int(sys.argv[1]) if len(sys.argv)>1 else 8
out=open("mc_sweep.jsonl","w")
for k,Ntr in itertools.product(["none","linear","full"],[16,32,64,128]):
    for s in range(SEEDS):
        r=run(k,2,Ntr,s); out.write(json.dumps(r)+"\n"); out.flush()
    print(f"done {k} N={Ntr}",flush=True)
out.close(); print("ALL DONE",flush=True)
