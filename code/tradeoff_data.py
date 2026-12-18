"""Regenerate the data behind fig_tradeoff: train/test accuracy and deff per
connectivity at N=64, so the figure can be redrawn with the corrected axis name."""
import numpy as np, torch, pennylane as qml, math, json
N_QUBITS=4; GAMMA=50.0
dev=qml.device("default.qubit",wires=N_QUBITS)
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
def run(k,Ntr,seed,depth=2):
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
    def acc(X,y):
        with torch.no_grad(): z=qn(torch.tensor((X*np.pi).astype(np.float32)),w).numpy()
        pr=np.sign(z*scv); pr[pr==0]=1; return float(np.mean(pr==y))
    Xs=(np.random.uniform(-1,1,(40,4)).astype(np.float32)*np.pi); d=w.numel(); F=np.zeros((d,d))
    for i in range(len(Xs)):
        xi=torch.tensor(Xs[i]); w2=w.detach().clone().requires_grad_(True)
        fv=qn1(xi,w2); fv.backward(); g=w2.grad.reshape(-1).numpy(); f0=float(fv.detach())
        p=1/(1+math.exp(-scv*f0)); F+=(scv**2)*p*(1-p)*np.outer(g,g)
    ev=np.clip(np.linalg.eigvalsh(F/len(Xs)),0,None)
    return dict(kind=k,N=Ntr,seed=seed,train_acc=acc(Xtr,ytr),test_acc=acc(Xte,yte),
                deff=float(np.sum(np.log(1+GAMMA*ev))))
out=open("tradeoff_data.jsonl","w")
for k in ["none","linear","full"]:
    for s in range(8):
        out.write(json.dumps(run(k,64,s))+"\n"); out.flush()
    print("done "+k,flush=True)
out.close(); print("ALL DONE",flush=True)
