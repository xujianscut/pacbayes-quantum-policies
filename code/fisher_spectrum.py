"""Dump Fisher eigenvalue spectra for none/linear/full (trained, d2) for a spectrum figure."""
import numpy as np, torch, pennylane as qml, json, math
np.random.seed(1); torch.manual_seed(1); NQ=4; depth=2
dev=qml.device("default.qubit",wires=NQ)
def cn(k): return {"none":[],"linear":[(i,i+1) for i in range(NQ-1)],"full":[(i,j) for i in range(NQ) for j in range(i+1,NQ)]}[k]
def teach(X): return np.sign(X[:,0]*X[:,1]-X[:,2]*X[:,3]+0.5*X[:,0]).astype(np.float32)
def make(kind):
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
out={}
Xtr=np.random.uniform(-1,1,(64,4)).astype(np.float32); ytr=teach(Xtr)
for kind in ["none","linear","full"]:
    torch.manual_seed(1); np.random.seed(1)
    qn,qn1=make(kind); w=torch.nn.Parameter(0.1*torch.randn((depth,NQ,2))); sc=torch.nn.Parameter(torch.tensor(2.0))
    opt=torch.optim.Adam([w,sc],lr=0.08); Xt=torch.tensor(Xtr*np.pi).float(); yt=torch.tensor((ytr+1)/2).float()
    for it in range(600):
        p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype)); opt.zero_grad(); loss.backward(); opt.step()
    Xs=np.random.uniform(-1,1,(40,4)).astype(np.float32)*np.pi; d=w.numel(); F=np.zeros((d,d))
    for i in range(len(Xs)):
        w2=w.detach().clone().requires_grad_(True); f=qn1(torch.tensor(Xs[i]).float(),w2); f.backward()
        g=w2.grad.reshape(-1).numpy(); fv=float(f.detach()); p=1/(1+math.exp(-float(sc)*fv)); F+=(float(sc)**2)*p*(1-p)*np.outer(g,g)
    ev=np.sort(np.clip(np.linalg.eigvalsh(F/len(Xs)),0,None))[::-1]
    out[kind]=ev.tolist()
    print(f"{kind}: top eigs {[round(x,4) for x in ev[:6]]}",flush=True)
json.dump(out, open("fisher_spectrum.json","w")); print("SPEC_DONE",flush=True)
