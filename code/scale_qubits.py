"""Scale test: does entanglement->gap persist at n=6,8 qubits? Single-observable readout.
Run: python scale_qubits.py <kind> <nq> <N> <seed>"""
import sys, json, numpy as np, torch, pennylane as qml
kind=sys.argv[1]; NQ=int(sys.argv[2]); N=int(sys.argv[3]); seed=int(sys.argv[4]); depth=2
torch.manual_seed(seed); np.random.seed(seed)
dev=qml.device("default.qubit",wires=NQ)
def cn(k): return {"none":[],"linear":[(i,i+1) for i in range(NQ-1)],"full":[(i,j) for i in range(NQ) for j in range(i+1,NQ)]}[k]
@qml.qnode(dev,interface="torch",diff_method="backprop")
def qn(x,w):
    for i in range(NQ): qml.RY(x[:,i],wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(kind): qml.CNOT(wires=[a,b])
    return qml.expval(qml.PauliZ(0))
def teach(X):
    s=0.5*X[:,0]
    for i in range(0,NQ-1,2): s=s+((-1)**(i//2))*X[:,i]*X[:,i+1]
    return np.sign(s).astype(np.float32)
Xtr=np.random.uniform(-1,1,(N,NQ)).astype(np.float32); ytr=teach(Xtr)
Xte=np.random.uniform(-1,1,(2000,NQ)).astype(np.float32); yte=teach(Xte)
w=torch.nn.Parameter(0.1*torch.randn((depth,NQ,2))); sc=torch.nn.Parameter(torch.tensor(2.0))
opt=torch.optim.Adam([w,sc],lr=0.08)
Xt=torch.tensor((Xtr*np.pi).astype(np.float32)); yt=torch.tensor(((ytr+1)/2).astype(np.float32))
for it in range(700):
    p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype))
    opt.zero_grad(); loss.backward(); opt.step()
def acc(X,y):
    with torch.no_grad(): z=qn(torch.tensor((X*np.pi).astype(np.float32)),w).numpy()
    pr=np.sign(z*float(sc)); pr[pr==0]=1; return float(np.mean(pr==y))
tr=acc(Xtr,ytr); te=acc(Xte,yte)
res=dict(kind=kind,nq=NQ,N=N,seed=seed,train=round(tr,3),test=round(te,3),gap=round(tr-te,3))
print("SCALE "+json.dumps(res),flush=True)
with open("scale_qubits.jsonl","a") as f: f.write(json.dumps(res)+"\n")
