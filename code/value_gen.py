"""Multi-step RL: VALUE-FUNCTION generalization (Monte-Carlo policy evaluation, no
bootstrapping). Deterministic horizon-T MDP; V*(x)=sum_t gamma^t r(x_t) along the trajectory
(r = interaction rule) is a genuine multi-step value with interaction structure. Fit a VQC
value head <Z0> to V* on N training states; measure R^2 gap (train R^2 - held-out R^2).
Run: python value_gen.py <kind> <N> <seed>"""
import sys, json, numpy as np, torch, pennylane as qml
kind=sys.argv[1]; N=int(sys.argv[2]); seed=int(sys.argv[3]); depth=2; NQ=4; T=6; G=0.9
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
def r1(x): return 1.0 if (x[0]*x[1]-x[2]*x[3]+0.5*x[0]>0) else 0.0
def trans(x): return np.tanh(1.3*np.roll(x,1)+0.2*x)
def Vstar(X):
    out=[]
    for x0 in X:
        x=x0.copy(); v=0.0
        for t in range(T): v+=(G**t)*r1(x); x=trans(x)
        out.append(v)
    return np.array(out,dtype=np.float32)
Xtr=np.random.uniform(-1,1,(N,4)).astype(np.float32); Vtr=Vstar(Xtr)
Xte=np.random.uniform(-1,1,(1000,4)).astype(np.float32); Vte=Vstar(Xte)
mu,sd=Vtr.mean(),Vtr.std()+1e-6; ytr=(Vtr-mu)/sd; yte=(Vte-mu)/sd   # normalize target
w=torch.nn.Parameter(0.1*torch.randn((depth,NQ,2))); sc=torch.nn.Parameter(torch.tensor(1.0)); b=torch.nn.Parameter(torch.tensor(0.0))
opt=torch.optim.Adam([w,sc,b],lr=0.05)
Xt=torch.tensor(Xtr*np.pi).float(); yt=torch.tensor(ytr)
for it in range(800):
    pred=sc*qn(Xt,w)+b; loss=((pred-yt)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
def r2(X,y):
    with torch.no_grad(): p=(sc*qn(torch.tensor(X*np.pi).float(),w)+b).numpy()
    ss=((p-y)**2).sum(); tot=((y-y.mean())**2).sum(); return float(1-ss/tot)
tr=r2(Xtr,ytr); te=r2(Xte,yte)
res=dict(kind=kind,N=N,seed=seed,train_r2=round(tr,3),test_r2=round(te,3),gap=round(tr-te,3))
print("VG "+json.dumps(res),flush=True)
with open("value_gen.jsonl","a") as f: f.write(json.dumps(res)+"\n")
