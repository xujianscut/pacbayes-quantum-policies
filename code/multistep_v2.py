"""Multi-step MDP v2 (robust): finite-horizon interaction MDP, deterministic transitions,
VQC Q-function by Fitted-Q Iteration (genuine bootstrapping). Metric = greedy per-step
ACTION ACCURACY on training-init vs held-out-init trajectories. Single-observable per action.
Run: python multistep_v2.py <kind> <Ninit> <seed>"""
import sys, json, numpy as np, torch, pennylane as qml
kind=sys.argv[1]; Ninit=int(sys.argv[2]); seed=int(sys.argv[3]); depth=2; NQ=4; T=5; G=0.9
torch.manual_seed(seed); np.random.seed(seed)
dev=qml.device("default.qubit",wires=NQ)
def cn(k): return {"none":[],"linear":[(i,i+1) for i in range(NQ-1)],"full":[(i,j) for i in range(NQ) for j in range(i+1,NQ)]}[k]
@qml.qnode(dev,interface="torch",diff_method="backprop")
def circ(x,w):
    for i in range(NQ): qml.RY(x[:,i],wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(kind): qml.CNOT(wires=[a,b])
    return [qml.expval(qml.PauliZ(0)),qml.expval(qml.PauliZ(1))]
def astar(x): return int(x[0]*x[1]-x[2]*x[3]+0.5*x[0]>0)
def trans(x): return np.tanh(1.3*np.roll(x,1)+0.2*x)
w=torch.nn.Parameter(0.1*torch.randn((depth,NQ,2))); sc=torch.nn.Parameter(torch.tensor(2.0)); bias=torch.nn.Parameter(torch.tensor(1.0))
opt=torch.optim.Adam([w,sc,bias],lr=0.03)
def Q(X): z=torch.stack(circ(torch.tensor(np.asarray(X)*np.pi,dtype=torch.float32),w),dim=-1); return sc*z+bias
def gather(inits):
    S=[];A=[];R=[];S2=[];D=[]
    for x0 in inits:
        x=x0.copy()
        for t in range(T):
            a=np.random.randint(2); r=float(a==astar(x)); x2=trans(x)
            S.append(x);A.append(a);R.append(r);S2.append(x2);D.append(1.0 if t==T-1 else 0.0); x=x2
    return np.array(S,dtype=np.float32),np.array(A),np.array(R,dtype=np.float32),np.array(S2,dtype=np.float32),np.array(D,dtype=np.float32)
tr_inits=np.random.uniform(-1,1,(Ninit,4)).astype(np.float32); te_inits=np.random.uniform(-1,1,(300,4)).astype(np.float32)
S,A,R,S2,D=gather(tr_inits); At=torch.tensor(A); Rt=torch.tensor(R); Dt=torch.tensor(D)
for outer in range(60):
    with torch.no_grad(): y=Rt+G*(1-Dt)*Q(S2).max(1).values
    for _ in range(12):
        q=Q(S).gather(1,At.long().view(-1,1)).squeeze(1); loss=((q-y)**2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([w,sc,bias],5.0); opt.step()
def greedy_acc(inits):
    correct=0;tot=0
    for x0 in inits:
        x=x0.copy()
        for t in range(T):
            with torch.no_grad(): a=int(torch.argmax(Q(x[None])[0]))
            correct+=int(a==astar(x)); tot+=1; x=trans(x)
    return correct/tot
tr=greedy_acc(tr_inits); te=greedy_acc(te_inits)
res=dict(kind=kind,Ninit=Ninit,seed=seed,train_acc=round(tr,3),test_acc=round(te,3),gap=round(tr-te,3))
print("MDP2 "+json.dumps(res),flush=True)
with open("multistep_v2.jsonl","a") as f: f.write(json.dumps(res)+"\n")
