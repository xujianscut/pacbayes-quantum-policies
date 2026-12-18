"""
RL that WORKS: quantum contextual bandit (one-step RL) generalization.
Context x~U[-1,1]^4; optimal action depends on an INTERACTION rule
a*(x)=1[ x1 x2 - x3 x4 + 0.5 x1 > 0 ]; reward r=1 iff chosen action=a*. The policy is a
VQC trained by REINFORCE on BANDIT feedback (only the reward, not the label) over a small
set of N training contexts; we measure train vs held-out expected reward. Fixed rotation
params, vary only CNOT connectivity (none/full).
Run: python quantum_bandit.py <kind> <N> <seed>
"""
import sys, json, numpy as np, torch, pennylane as qml
kind=sys.argv[1]; N=int(sys.argv[2]); seed=int(sys.argv[3]); depth=2; N_QUBITS=4
torch.manual_seed(seed); np.random.seed(seed)
dev=qml.device("default.qubit",wires=N_QUBITS)
def cnots(k): return {"none":[],"linear":[(i,i+1) for i in range(N_QUBITS-1)],"full":[(i,j) for i in range(N_QUBITS) for j in range(i+1,N_QUBITS)]}[k]
@qml.qnode(dev,interface="torch",diff_method="backprop")
def circ(x,w):                      # x:(B,4)
    for i in range(N_QUBITS): qml.RY(x[:,i],wires=i)
    for l in range(depth):
        for q in range(N_QUBITS): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cnots(kind): qml.CNOT(wires=[a,b])
    return [qml.expval(qml.PauliZ(0)),qml.expval(qml.PauliZ(1))]
def astar(X): return (np.sign(X[:,0]*X[:,1]-X[:,2]*X[:,3]+0.5*X[:,0])>0).astype(np.int64)
Xtr=np.random.uniform(-1,1,(N,4)).astype(np.float32); atr=astar(Xtr)
Xte=np.random.uniform(-1,1,(600,4)).astype(np.float32); ate=astar(Xte)
wshape=(depth,N_QUBITS,2); w=torch.nn.Parameter(0.1*torch.randn(wshape)); sc=torch.nn.Parameter(torch.tensor(2.0))
opt=torch.optim.Adam([w,sc],lr=0.1)
def logits(X): return sc*torch.stack(circ(torch.tensor(X*np.pi,dtype=torch.float32),w),dim=-1)  # (B,2)
Xtr_pi=Xtr; baseline=0.5
for ep in range(500):
    p=torch.softmax(logits(Xtr_pi),dim=-1)              # (N,2)
    a=torch.multinomial(p,1).squeeze(1)                 # sampled actions (bandit)
    r=torch.tensor((a.numpy()==atr).astype(np.float32)) # bandit reward (no label leak)
    logpa=torch.log(p.gather(1,a.view(-1,1)).squeeze(1)+1e-8)
    baseline=0.95*baseline+0.05*float(r.mean())
    loss=-((r-baseline)*logpa).mean()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([w,sc],5.0); opt.step()
def rew(X,ast):
    with torch.no_grad(): a=torch.argmax(logits(X),dim=-1).numpy()
    return float(np.mean(a==ast))
tr=rew(Xtr,atr); te=rew(Xte,ate); gap=tr-te
res=dict(kind=kind,N=N,seed=seed,train_rew=round(tr,3),test_rew=round(te,3),gap=round(gap,3))
print("BANDIT "+json.dumps(res),flush=True)
with open("quantum_bandit.jsonl","a") as f: f.write(json.dumps(res)+"\n")
