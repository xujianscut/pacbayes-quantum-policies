"""
RL that WORKS: offline quantum value-function generalization.
Fit a VQC Q-function by Fitted-Q Iteration on a FIXED offline transition dataset from a
sample of training environments; measure the mean-squared Bellman error (MSBE) on training
vs held-out environments. gap = MSBE_test - MSBE_train. No rollout variance. Fixed rotation
params, vary only CNOT connectivity (none/full).
Run: python offline_fqi.py <kind:none|full> <seed>
"""
import sys, json, numpy as np, torch, pennylane as qml, gymnasium as gym
kind=sys.argv[1]; seed=int(sys.argv[2]); depth=2; N_QUBITS=4; GAMMA=0.95
torch.manual_seed(seed); np.random.seed(seed)
dev=qml.device("default.qubit",wires=N_QUBITS)
def cnots(k): return {"none":[],"full":[(i,j) for i in range(N_QUBITS) for j in range(i+1,N_QUBITS)]}[k]
@qml.qnode(dev,interface="torch",diff_method="backprop")
def circ(x,w):                              # x:(B,4) batched
    for i in range(N_QUBITS): qml.RY(x[:,i],wires=i)
    for l in range(depth):
        for q in range(N_QUBITS): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cnots(kind): qml.CNOT(wires=[a,b])
    return [qml.expval(qml.PauliZ(0)),qml.expval(qml.PauliZ(1))]
def make_cp(length,mp,g):
    e=gym.make("CartPole-v1"); u=e.unwrapped
    u.length=length; u.masspole=mp; u.gravity=g; u.total_mass=u.masspole+u.masscart; u.polemass_length=u.masspole*u.length
    return e
rng=np.random.default_rng(777)
def si(n): return [(rng.uniform(0.35,0.75),rng.uniform(0.05,0.5),rng.uniform(7,13)) for _ in range(n)]
train_inst=si(6); test_inst=si(20)
# state normalization
SC=np.array([2.4,3.0,0.21,3.0],dtype=np.float32)
def collect(insts,n_per):
    S=[];A=[];R=[];S2=[];D=[]
    for inst in insts:
        e=make_cp(*inst); s,_=e.reset(seed=int(rng.integers(1e6))); c=0
        while c<n_per:
            a=np.random.randint(2); s2,r,te,tr,_=e.step(a); done=te or tr
            S.append(s/SC);A.append(a);R.append(r);S2.append(s2/SC);D.append(float(done)); c+=1
            s=s2 if not done else e.reset()[0]
    return (torch.tensor(np.array(S),dtype=torch.float32),torch.tensor(A),
            torch.tensor(R,dtype=torch.float32),torch.tensor(np.array(S2),dtype=torch.float32),
            torch.tensor(D,dtype=torch.float32))
NTR=int(__import__('os').environ.get('NTR','6'))
tr=collect(train_inst,NTR); teD=collect(test_inst,120)
wshape=(depth,N_QUBITS,2); w=torch.nn.Parameter(0.1*torch.randn(wshape))
scale=torch.nn.Parameter(torch.tensor(10.0)); bias=torch.nn.Parameter(torch.tensor(10.0))
opt=torch.optim.Adam([w,scale,bias],lr=0.05)
def Qvals(S):                # returns (B,2)
    z=torch.stack(circ(torch.tanh(S)*np.pi,w),dim=-1)   # (B,2)
    return scale*z+bias
def msbe(data):
    S,A,R,S2,D=data
    with torch.no_grad():
        q=Qvals(S).gather(1,A.long().view(-1,1)).squeeze(1)
        q2=Qvals(S2).max(1).values
        y=R+GAMMA*(1-D)*q2
    return float(((q-y)**2).mean())
# Fitted-Q Iteration: target net fixed within each outer iter
S,A,R,S2,D=tr
for outer in range(40):
    with torch.no_grad():
        y=R+GAMMA*(1-D)*Qvals(S2).max(1).values      # target with current (frozen) Q
    for _ in range(15):                               # fit to fixed targets
        q=Qvals(S).gather(1,A.long().view(-1,1)).squeeze(1)
        loss=((q-y)**2).mean(); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([w,scale,bias],5.0); opt.step()
tr_msbe=msbe(tr); te_msbe=msbe(teD); gap=te_msbe-tr_msbe
res=dict(kind=kind,seed=seed,train_msbe=round(tr_msbe,3),test_msbe=round(te_msbe,3),gap=round(gap,3))
print("FQI "+json.dumps(res),flush=True)
with open("offline_fqi.jsonl","a") as f: f.write(json.dumps(res)+"\n")
