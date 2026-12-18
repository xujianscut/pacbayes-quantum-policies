"""Deliver multi-step RL: end-to-end policy learning by REINFORCE on multi-step return, with a
value baseline (lower variance), longer horizon T=8, small train-init set (overfitting shows),
deterministic transitions (greedy return deterministic -> only seed variance). Measure return
generalization gap across held-out initial states. Run: python policy_mdp2.py <kind> <N> <seed>"""
import sys,json,numpy as np,torch,pennylane as qml
kind=sys.argv[1]; N=int(sys.argv[2]); seed=int(sys.argv[3]); depth=2; NQ=4; T=8
torch.manual_seed(seed); np.random.seed(seed)
dev=qml.device("default.qubit",wires=NQ)
def cn(k): return {"none":[],"linear":[(i,i+1) for i in range(NQ-1)],"full":[(i,j) for i in range(NQ) for j in range(i+1,NQ)]}[k]
@qml.qnode(dev,interface="torch",diff_method="backprop")
def qn(x,w):
    for i in range(NQ): qml.RY(x[i],wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
        for (a,b) in cn(kind): qml.CNOT(wires=[a,b])
    return qml.expval(qml.PauliZ(0))
def astar(x): return int(x[0]*x[1]-x[2]*x[3]+0.5*x[0]>0)
def tgood(x): return np.tanh(1.3*np.roll(x,1)+0.2*x)
def tbad(x): return np.tanh(-1.1*np.roll(x,-1)+0.1*x)
w=torch.nn.Parameter(0.1*torch.randn((depth,NQ,2))); sc=torch.nn.Parameter(torch.tensor(2.0))
V=torch.nn.Sequential(torch.nn.Linear(4,32),torch.nn.Tanh(),torch.nn.Linear(32,1))  # value baseline
popt=torch.optim.Adam([w,sc],lr=0.03); vopt=torch.optim.Adam(V.parameters(),lr=0.01)
def p1(x): return torch.sigmoid(sc*qn(torch.tensor(x*np.pi).float(),w))
tr_init=np.random.uniform(-1,1,(N,4)).astype(np.float32); te_init=np.random.uniform(-1,1,(200,4)).astype(np.float32)
def episode(x0,greedy=False):
    x=x0.copy(); lp=[]; states=[]; rews=[]
    for t in range(T):
        p=p1(x)
        if greedy: a=int(p.item()>0.5)
        else: a=int(torch.bernoulli(p).item()); lp.append(torch.log(p if a==1 else 1-p)); states.append(x.copy())
        r=1.0 if a==astar(x) else 0.0; rews.append(r); x=tgood(x) if a==astar(x) else tbad(x)
    return lp,states,rews
for ep in range(700):
    idx=np.random.randint(N); lp,states,rews=episode(tr_init[idx])
    if not lp: continue
    G=0; rtg=[]
    for r in reversed(rews): G=r+0.97*G; rtg.append(G)
    rtg=torch.tensor(list(reversed(rtg)),dtype=torch.float32)
    Sb=torch.tensor(np.array(states),dtype=torch.float32); v=V(Sb).squeeze(-1)
    adv=(rtg-v.detach())
    ploss=-(torch.stack(lp)*adv).sum(); popt.zero_grad(); ploss.backward(); torch.nn.utils.clip_grad_norm_([w,sc],5.0); popt.step()
    vloss=((v-rtg)**2).mean(); vopt.zero_grad(); vloss.backward(); vopt.step()
def avg_ret(inits):
    with torch.no_grad(): return float(np.mean([sum(episode(x,greedy=True)[2]) for x in inits]))
tr=avg_ret(tr_init); te=avg_ret(te_init)
res=dict(kind=kind,N=N,seed=seed,train_ret=round(tr,3),test_ret=round(te,3),gap=round(tr-te,3))
print("PM2 "+json.dumps(res),flush=True)
open("policy_mdp2.jsonl","a").write(json.dumps(res)+"\n")
