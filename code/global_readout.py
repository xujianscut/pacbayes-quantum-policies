"""
CONTROL for reviewer point #1 / rebuttal Q1:
Does the entanglement->gap ordering (none<linear<full at fixed nominal params)
survive a GLOBAL readout (1/n) sum_i <Z_i>, or is it an artifact of the single
LOCAL readout <Z_0> (where rotations on wires 1..n-1 have zero gradient when
un-entangled = "dead params")?

Prediction of the reviewer's mechanism: under local readout, none has few LIVE
params (only wire 0 reaches the readout) -> small d_eff/gap; entanglement recruits
dead params -> large d_eff/gap. Under GLOBAL readout every wire feeds the readout,
so even none has all params live -> none's d_eff should JUMP and the none-vs-full
gap gap should COMPRESS.

We measure, per (readout, ansatz): d_eff (log-det Fisher, gamma=50), Fisher
participation ratio, live-param fraction (rank of Fisher), train/test gap. 8 seeds.
"""
import numpy as np, torch, pennylane as qml, itertools, math, json
from scipy.stats import spearmanr

def teacher(X): return np.sign(X[:,0]*X[:,1]-X[:,2]*X[:,3]+0.5*X[:,0]).astype(np.float32)
def cnots(k,n):
    return {"none":[],"linear":[(i,i+1) for i in range(n-1)],
            "full":[(i,j) for i in range(n) for j in range(i+1,n)]}[k]

def build(n,k,depth,readout):
    dev=qml.device("default.qubit",wires=n)
    def ans(w):
        for l in range(depth):
            for q in range(n): qml.RY(w[l,q,0],wires=q); qml.RZ(w[l,q,1],wires=q)
            for (a,b) in cnots(k,n): qml.CNOT(wires=[a,b])
    def obs():
        if readout=="local": return qml.expval(qml.PauliZ(0))
        H=qml.Hamiltonian([1.0/n]*n,[qml.PauliZ(i) for i in range(n)])   # global mean (1/n) sum_i Z_i
        return qml.expval(H)
    @qml.qnode(dev,interface="torch",diff_method="backprop")
    def qn(x,w):
        for i in range(n): qml.RY(x[:,i],wires=i)
        ans(w); return obs()
    @qml.qnode(dev,interface="torch",diff_method="backprop")
    def qn1(x,w):
        for i in range(n): qml.RY(x[i],wires=i)
        ans(w); return obs()
    return qn,qn1

def fisher(qn1,w,Xs,sc,n):
    d=w.numel(); F=np.zeros((d,d))
    for i in range(len(Xs)):
        xi=torch.tensor(Xs[i]); w2=w.detach().clone().requires_grad_(True)
        f=qn1(xi,w2); f.backward()
        g=w2.grad.reshape(-1).numpy(); fv=float(f.detach())
        p=1/(1+math.exp(-sc*fv)); F+=(sc**2)*p*(1-p)*np.outer(g,g)
    F/=len(Xs)
    ev=np.clip(np.linalg.eigvalsh(F),0,None)
    pr=(ev.sum()**2)/(np.sum(ev**2)+1e-12)
    dld50=float(np.sum(np.log(1+50.0*ev)))
    rank=int(np.sum(ev>1e-6*(ev.max()+1e-12)))          # # live directions
    return pr,dld50,rank,d

def run(n,k,depth,readout,Ntr,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr=np.random.uniform(-1,1,(Ntr,n)).astype(np.float32); ytr=teacher(Xtr)
    Xte=np.random.uniform(-1,1,(400,n)).astype(np.float32); yte=teacher(Xte)
    qn,qn1=build(n,k,depth,readout); wshape=(depth,n,2)
    w0=0.1*torch.randn(wshape); w=torch.nn.Parameter(w0.clone()); sc=torch.nn.Parameter(torch.tensor(2.0))
    opt=torch.optim.Adam([w,sc],lr=0.08)
    Xt=torch.tensor((Xtr*np.pi).astype(np.float32)); yt=torch.tensor(((ytr+1)/2).astype(np.float32))
    for it in range(600):
        p=torch.sigmoid(sc*qn(Xt,w)); loss=torch.nn.functional.binary_cross_entropy(p,yt.to(p.dtype))
        opt.zero_grad(); loss.backward(); opt.step()
    def acc(X,y):
        with torch.no_grad(): z=qn(torch.tensor((X*np.pi).astype(np.float32)),w).numpy()
        pr=np.sign(z*float(sc)); pr[pr==0]=1; return float(np.mean(pr==y))
    tra=acc(Xtr,ytr); tea=acc(Xte,yte)
    Xs=(np.random.uniform(-1,1,(40,n)).astype(np.float32)*np.pi)
    fpr,dld50,rank,d=fisher(qn1,w,Xs,float(sc),n)
    return dict(train=tra,test=tea,gap=tra-tea,fpr=fpr,dld50=dld50,rank=rank,d=d)

if __name__=="__main__":
    N_QUBITS=[4,6]; depth=2; Ntr=64; SEEDS=8
    allrows=[]
    for n in N_QUBITS:
        print(f"\n######## n={n} depth={depth} Ntr={Ntr} ########",flush=True)
        for readout in ["local","global"]:
            print(f"  --- readout={readout} ---",flush=True)
            for k in ["none","linear","full"]:
                a=[run(n,k,depth,readout,Ntr,s) for s in range(SEEDS)]
                r=dict(n=n,readout=readout,kind=k)
                for kk in ["train","test","gap","fpr","dld50","rank","d"]:
                    r[kk]=float(np.mean([x[kk] for x in a])); r[kk+"_se"]=float(np.std([x[kk] for x in a])/math.sqrt(SEEDS))
                allrows.append(r)
                print(f"    {k:6s}: gap={r['gap']:+.3f}±{r['gap_se']:.3f}  d_eff={r['dld50']:5.1f}  "
                      f"live={r['rank']:.1f}/{int(r['d'])}  test={r['test']:.3f}",flush=True)
        # key contrast: none-vs-full gap gap under each readout
        for readout in ["local","global"]:
            sub={x['kind']:x for x in allrows if x['n']==n and x['readout']==readout}
            dgap=sub['full']['gap']-sub['none']['gap']
            se=math.sqrt(sub['full']['gap_se']**2+sub['none']['gap_se']**2)
            ddeff=sub['full']['dld50']-sub['none']['dld50']
            print(f"  [n={n} {readout:6s}] full-none gap gap = {dgap:+.3f} ({dgap/se:+.1f} SE)  "
                  f"d_eff gap = {ddeff:+.1f}  none_live={sub['none']['rank']:.1f} full_live={sub['full']['rank']:.1f}",flush=True)
    print("\nJSON "+json.dumps(allrows),flush=True)
    print("GLOBAL_READOUT_DONE",flush=True)
