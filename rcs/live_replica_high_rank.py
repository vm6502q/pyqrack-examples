# Reserve patch width for live replicas: exact seams with no truncation, vs. QrackBridge.
# Needs qrack_ace_live_backend.py in the pyqrack package directory. 20 qubits, 2 patches of 10 + bonds.
# Sampling: collapse patch A, then project patch B's bond register onto A's leftover bond state, with a
# Metropolis step on that projection's probability. (Prototype: uses out_ket() on the host for the projection.)
import math,random,time,sys,numpy as np
from pyqrack.qrack_ace_live_backend import QrackAceLiveBackend as L
from pyqrack import QrackBridge as B
L._SLACK=0

def ideal(n,c):
    v=np.zeros(1<<n,complex);v[0]=1;ix=np.arange(1<<n)
    for g in c:
        if g[0]=="u":
            _,q,t,p,l=g;b=1<<q;i=ix[(ix&b)==0];x,y=v[i].copy(),v[i|b].copy();C,S=math.cos(t/2),math.sin(t/2)
            v[i]=C*x-np.exp(1j*l)*S*y;v[i|b]=np.exp(1j*p)*S*x+np.exp(1j*(p+l))*C*y
        elif g[0]=="cx":
            i=ix[((ix>>g[1])&1==1)&((ix>>g[2])&1==0)];j=i|(1<<g[2]);v[i],v[j]=v[j].copy(),v[i].copy()
        else: v[((ix>>g[1])&1==1)&((ix>>g[2])&1==1)]*=-1
    return v
def run(s,c):
    for g in c:
        if g[0]=="u": s.u(*g[1:])
        elif g[0]=="cx": s.mcx([g[1]],g[2])
        else: s.mcz([g[1]],g[2])
    return s

R,C=4,5;n=R*C;H=n//2
ED=[(r*C+c,r*C+c+1) for r in range(R) for c in range(C-1)]+[(r*C+c,r*C+C+c) for r in range(R-1) for c in range(C)]
U=lambda q:("u",q,math.acos(random.uniform(-1,1)),random.uniform(0,6.283),random.uniform(0,6.283))
def circ(d):
    o=[]
    for _ in range(d):
        o+=[U(q) for q in range(n)];e=ED[:];random.shuffle(e);u=set()
        for a,b in e:
            if a in u or b in u: continue
            u|={a,b};o.append(("cx",a,b) if random.random()<.5 else ("cx",b,a))
    return o+[U(q) for q in range(n)]
def need(c):  # every circuit ends in U on all qubits, so each cut CX closes into one bond, at most
    return sum(g[0]=="cx" and (g[1]<H)!=(g[2]<H) for g in c)
def ket(s,p):
    w=s.sim[p].num_qubits();k=np.array(s.sim[p].out_ket(),dtype=np.complex64).reshape([2]*w).transpose(list(range(w))[::-1])
    b=[d[p] for d in s.bonds.values()]; free=[i for i in range(w) if i>=H and i not in b]
    k=k[tuple(0 if i in free else slice(None) for i in range(w))];keep=[i for i in range(w) if i not in free]
    return k.transpose([keep.index(i) for i in range(H)]+[keep.index(i) for i in b]).reshape(1<<H,-1)
def bits(i): return sum(((i>>(H-1-j))&1)<<j for j in range(H))
rng=np.random.default_rng(5)
def sample(s,shots):
    # x ~ p_A; w = probability that patch B's bond register is in A's collapsed bond state; Metropolis on w; then y ~ p_B(.|x)
    KA,KB=ket(s,0),ket(s,1);pa=(abs(KA)**2).sum(1);pa/=pa.sum()
    out=[];acc=0;cur=None;ws=[]
    for t in range(shots+10):
        x=rng.choice(len(pa),p=pa);a=KA[x]/np.linalg.norm(KA[x]);v=KB@a;w=(abs(v)**2).sum();ws.append(w)
        if cur is None or rng.random()*cur[2]<w: cur=(x,abs(v)**2/w,w);acc+=1
        if t>=10: out.append(bits(cur[0])|bits(rng.choice(len(pa),p=cur[1]/cur[1].sum()))<<H)
    return out,acc/(shots+10),KA,KB
for d,lo in ((8,8),(10,10),(12,12)):
  random.seed(d)
  for _ in range(2):
    c=circ(d);b=need(c)
    while not (lo<=b<=lo+1): c=circ(d);b=need(c)
    p=abs(ideal(n,c))**2;x=lambda m:((1<<n)*m-1)/((1<<n)*(p*p).sum()-1)
    t=time.time();s=run(L(n,row_length=C,long_range_rows=1,long_range_columns=C,max_bonds=b,is_gpu=False),c);[q.prob(0) for q in s.sim];tg=time.time()-t
    t=time.time();o,ac,KA,KB=sample(s,1000);ts=time.time()-t
    v=abs(KA@KB.T)**2;v/=v.sum();ix=np.array([bits(i) for i in range(1<<H)]);f=np.zeros(1<<n);f[(ix[None,:]<<H)|ix[:,None]]=v
    print("depth",d,"cut CX",b,"bonds",len(s.bonds),"patch width",H+b,"trunc",s.truncations,"| exact XEB %.4f max prob err %.1e | sampled XEB %.3f accept %.2f | gates %.1fs 1000 shots %.1fs"%(x((p*f).sum()),abs(p-f).max()/p.max(),x(p[o].mean()),ac,tg,ts),flush=True)
    for mb in (5,8,10):
        t=time.time();q=run(B(n,max_bonds=mb,is_gpu=False),c);k=abs(np.array(q.out_ket()))**2;print("    bridge max_bonds",mb,"XEB %.4f %.2fs"%(x((p*k).sum()),time.time()-t),flush=True)
