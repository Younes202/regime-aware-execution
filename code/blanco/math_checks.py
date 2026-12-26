"""Numerical checks of the theory, printed and not stored (copy of the output in results/math_checks.txt).

Sign condition of the break-even and its weaker version, value with and without switching, shrinkage weight,
linear policies under square-root impact by order size, horizon and Jensen terms, noise condition of the
corollary, break-even against urgency, and basket break-evens with stock-level or median profiles.

The case in which regimes switch faster than estimated is in the block "sign condition" (third number of each
row, the multiple m of the switching probabilities), and the linear policy with its impact level recalibrated
is in "linear policies in a square-root market" (last pair of each row, the saving and the best level).

Run from the root of noax-research:  python -m academic.papers.regime_execution.math_checks
or from code/ in regime-aware-execution:  python -m blanco.math_checks
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from . import basket_map as bm
from .revision_checks import M, PHAT, PI, SIG, SPD, make_market

I4=np.eye(4); sb=np.sqrt(PI@SIG**2); l=np.log(SIG/sb); print('ell',l.round(3))
def rec(eta,s,lam,P):
    f=np.ones((M,4)); A=eta.copy()
    for k in range(M-2,-1,-1):
        c=lam*s**2+((P if (k+1)%SPD==0 else I4)@A); f[k]=c/(eta+c); A=eta*c/(eta+c)
    return f,A
def NI(f,p0,P):
    x2=p0.copy(); N=np.zeros(4); I=np.zeros(4)
    for k in range(M):
        N+=x2*f[k]**2; x2=x2*(1-f[k])**2; I+=x2
        if (k+1)%SPD==0: x2=x2@P
    return N,I
mt=make_market(SIG,.7,PHAT)[0]; s=np.asarray(mt.s); eta0=(mt.eta/(SIG/sb)**.7)[0]
prof=lambda b:eta0*(SIG/sb)**b
def des(bh,P,kM=2.):
    eb=PI@prof(bh); s2=PI@s**2; lam=2*eb*(np.cosh(kM/M)-1)/s2
    fr,_=rec(prof(bh),s,lam,P); fa,_=rec(np.array([eb]*4),np.sqrt([s2]*4),lam,I4); return lam,fr,fa
cr=np.array([0,0,0,1.])
def cond(dN,dR):
    if (np.sign(dN)==np.sign(l)).all(): return 'old'
    for t in [0]+list(l[l>0]+1e-9)+list(l[l>0]-1e-9)+[.5*(l[i]+l[i+1]) for i in range(3) if l[i+1]>0]:
        if t<0: continue
        if (dN[l<t]<=0).all() and (dN[l>t]>=0).all() and (t==0 or dR<=0): return 'new'
    return 'NONE'
B=np.arange(0,4.001,.02)
print('--- sign condition'); 
for bh,kM,m in [(.7,2,1),(1.,2,1),(.7,2,0),(1.,2,0),(1.,2,.25),(1.,2,.5),(1.,2,1.5),(1.,2,2),(.7,2,2),(.7,.5,1),(.7,1,1),(.7,1.5,1),(.7,3,1),(.7,4,1)]:
    P=I4+m*(PHAT-I4); lam,fr,fa=des(bh,P,kM)
    for nm,p0 in (('all',PI),('crisis',cr)):
        a=NI(fr,p0,P); b=NI(fa,p0,P); dN=a[0]-b[0]; dR=s**2@(a[1]-b[1]); D=np.array([prof(q)@dN+lam*dR for q in B])
        r=[B[i]+.02*D[i]/(D[i]-D[i+1]) for i in range(len(B)-1) if D[i]*D[i+1]<0]
        print(bh,kM,m,nm,(dN*1e4).round(2),'dR<0',dR<0,cond(dN,dR),'roots',np.round(r,3))
# random test of the weaker condition
rng=np.random.default_rng(5); held=viol=0
for _ in range(4000):
    S=np.sort(np.exp(rng.normal(0,.7,4))); P=rng.dirichlet(np.ones(4)*.4,4)*(w:=rng.random())+(1-w)*I4; p=np.linalg.matrix_power(P,4000)[0] if rng.random()<.5 else rng.dirichlet(np.ones(4))
    sbar=np.sqrt(p@S**2); L=np.log(S/sbar); bh=rng.uniform(0,1.9); e=S*0+0; et=lambda b:(S/sbar)**b
    lam=(rng.uniform(.3,5)/M)**2*(p@et(bh))/(p@S**2); fr,_=rec(et(bh),S,lam,P); fa,_=rec(np.full(4,p@et(bh)),np.full(4,sbar),lam,I4)
    p0=p if rng.random()<.5 else I4[rng.integers(4)]
    a=NI(fr,p0,P); b=NI(fa,p0,P); dN=a[0]-b[0]; dR=S**2@(a[1]-b[1]); ok=False
    for t in [0]+[x for x in np.r_[L,(L[1:]+L[:-1])/2] if x>0]:
        if (dN[L<t]<=1e-15).all() and (dN[L>t]>=-1e-15).all() and (t==0 or dR<=0): ok=True
    if ok:
        held+=1; q=np.arange(-3,6,.05); D=np.array([et(x)@dN+lam*dR for x in q]); D=D[np.abs(D)>1e-13]
        viol+=((np.diff(np.sign(D))!=0).sum()>1) or ((np.diff(np.sign(D))<0).any())
print('random: held',held,'violations',viol)
print('--- value with and without switching')
def val(b,P,p0,lam):
    f,A=rec(prof(b),s,lam,P); eb=PI@prof(b); fa,_=rec(np.array([eb]*4),np.sqrt([PI@s**2]*4),lam,I4)
    N,I=NI(fa,p0,P); return 100*((prof(b)@N+lam*(s**2@I))/(p0@A)-1)
for conv,lamf in (('lam fixed at beta=1',lambda b:des(1.,PHAT)[0]),('recalibrated',lambda b:des(b,PHAT)[0])):
    for nm,p0 in (('all',PI),('crisis',cr)):
        g=lambda b:val(b,PHAT,p0,lamf(b))-val(b,I4,p0,lamf(b)); print(conv,nm,'cross',round(brentq(g,1.3,1.99),3),'at 1.9',round(val(1.9,PHAT,p0,lamf(1.9)),2),round(val(1.9,I4,p0,lamf(1.9)),2))
    lam=lamf(2.); f,_=rec(prof(2.),s,lam,PHAT); eb=PI@prof(2.); fa,_=rec(np.array([eb]*4),np.sqrt([PI@s**2]*4),lam,I4); print('left day one',np.prod(1-f[:13],0).round(3),np.prod(1-fa[:13],0)[0].round(3))
print('--- shrinkage'); lam,fr,fa=des(.7,PHAT); fw=.6*fr+.4*fa; G=np.arange(0,2.01,.1)
def reg(f,b): N,I=NI(f,PI,PHAT); _,A=rec(prof(b),s,lam,PHAT); return 100*((prof(b)@N+lam*(s**2@I))/(PI@A)-1)
rw=np.array([reg(fw,b) for b in G]); 
for bh in np.arange(.9,1.31,.04): 
    fb,_=rec(prof(bh),s,lam,PHAT); print(round(bh,2),round(np.abs(np.array([reg(fb,b) for b in G])-rw).max(),2),end=' | ')

print('--- linear policies in a square-root market')
lam,fr,fa=des(.7,PHAT); X=1.0; b=.7
eb=PI@prof(b)
# p=3/2 level: TWAP costs the same as linear at the reference order
def evalf(f,etap,p0=PI):
    m2=p0*X**2; m15=p0*X**1.5; J=0
    for k in range(M):
        J+=(etap*m15*f[k]**1.5).sum(); m15=m15*(1-f[k])**1.5; m2=m2*(1-f[k])**2; J+=lam*(s**2*m2).sum()
        if (k+1)%SPD==0: m2=m2@PHAT; m15=m15@PHAT
    return J
c=(1/M)**2/(1/M)**1.5; etap=prof(b)*c
def classic(eb15):
    s2=PI@s**2
    def J(y):
        n=np.exp(y-y.max()); n=n/n.sum(); x=1-np.cumsum(n); return eb15*(n**1.5).sum()+lam*s2*(x**2).sum()
    y=np.log(-np.diff(np.sinh(2*(1-np.arange(M+1)/M))))
    r=minimize(J,y,method='L-BFGS-B',options=dict(maxiter=5000,maxfun=10**6)); n=np.exp(r.x-r.x.max()); n/=n.sum(); x=1-np.cumsum(n); return n,x
lam0=lam
for adv in (.5,.15,.05):
    r=np.sqrt(adv/.5); lam=lam0*r; n,x=classic(eb*c); Jac=(PI@etap)*(n**1.5).sum()+lam*(PI@s**2)*(x**2).sum(); o=[]
    for q,nm in ((1,'level reset by size'),(r,'level fixed at the half-day order')): o.append((nm,round(100*(1-evalf(rec(prof(b)*q,s,lam,PHAT)[0],etap)/Jac),2)))
    g=[(100*(1-evalf(rec(prof(b)*q,s,lam,PHAT)[0],etap)/Jac),round(q,2)) for q in np.arange(.06,1.01,.02)]; print(adv,o,'best rescaled',max(g))

C=lambda t:1+2*t/np.sinh(2*t)-2*t**2/np.sinh(t)**2
def Jh(kh,k,T=1.): return ((kh**2+k**2)*np.sinh(2*kh*T)/(4*kh)+(kh**2-k**2)*T/2)/np.sinh(kh*T)**2
def setup(b,ell,pi,kM=2.,T=1.):
    e=np.exp(b*ell); L=np.log(pi@e); k=kM*np.exp((2-b)/2*ell); J=e*k/np.tanh(k*T); w=pi*J/(pi@J); return k,w,L
print('--- horizon: crisis weight and value, lambda calibrated at beta=1 five days')
for b in (.75,1.,1.5):
    for D in (1,5,20):
        lamk=4*(PI@np.exp(l)); k=np.sqrt(lamk*np.exp((2-b)*l)); T=D/5; J=np.exp(b*l)*k/np.tanh(k*T); w=PI*J/(PI@J); c=C(k*T); L=np.log(PI@np.exp(b*l)); g=(2-b)/2
        full=50*(w*c*(g*l+L/2)**2).sum(); noL=50*(w*c*(g*l)**2).sum(); print(b,D,'w crisis',round(w[3],3),'formula',round(full,2),'without L',round(noL,2),'ratio',round(noL/full,2),'V/(2-b)^2',round(full/(2-b)**2,2))
print('--- order of the Jensen terms, bh=.7')
def be(ell,pi,bh,kM=2.):
    # rms normalisation
    ell=ell-.5*np.log(pi@np.exp(2*ell)); lamk=kM**2*(pi@np.exp(bh*ell)); K=lambda b:np.sqrt(lamk*np.exp((2-b)*ell))
    kac=np.sqrt(lamk/(pi@np.exp(bh*ell)))
    # classic fixed at design; RAC fixed at design
    D=lambda b:(pi*np.exp(b*ell)*(Jh(K(bh),K(b))-Jh(kac,K(b)))).sum()
    k=K(bh); J=np.exp(bh*ell)*k/np.tanh(k); w=pi*J/(pi@J); W=w*C(k); a=W@ell**2; b=W@ell; c=W.sum(); L=np.log(pi@np.exp(bh*ell)); h=2-bh
    f=(h*(2+bh)*a+4*L*b+L*L*c)/(2*h*a+2*L*b)
    g=np.linspace(bh+1e-6,4,60); d=np.array([D(x) for x in g]); i=np.where(d[:-1]*d[1:]<0)[0]
    return (brentq(D,g[i[0]],g[i[0]+1],xtol=1e-13) if len(i) else np.nan),f,1+bh/2
for eps in (1,.3,.1,.03,.01):
    e,f,m=be(eps*l,PI,.7); print(eps,'exact-mid /eps',round((e-m)/eps,4),'formula-mid /eps',round((f-m)/eps,4))
rng=np.random.default_rng(3)
for sd in (.1,.3,.6):
    n=wf=0
    for _ in range(1500):
        e,f,m=be(rng.normal(0,sd,4),rng.dirichlet(np.ones(4)),rng.uniform(0,1.5),rng.uniform(.5,5))
        if np.isfinite(e): n+=1; wf+=abs(e-f)<abs(e-m)
    print('sd',sd,'n',n,'formula closer than midpoint %.0f%%'%(100*wf/n))
print('--- corollary 1, L=0'); 
for r,vca in ((.8,.3),(.8,.1),(.8,0),(.5,.3),(1,.3)): print(r,vca,'beta*',round(2-r*1.3/2-1.3*vca/(2*r),3),'mid 1.35, bound rho(1-rho)=',round(r*(1-r),2),'rho^2',round(r*r,2))
print('--- break-even against urgency'); 
for m in (1,0):
    P=I4+m*(PHAT-I4); o=[]
    for kM in (1,2,4):
        lam,fr,fa=des(.7,P,kM); a=NI(fr,PI,P); b=NI(fa,PI,P); o.append(round(brentq(lambda q:prof(q)@(a[0]-b[0])+lam*(s**2@(a[1]-b[1])),.71,3),3))
    print('m',m,o)

print('--- baskets')
# --- baskets: stock-level averaging against median profile, mean impact fixed against eta0 fixed
dec=bm.decile_map(); mom=bm.regime_moments(pd.read_parquet(bm.WORK/'decile_baskets.parquet'))
prf=bm.stock_profiles(bm.build()[lambda t:t.permno!=bm.SPY],'range').join(dec,how='inner')
for d in (1,5,10):
    md=mom[mom.dec==d].set_index('z').reindex(range(4)); ell=prf.loc[prf.dec==d,[f'ell_{z}' for z in range(4)]].to_numpy()
    for N in (1,20):
        sg=np.sqrt(md.avgvar.to_numpy()/N+(1-1/N)*md.avgcov.to_numpy()); S=sg/np.sqrt(PI@sg**2); out=[]
        for avg in ('stocks','median'):
            for norm in ('mean','eta0'):
                q=lambda t:(np.exp(t*ell).mean(0) if avg=='stocks' else np.exp(t*np.median(ell,0)))
                h=lambda t:q(t)/(PI@q(t)) if norm=='mean' else q(t)/(PI@q(.7))
                L=2*(np.cosh(2/M)-1); fR,_=rec(h(.7),S,L,PHAT); fA,_=rec(np.ones(4)*(PI@h(.7)),np.ones(4),L,I4)
                a,g=NI(fR,PI,PHAT),NI(fA,PI,PHAT); D=lambda t:h(t)@(a[0]-g[0])+L*(S**2@(a[1]-g[1])); out.append((avg,norm,round(brentq(D,.71,8),3)))
        print(d,N,out)
