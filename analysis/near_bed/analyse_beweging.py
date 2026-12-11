"""analyse_beweging.py (25 nov. 2026; beschrijvend, achteraf): vormbehoud tijdens de migratie.
Hoogteprofiel (golflengten 40-300 mm), 60-240 min. Migratie v = verschuiving met de hoogste correlatie over 2 min. C(dt) = hoogste correlatie tussen profiel t en t+dt
rond de verwachte verschuiving v dt (+- L/4). tau1/2 = tijd tot C = 0.5; afgelegd = v tau1/2 / L = aantal ribbellengtes dat een ribbel aflegt voordat zijn vorm voor de helft vernieuwd is.
De staart (C bij 32-64 min) is onbetrouwbaar (weinig onafhankelijke paren, periodiek domein)."""
import os, numpy as np
W = M = os.environ.get("RUNS", ".")   # release 1.3: folder with the runs
R=[(n,W) for n in os.environ["REEKS"].split(",")] if os.environ.get("REEKS") else [("SR0",M),("OP8",W),("TO2",W),("TK2",W),("TK4",W),("TK6",W)]   # 26 nov.: REEKS=TK2,OKT,... (opruimproef)
T0,T1=3600,14400
def filt(h,dx):
    n=h.shape[-1]; k=np.fft.rfftfreq(n,dx); F=np.fft.rfft(h-h.mean(-1,keepdims=True),axis=-1)
    F[...,k<1/300.]=0; F[...,k>1/40.]=0   # golflengten 4-400 mm
    return np.fft.irfft(F,n,axis=-1)
def xc(a,b):  # circulaire correlatie b t.o.v. a, per verschuiving (b verschoven met s ~ a)
    return np.fft.irfft(np.conj(np.fft.rfft(a))*np.fft.rfft(b),len(a))/(len(a)*a.std()*b.std())
DTS=[0.5,1,2,4,8,16,32,64]
for naam,m in R:
    rows=[]
    for z in (271,272,273,274):
        f=os.path.join(m,f"c23_z{z}_{naam}.npz")
        if not os.path.exists(f): continue
        d=np.load(f); t=d["t"]; dx=float(d["dx"]); dz=float(d["dz"])
        if t[-1]<T1-1: continue
        k=(t>=T0-1)&(t<=T1+1); h=filt(d["h"][k]*dz,dx); tt=t[k]; dt=tt[1]-tt[0]
        # snelheid uit verschuiving bij 2 min
        j=int(round(120/dt)); sh=[]
        for i in range(0,len(h)-j,4):
            c=xc(h[i],h[i+j]); s=np.argmax(c); s=s if s<len(c)//2 else s-len(c); sh.append(s)
        v=np.median(sh)*dx/(j*dt)*60   # mm/min
        # golflengte: piek van het spectrum
        P=(np.abs(np.fft.rfft(h,axis=1))**2).mean(0); kk=np.fft.rfftfreq(h.shape[1],dx); L=1/kk[np.argmax(P[1:])+1]
        C=[]
        for D in DTS:
            j=int(round(D*60/dt)); cs=[]
            if j>=len(h): C.append(np.nan); continue
            for i in range(0,len(h)-j,2):
                c=xc(h[i],h[i+j]); s0=v/60*j*dt/dx; w=int(L/4/dx)
                idx=(np.arange(int(s0)-w,int(s0)+w+1))%len(c); cs.append(c[idx].max())
            C.append(np.mean(cs))
        # zelfde zonder beweging (verschuiving 0, alleen vergelijking)
        rows.append((z,v,L,C))
    if not rows: print(naam,"geen volledige runs"); continue
    v=np.mean([r[1] for r in rows]); L=np.mean([r[2] for r in rows]); C=np.nanmean([r[3] for r in rows],0)
    # tijd tot C = 0.5 (log-interpolatie)
    Cs=np.array(C); D=np.array(DTS); i=np.where(Cs<0.5)[0]
    if len(i): i=i[0]; tau=np.exp(np.interp(0.5,[Cs[i],Cs[i-1]],[np.log(D[i]),np.log(D[i-1])]))
    else: tau=np.nan
    print(f"{naam:4s} zaden {len(rows)}  v {v:5.1f} mm/min  L(spectrum) {L:5.0f} mm  tau1/2 {tau:6.1f} min  afgelegd {v*tau/L:5.2f} L   C(dt): "+" ".join(f"{D}:{c:.2f}" for D,c in zip(DTS,C)))
    print("      per zaad v:", " ".join(f"{r[1]:.1f}" for r in rows))
