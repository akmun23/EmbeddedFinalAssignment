"""Independent kinematic gesture simulator. Geometry is used only OFFLINE
to generate known shapes; network input is ordinary six-axis temporal IMU."""
import os,json,csv,time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy import signal
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from sklearn.cluster import KMeans
from augmentation import ROOT, branches,CLASSES,MODES,N0,D,W,MU,K,normalize_q12,round_q12

FFT_N = 256
EPS = 1e-8

def descriptor(q6):
    x=np.asarray(q6,dtype=float)/64.
    a=x[:,:3];w=x[:,3:]
    e=np.sum((a/2.)**2,axis=1)+np.sum((w/30.)**2,axis=1)
    e=gaussian_filter1d(e,1.5)
    e=np.maximum(e-np.quantile(e,.1),0)+max(e.mean()*.02,1e-10)
    p=np.cumsum(e);p=(p-p[0])/max(p[-1]-p[0],1e-10)
    u=np.linspace(0,1,64)
    x=np.column_stack([np.interp(u,p,v) for v in x.T])
    a=x[:,:3];w=x[:,3:]
    a/=max(np.sqrt(np.mean(np.sum(a*a,axis=1))),1e-8)
    w/=max(np.sqrt(np.mean(np.sum(w*w,axis=1))),1e-8)
    # Inner products give rotation invariance after energy alignment.
    f=[np.sum(a*a,axis=1),np.sum(w*w,axis=1),np.sum(a*w,axis=1)]
    for lag in (1,4,8,16):
        for v1,v2 in ((a,a),(w,w),(a,w),(w,a)):
            f.append(np.sum(v1[:-lag]*v2[lag:],axis=1))
    return np.concatenate(f)


def spectrum_factor(rows,index):
    # Limit outlier power before estimating the population cross-spectrum.
    all_psd=np.stack([r[index] for r in rows])
    power=np.real(np.diagonal(all_psd,axis1=-2,axis2=-1)).sum(axis=1)
    med=np.median(power,axis=0)
    ratio=np.sqrt(np.minimum(1,med*3/np.maximum(power,EPS)))
    psd=np.mean(all_psd*ratio[:,None,:,None]*ratio[:,None,None,:],axis=0)
    actual=np.real(np.diagonal(psd,axis1=-2,axis2=-1)).sum(axis=0)
    scale=np.sqrt(med/np.maximum(actual,EPS))
    psd=psd*scale[None,:,None]*scale[None,None,:]
    eig,vec=np.linalg.eigh(psd)
    return vec*np.sqrt(np.maximum(eig,0))[:,None,:]


def spectral_noise(rng,n,lo,hi,m):
    hop=FFT_N//2
    taper=np.sin(np.pi*(np.arange(FFT_N)+.5)/FFT_N)
    z=np.zeros((n+FFT_N,6))
    weight=np.zeros((len(z),1))
    # Draw independent complex Gaussian spectral coefficients.
    for i in range(0,n,hop):
        frac=np.clip((min(i+FFT_N,hi)-max(i,lo))/FFT_N,0,1)
        a=m['active_spectral'];b=m['context_spectral']
        white=lambda:(rng.normal(size=(FFT_N//2+1,6))+1j*rng.normal(size=(FFT_N//2+1,6)))/np.sqrt(2)
        fa=np.einsum('fij,fj->fi',a,white())
        fb=np.einsum('fij,fj->fi',b,white())
        f=np.sqrt(frac)*fa+np.sqrt(1-frac)*fb
        f[0]=0
        f[-1]=f[-1].real*np.sqrt(2)
        v=np.fft.irfft(f,n=FFT_N,axis=0)*np.sqrt(FFT_N)
        z[i:i+FFT_N]+=v*taper[:,None]
        weight[i:i+FFT_N]+=taper[:,None]**2
    return (z/np.sqrt(np.maximum(weight,1e-12)))[:n]


def features(x):
    # Offline temporal quality diagnostics, never fed to the CNN.
    x=x.astype(float)/64
    a=x[:,:3];w=x[:,3:]
    f=[]
    for v in (a,w):
        mag=np.linalg.norm(v,axis=-1)
        rms=np.sqrt(np.mean(mag**2))
        f.extend(np.log(np.maximum([rms,np.quantile(mag,.95),np.sqrt(np.mean(np.diff(v,axis=0)**2)),np.sqrt(np.mean(np.diff(v,n=2,axis=0)**2))],1e-5)))
        e=gaussian_filter1d(mag**2,1.5); e/=max(e.sum(),1e-12)
        f.extend([e[:37].sum(),e[37:74].sum(),e[74:111].sum(),e[111:].sum(),np.sum(np.arange(147)*e)/146])
    return np.array(f)

OUT=ROOT/'.build/reconstructed_release'
SRC=OUT/'augmented'
MODEL={}
T=np.linspace(0,1,37);U=np.linspace(0,1,513)
def curve(y,rounding):
    if y==3:
        p=np.stack([np.cos(2*np.pi*U),np.sin(2*np.pi*U)],1)/(2*np.pi)
    else:
        n=4 if y==1 else 3
        v=np.stack([np.cos(2*np.pi*np.arange(n)/n),np.sin(2*np.pi*np.arange(n)/n)],1)
        j=U*n;lo=np.floor(j).astype(int);a=j-lo
        p=(1-a[:,None])*v[lo%n]+a[:,None]*v[(lo+1)%n]
        p/=n*2*np.sin(np.pi/n)
        p[:-1]=gaussian_filter1d(p[:-1],rounding*512,axis=0,mode='wrap')
    p[-1]=p[0]
    p/=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
    return CubicSpline(U,p,bc_type='periodic')
CURVES={(y,r):curve(y,r) for y in (1,2,3) for r in (.008,.015,.025,.04)}
def fit_record(item):
    y,q,raw,rate=item;dt=1/rate
    v=q.astype(float)/64;w=v[:,3:];a=v[:,:3]
    dr=Rotation.from_rotvec(np.deg2rad((w[:-1]+w[1:])*.5*dt)).as_matrix()
    r=np.empty((len(w),3,3));r[0]=np.eye(3)
    for i in range(len(dr)):r[i+1]=r[i]@dr[i]
    aw=np.einsum('tij,tj->ti',r,a);ww=np.einsum('tij,tj->ti',r,w)
    vel=cumulative_trapezoid(aw,axis=0,initial=0)*dt;vel-=np.linspace(0,1,len(v))[:,None]*vel[-1]
    pos=cumulative_trapezoid(vel,axis=0,initial=0)*dt
    # Correct closure drift only during OFFLINE fitting of known closed classes.
    pos-=np.linspace(0,1,len(v))[:,None]*pos[-1]
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pos,axis=0),axis=1))];length=arc[-1]
    if length<.1:return None
    phase=arc/length;pc=pos-pos.mean(0);norm=np.linalg.norm(pc)
    n=4 if y==1 else 3 if y==2 else 1
    best=None
    for rounding in ((.015,) if y==3 else (.008,.015,.025,.04)):
        c=CURVES[y,rounding]
        for offset in (np.array([0.]) if y==3 else np.arange(20)/(20*n)):
            p=c((phase+offset)%1);p-=p.mean(0)
            u,s,vt=np.linalg.svd(p.T@pc,full_matrices=False)
            m=u@vt;scale=s.sum()/max(np.sum(p*p),1e-10)
            error=np.linalg.norm(scale*p@m-pc)/max(norm,1e-10)
            if best is None or error<best[0]:best=(error,scale,m,offset,rounding)
    err,scale,m,offset,rounding=best
    mat=np.vstack([m,np.cross(m[0],m[1])])
    wshape=ww@mat.T
    speed=gaussian_filter1d(np.gradient(phase,np.linspace(0,1,len(v))),1.8).clip(.03)
    ls=np.interp(T,np.linspace(0,1,len(v)),np.log(speed))
    wz=np.column_stack([np.interp(T,np.linspace(0,1,len(v)),z) for z in wshape.T])
    # Noise is fit from the high-frequency residual of measured unfiltered input.
    u=raw.astype(float)/64
    residual=u-signal.sosfiltfilt(signal.butter(3,10,fs=rate,output='sos'),u,axis=0)
    cov=np.cov(residual,rowvar=False)
    return dict(y=y,error=err,scale=scale,offset=offset,rounding=rounding,speed=ls,w=wz,cov=cov,rate=rate,amp=features(q),desc=descriptor(q))
def fit(rows,y):
    # Reject only gross template mismatch, retaining variation in speed/size.
    cutoff=min(.65,max(.3,np.quantile([r['error'] for r in rows],.9)))
    rr=[r for r in rows if r['error']<=cutoff]
    n=4 if y==1 else 3 if y==2 else 1
    x=np.stack([np.r_[r['speed'],r['w'].ravel()/50,np.log(r['scale']),np.cos(2*np.pi*n*r['offset']),np.sin(2*np.pi*n*r['offset']),np.log(r['rounding'])] for r in rr])
    mu=x.mean(0);sd=x.std(0).clip(.1)
    z=(x-mu)/sd;_,s,vt=np.linalg.svd(z,full_matrices=False)
    rank=min(24,len(rr)-4,max(8,int(np.searchsorted(np.cumsum(s*s)/np.sum(s*s),.93)+1)))
    basis=vt[:rank];a=z@basis.T;ascl=a.std(0).clip(.03);a/=ascl
    nc=4;cl=KMeans(n_clusters=nc,n_init=10,random_state=20261209).fit_predict(a[:,:min(8,rank)])
    global_cov=np.cov(a,rowvar=False);groups=[]
    for k in range(nc):
        b=a[cl==k]
        if len(b)<5:continue
        cov=.86*np.cov(b,rowvar=False)+.11*global_cov+.03*np.diag(np.diag(global_cov))
        groups.append((len(b),b.mean(0),np.linalg.cholesky(cov+np.eye(rank)*1e-6)))
    cov=np.median([r['cov'] for r in rr],axis=0);eig,vec=np.linalg.eigh(cov);noise=vec@np.diag(np.sqrt(np.maximum(eig,0)))
    amp=np.stack([r['amp'] for r in rows]);med=np.median(amp,axis=0);iq=np.maximum((np.quantile(amp,.9,axis=0)-np.quantile(amp,.1,axis=0))/2.56,.04)
    return dict(mu=mu,sd=sd,basis=basis,ascl=ascl,groups=groups,noise=noise,scale_bounds=np.quantile([r['scale'] for r in rr],[.025,.975]),rates=np.quantile([r['rate'] for r in rr],[.05,.5,.95]),amp_med=med,amp_scale=iq,desc=np.stack([r['desc'] for r in rows]),fit_errors=np.quantile([r['error'] for r in rows],[.1,.5,.9]).tolist(),n=len(rr),n_total=len(rows))
def sample(task):
    y,seed=task;m=MODEL[y];rng=np.random.default_rng(seed)
    n=4 if y==1 else 3 if y==2 else 1
    gp=np.array([g[0] for g in m['groups']])
    for attempt in range(1,151):
        k=rng.choice(len(gp),p=gp/gp.sum());_,mu,L=m['groups'][k]
        z=mu+L@rng.normal(size=len(mu))*rng.uniform(.65,1.05)
        x=m['mu']+((z*m['ascl'])@m['basis'])*m['sd']
        l=np.exp(x[-4]);l=np.clip(l,*m['scale_bounds'])*rng.uniform(.9,1.1)
        offset=(np.arctan2(x[-2],x[-3])/(2*np.pi*n))%(1/n)
        rounding=float(np.clip(np.exp(x[-1]),.008,.045));c=curve(y,rounding)
        fs=float(rng.triangular(*m['rates']))*D
        t=np.arange(round(5*fs))/fs;u=np.clip((t-1)/3,0,1)
        active=(t>=1)&(t<=4)
        speed=np.exp(np.clip(CubicSpline(T,x[:37])(u),-4,2.2))
        # Smooth start/end velocity, no discontinuous acceleration at boundary.
        ramp=np.minimum(np.minimum(u/.035,(1-u)/.035),1).clip(0,1)
        taper=np.sin(.5*np.pi*ramp)**2
        speed*=taper*active
        phase=cumulative_trapezoid(speed,t,initial=0);area=phase[-1]
        if area<.1:continue
        speed/=area;phase/=area
        accel_phase=np.gradient(speed,t)
        p=(phase+offset)%1
        a=l*(c(p,2)*speed[:,None]**2+c(p,1)*accel_phase[:,None])
        # Plausible aspect-ratio variation of the known closed path.
        a*=rng.uniform(.92,1.08,2)
        aw=np.c_[a,np.zeros(len(a))]
        # Small periodic out-of-plane motion, zero at endpoints.
        zamp=l*rng.uniform(0,.012);angle=2*np.pi*phase
        aw[:,2]=zamp*(-(2*np.pi)**2*np.cos(angle)*speed**2-2*np.pi*np.sin(angle)*accel_phase)
        ww=CubicSpline(T,x[37:148].reshape(37,3)*50)(u)*taper[:,None]*active[:,None]
        # Joint gyro profile was fit in the frame of the known path.
        # Integrate attitude to obtain physically coherent body-frame IMU data.
        dr=Rotation.from_rotvec(np.deg2rad((ww[:-1]+ww[1:])*.5/fs)).as_matrix()
        r=np.empty((len(t),3,3));r[0]=Rotation.random(random_state=rng).as_matrix()
        for i in range(len(dr)):r[i+1]=dr[i]@r[i]
        body=np.c_[np.einsum('tji,tj->ti',r,aw),np.einsum('tji,tj->ti',r,ww)]
        noise=rng.normal(size=body.shape)@m['noise'].T
        body+=noise*rng.uniform(.65,1.15)
        q6=np.rint(body*64)
        if np.max(np.abs(q6[:,:3]))>3*9.80665*64 or np.max(np.abs(q6[:,3:]))>280*64:continue
        lo=N0+round(fs);pp=branches(q6,lo,fs)
        if pp is None:continue
        q,starts=pp;un=round_q12(q,MU,K)
        if np.any((un<-32768)|(un>32767)):continue
        amp=features(q[1]);shift=np.sqrt(np.mean(((amp-m['amp_med'])/m['amp_scale'])**2))
        if shift>2.6:continue
        # Class is specified by path, not by a learned label-rejection rule.
        ds=descriptor(q[1]);same=np.linalg.norm(m['desc']-ds,axis=1)/np.sqrt(len(ds))
        other=np.concatenate([np.linalg.norm(o['desc']-ds,axis=1)/np.sqrt(len(ds)) for c,o in MODEL.items() if c!=y])
        return dict(y=y,id=f'{CLASSES[y]}/physics_independent_{seed}',seed=seed,fs=fs,q=q,q12=normalize_q12(q,MU,K),starts=starts,scale=l,rounding=rounding,offset=offset,component=int(k),attempt=attempt,descriptor_agrees=bool(same.min()<other.min()),amplitude_distance=float(shift))
    return None
def main():
    global MODEL
    t=time.monotonic();f=np.load(SRC/'dataset.npz');a={k:f[k] for k in f.files if k in ['labels','splits','training_only','FIR_q6','unfiltered_q6','nn_rate_hz']}
    ix=np.flatnonzero((a['splits']=='train')&~a['training_only']&np.isin(a['labels'],[1,2,3]))
    tasks=[(int(a['labels'][i]),a['FIR_q6'][i],a['unfiltered_q6'][i],float(a['nn_rate_hz'][i])) for i in ix]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("GESTURE_GENERATOR_JOBS","4")),mp_context=get_context("fork")) as ex:rr=[r for r in ex.map(fit_record,tasks,chunksize=4) if r is not None]
    for y in (1,2,3):
        MODEL[y]=fit([r for r in rr if r['y']==y],y)
        print('template_fit',CLASSES[y],MODEL[y]['fit_errors'],MODEL[y]['n'],MODEL[y]['n_total'],flush=True)
    # 300 independent known-path draws per shape, no idle/stroke simulator.
    result=[];seed=202612099000
    with ProcessPoolExecutor(max_workers=int(os.environ.get("GESTURE_GENERATOR_JOBS","4")),mp_context=get_context("fork")) as ex:
        for y in (1,2,3):
            out=[]
            for _ in range(5):
                n=300-len(out)
                if n<=0:break
                ts=[(y,seed+i) for i in range(n)];seed+=n
                out.extend(r for r in ex.map(sample,ts,chunksize=4) if r is not None)
                print('draw',CLASSES[y],len(out),'/300',flush=True)
            result.extend(out)
    assert len(result)==900, len(result)
    syn=OUT/'synthetic_physics';syn.mkdir(exist_ok=True)
    static={k:f[k] for k in ('classes','channels','modes','decimation','window_samples')}
    vals={'labels':[r['y'] for r in result],'recording_ids':[r['id'] for r in result],'sessions':['physics_independent']*len(result),'splits':['train']*len(result),'training_only':[True]*len(result),'sample_rate_hz':[r['fs'] for r in result],'nn_rate_hz':[r['fs']/D for r in result],'raw_start_indices':[r['starts'] for r in result],'mixed_q12':[r['q12'] for r in result]}
    for j,m in enumerate(MODES):vals[m+'_q6']=[r['q'][j] for r in result];vals[m+'_q12']=[r['q12'][j] for r in result]
    np.savez_compressed(syn/'synthetic_only.npz',**static,**{k:np.asarray(v) for k,v in vals.items()})
    lineage=[dict(id=r['id'],label=CLASSES[r['y']],source_kind='independent_synthetic',parent='',**{k:r[k] for k in ['seed','scale','rounding','offset','component','attempt','descriptor_agrees','amplitude_distance']}) for r in result]
    with (syn/'lineage.csv').open('w',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(lineage[0]));wr.writeheader();wr.writerows(lineage)
    report={CLASSES[y]:dict(n=300,fit_errors=MODEL[y]['fit_errors'],fit_count=MODEL[y]['n'],descriptor_agreement=float(np.mean([r['descriptor_agrees'] for r in result if r['y']==y])),mean_attempts=float(np.mean([r['attempt'] for r in result if r['y']==y]))) for y in (1,2,3)}
    (syn/'quality_report.json').write_text(json.dumps(report,indent=2));print('COMPLETE',report,'seconds',time.monotonic()-t,flush=True)


from imu_compensator import Compensator,A_LSB,W_LSB,G
from testDataHandler import DEFAULT_CAL,calibration_constants
C=calibration_constants(DEFAULT_CAL)
CAL=json.loads(DEFAULT_CAL.read_text())
AB=np.array(CAL['accel_bias_counts']);SC=np.array(CAL['accel_scale_multiplier'])*A_LSB*G;GB=np.array(CAL['gyro_bias_counts'])
OPEN_U=np.linspace(0,1,41)
def reconstruct(q,rate):
    x=q.astype(float)/64;dt=1/rate
    dr=Rotation.from_rotvec(np.deg2rad((x[:-1,3:]+x[1:,3:])*.5*dt)).as_matrix()
    r=np.empty((len(x),3,3));r[0]=np.eye(3)
    for i in range(len(dr)):r[i+1]=r[i]@dr[i]
    aw=np.einsum('tij,tj->ti',r,x[:,:3]);ww=np.einsum('tij,tj->ti',r,x[:,3:])
    vel=cumulative_trapezoid(aw,axis=0,initial=0)*dt
    vel-=np.linspace(0,1,len(x))[:,None]*vel[-1]
    pos=cumulative_trapezoid(vel,axis=0,initial=0)*dt
    return pos,ww
def bends(path):
    # Arc-resampled turning angles (offline diagnostic only). No closure.
    p=gaussian_filter1d(path,0.8,axis=0,mode='nearest')
    v=p[2:]-p[:-2];v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
    angle=np.rad2deg(np.arccos(np.clip(np.sum(v[2:]*v[:-2],axis=1),-1,1)))
    peaks,_=signal.find_peaks(angle,distance=4,prominence=8,height=19)
    return ((peaks+2)/(len(path)-1)).tolist(),angle[peaks].tolist()

def canonical(p,y):
    # Fit pose only. No correction of endpoint displacement and no restriction on number of turns.
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    length=arc[-1]
    if length<.1:return None
    phase=arc/length;pc=p-p.mean(0);norm=np.linalg.norm(pc);n=4 if y==1 else 3 if y==2 else 1
    best=None
    for rounding in ((.015,) if y==3 else (.008,.015,.025,.04)):
        c=CURVES[y,rounding]
        for offset in (np.array([0.]) if y==3 else np.arange(20)/(20*n)):
            v=c((phase+offset)%1);v-=v.mean(0)
            a,s,b=np.linalg.svd(v.T@pc,full_matrices=False);m=a@b;l=s.sum()/max(np.sum(v*v),1e-10)
            error=np.linalg.norm(l*v@m-pc)/max(norm,1e-10)
            if best is None or error<best[0]:best=(error,m)
    err,m=best;R=np.vstack([m,np.cross(m[0],m[1])])
    path=(p-p[0])@R.T/length
    pp=np.column_stack([np.interp(OPEN_U,phase,v) for v in path.T])
    # Suppress only small reconstruction oscillations, preserving endpoint displacement.
    pp=gaussian_filter1d(pp,.55,axis=0,mode='nearest')
    pp[0]=0;pp[-1]=path[-1]
    return length,phase,R,pp,err

def spectral(parts):
    win=np.hanning(FFT_N)
    chunks=[v[i:i+FFT_N] for v in parts for i in range(0,len(v)-FFT_N+1,FFT_N//2)]
    if not chunks:raise ValueError('missing noise context')
    ff=np.fft.rfft(np.stack(chunks)*win[None,:,None],axis=1)/np.sqrt(np.sum(win**2))
    return np.einsum('nfi,nfj->fij',ff,ff.conj())/len(ff)

def fit_one(item):
    y,q,rate,rid=item
    p,w=reconstruct(q,rate)
    r=canonical(p,y)
    if r is None:return None
    length,phase,R,path,err=r
    if length>2.5 or np.linalg.norm(path[-1])>.55:return None
    speed=gaussian_filter1d(np.gradient(phase,np.linspace(0,1,len(p))),1.8).clip(.025)
    ls=np.interp(T,np.linspace(0,1,len(p)),np.log(speed))
    wz=np.column_stack([np.interp(T,np.linspace(0,1,len(w)),a) for a in (w@R.T).T])
    file=ROOT/'Data'/(rid+'.csv')
    meta=json.loads(file.with_suffix('.json').read_text());lo=meta['phases'][1]['first_row'];hi=meta['phases'][1]['end_row_exclusive'];fs=meta['sample_rate_hz']
    raw=np.loadtxt(file,delimiter=',',skiprows=1)[:,1:]
    # Gravity direction estimated immediately before the gesture.
    gv=np.mean((raw[max(0,lo-round(.3*fs)):lo,:3]-AB)*SC,axis=0)
    gv=R@(gv/max(np.linalg.norm(gv),1e-8))
    # Measured low-frequency gyro residual during stationary context.
    pre=raw[max(0,lo-round(.7*fs)):max(1,lo-round(.2*fs))]
    bias=np.median(pre[:,3:],axis=0)-GB
    bias=np.clip(bias,-30,30)
    res=raw-signal.sosfiltfilt(signal.butter(4,12,fs=fs,output='sos'),raw,axis=0)
    knots,angles=bends(path)
    return dict(y=y,path=path,length=length,speed=ls,w=wz,g=gv,bias=bias,fs=fs,amp=features(q),desc=descriptor(q),gap=np.linalg.norm(path[-1]),fit_error=err,knots=knots,angles=angles,active=spectral([res[lo:hi]]),context=spectral([res[:lo],res[hi:]]))

if __name__=="__main__":main()
