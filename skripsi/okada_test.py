import numpy as np
from pyrocko.modelling import okada as pk

def okada_uz(E, N, Ec, Nc, depth_c, strike, dip, rake, L, W, slip, mu=3e10, nu=0.25):
    d2r=np.pi/180.
    phi=strike*d2r; dl=dip*d2r; rk=rake*d2r
    sd, cd = np.sin(dl), np.cos(dl)
    lam=2*mu*nu/(1-2*nu)
    k=mu/(lam+mu)
    dE=E-Ec; dN=N-Nc
    s=dE*np.sin(phi)+dN*np.cos(phi)            # sepanjang strike
    t=dE*np.cos(phi)-dN*np.sin(phi)            # horizontal searah miring (kanan strike)
    x=s+L/2.0
    y=(W/2.0)*cd-t                              # horizontal arah up-dip dari tepi bawah
    d=depth_c+(W/2.0)*sd                        # kedalaman tepi bawah
    p=y*cd+d*sd
    q=y*sd-d*cd
    U1=slip*np.cos(rk); U2=slip*np.sin(rk)
    def f_ss(xi,eta):
        R=np.sqrt(xi**2+eta**2+q**2)
        dt=eta*sd-q*cd
        I4=k/cd*(np.log(R+dt)-sd*np.log(R+eta))
        return dt*q/(R*(R+eta))+q*sd/(R+eta)+I4*sd
    def f_ds(xi,eta):
        R=np.sqrt(xi**2+eta**2+q**2)
        dt=eta*sd-q*cd
        X=np.sqrt(xi**2+q**2)
        with np.errstate(divide='ignore',invalid='ignore'):
            I5=np.where(xi==0,0.0,k*2/cd*np.arctan((eta*(X+q*cd)+X*(R+X)*sd)/(xi*(R+X)*cd)))
            at=np.where(q==0,0.0,np.arctan(xi*eta/(q*R)))
        return dt*q/(R*(R+xi))+sd*at-I5*sd*cd
    def chin(f):
        return f(x,p)-f(x,p-W)-f(x-L,p)+f(x-L,p-W)
    uz=np.zeros_like(x,dtype=float)
    if U1!=0: uz+=-U1/(2*np.pi)*chin(f_ss)
    if U2!=0: uz+=-U2/(2*np.pi)*chin(f_ds)
    return uz

def ref_uz(E,N,Ec,Nc,depth_c,strike,dip,rake,L,W,slip):
    s=pk.OkadaSource(lat=0,lon=0,north_shift=Nc,east_shift=Ec,depth=depth_c,strike=strike,dip=dip,rake=rake,slip=slip,al1=-L/2,al2=L/2,aw1=-W/2,aw2=W/2,shearmod=3e10,poisson=0.25)
    patch=s.source_patch(); disl=s.source_disloc()
    rc=np.column_stack([N.ravel(),E.ravel(),np.zeros(E.size)])
    res=pk.okada_ext.okada(patch[None,:],disl[None,:],rc,s.lamb,s.shearmod,nthreads=1,rotate_sdn=0,stack_sources=0)
    return res[0,:,:3]

if __name__=='__main__':
    rng=np.random.default_rng(1)
    xs=np.linspace(-200e3,200e3,41)+137.0
    E,N=np.meshgrid(xs,xs+51.0)
    worst=0
    for strike,dip,rake in [(278,16,90),(0,45,90),(90,30,90),(200,10,60),(45,70,0),(310,20,-45)]:
        L,W,slip,dc=120e3,40e3,3.0,25e3
        mine=okada_uz(E,N,0,0,dc,strike,dip,rake,L,W,slip)
        ref=ref_uz(E,N,0,0,dc,strike,dip,rake,L,W,slip)
        # tentukan kolom/tanda z pyrocko
        for col in range(3):
            for sgn in (1,-1):
                err=np.max(np.abs(mine.ravel()-sgn*ref[:,col]))
                if err<1e-6*max(1,np.max(np.abs(mine))): print(strike,dip,rake,'kolom',col,'tanda',sgn,'err',err)
        print(strike,dip,rake,'maks uz',mine.max(),mine.min(), 'ref kolom2',ref[:,2].max(),ref[:,2].min())
