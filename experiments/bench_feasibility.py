# Feasibility: small world + a separate plastic recurrent net per agent, one tick at a time.
import torch, time
import torch.nn.functional as F
d='cuda'; torch.set_grad_enabled(False)
def run(n,h,size=128,ch=24,obs=160,act=24,plastic=True,worlds=1,T=300):
    N=n*worlds
    Wi=torch.randn(N,h,obs,device=d)*.1; Wr=torch.randn(N,h,h,device=d)*.1; Wo=torch.randn(N,act,h,device=d)*.1
    Hb=torch.zeros(N,h,h,device=d); s=torch.zeros(N,h,1,device=d)
    G=torch.rand(worlds,ch,size,size,device=d); k=torch.ones(ch,1,3,3,device=d)/9
    y=torch.randint(2,size-2,(N,),device=d); x=torch.randint(2,size-2,(N,),device=d); w=torch.arange(worlds,device=d).repeat_interleave(n)
    P=torch.randn(ch*25,obs,device=d)*.05; off=torch.arange(-2,3,device=d)
    def tick():
        nonlocal G,s,Hb,x,y
        G=G*.99+F.conv2d(G,k,padding=1,groups=ch)*.01            # climate/water/smell fields
        v=G[w[:,None,None],:,(y[:,None,None]+off[:,None]),(x[:,None,None]+off[None])]  # 5x5 view
        o=(v.reshape(N,-1)@P)[...,None]
        sn=torch.tanh(Wi@o+(Wr+Hb)@s)
        if plastic: Hb=(Hb*.99+.01*sn@s.mT).clamp(-1,1)
        s=sn; a=(Wo@s)[...,0].argmax(-1)
        y=(y+(a==0).long()-(a==1).long()).clamp(2,size-3); x=(x+(a==2).long()-(a==3).long()).clamp(2,size-3)
        G.index_put_((w,torch.zeros_like(w),y,x),torch.full((N,),-.01,device=d),accumulate=True)
    for _ in range(30): tick()
    torch.cuda.synchronize(); t=time.time()
    for _ in range(T): tick()
    torch.cuda.synchronize(); r=T/(time.time()-t)
    p=N*(h*obs+h*h+act*h)
    print(f"agents={n:5d} worlds={worlds:3d} hidden={h:3d} params={p/1e6:7.1f}M ticks/s={r:7.0f} agent-steps/s={r*N/1e6:6.2f}M vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB",flush=True)
    torch.cuda.reset_peak_memory_stats()
for a in [(2,64),(128,64),(512,64),(2048,64),(512,128),(2048,128)]:
    run(*a); torch.cuda.empty_cache()
for w in (16,64): run(64,64,worlds=w); torch.cuda.empty_cache()
