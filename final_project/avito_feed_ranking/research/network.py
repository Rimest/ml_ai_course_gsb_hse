"""Permutation-equivariant feed ranking with listwise cross entropy."""
from wide_grid import *
import torch
from torch import nn
import torch.nn.functional as F
import random,math,csv,gc,os
from concurrent.futures import ThreadPoolExecutor
# Inference falls back to CPU when CUDA is absent; training still requires CUDA.
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def cool():
    path=root/'telemetry.csv'
    if not path.exists():return
    while time.time()-path.stat().st_mtime<35:
        recent=path.read_text().splitlines()[-1].split(',')
        if recent[1]=='degC' or float(recent[1])<86:return
        torch.cuda.synchronize()
        time.sleep(6)
class Layer(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.out=nn.Linear(width,width)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Dropout(.10),nn.Linear(width*2,width))
    def forward(self,x,valid):
        b,t,w=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,t,3,4,w//4).permute(2,0,3,1,4).unbind()
        context=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:])
        x=x+self.out(context.transpose(1,2).reshape(b,t,w))
        return x+self.ff(x)
class Model(nn.Module):
    def __init__(self,mu,std,width,depth,spline=False):
        super().__init__()
        self.register_buffer('mean',torch.as_tensor(mu))
        self.register_buffer('sd',torch.as_tensor(std))
        self.cat=nn.Embedding(54,9)
        self.spline=spline
        if spline:
            self.register_buffer('knots',torch.arange(8).float())
            self.register_buffer('ix',torch.tensor([fields.index(k) for k in basic+['cos','hist_max','max32','mean32','share','recent','top3']]))
        self.init=nn.Sequential(nn.Linear(len(fields)-1+9+(120 if spline else 0),width),nn.GELU(),nn.Dropout(.08),nn.Linear(width,width))
        self.layers=nn.ModuleList(Layer(width) for _ in range(depth))
        self.score=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width//2),nn.GELU(),nn.Linear(width//2,1))
    def forward(self,x,mask):
        z=((x[:,:,:-1].float()-self.mean)/self.sd).clamp(-6,6)
        if self.spline:
            raw=x.index_select(-1,self.ix).float()
            scaled=z.index_select(-1,self.ix)
            avg=(scaled*mask.unsqueeze(2)).sum(1,keepdim=True)/mask.sum(1,keepdim=True).unsqueeze(2)
            mx=scaled.masked_fill(~mask.unsqueeze(2),-100).amax(1,keepdim=True)
            pieces=(raw.unsqueeze(3)*8-self.knots).clamp(0,1).flatten(2)
            z=torch.cat([z,scaled-avg,scaled-mx,pieces],2)
        z=self.init(torch.cat([z,self.cat(x[:,:,-1].long())],2))
        for layer in self.layers:z=layer(z,mask)
        return self.score(z).squeeze(-1).float().masked_fill(~mask,-1e5)
def batches(data,rng=None,budget=24576):
    x,y,n,*_=data
    a=np.r_[0,np.cumsum(n)[:-1]]
    X=torch.from_numpy(x).to(DEVICE)
    Y=torch.from_numpy(y).to(DEVICE)
    parts=[]
    last=0
    for limit in [16,32,64,96,144,208,304]:
        rows=np.flatnonzero((n>last)&(n<=limit))
        if rng is not None:rng.shuffle(rows)
        batch=budget//limit
        parts.extend((limit,rows[i:i+batch]) for i in range(0,len(rows),batch))
        last=limit
    if rng is not None:rng.shuffle(parts)
    for t,idx in parts:
        inds=torch.from_numpy(np.stack([a[idx],n[idx]],1)).to(DEVICE,non_blocking=True)
        j=torch.arange(t,device=DEVICE)[None,:]
        mask=j<inds[:,1:2]
        ix=(j+inds[:,:1]).masked_fill(~mask,0)
        yield X[ix],mask,Y[ix].float()*mask,ix
def load_seq(seq):
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(block,seq[0],'train')
        for j,i in enumerate(seq):
            d=future.result()
            if j+1<len(seq):future=pool.submit(block,seq[j+1],'train')
            yield d
def combine(seq,mode):
    return tuple(np.concatenate(u) for u in zip(*(block(i,mode) for i in seq)))
@torch.no_grad()
def predict(m,d):
    m.eval()
    out=torch.empty(len(d[1]),device=DEVICE)
    for x,mask,_,ix in batches(d):
        with torch.autocast(DEVICE.type,dtype=torch.bfloat16):
            p=m(x,mask)
        out[ix[mask]]=p[mask]
    return out.cpu().numpy()
def asdf(d):
    _,y,n,f,u,day=d
    return pd.DataFrame(dict(target=y,feed_id=np.repeat(f,n),user_id=np.repeat(u,n),day=np.repeat(day,n)))
def train(name,size,epochs,width,depth,seed,loss='list'):
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    rng=np.random.default_rng(seed)
    x=block(order[0],'train')[0][:,:-1].astype('f')
    mu=x.mean(0,dtype='d').astype('f')
    sd=x.std(0,dtype='d').astype('f').clip(min=.001)
    del x
    m=Model(mu,sd,width,depth,name.startswith('spline')).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=True)
    dev=combine(pilot,'dev')
    v=asdf(dev)
    seq=np.array(order[:size])
    best=-1
    t=time.time()
    print(name,torch.cuda.get_device_name(),sum(p.numel() for p in m.parameters()),flush=True)
    for e in range(epochs):
        rng.shuffle(seq)
        m.train()
        total=torch.zeros((),device='cuda')
        count=0
        for j,data in enumerate(load_seq(seq)):
            if j%4==0:cool()
            frac=(e+j/size)/epochs
            lr=.00015+.00185*min(1,(e*size+j+1)/min(12,size))*(1+math.cos(math.pi*frac))/2
            for group in opt.param_groups:group['lr']=lr
            for X,mask,y,idx in batches(data,rng):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    s=m(X,mask)
                if loss=='bce':
                    obj=F.binary_cross_entropy_with_logits(s-3,y,reduction='sum')/mask.sum()
                else:
                    weights=y/y.sum(1,keepdim=True)
                    obj=-(F.log_softmax(s,1)*weights).sum(1).mean()
                obj.backward()
                nn.utils.clip_grad_norm_(m.parameters(),2)
                opt.step()
                total+=obj.detach()
                count+=1
            if (j+1)%32==0:
                print(name,e+1,j+1,round(total.item()/count,5),round(time.time()-t),flush=True)
                assert torch.isfinite(total)
            if (j+1)%128==0 and j+1<size:
                snap=folder/(name+'_live.pt')
                torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),e=e,j=j,seq=seq.tolist(),rng=rng.bit_generator.state),snap)
        scores=predict(m,dev)
        z,h=measure(v,scores)
        row=[name,size,width,depth,loss,seed,e+1,round(time.time()-t,2),total.item()/count,z.mean(),h.mean()*1000,measure(v,scores,12)[1].mean()*1000]
        path=Path(__file__).parent/'network.csv'
        with path.open('a',newline='') as f:
            writer=csv.writer(f)
            if f.tell()==0:writer.writerow('run shards width depth loss seed epoch seconds objective ndcg hit5 hit12'.split())
            writer.writerow(row)
        print(row,flush=True)
        if z.mean()>best:
            best=z.mean()
            torch.save(dict(model=m.state_dict(),width=width,depth=depth,epoch=e+1),folder/(name+'.pt'))
            np.save(folder/(name+'.npy'),scores)
        if e==0:
            with torch.no_grad():
                X,mask,_,_=next(batches(dev))
                p=m(X[:8],mask[:8])
                rev=m(X[:8].flip(1),mask[:8].flip(1)).flip(1)
                torch.testing.assert_close(p,rev,rtol=1e-4,atol=.0002)
    print('peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':
    print(torch.__version__,torch.cuda.get_device_capability())
    for spec in sys.argv[1:]:
        name,size,epochs,width,depth,seed,loss=spec.split(',')
        train(name,*map(int,[size,epochs,width,depth,seed]),loss)
        gc.collect()
        torch.cuda.empty_cache()
