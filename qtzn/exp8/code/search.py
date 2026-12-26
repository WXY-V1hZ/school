import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np

data = Path(".cache/mnist.npz")
if not data.exists():
    data.parent.mkdir(exist_ok=True)
    urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", data)
raw = np.load(data)
def pixels(x):
    return x.reshape(-1,14,2,14,2).mean((2,4),dtype='f').reshape(-1,196)/255

idx = np.random.default_rng(8).permutation(60000)
X, Y = pixels(raw["x_train"][idx]), raw["y_train"][idx]
T, L = pixels(raw["x_test"]), raw["y_test"]
eye = np.eye(10,dtype='f')

def score(z, full=False):
    h, lr, reg = int(z[0]), 10.**z[1], 10.**z[2]
    n, epochs = (60000, 5) if full else (1536, 2)
    u, y = (T,L) if full else (X[1536:2560],Y[1536:2560])
    rng = np.random.default_rng(42)
    def weight(a,b):
        return (rng.standard_normal((a,b))*(2/a)**.5).astype('f')
    W,b,V,c = weight(196,h),np.zeros(h,'f'),weight(h,10),np.zeros(10,'f')
    params = [W,b,V,c]
    m,s = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for i in range(0,n,256):
            j = order[i:i+256]
            x = X[j]
            a = np.maximum(x@W+b,0)
            f = a@V+c
            p = np.exp(f-f.max(1,keepdims=True))
            d = (p/p.sum(1,keepdims=True)-eye[Y[j]])/len(j)
            e = (d@V.T)*(a>0)
            g = [x.T@e+float(reg)*W,e.sum(0),a.T@d+float(reg)*V,d.sum(0)]
            t += 1
            for k,w in enumerate(params):
                m[k] = .9*m[k]+.1*g[k]
                s[k] = .999*s[k]+.001*g[k]**2
                w -= float(lr*(1-.999**t)**.5/(1-.9**t))*m[k]/(np.sqrt(s[k])+1e-8)
    return int(((np.maximum(u@W+b,0)@V+c).argmax(1)==y).sum())

lo, hi = np.array([10,-3,-4]), np.array([100,-1,-2])
def search(mode,seed):
    r = np.random.default_rng(seed)
    x = r.uniform(lo,hi,(30,3))
    x[:,0] = x[:,0].round()
    v = np.zeros_like(x)
    best, pb = np.full(30,-1), x.copy()
    history = []
    for step in range(50):
        fit = np.array([score(z) for z in x])
        win = fit>best
        best[win],pb[win] = fit[win],x[win]
        top = pb[best.argmax()].copy()
        history.append([int(best.max()),float(fit.mean()),*top])
        if step==49:
            break
        def select():
            j = r.integers(30,size=(30,3))
            return x[j[np.arange(30),fit[j].argmax(1)]]
        a,b = select(),select()
        cross = r.random((30,1))<.8
        mix = r.random(x.shape)
        mix[:,0] = mix[:,0].round()
        child = np.where(cross,mix*a+(1-mix)*b,a)
        child += (r.random(x.shape)<.15)*r.normal(size=x.shape)*.1*(hi-lo)
        child[0] = top
        v = (.7*v+2*r.random(x.shape)*(pb-x)
             +2*r.random(x.shape)*(top-x))
        v = np.clip(v,-.2*(hi-lo),.2*(hi-lo))
        q = {"GA":3,"PSO":0,"GA-PSO":1}[mode]
        x += v
        x[:,:q] = child[:,:q]
        x = np.clip(x,lo,hi)
        x[:,0] = x[:,0].round()
    return history

if __name__ == "__main__":
    for mode in ["GA","PSO","GA-PSO"]:
        hist = search(mode,8)
        print(mode,hist[-1],flush=True)
        Path(f"output/{mode}.json").write_text(json.dumps(hist))
