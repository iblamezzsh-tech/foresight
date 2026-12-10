"""Small, deterministic, trainable recurrent transition head (NumPy CPU).

Both input and recurrent matrices are learned by backpropagation through the
ordered lag sequence. No external weights. Fixed budget, no evaluation labels.
"""
import numpy as np

class RecurrentTransition:
    def __init__(self,index,hidden=16,epochs=32,seed=42):
        self.index=np.asarray(index,dtype=int)
        self.hidden=hidden
        self.epochs=epochs
        self.seed=seed

    def _forward(self,x):
        seq=x[:,self.index]
        h=np.zeros((len(x),self.hidden))
        states=[h]
        for step in range(seq.shape[1]):
            h=np.tanh(seq[:,step]@self.params[0]+h@self.params[1]+self.params[2])
            states.append(h)
        z=np.column_stack([x,h])
        return z@self.params[3]+self.params[4],seq,states,z

    def fit(self,x,y):
        x=np.asarray(x,float);y=np.asarray(y,float)
        if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid recurrent training data")
        rng=np.random.default_rng(self.seed)
        h=self.hidden
        self.params=[rng.normal(0,.15,(self.index.shape[1],h)),
                     rng.normal(0,.12,(h,h)),np.zeros(h),
                     rng.normal(0,.03,(x.shape[1]+h,y.shape[1])),np.zeros(y.shape[1])]
        self.initial_recurrent=self.params[1].copy()
        m=[np.zeros_like(v) for v in self.params];v=[a.copy() for a in m]
        iteration=0
        for _ in range(self.epochs):
            for ids in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/128)))):
                batch=x[ids];target=y[ids]
                pred,seq,states,z=self._forward(batch)
                err=2*(pred-target)/(target.size)
                gradients=[np.zeros_like(p) for p in self.params]
                gradients[3]=z.T@err;gradients[4]=err.sum(axis=0)
                dh=err@self.params[3][-h:].T
                for k in range(seq.shape[1]-1,-1,-1):
                    dz=dh*(1-states[k+1]**2)
                    gradients[0]+=seq[:,k].T@dz
                    gradients[1]+=states[k].T@dz
                    gradients[2]+=dz.sum(axis=0)
                    dh=dz@self.params[1].T
                for j in (0,1,3):gradients[j]+=.002*self.params[j]
                norm=np.sqrt(sum(np.sum(g*g) for g in gradients))
                if not np.isfinite(norm):raise ValueError("Nonfinite recurrent gradient")
                iteration+=1
                for j,g in enumerate(gradients):
                    g=g*min(1.,2./max(norm,1e-12))
                    m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                    self.params[j]-=.003*(m[j]/(1-.9**iteration))/(np.sqrt(v[j]/(1-.999**iteration))+1e-8)
        if not all(np.isfinite(p).all() for p in self.params):raise ValueError("Nonfinite recurrent parameters")
        self.recurrent_update_norm=float(np.linalg.norm(self.params[1]-self.initial_recurrent))
        return self

    def predict(self,x):
        p=self._forward(np.asarray(x,float))[0]
        if not np.isfinite(p).all():raise ValueError("Nonfinite recurrent forecast")
        return p
