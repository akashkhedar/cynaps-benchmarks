"""Matched gated attention heads for weak-label whole-slide bags.

ABMIL follows gated attention pooling. CLAM-SB adds an in-class top/bottom
instance clustering objective. This compact binary implementation is trained
from scratch on shared frozen features; it is not an official released checkpoint.
"""
import torch
from torch import nn
from torch.nn import functional as F


class GatedMIL(nn.Module):
    def __init__(self, input_dim, hidden=128, attention=64, clam=False, k=8):
        super().__init__()
        self.projection=nn.Sequential(nn.Linear(input_dim,hidden),nn.ReLU(),nn.Dropout(.25))
        self.v=nn.Linear(hidden,attention)
        self.u=nn.Linear(hidden,attention)
        self.attention=nn.Linear(attention,1)
        self.classifier=nn.Linear(hidden,2)
        self.clam=clam
        self.k=k
        self.instance_classifiers=nn.ModuleList([nn.Linear(hidden,2) for _ in range(2)]) if clam else None

    def forward(self, bag, target=None):
        h=self.projection(bag)
        logits=self.attention(torch.tanh(self.v(h))*torch.sigmoid(self.u(h))).squeeze(-1)
        weights=logits.softmax(0)
        prediction=self.classifier((weights[:,None]*h).sum(0))
        instance_loss=None
        if self.clam and target is not None:
            k=min(self.k,len(h)//2)
            if k<1:raise ValueError("CLAM requires at least two instances")
            indices=torch.argsort(logits,descending=True)
            instances=torch.cat((h[indices[:k]],h[indices[-k:]]),dim=0)
            pseudo=torch.cat((torch.ones(k,dtype=torch.long,device=h.device),
                              torch.zeros(k,dtype=torch.long,device=h.device)))
            instance_loss=F.cross_entropy(self.instance_classifiers[int(target)](instances),pseudo)
        return prediction,weights,instance_loss


def fit(bags,labels,seed,clam,epochs=35):
    torch.manual_seed(seed)
    generator=torch.Generator().manual_seed(seed)
    model=GatedMIL(bags[0].shape[1],clam=clam)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3)
    history=[]
    for _ in range(epochs):
        model.train();losses=[]
        for idx in torch.randperm(len(bags),generator=generator).tolist():
            h=F.normalize(bags[idx],dim=1)
            label=torch.tensor(labels[idx],dtype=torch.long)
            optimizer.zero_grad()
            output,_,instance_loss=model(h,label)
            bag_loss=F.cross_entropy(output[None,:],label[None])
            loss=bag_loss if instance_loss is None else .7*bag_loss+.3*instance_loss
            loss.backward();optimizer.step();losses.append(float(loss.detach()))
        history.append(sum(losses)/len(losses))
    model.eval()
    return model,history


@torch.no_grad()
def score(model,bag):
    output,attention,_=model(F.normalize(bag,dim=1))
    return float(output.softmax(0)[1]),attention.numpy()
