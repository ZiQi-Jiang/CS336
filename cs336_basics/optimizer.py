from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f'Invalid learning rate: {lr}')
        defaults = {'lr': lr}
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get('t', 0)
                grad = p.grad.data
                p.data = p.data -  lr / math.sqrt(t+1) * grad
                state['t'] = t + 1

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9,0.999), eps=1e-8, weight_decay=1e-2):
        if lr < 0:
            raise ValueError(f'Invalid learning rate: {lr}')
        defaults = {'lr': lr, 'betas':betas, 'eps':eps, 'weight_decay':weight_decay}
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            lr, betas, eps, weight_decay = group['lr'], group['betas'], group['eps'], group['weight_decay']
            beta1, beta2 = betas
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad.data
                state = self.state[p]
                t = state.get('t',1)
                adjusted_lr = lr * math.sqrt(1 - beta2**t)/(1-beta1**t)
                m,v = state.get('m',0), state.get('v',0)
                m = beta1 * m + (1-beta1)*g
                v = beta2 * v + (1-beta2)*(g**2)
                p.data = p.data - adjusted_lr * m /(torch.sqrt(v) + eps) - lr * weight_decay * p.data
                state['t'] = t + 1
                state['m'], state['v'] = m,v
    

def cosine_lr_schedule(t,max_lr, min_lr, T_w, T_c):
    if t < T_w:  
        lr = t/T_w * max_lr
    elif T_w <= t <=T_c:
        lr = min_lr + 0.5*(1 + math.cos(math.pi * (t - T_w)/(T_c - T_w)))* (max_lr - min_lr)
    elif t > T_c:
        lr = min_lr
    return lr
    

def gradient_clipping(parameters, max_norm, eps=1e-6):
    total_norm = 0
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = torch.sqrt(sum(g.detach().square().sum()for g in grads))

    if total_norm > max_norm:
        scale = max_norm / (total_norm + eps)
        with torch.no_grad():
            for g in grads:
                g.mul_(scale)

    return total_norm
