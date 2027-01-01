import numpy as np
import torch

def data_loading(dataset, batch_size, context_length, device):
    # dataset: integer array with token IDs
    ix = np.random.randint(0, len(dataset)-context_length, size=(batch_size,)) #[B,]
    input = torch.stack([torch.from_numpy(dataset[i:i+context_length]) for i in ix],dim=0)
    target = torch.stack([torch.from_numpy(dataset[i+1:i+1+context_length]) for i in ix],dim=0)

    input = input.to(device=device, dtype=torch.long)
    target = target.to(device=device, dtype=torch.long)

    return input, target 


def save_checkpoint(model, optimizer, iteration, out):
    state_dict = {'model':model.state_dict(), 
             'optimizer': optimizer.state_dict(),
             'iteration':iteration}
    torch.save(state_dict, out)

def load_checkpoint(src, model, optimizer):
    state_dict = torch.load(src,map_location='cpu')
    model.load_state_dict(state_dict['model'])
    optimizer.load_state_dict(state_dict['optimizer'])
    return state_dict['iteration']
