
import torch.nn as nn
import torch
import math
from einops import rearrange, einsum, repeat
class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        # self.bias = nn.Parameter(torch..empty(out_features))
        sigma = math.sqrt(2.0/(in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0, std = sigma, a= -3*sigma, b=3*sigma)
    def forward(self, x):
        # x: [B, in_features]
        return x @ self.weight.T # [B, out_feautures]
    
class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim,device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0, std=1, a=-3, b=3)

    def forward(self, token_ids):
        # token_ids: [B,]
        return self.weight[token_ids] #[B, embedding_dim]

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x):
        # x: [B, N, D]
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(x.square().mean(-1,keepdim=True) + self.eps)
        x = x / rms * self.weight
        return x.to(in_dtype)

class SiLU(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x * torch.sigmoid(x)
    
class SwiGLU(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        # hidden_dim = int(8/3 * in_dim)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.w1 = Linear(in_dim, hidden_dim)
        self.w3 = Linear(in_dim, hidden_dim)
        self.w2 = Linear(hidden_dim, in_dim)
        self.silu = SiLU()
    def forward(self, x):
        # x: [B,N,D]
        x = self.silu(self.w1(x)) * self.w3(x)
        x = self.w2(x)
        return x


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        pos = torch.arange(0,max_seq_len, device=device)#[seq_len, ]
        omega = 1/ (theta**(torch.arange(0,d_k//2, device=device) / (d_k//2) )) #[d_k//2, ]
        freq = pos[:,None] * omega[None,:] # [seq_len, d_k//2]
        self.register_buffer('sin', torch.sin(freq), persistent=False)
        self.register_buffer('cos', torch.cos(freq), persistent=False)
    def forward(self, x, token_positions=None):
        if token_positions is None:
            token_positions = torch.arange(0, x.shape[-2], device=x.device) # [0,1,2...]
        sin,cos = self.sin[token_positions], self.cos[token_positions] 
        x1, x2 = x[..., 0::2], x[..., 1::2]

        # This is my version, after rope, we change the feature dim from [ax1, ax2, ax3, ax4] -> [ax1, ax3, ax2, ax4]
        # This would not affect the attention score, so it's correct.
        # return torch.cat([cos * x1 - sin * x2, sin * x1 + cos * x2], dim=-1)
        
        # In  this assignment, we are required to keep the dimension order.
        first_part, second_part = cos * x1 - sin * x2, sin * x1 + cos * x2 #[B, heads, seq_len, half_dim] or [B, seq_len, half_dim]
        res = rearrange(torch.stack([first_part, second_part],dim=-1), '... half_dim two -> ... (half_dim two)')
        return res #[batch, heads, seq, d_k]


def softmax(x, dim):  
    max_element, _ = torch.max(x, dim=dim, keepdim=True)
    x = x - max_element
    exp_x = torch.exp(x)
    return exp_x / exp_x.sum(dim=dim,keepdim=True)


def scaled_dot_product_attention(query, key, value, mask=None):
    # key, query: (batch_size, heads, seq_len, d_k)
    # value: (batch_size, heads, seq_len, d_v)
    # mask: [seq_len, seq_len]
    attention_score = einsum(query, key, '... q_len d_k, ... k_len d_k -> ... q_len k_len')
    attention_score = attention_score / key.shape[-1]**0.5
    if mask is not None:
        # attention_score[~mask] = float('-inf')
        attention_score = attention_score.masked_fill(~mask, float('-inf'))

    attention_score = softmax(attention_score,dim=-1)

    res = einsum(attention_score, value, '... q_len k_len, ... k_len d_v -> ... q_len d_v')
    return res


class CausalAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        # self.qkv = Linear(in_features=d_model, out_features=d_model*3)
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)
    
    # def forward(self, x, rope=None, token_positions=None):
    def forward(self,x, rope=None):
        # x: (B,seq_len,d_model)
        q = rearrange(self.q_proj(x), 'batch seq_len (num_heads d_k) -> batch num_heads seq_len d_k',num_heads=self.num_heads)
        k = rearrange(self.k_proj(x), 'batch seq_len (num_heads d_k) -> batch num_heads seq_len d_k',num_heads=self.num_heads)
        v = rearrange(self.v_proj(x), 'batch seq_len (num_heads d_k) -> batch num_heads seq_len d_k',num_heads=self.num_heads)

        causal_mask = torch.tril(torch.ones(q.shape[-2], q.shape[-2],dtype=torch.bool, device=q.device))
        if rope:
            q,k = rope(q), rope(k)
        
        res = scaled_dot_product_attention(q, k, v, mask=causal_mask)
        res = rearrange(res, 'batch num_heads seq_len d_k -> batch seq_len (num_heads d_k)')
        res = self.output_proj(res)
        return res

    
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.attn = CausalAttention(d_model=d_model, num_heads=num_heads)
        self.ffn = SwiGLU(in_dim=d_model, hidden_dim=d_ff)
        self.ln1 = RMSNorm(d_model=d_model)
        self.ln2 = RMSNorm(d_model=d_model)
    
    def forward(self, x, rope=None):
        x = x + self.attn(self.ln1(x), rope)
        x = x + self.ffn(self.ln2(x))
        return x

class TransformerLM(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, context_length, vocab_size, rope_theta=10000):
        super().__init__()
        self.d_model=d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.context_length = context_length
        self.vocab_size = vocab_size
        self.token_embeddings = Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
        self.rope = RotaryPositionalEmbedding(theta=rope_theta, max_seq_len=context_length,d_k=d_model//num_heads)
        self.layers = nn.ModuleList(TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff) for _ in range(num_layers))
        self.ln_final = RMSNorm(d_model=d_model)
        self.lm_head = Linear(d_model, vocab_size)
    def forward(self,tokens_id):
        # tokens_id: [B,N]
        x = self.token_embeddings(tokens_id) #[B,N,d_model]
        for layer in self.layers:
            x = layer(x,self.rope)
        return self.lm_head(self.ln_final(x))

