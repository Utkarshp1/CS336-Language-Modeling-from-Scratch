import torch
import torch.nn as nn

from einops import einsum, rearrange

from utils import extract_required_kwargs

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()

        self.w = nn.Parameter(
            torch.empty(out_features, in_features, dtype = dtype, device = device))
        std = (2 / (in_features + out_features)) ** 0.5
        nn.init.trunc_normal_(self.w, mean = 0, std = std, a = -3 * std, b = 3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(self.w, x, "dout din, ... din -> ... dout")

class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int,
                device: torch.device | None = None,
                dtype: torch.dtype | None = None):
        super().__init__()

        self.lookup_table = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype = dtype, device = device)
        )
        nn.init.trunc_normal_(self.lookup_table, mean = 0, std = 1, a = -3, b = 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lookup_table[x]

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5,
                device: torch.device | None = None,
                dtype: torch.dtype | None = None):
        super().__init__()

        self.gain = nn.Parameter(
            torch.ones(d_model, dtype = dtype, device = device)
        )
        self.eps = eps
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        norm = einsum(x, x, "batch seq_len d_model, batch seq_len d_model -> batch seq_len")
        norm = 1 / torch.sqrt(norm / self.d_model + self.eps)

        x = einsum(x, self.gain, "batch seq_len d_model, d_model -> batch seq_len d_model")
        x = einsum(x, norm, "batch seq_len d_model, batch seq_len -> batch seq_len d_model")

        return x.to(in_dtype)

def silu(x):
    return x * torch.sigmoid(x)

class SwiGLUFeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None,
                device: torch.device | None = None,
                dtype: torch.dtype | None = None):
        super().__init__()

        if d_ff is None:
            # d_ff ~ 8/3 * d_model
            # d_ff should be a factor of 64 to make good use of hardware
            d_ff = round((8 * d_model // 3) / 64) * 64
        self.linear1 = Linear(d_model, d_ff, device = device, dtype = dtype)
        self.linear2 = Linear(d_ff, d_model, device = device, dtype = dtype)
        self.linear3 = Linear(d_model, d_ff, device = device, dtype = dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(silu(self.linear1(x)) * self.linear3(x))

class RotaryPositionEmbedding(nn.Module):
    def __init__(self, d_k: int, max_seq_len: int, theta: float = 10_000,
                 device: torch.device | None = None):
        '''
            Store pre-computed rotation matrix for every sequence
            position and for every k in {1, ..., d/2}. So the R is a
            tensor of shape [max_seq_len, d_k // 2, 2, 2].
        '''
        super().__init__()
        i, k = torch.meshgrid(
            torch.arange(max_seq_len, device = device),
            torch.arange(d_k // 2, device = device),
            indexing="ij")
        theta_i_k = i / theta ** (2 * k / d_k)
        cos_i_k, sin_i_k = torch.cos(theta_i_k), torch.sin(theta_i_k)

        R = torch.stack([torch.stack([cos_i_k, -sin_i_k], dim = -1),
                            torch.stack([sin_i_k, cos_i_k], dim = -1)],
                        dim = -2)
        self.register_buffer("R", R, persistent=False) # False because we don't this to be in the state_dict


    def forward(self, x : torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        R_idx = self.R[token_positions]

        x = rearrange(x, "... seq_len (k two) -> ... seq_len k two", two=2)
        x = einsum(R_idx, x, "... seq_len k i j, ... seq_len k j -> ... seq_len k i")
        return rearrange(x, "... seq_len k two -> ... seq_len (k two)")

def softmax(x : torch.Tensor, dim : int):
    '''
    Softmax is invariant to adding any constant c to all inputs. So to
    prevent exp(v_i) -> inf for large values if v_i, we substract the
    max_val. This way all the values becomes <= 0.
    '''

    max_val = x.amax(dim = dim, keepdim = True)
    x = x - max_val
    x = torch.exp(x)

    return x / x.sum(dim = dim, keepdim = True)

def scaled_dot_product_attention(query: torch.Tensor, key: torch.Tensor,
                                 value: torch.Tensor,
                                 mask: torch.Tensor | None = None):
    d_k = query.shape[-1]

    x = einsum(query, key, "... seq_len1 d_k, ... seq_len2 d_k -> ... seq_len1 seq_len2")
    x = x / (d_k ** 0.5)

    if mask is not None:
        x = x.masked_fill_(~mask, float('-inf'))

    x = softmax(x, dim=-1)
    return einsum(x, value, "... seq_len1 seq_len2, ... seq_len2 d_v -> ... seq_len1 d_v")

class CausalMultiHeadSelfAttention(nn.Module):
    '''
        During training the length of the input sequence = max sequence
        length. However, during inference this may not be true. Think
        about a very small prompt or token by token generation. Therefore,
        we can cache max_seq_len x max_seq_len causal mask and index it
        based on the input seq length.
    '''

    def __init__(self, d_model: int, num_heads: int,
                 max_seq_len: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()

        self.w_q = Linear(d_model, d_model, device, dtype)
        self.w_k = Linear(d_model, d_model, device, dtype)
        self.w_v = Linear(d_model, d_model, device, dtype)
        self.w_o = Linear(d_model, d_model, device, dtype)

        self.d_h = d_model // num_heads
        self.num_heads = num_heads

        causal_mask = torch.ones(max_seq_len, max_seq_len, dtype=torch.bool, device = device)
        causal_mask = causal_mask.tril_(diagonal= 0)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x):
        seq_len = x.shape[-2]
        Q, K, V = self.w_q(x), self.w_k(x), self.w_v(x)
        Q = rearrange(Q, "... seq_len (num_heads d_h) -> ... num_heads seq_len d_h", d_h = self.d_h)
        K = rearrange(K, "... seq_len (num_heads d_h) -> ... num_heads seq_len d_h", d_h = self.d_h)
        V = rearrange(V, "... seq_len (num_heads d_h) -> ... num_heads seq_len d_h", d_h = self.d_h)

        x = scaled_dot_product_attention(Q, K, V, self.causal_mask[:seq_len, :seq_len])
        x = rearrange(x, "... num_heads seq_len d_h -> ... seq_len (num_heads d_h)")

        return self.w_o(x)

class CausalMultiHeadSelfAttentionWithRoPE(nn.Module):
    def __init__(self, d_model: int, num_heads: int,
                 max_seq_len: int, rope: RotaryPositionEmbedding | None = None,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()

        self.w_q = Linear(d_model, d_model, device, dtype)
        self.w_k = Linear(d_model, d_model, device, dtype)
        self.w_v = Linear(d_model, d_model, device, dtype)
        self.w_o = Linear(d_model, d_model, device, dtype)

        self.d_h = d_model // num_heads
        self.num_heads = num_heads
        self.rope = rope

        causal_mask = torch.ones(max_seq_len, max_seq_len, dtype=torch.bool, device = device)
        causal_mask = causal_mask.tril_(0)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x, token_positions):
        # token_positions = token_positions[..., None, :] # Add num_heads dim
        # token_positions = token_positions.expand(-1, self.num_heads, -1)
        # batch, seq_len = x.shape[0], x.shape[-2]
        # token_positions = torch.arange(seq_len).view(1, 1, -1) # Expand along the Batch, num_heads dim
        # token_positions = token_positions.expand(batch, self.num_heads, -1)

        seq_len = x.shape[-2]
        Q, K, V = self.w_q(x), self.w_k(x), self.w_v(x)
        Q = rearrange(Q, "... seq_len (num_heads d_h) -> ... num_heads seq_len d_h", d_h = self.d_h)
        K = rearrange(K, "... seq_len (num_heads d_h) -> ... num_heads seq_len d_h", d_h = self.d_h)
        V = rearrange(V, "... seq_len (num_heads d_h) -> ... num_heads seq_len d_h", d_h = self.d_h)

        if self.rope:
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        x = scaled_dot_product_attention(Q, K, V, self.causal_mask[:seq_len, :seq_len])
        x = rearrange(x, "... num_heads seq_len d_h -> ... seq_len (num_heads d_h)")

        return self.w_o(x)

class PreNormTransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 use_rope: bool = True,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None,
                **kwargs):
        super().__init__()

        rms_keys = {"eps"}
        mha_keys = {"rope", "max_seq_len"} if use_rope else {"max_seq_len"}
        rms_kwargs = extract_required_kwargs(kwargs, rms_keys)
        mha_kwargs = extract_required_kwargs(kwargs, mha_keys)

        self.rms_norm1 = RMSNorm(d_model, device = device, dtype = dtype, **rms_kwargs)
        self.rms_norm2 = RMSNorm(d_model, device = device, dtype = dtype, **rms_kwargs)
        if use_rope:
            self.mha = CausalMultiHeadSelfAttentionWithRoPE(
                d_model, num_heads, device = device, dtype = dtype, **mha_kwargs)
        else:
            self.mha = CausalMultiHeadSelfAttention(
                d_model, num_heads, device = device, dtype = dtype, **mha_kwargs)
        self.ff = SwiGLUFeedForwardNetwork(d_model, d_ff, device, dtype)

    def forward(self, x, token_positions = None):
        x = x + self.mha(self.rms_norm1(x), token_positions)
        return x + self.ff(self.rms_norm2(x))

class TransformerLM(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 vocab_size: int, context_length: int, num_layers: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None,
                 **kwargs):
        super().__init__()

        rope_keys = {'theta'}
        rope_kwargs = {
            "d_k": d_model // num_heads,
            "max_seq_len": context_length,
        }
        rope_kwargs.update(extract_required_kwargs(kwargs, rope_keys))
        rope = RotaryPositionEmbedding(device = device, **rope_kwargs)

        trans_block_keys = {'eps', 'use_rope', 'max_seq_len'}
        trans_block_kwargs = {
            "d_model": d_model,
            "num_heads": num_heads,
            "d_ff": d_ff,
            "rope": rope,
            "max_seq_len": context_length
        }
        trans_block_kwargs.update(extract_required_kwargs(kwargs, trans_block_keys))

        rms_keys = {"eps"}
        rms_kwargs = {
            "d_model": d_model,
        }
        rms_kwargs.update(extract_required_kwargs(kwargs, rms_keys))

        self.in_embed = Embedding(vocab_size, d_model,
                                  device = device, dtype = dtype)
        self.transformer_blocks = nn.ModuleList([
            PreNormTransformerBlock(device = device, dtype = dtype, **trans_block_kwargs)
            for _ in range(num_layers)
        ])
        self.rms_norm = RMSNorm(device = device, dtype = dtype, **rms_kwargs)
        self.out_embed = Linear(d_model, vocab_size, device = device, dtype = dtype)

    def forward(self, x):
        batch, seq_len = x.shape[0], x.shape[1]
        token_positions = torch.arange(seq_len, device = x.device).view(1, -1) # Expand along the Batch dim
        token_positions = token_positions.expand(batch, -1)

        x = self.in_embed(x)
        for block in self.transformer_blocks:
            x = block(x, token_positions)
        x = self.rms_norm(x)
        return self.out_embed(x)