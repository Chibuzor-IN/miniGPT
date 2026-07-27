import time

import torch
import torch.nn as nn
from torch.nn import functional as F

import dataset as ds

from typing import cast

torch.manual_seed(1337)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class KVCache:
    def __init__(self):
        self.reset()

    def reset(self):
        self.k = None
        self.v = None
        self.prefilled = False

    def update(self, key, value):
        if self.prefilled:
            self.k = torch.cat([self.k, key], dim=2)
            self.v = torch.cat([self.v, value], dim=2)
            if self.k.size(2) >= ds.context_length:
                self.prefilled = False
                self.k = None
                self.v = None
        else:
            is_context_window_full = key.size(2) >= ds.context_length
            if is_context_window_full:
                self.k = None
                self.v = None
                self.prefilled = False
                return
            self.k = key
            self.v = value
            self.prefilled = True

    def get_cache(self):
        return {'k': self.k, 'v': self.v}

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, n_embed: int):
        super().__init__()
        self.cache_enabled = False
        # The dims for this are 3*n_embed because we are collapsing num_heads into 1 vectorized
        # rep. For each qkv in n_heads, we'd have a mapping from n_embed to n_embed//n_heads(head_size)
        # And then concat all the results, meaning that q for example will be nn.Linear(n_embed, head_size)
        # Because we do all together q will now be nn.Linear(n_embed, n_embed). We further vectorise by collapsing
        # the q, k and v linear layers and so we have 3*n_embed
        self.qkv = nn.Linear(n_embed, 3*n_embed, bias=False)
        self.num_heads = num_heads
        self.head_size = n_embed // num_heads
        self.proj = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(ds.dropout)
        self.kv_cache = KVCache()
        self.register_buffer('tril', torch.tril(torch.ones(ds.context_length, ds.context_length)))
    
    def reset_cache(self):
        self.kv_cache.reset()
    
    def set_cache_enabled(self, enabled: bool):
        self.cache_enabled = enabled

    def attention_forward(self, x: torch.Tensor):
        with torch.profiler.record_function("multi_head_forward"):
            B, T, C = x.shape

            keys: torch.Tensor
            scored_value: torch.Tensor

            head_size = self.head_size

            cache_enabled = self.cache_enabled
            is_prefilled = self.kv_cache.prefilled if cache_enabled else False
            if is_prefilled:
                new_x = x[:, -1:, :] # Take the last token in the context window as we've KV cached the previous ones
                with torch.profiler.record_function("new_qkv_projection"):
                    new_q, new_k, new_v = self.qkv(new_x).chunk(3, dim=-1) # (B, 1, C*3) and so each is (B, 1, C)
                    new_q = new_q.reshape(B, 1, self.num_heads, self.head_size).transpose(1, 2) # (B, NH, 1, HS)
                    new_k = new_k.reshape(B, 1, self.num_heads, self.head_size).transpose(1, 2) # (B, NH, 1, HS)
                    new_v = new_v.reshape(B, 1, self.num_heads, self.head_size).transpose(1, 2) # (B, NH, 1, HS)

                with torch.profiler.record_function("kv_cache_access"):
                    cached_keys = self.kv_cache.k
                    cached_values = self.kv_cache.v
                    keys = torch.cat([cached_keys, new_k], dim=2) # (B, NH, T, HS)
                    all_raw_values = torch.cat([cached_values, new_v], dim=2) # (B, NH, T, HS)

                with torch.profiler.record_function("new_qkv_scoring"):
                    scores = new_q @ keys.transpose(-2, -1) # (B, NH, 1, HS) @ (B, NH, HS, T) -> (B, NH, 1, T)
                    scaled_scores: torch.Tensor = scores * (head_size**-0.5)
                    softmaxed_scores: torch.Tensor = self.dropout(F.softmax(scaled_scores, dim=-1))

                    scored_value: torch.Tensor = softmaxed_scores @ all_raw_values # (B, NH, 1, T) @ (B, NH, T, HS) -> (B, NH, 1, HS)
                    scored_value = scored_value.transpose(1, 2).reshape(B, 1, C)
                with torch.profiler.record_function("cache_update"):
                    self.kv_cache.update(new_k, new_v)

            else:
                with torch.profiler.record_function("qkv_projection"):
                    q, k, v = self.qkv(x).chunk(3, dim=-1) # (B, T, C*3) and so each is (B, T, C)
                    q = q.reshape(B, T, self.num_heads, self.head_size).transpose(1, 2) # (B, NH, T, HS)
                    k = k.reshape(B, T, self.num_heads, self.head_size).transpose(1, 2) # (B, NH, T, HS)
                    v = v.reshape(B, T, self.num_heads, self.head_size).transpose(1, 2) # (B, NH, T, HS)

                with torch.profiler.record_function("scoring"):
                    scores = q @ k.transpose(-2, -1) # (B, NH, T, HS) @ (B, NH, HS, T) -> (B, NH, T, T)
                    scaled_scores: torch.Tensor = scores * (head_size**-0.5)
                    
                    masked_scores = scaled_scores.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
                    softmaxed_scores: torch.Tensor = self.dropout(F.softmax(masked_scores, dim=-1))

                    scored_value: torch.Tensor = softmaxed_scores @ v # (B, NH, T, T) @ (B, NH, T, HS) -> (B, NH, T, HS)
                    scored_value = scored_value.transpose(1, 2).reshape(B, T, C)
                if cache_enabled:
                    with torch.profiler.record_function("cache_prefill"):
                        self.kv_cache.update(k, v)

            return scored_value

    def forward(self, x: torch.Tensor):
        with torch.profiler.record_function("multi_head_attn"):
            out = self.attention_forward(x)
            out = self.proj(out)
            return self.dropout(out)

class FeedForward(nn.Module):
    def __init__(self, n_embed: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(ds.dropout)
        )
    
    def forward(self, x):
        with torch.profiler.record_function("ffwd_forward"):
            return self.net(x)
    
class Block(nn.Module):
    def __init__(self, block_id: int, n_embed, n_head):
        super().__init__()
        self.id = block_id
        self.sa = MultiHeadAttention(n_head, n_embed)
        self.ffwd = FeedForward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)
    
    def reset_cache(self):
        self.sa.reset_cache()

    def set_cache_enabled(self, enabled: bool):
        self.sa.set_cache_enabled(enabled)

    def forward(self, x):
        with torch.profiler.record_function(f"block_forward_{self.id}"):
            x = x + self.sa(self.ln1(x))
            x = x + self.ffwd(self.ln2(x))

            return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int, n_embed: int, context_length: int, n_layers: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(context_length, n_embed)
        self.blocks = nn.Sequential(*[Block(i+1, n_embed, ds.n_heads) for i in range(n_layers)])
        
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)
    
    def reset_cache(self):
        for block in self.blocks:
            block.reset_cache()

    def set_cache_enabled(self, enabled: bool):
        for block in self.blocks:
            block.set_cache_enabled(enabled)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor=None, position_info: torch.Tensor=None):
        with torch.profiler.record_function("forward"):
            B, T = idx.shape

            tok_emb = cast(torch.Tensor, self.token_embedding_table(idx))

            # input_position_info is a tensor containing the indexes for every token in the context window
            # We have the option to pass it explicitly because we want to be able to pass in only one token
            # without including the full context
            input_position_info = position_info if position_info is not None else torch.arange(T, device=idx.device)
            pos_emb = cast(torch.Tensor, self.position_embedding_table(input_position_info))

            x = tok_emb + pos_emb
            x = self.blocks(x)
            x = self.ln_f(x)
            logits = self.lm_head(x)

            loss = None
            if targets is not None:
                batch_size, context_length, embedding_dim = logits.shape
                logits = logits.view(batch_size*context_length, embedding_dim)
                targets = targets.view(batch_size*context_length)
                loss = F.cross_entropy(logits, targets)

            return logits, loss
    
    @torch.no_grad()
    def _prefill(self, input_tokens: torch.Tensor, temperature: float):
        with torch.profiler.record_function("prefill"):
            idx_cond = input_tokens[:, -ds.context_length:]
            logits, _ = self(idx_cond)

            idx_next = self.sample_from_logits(logits, temperature)
            return idx_next
    
    @torch.no_grad()
    def _decode(self, last_token: torch.Tensor, current_token_index: int, temperature: float):
        with torch.profiler.record_function("decode"):
            position_info = torch.tensor([current_token_index],
                                        dtype=torch.long,
                                        device=last_token.device)
            logits, _ = self(last_token, position_info=position_info)
            idx_next = self.sample_from_logits(logits, temperature)

            return idx_next
    
    @torch.no_grad()
    def sample_from_logits(self, logits: torch.Tensor, temperature: float):
        with torch.profiler.record_function("sample_from_logits"):
            logits = logits[:, -1, :]
            if temperature == 0:
                idx_next = torch.argmax(logits, dim=-1).unsqueeze(-1)
            else:
                idx_next = torch.multinomial(F.softmax(logits/temperature, dim=-1), num_samples=1)
        
            return idx_next # scalar idx in vocab 
    
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens, temperature=0, disable_cache=False):
        # idx is a (batch_size, context_length). matrix with each value being the index in the vocab set
        with torch.profiler.record_function("generate"):
            self.set_cache_enabled(not disable_cache)
            self.reset_cache()
            was_training = self.training
            self.eval()
            try:
                idx_next = self._prefill(idx, temperature)
                idx = torch.cat([idx, idx_next], dim=1)
                for i in range(max_new_tokens - 1):
                    use_full_context = idx.size(1) > ds.context_length or disable_cache
                    current_token_index = min(idx.size(1) - 1, ds.context_length - 1)
                    if use_full_context:
                        idx_next = self._prefill(idx, temperature)
                    else:
                        last_token = idx[:, -1:]
                        idx_next = self._decode(last_token, current_token_index, temperature)

                    idx = torch.cat((idx, idx_next), dim=1)
            finally:
                self.reset_cache()
                self.train(was_training)

            return idx 
    
    def prompt(self, prompt_str: str, max_new_tokens=900, temperature=0, disable_cache=False):
        assert len(prompt_str) <= ds.context_length
        encoded_prompt = ds.load_data_tensor(prompt_str, ds.char_to_token_map) # (T, 1)
        idx = encoded_prompt.unsqueeze(0).to(device) # (1, T, 1)

        result_batches = self.generate(idx, max_new_tokens, temperature, disable_cache=disable_cache)
        result = result_batches[0]
        return ds.decode(result.tolist(), ds.token_to_char_map)

    def profiled_prompt(self, *args, **kwargs):
        with torch.profiler.profile() as profile:
            response = self.prompt(*args, **kwargs)

        return profile, response
    
    def load(self):
        self.load_state_dict(torch.load('model.pt', map_location=device))
    
    def save(self):
        torch.save(model.state_dict(), "model.pt")

model = MiniGPT(ds.vocab_size, ds.n_embed, ds.context_length, ds.n_layers)
model = model.to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    model.set_cache_enabled(False)
    for split in ['train', 'val']:
        losses = torch.zeros(ds.eval_iters)
        for k in range(ds.eval_iters):
            X, Y = ds.get_batch(split)
            X, Y = X.to(device), Y.to(device)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

optimizer = torch.optim.AdamW(model.parameters(), lr=ds.learning_rate)
def train():
    model.set_cache_enabled(False)
    for i in range(ds.max_iters):
        xb, yb = ds.get_batch('train')
        xb, yb = xb.to(device), yb.to(device)

        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if i % ds.eval_interval == 0:
            print(f"Step: {i+1};Loss: {loss}")
    
    print("Final Loss: ", loss.item())


def time_cache_gains():
    model.load()
    prompts = (
        "Before we proceed any further, hear me speak.",
        "You are all resolved rather to die than to famish?",
        "First, you know Caius Marcius is chief enemy to the people.",
        "Let us kill him, and we'll have corn at our own price.",
        "No more talking on't; let it be done: away, away!",
    )
    max_new_tokens = ds.context_length - max(map(len, prompts))

    no_cache_now = time.perf_counter_ns()
    for prompt in prompts:
        model.prompt(prompt, max_new_tokens=max_new_tokens, disable_cache=True)
    no_cache_end = time.perf_counter_ns()

    no_cache_avg = (no_cache_end - no_cache_now) / len(prompts) / 1_000_000_000
    print(f"Avg no cache bench in {no_cache_avg:.3f} seconds")

    cache_now = time.perf_counter_ns()
    for prompt in prompts:
        model.prompt(prompt, max_new_tokens=max_new_tokens)
    cache_end = time.perf_counter_ns()

    cache_avg = (cache_end - cache_now) / len(prompts) / 1_000_000_000
    print(f"Avg cache bench in {cache_avg:.3f} seconds")
