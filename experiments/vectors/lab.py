"""Shared pieces for the later experiments: load both frozen models, build slot caches, score.

The first experiments keep their own copies of this logic because their source hashes are
recorded in their results. This module reproduces those computations exactly when every
candidate has the full number of slots (each script that uses it gates on that), and adds
two things: candidates may have fewer slots than their neighbours (padding goes in front
and is masked), and a cache may be left unpooled.
"""
import time
from pathlib import Path
import torch
from transformers import DynamicCache
from run import load, rotate, hid, ridges, ids

ROOT = Path(__file__).resolve().parent
SUMMARY_PROMPT = "Describe what the Python function does in one short English sentence. Do not copy code or names.\n"


def pool_to(x, k):
    """Mean-pool [1, n, d] into min(k, n) proportional segments."""
    n = x.shape[1]; k = min(k, n)
    return torch.stack([x[:, i * n // k:(i + 1) * n // k].mean(1) for i in range(k)], 1)


class Lab:
    def __init__(self, dtype=None, threads=4):
        torch.set_num_threads(threads)
        self.dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        self.dt = dtype or (torch.float16 if self.dev.type == 'mps' else torch.float32)
        self.st, self.s = load('sender', self.dev, self.dt); self.qt, self.q = load('receiver', self.dev, self.dt)
        q, s = self.q, self.s
        self.nc, ds = q.config.num_hidden_layers, s.config.num_hidden_layers
        self.heads = q.config.num_key_value_heads; self.hd = q.config.hidden_size // q.config.num_attention_heads
        self.width = 2 * self.heads * self.hd                      # keys + values per slot per layer
        self.match = [round(i * (ds - 1) / (self.nc - 1)) for i in range(self.nc)]
        self.cue = ids(self.qt, '\nTask: ')

    def sync(self):
        if self.dev.type == 'mps': torch.mps.synchronize()

    def clock(self):
        self.sync(); return time.perf_counter()

    # ---- what each model holds after reading a text ------------------------------------------
    def sender_read(self, text):
        return hid(self.s, self.st, text, 0, self.dev)[1]

    def sender_states(self, text, k, hidden=None):
        ss = hidden or self.sender_read(text)
        return [pool_to(ss[j], k)[0].float().cpu() for j in self.match]

    def receiver_read(self, text):
        return hid(self.q, self.qt, text, 0, self.dev)[1]

    def own_kv(self, text, k=None, hidden=None):
        """Qwen's own pre-rotation keys and values per layer; pooled to k slots, or unpooled if k is None."""
        qq = hidden or self.receiver_read(text); out = []
        for i, l in enumerate(self.q.model.layers):
            h = l.input_layernorm(qq[i]); kv = torch.cat([l.self_attn.k_proj(h), l.self_attn.v_proj(h)], -1)
            out.append((kv if k is None else pool_to(kv, k))[0].float().cpu())
        return out

    # ---- bridges ------------------------------------------------------------------------------
    @staticmethod
    def fit(X, Y, lam, rows=None):
        sel = (lambda v: v) if rows is None else (lambda v: [v[i] for i in rows])
        return [ridges(torch.cat(sel(x)), torch.cat(sel(y)), lam) for x, y in zip(X, Y)]

    @staticmethod
    def translate(maps, states):
        return [((x - mu) / sd) @ w + ym for x, (mu, sd, ym, w) in zip(states, maps)]

    @staticmethod
    def r2(maps, X, Y, rows=None):
        out = []
        for (mu, sd, ym, w), x, y in zip(maps, X, Y):
            x = torch.cat(x if rows is None else [x[i] for i in rows]); y = torch.cat(y if rows is None else [y[i] for i in rows])
            out.append(1 - float(((((x - mu) / sd) @ w + ym - y) ** 2).sum() / ((y - ym) ** 2).sum()))
        return out

    # ---- receiver side --------------------------------------------------------------------------
    def cache(self, vectors):
        """vectors: per candidate, per layer, [slots_i, width]. Returns the cache and a [B, W] slot mask."""
        W = max(v[0].shape[0] for v in vectors); B = len(vectors)
        mask = torch.zeros((B, W), device=self.dev, dtype=torch.long)
        for b, v in enumerate(vectors): mask[b, W - v[0].shape[0]:] = 1
        c = DynamicCache(config=self.q.config); pos = torch.arange(W, device=self.dev).reshape(1, W)
        for i in range(self.nc):
            if all(v[i].shape[0] == W for v in vectors):
                t = torch.stack([v[i] for v in vectors]).to(self.dev, self.dt)
            else:
                t = torch.zeros((B, W, self.width), device=self.dev, dtype=self.dt)
                for b, v in enumerate(vectors): t[b, W - v[i].shape[0]:] = v[i].to(self.dev, self.dt)
            kp, vp = t.split(self.heads * self.hd, dim=-1)
            kp = kp.reshape(B, W, self.heads, self.hd).transpose(1, 2); vp = vp.reshape(B, W, self.heads, self.hd).transpose(1, 2)
            cos, sin = self.q.model.rotary_emb(kp, pos)
            c.update(kp * cos[:, None] + rotate(kp) * sin[:, None], vp, i)
        return c, mask

    def score(self, query, prefixes, vectors=None):
        """Mean NLL of the task description after each prefix (and, optionally, each candidate's slots)."""
        qt, dev = self.qt, self.dev
        targ = ids(qt, query); buf = [ids(qt, p)[:256] + self.cue + targ for p in prefixes]; n = max(map(len, buf))
        past, slot_mask = self.cache(vectors) if vectors is not None else (None, None)
        W = 0 if vectors is None else slot_mask.shape[1]
        x = torch.zeros((len(buf), n), device=dev, dtype=torch.long)
        att = torch.zeros((len(buf), W + n), device=dev, dtype=torch.long)
        if W: att[:, :W] = slot_mask
        for i, row in enumerate(buf):
            x[i, :len(row)] = torch.tensor(row, device=dev); att[i, W:W + len(row)] = 1
        result = self.q.model(input_ids=x, attention_mask=att, past_key_values=past, use_cache=False)
        last = len(targ)
        qh = torch.stack([result.last_hidden_state[i, len(row) - last - 1:len(row) - 1] for i, row in enumerate(buf)])
        nll = -torch.log_softmax(self.q.lm_head(qh).float(), -1).gather(-1, torch.tensor(targ, device=dev)[None, :, None].expand(len(buf), -1, -1)).mean(1)
        assert torch.isfinite(nll).all()
        return nll.reshape(-1).cpu().tolist()

    # ---- text channel -----------------------------------------------------------------------------
    def summarize(self, who, code, cap):
        tok, model = (self.st, self.s) if who == 'smol' else (self.qt, self.q)
        p = tok.apply_chat_template([{'role': 'user', 'content': SUMMARY_PROMPT + code}], tokenize=False, add_generation_prompt=True)
        inp = tok(p, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=384).input_ids.to(self.dev)
        out = model.generate(inp, attention_mask=torch.ones_like(inp), do_sample=False, max_new_tokens=cap, pad_token_id=tok.eos_token_id)
        new = out[0, inp.shape[1]:]
        return tok.decode(new, skip_special_tokens=True).strip(), int(new.numel())
