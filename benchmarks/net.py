from pathlib import Path
import json
import numpy as np, torch, torch.nn.functional as F

from safetensors import safe_open

from engine import root

device = "cuda"
C = 176
K = 4
D = 64
B = 32
L = 32
dt = torch.float16


def norm(x, w):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, True) + 1.0e-5)).to(dt) * w


class Net:
    def __init__(self, size, capacity):
        C = capacity
        K = 0
        self.size = size
        loc = root / "models" / size
        cfg = json.loads((loc / "config.json").read_text())
        self.h = cfg["num_attention_heads"]
        self.n = cfg["num_key_value_heads"]
        self.layers = cfg["num_hidden_layers"]
        self.width = cfg["hidden_size"]
        freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, 64, 2, device=device).float() / 64))
        theta = torch.arange(C + 8, device=device).float().view(-1, 1) * freq
        ang = torch.cat([theta, theta], -1)[:, None, :]
        self.cos, self.sin = ang.cos().to(dt), ang.sin().to(dt)
        z = (self.layers, 2, self.n, C + K, 64)
        self.kv = torch.zeros(z, device=device, dtype=dt)
        self.axis = torch.arange(C + K, device=device)
        self.w = []
        with safe_open(str(loc / "model.safetensors"), framework="pt", device="cpu") as f:
            load = lambda k: f.get_tensor("model." + k + ".weight").to(device=device, dtype=dt)
            self.emb = load("embed_tokens")
            self.last = load("norm")
            for i in range(self.layers):
                get = lambda k: load("layers." + str(i) + "." + k)
                qkv = torch.cat([get("self_attn." + k + "_proj") for k in ("q", "k", "v")])
                up = torch.cat([get("mlp." + k + "_proj") for k in ("gate", "up")])
                self.w.append(
                    (
                        get("input_layernorm"),
                        qkv,
                        get("self_attn.o_proj"),
                        get("post_attention_layernorm"),
                        up,
                        get("mlp.down_proj"),
                    )
                )
        self.embT = self.emb.T
        print("loaded", size, torch.cuda.memory_allocated() // 2**20, flush=True)

    def prefill(self, ids):
        self.kv.zero_()
        t = torch.arange(len(ids), device=device)
        self.forward(ids, t, t, t[:, None] >= self.axis, "prefill")

    def forward(self, ids, rot, write, mask, mode=""):
        nb, length = ids.shape
        n = nb * length
        ids = ids.reshape(-1)
        rot = rot.reshape(-1)
        write = write.reshape(-1)
        capacity = mask.shape[-1]
        x = self.emb.index_select(0, ids)
        c = self.cos.index_select(0, rot)
        s = self.sin.index_select(0, rot)

        def rope(u):
            f, g = u.chunk(2, -1)
            return (u * c + torch.cat([-g, f], -1) * s).transpose(0, 1)

        group = self.h // self.n
        attmask = (mask if group == 1 else mask.repeat(1, group, 1))[:, None]
        # Flatten the KV group and query positions so SDPA can share one cache read.
        attmask = torch.where(attmask, 0.0, -torch.inf).to(dt)
        for il, (a, qkv, o, b, up, dn) in enumerate(self.w):
            y = F.linear(norm(x, a), qkv).view(n, self.h + 2 * self.n, 64)
            q, k, v = y.split([self.h, self.n, self.n], 1)
            q, k, v = rope(q), rope(k), v.transpose(0, 1)
            cache = self.kv[il]
            cache.index_copy_(2, write, torch.stack([k, v]))
            kc, vc = (
                cache[:, :, : nb * capacity]
                .view(2, self.n, nb, capacity, 64)
                .transpose(1, 2)
                .unbind()
            )
            qa = (
                q.reshape(self.h, nb, length, 64)
                .transpose(0, 1)
                .reshape(nb, self.n, group * length, 64)
            )
            y = F.scaled_dot_product_attention(qa, kc, vc, attn_mask=attmask).reshape(
                nb, self.h, length, 64
            )
            x = x + F.linear(y.transpose(1, 2).reshape(n, -1).to(dt), o)
            u, v = F.linear(norm(x, b), up).chunk(2, -1)
            x = x + F.linear(F.silu(u) * v, dn)
        if mode == "prefill":
            return
        h = norm(x, self.last)
        if mode == "draft":
            h = h.view(nb, length, -1)[:, -1]
        logits = F.linear(h, self.emb).float()
        if getattr(self, "deterministic", False):
            if self.size == "1.7B":
                ix = logits.argmax(-1, keepdim=True).expand(-1, B)
                top = logits.topk(2, dim=-1).values
                values = (top[:, :1] - top[:, 1:]).expand(-1, B)
            else:
                ix = logits.topk(2, dim=-1).indices.repeat(1, B // 2)
                values = torch.zeros_like(ix, dtype=torch.float32)
        else:
            values, ix = torch.topk(logits, B, dim=-1)
        return torch.cat([ix.float(), values], -1).view(nb, -1, 64)
