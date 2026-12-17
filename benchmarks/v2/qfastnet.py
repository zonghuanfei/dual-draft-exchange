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
dt = torch.bfloat16


def norm(x, w):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, True) + 1.0e-6)).to(dt) * w


class Net:
    level = 0

    def normalize(self, x, w):
        if self.level < 2:
            return norm(x, w)
        mean = x.float().square().mean(-1, True)
        y = torch.empty_like(x)
        self.fused.launch(
            "scale", [x, mean, w, y, self.width, x.numel()], (x.numel() + 255) // 256, 256
        )
        return y

    def swiglu(self, u):
        if self.level < 3:
            a, b = u.chunk(2, -1)
            return F.silu(a) * b
        width = u.shape[1] // 2
        y = torch.empty((len(u), width), device=u.device, dtype=u.dtype)
        self.fused.launch("gate", [u, y, width, y.numel()], (y.numel() + 255) // 256, 256)
        return y

    def __init__(self, size, capacity):
        C = capacity
        K = 0
        self.size = size
        loc = root / "models" / size
        cfg = json.loads((loc / "config.json").read_text())
        self.h = cfg["num_attention_heads"]
        self.n = cfg["num_key_value_heads"]
        self.layers = cfg["num_hidden_layers"]
        assert (
            cfg["tie_word_embeddings"]
            and cfg["model_type"] == "qwen2"
            and cfg["rms_norm_eps"] == 1.0e-6
            and not cfg["use_sliding_window"]
        )
        self.D = D = cfg["hidden_size"] // self.h
        self.width = cfg["hidden_size"]
        freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, D, 2, device=device).float() / D))
        theta = torch.arange(C + 8, device=device).float().view(-1, 1) * freq
        ang = torch.cat([theta, theta], -1)[:, None, :]
        self.cos, self.sin = ang.cos().to(dt), ang.sin().to(dt)
        z = (self.layers, 2, self.n, C + K, D)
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
                bias = torch.cat(
                    [
                        f.get_tensor(f"model.layers.{i}.self_attn.{k}_proj.bias").to(
                            device=device, dtype=dt
                        )
                        for k in "qkv"
                    ]
                )
                up = torch.cat([get("mlp." + k + "_proj") for k in ("gate", "up")])
                self.w.append(
                    (
                        get("input_layernorm"),
                        qkv,
                        bias,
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
        for il, (a, qkv, bias, o, b, up, dn) in enumerate(self.w):
            y = F.linear(self.normalize(x, a), qkv, bias).view(n, self.h + 2 * self.n, self.D)
            cache = self.kv[il]
            if self.level >= 1:
                qa = torch.empty((nb, self.n, group * length, self.D), device=device, dtype=dt)
                self.fused.launch(
                    "rot" + str(self.D),
                    [y, c, s, write, qa, cache, self.h, self.n, length, cache.shape[2], n],
                    (y.numel() + 255) // 256,
                    256,
                )
            else:
                q, k, v = y.split([self.h, self.n, self.n], 1)
                q, k, v = rope(q), rope(k), v.transpose(0, 1)
                cache.index_copy_(2, write, torch.stack([k, v]))
                qa = (
                    q.reshape(self.h, nb, length, self.D)
                    .transpose(0, 1)
                    .reshape(nb, self.n, group * length, self.D)
                )
            kc, vc = (
                cache[:, :, : nb * capacity]
                .view(2, self.n, nb, capacity, self.D)
                .transpose(1, 2)
                .unbind()
            )
            y = F.scaled_dot_product_attention(qa, kc, vc, attn_mask=attmask).reshape(
                nb, self.h, length, self.D
            )
            x = x + F.linear(y.transpose(1, 2).reshape(n, -1).to(dt), o)
            u = F.linear(self.normalize(x, b), up)
            x = x + F.linear(self.swiglu(u), dn)
        if mode == "prefill":
            return
        h = self.normalize(x, self.last)
        if mode == "draft":
            h = h.view(nb, length, -1)[:, -1]
        logits = F.linear(h, self.emb)
        if mode == "check":
            return logits.float()
        if self.level < 4:
            logits = logits.float()
        values, ix = torch.topk(logits, B, dim=-1)
        return torch.cat([ix.float(), values.float()], -1).view(nb, -1, 64)
