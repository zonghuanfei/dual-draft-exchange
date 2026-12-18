from qnet import Net, dt, device, B
import torch
import torch.nn.functional as F
from engine import Engine


def init():
    e = Engine("forward.cu", ("squares", "normscale", "rotary_cache", "gate"))
    s = F.silu(torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16).view(dt))
    return e, s


def asfast(net, env):
    net.__class__ = Fast
    net.engine, net.silu = env
    net.enabled = True
    return net


class Fast(Net):
    def rs(self, x, w):
        assert x.is_contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        table = torch.empty_like(x, dtype=torch.float32)
        self.engine.launch("squares", [x, table, n], (n + 255) // 256, 256)
        ms = table.mean(-1, True)
        self.engine.launch("normscale", [x, w, ms, out, x.size(1), n], (n + 255) // 256, 256)
        return out

    def rotate(self, y, r, w, kv, nb, length):
        assert (
            y.is_contiguous() and r.is_contiguous() and w.is_contiguous() and kv.is_contiguous()
        )
        qa = torch.empty(
            (nb, self.n, self.h // self.n * length, self.D), device=device, dtype=dt
        )
        heads = nb * length * (self.h + 2 * self.n)
        assert self.D in (64, 128) and y.numel() == heads * self.D
        self.engine.launch(
            "rotary_cache",
            [
                y,
                self.cos,
                self.sin,
                r,
                w,
                qa,
                kv,
                self.h,
                self.n,
                length,
                kv.size(2),
                heads,
                self.D,
            ],
            (heads * (self.D // 2) + 255) // 256,
            256,
        )
        return qa

    def gate(self, y):
        assert y.is_contiguous()
        n, d = y.size(0), y.size(1) // 2
        out = torch.empty((n, d), device=device, dtype=dt)
        self.engine.launch("gate", [y, self.silu, out, d, n * d], (n * d + 255) // 256, 256)
        return out

    def forward(self, ids, rot, write, mask, mode=""):
        if not self.enabled or mode == "prefill":
            return Net.forward(self, ids, rot, write, mask, mode)
        nb, length = ids.shape
        n = nb * length
        ids = ids.reshape(-1)
        rot = rot.reshape(-1).contiguous()
        write = write.reshape(-1).contiguous()
        capacity = mask.shape[-1]
        x = self.emb.index_select(0, ids)
        group = self.h // self.n
        attmask = (mask if group == 1 else mask.repeat(1, group, 1))[:, None]
        attmask = torch.where(attmask, 0.0, -torch.inf).to(dt)
        for il, (a, qkv, bias, o, b, up, dn) in enumerate(self.w):
            y = F.linear(self.rs(x, a), qkv, bias)
            cache = self.kv[il]
            qa = self.rotate(y, rot, write, cache, nb, length)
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
            x = x + F.linear(self.gate(F.linear(self.rs(x, b), up)), dn)
        h = self.rs(x, self.last)
        if mode == "draft":
            h = h.view(nb, length, -1)[:, -1]
        logits = F.linear(h, self.emb).float()
        if mode == "check":
            return logits
        values, ix = torch.topk(logits, B, dim=-1)
        return torch.cat([ix.float(), values], -1).view(nb, -1, 64)
