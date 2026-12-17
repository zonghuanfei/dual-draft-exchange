import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
"""T=0 limit test. Target argmax, same deterministic top-2 proposals.
No random exchange needed at a point mass. Do not attribute tree vs AR to exchange.
"""
from plainbench import *
from pathlib import Path


def prepare():
    src = (code / "paths.cu").read_text().split('extern "C" __global__ void grow(')[0]
    src += r"""
extern "C" __global__ void grow(const ll*state,const float* logits,const Real*noise,ll*words,int*id,int*first,Real*score,unsigned char*tree,const int*chosen,int prev,int start,int k,int N,int path){
    int i=idx(),g=blockIdx.x%path,req=blockIdx.x/path;
    logits+=req*N*64;words+=req*N;tree+=req*N*N;
    int pa=start==1?0:prev+g,s=start+g*k;
    if(i<2)words[s+i]=ll(logits[64*pa+i]);
    for(int j=0;j<2;j++){
        for(int u=i;u<N;u+=32)tree[(s+j)*N+u]=u==(s+j)||(pa>0 && tree[pa*N+u]);
    }
}
extern "C" __global__ void walk(ll*state,const float*draft,const float*pred,const Real*noise,const ll*words,const int*id,const int*first,ll*stream,Real*hist,int L,int K,int path){
    if(idx())return;
    int req=blockIdx.x,B=(1<<L)-1,N=2*B+1;
    state+=req*24;int t=state[2];pred+=req*N*64;words+=req*N;stream+=req*32*(L+3);hist+=req*32*B*80;
    for(int j=0;j<B;j++){hist[(t*B+j)*80+64]=words[2*j+1];hist[(t*B+j)*80+65]=words[2*j+2];}
    ll*log=stream+t*(L+3);int n=0,h=0,next=0;
    while(true){
        hist[t*B*80+66+h]=pred[n*64+32];next=int(pred[n*64]);
        if(h==L)break;
        int c=2*n+1;
        if(words[c]==next)n=c;
        else if(words[c+1]==next)n=c+1;
        else break;
        state[5+h]=n;log[h++]=next;
    }
    for(int j=0;j<h;j++)state[5+2*L-h+j]=log[j];
    log[h]=next;log[L+1]=h;log[L+2]=state[0];
    state[5+2*L]=next;
    state[0]+=1+h;state[1]=next;state[2]++;state[3]=h;
}
"""
    (code / "zero.cu").write_text(src)


class GreedyAR(AR):
    def __init__(self, B, nb, cap):
        self.margin = zeros((nb, 48), torch.float32)
        super().__init__(B, nb, cap)

    def step(self):
        p = self.pos
        y = self.B.forward(self.token, p, p + self.shift, (self.axis <= p)[:, None, :])[:, 0]
        self.token.copy_(y[:, :1])
        self.margin.index_copy_(1, self.it, y[:, 32:33])
        self.log.index_copy_(1, self.it, self.token)
        self.pos.add_(1)
        self.it.add_(1)


def main():
    prepare()
    from net import Net as N

    torch.manual_seed(3910)
    E = Engine("zero.cu", ("grow", "walk"))
    A = N("135M", 4096)
    B = N("1.7B", 4096)
    A.deterministic = B.deterministic = True
    source = json.loads((root / "inputs/bench.json").read_text("utf8"))
    rows = json.loads((out / "sens_3_10.json").read_text())
    batches = [(r["ix"], r["cap"]) for r in rows if r["method"] == "univer"]
    assert len(set(i for ix, _ in batches for i in ix)) == 48
    logs = []
    prev = None
    for bi, (ix, cap) in enumerate(batches):
        cool()
        fresh = prev != (len(ix), cap)
        if fresh:
            if prev:
                del ar0, a
                gc.collect()
                torch.cuda.empty_cache()
            ar0 = GreedyAR(B, len(ix), cap)
            a = Batch(E, A, B, len(ix), cap, 3, 12, 1.0)
            prev = (len(ix), cap)
        prompts = [source[i]["tokens"] for i in ix]
        ar0.prefill(prompts)
        if fresh:
            ar0.run(ix, 1, 2)
        arinfo = ar0.run(ix, 1)
        a.prefill(prompts)
        if fresh:
            a.run(0, 1, ix, 2)
        info, x = a.run(0, 1, ix)
        records = []
        refmargin = ar0.margin.cpu().numpy()
        margins = a.hist[:, :12, 0, 66:70].cpu().numpy()
        for i, j in enumerate(ix):
            cand = [int(v) for row in x[i] for v in row[: row[-2] + 1]]
            ref = arinfo["outputs"][i][: len(cand)]
            cp = next((l for l, (u, v) in enumerate(zip(cand, ref)) if u != v), len(cand))
            gaps = [float(g) for k, row in enumerate(x[i]) for g in margins[i, k, : row[-2] + 1]]
            records.append(
                dict(
                    prompt=j,
                    n=len(cand),
                    common=cp,
                    same=ref == cand,
                    tree=cand,
                    ar=ref,
                    tree_gap=gaps,
                    ar_gap=refmargin[i, : len(cand)].tolist(),
                )
            )
        logs.append(
            dict(
                batch=bi,
                ix=ix,
                tree_ms=info["wall"],
                ar_ms=arinfo["wall"],
                ar_tokens=len(ix) * 48,
                rows=records,
            )
        )
        dump("deterministic", logs)
        print(bi + 1, len(ix), sum(r["same"] for r in records), flush=True)
    print(
        "first mismatch",
        [(r["prompt"], r["common"], r["n"]) for z in logs for r in z["rows"] if not r["same"]],
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
