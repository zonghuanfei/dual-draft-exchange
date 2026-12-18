// Modes: 0 Greedy, 1 Traversal, 5 RRSw, 8 PI, 10 UniVer, 13 Split, 21 explicit intervals.
// One 32-token distribution per warp. Input probabilities are normalized before invocation.
// Entry points: grow and walk. Candidate IDs index the aligned top-32 support.
#define ALL 0xffffffffu
#include "path.cuh"
typedef double Real;
template<typename T> I T lane(T a,int i){return __shfl_sync(ALL,a,i);}
I Real pos(Real a){return a>0?a:0;}
I Real psum(Real a){
    #pragma unroll
    for(int i=1;i<32;i<<=1){Real b=__shfl_up_sync(ALL,a,i); if(idx()>=i)a+=b;}return a;
}
I Real pmax(Real a){
    #pragma unroll
    for(int i=1;i<32;i<<=1){Real b=__shfl_up_sync(ALL,a,i); if(idx()>=i)a=fmax(a,b);}return a;
}
I Real reduce(Real a){
    #pragma unroll
    for(int i=16;i;i>>=1)a+=__shfl_xor_sync(ALL,a,i);return a;
}
I Real prev(Real a){Real b=__shfl_up_sync(ALL,a,1);return idx()?b:0;}
I void sort(Real& q,Real& p,int& id,bool distinct){
    Real t=q>0.?p/q+(distinct?q:0.):-1.;int i=idx();
    #pragma unroll
    for(int s=2;s<=32;s*=2){
        #pragma unroll
        for(int g=s/2;g;g>>=1){
            int j=i^g;
            Real t1=lane(t,j),p1=lane(p,j),q1=lane(q,j);int id1=lane(id,j);
            bool lesser=(t1<t)||(t1==t && id1<id);
            if(lesser==(((i&g)==0)==((i&s)==0))){p=p1;q=q1;t=t1;id=id1;}
        }
    }
}
// Optimal pair fallback for the split control.
struct S {int id,other;Real q,p,rem,e;};
I S pair_plan(Real q, Real p){
    int i=idx(),id=i;
    sort(q,p,id,true);
    Real x=psum(q),a=x-q;
    Real h=x+a,excess=q*2.*a-p;
    Real Y=psum(excess),rem,U,R;
    {
        Real lost=pmax(pos(Y));
        Real dl=lost-prev(lost);
        R=psum(pos(-excess));
        U=psum(pos(excess-dl));
        Real missing=pos(R-lane(U,31));
        rem=dl-(missing-prev(missing));
    }
    // At most one edge ends per interval boundary, with ties owned by supply.
    int lastS=31-__clz(__ballot_sync(ALL,excess>rem)&(ALL>>(31-i)));
    int lastR=31-__clz(__ballot_sync(ALL,excess<rem)&(ALL>>(31-i)));
    Real us=lane(U,lastS&31),rs=lane(R,lastR&31);
    R=pmax(lastR<0?0.:rs);U=pmax(lastS<0?0.:us);
    bool giver=excess>rem;
    Real leftU=prev(U),leftR=prev(R);
    Real end=giver?U:R; Real start=giver?leftU:leftR;
    int j=-1;
    #pragma unroll
    for(int k=16;k;k/=2){
        int t=j+k;
        Real r=lane(R,t),u=lane(U,t);
        if(giver?r<end:u<=end) j=t;
    }
    j++;
    Real loR=lane(leftR,j),loU=lane(leftU,j);
    Real low=fmax(start,giver?loR:loU);
    Real aR=lane(R,31),aU=lane(U,31);Real limit=giver?aR:aU;
    Real denom=fabs(h-lane(h,j));
    Real val=(end>low && (giver?end<=limit:end<limit) && denom>0)?(end-low)/denom:0.;
    S s={id,j,q,p,rem,val};
    return s;
}
typedef long long ll;
I Real probability(const float* log){
    Real w=exp(Real(log[32+idx()])-log[32]);
    return w/reduce(w);
}
I int pick(Real p,Real u){
    Real f=psum(p),a=u*lane(f,31);
    ui mask=__ballot_sync(ALL,f>a);return mask?__ffs(mask)-1:31;
}

// Multiple CPS candidates use odds weights with a safety mixture near concentration.
I Real complement(Real q){
    Real tail=reduce(idx()==0?0.:q);
    return idx()==0?tail:pos(1.-q);
}
I Real proposal(Real q,int m){
    if(m==4){
        Real w=q/fmax(complement(q),1.e-150);
        q=w/reduce(w);
    }

    if(m==4){
        Real qmax=lane(q,0);
        if(qmax>.999999)q=(1.-1.e-6)*q+1.e-6/32.;
    }
    return q;
}
I Real cap(Real x){return fmin(1.,pos(x));}
// Return mass at this rank given occurrence t, incl. its diagonal.
// Each undirected edge appears once at one endpoint.
I Real mark(const S &s,int t){
    int i=idx();Real sum=reduce((i==t||s.other==t)?s.e:0.);
    Real own=lane(s.q,t);
    Real te=lane(s.e,t);
    Real e=(s.other==t?s.e:0.)+((i==lane(s.other,t))?te:0.);
    return i==t?pos(own-sum)/own:e/own;
}
I double exsum(double q) {
    double l=before(pref(q)),r=pref<true>(q);
    double s=at(r,idx()+1);
    return l+(idx()<31?s:0.);
}
I double ex2(double q) {
    int i=idx();
    double a=before(pref(q)), r=pref<true>(q);
    double b=at(r,i+1);if(i==31)b=0.;
    double x=before(pref(a*q)),y=pref<true>(b*q),z=at(y,i+1);
    return x+a*b+(i==31?0.:z);
}
extern "C" __global__ void grow(const ll*state,const float* logits,const Real*noise,ll*words,int*id,int*first,Real*score,unsigned char*tree,const int*chosen,int prev,int start,int k,int N,int groups){
    int i=idx(),g=blockIdx.x%groups,req=blockIdx.x/groups;
    state+=req*24;logits+=req*N*64;noise+=req*32*256;words+=req*N;id+=req*N;first+=req*N;score+=req*N;tree+=req*N*N;
    int pa=prev+g,s=start+g*k,m=state[4];
    // The quota vector is packed in 2-bit fields in rank order.
    if(k>=64){
        int bits=k-64;
        s=start;
        for(int j=0;j<=g;j++){
            int rank=0;
            for(int h=0;h<groups;h++){
                double a=score[prev+j],b=score[prev+h];
                rank+=(b>a || (a==b&&h<j));
            }
            int count=(bits>>(2*rank))&3;
            if(j<g)s+=count;
            else k=count;
        }
    }
    if(m==0||m==10)m=2;
    if(k==0){if(!i)first[pa]=s;return;}
    const float*row=logits+64*pa;
    double raw=probability(row);double q=proposal(raw,k==1||m==2||m==1||m==5?2:4);
    if(!i)first[pa]=s;
    bool greedy=m==2,successive=m==1||m==5;
    double v=q;
    if(successive)v=q;
    else if(greedy)v=i<k-1?0.:q;
    else if(k==2)v=q*complement(q);
    else if(k==3)v=q*ex2(q);
    double left=q;
    for(int j=0;j<k;j++){
        int a=pick(v,noise[state[2]*256+s+j]);
        if(greedy && j<k-1)a=j;
        if(!greedy){if(i==a)left=0.;v=(!successive && k-j==3)?left*exsum(left):left;}
        double h=lane(q,a);
        if(!i){words[s+j]=ll(row[a]);id[s+j]=a;score[s+j]=score[pa]+log(h);}
        for(int u=i;u<N;u+=32)tree[(s+j)*N+u]=u==(s+j)||(pa>0 && tree[pa*N+u]);
    }
}
I void pathsolve(bool explicit_sum,double q,double p,int k,int ca,int cb,int cc,double& pa,double& pb,double& pc,double& residual) {
    int i=idx(),z=i;
    rank_sort(q,p,z);
    bool chosen=z==ca||z==cb||z==cc;
    double b=q*before(pref(q));
    if(k==3)b=q*before(pref(b));
    b/=sum(b);
    double v,d,g;
    project(q,p,b,v,d,g);
    double l=message<false>(q,d,g),r=message<true>(q,d,g);
    ui mask=__ballot_sync(MASK,chosen);
    double ell=d>0.?d/(d+g*l):0.;
    double rn=at(r,i+1);
    double rho=d>0. && i<31?d/(d+g*rn):0.;
    double win=explicit_sum?addition<1>(q,ell,rho,l,r,mask):addition<0>(q,ell,rho,l,r,mask);
    double mass=win*(v>p?p/v:1.);
    pa=at(mass,__ffs(__ballot_sync(MASK,z==ca))-1);
    pb=at(mass,__ffs(__ballot_sync(MASK,z==cb))-1);
    if(k==3)pc=at(mass,__ffs(__ballot_sync(MASK,z==cc))-1);
    double def=pos(p-v);
    #pragma unroll
    for(int l=0;l<32;l++){
        int x=lane(z,l);double y=lane(def,l);if(i==x)residual=y;
    }
}
extern "C" __global__ void walk(ll*state,const float*draft,const float*pred,const Real*noise,const ll*words,const int*id,const int*first,ll*stream,Real*hist,int L,int N,int B){
    int req=blockIdx.x;state+=req*24;
    int i=idx(),t=state[2],m=state[4];
    draft+=req*N*64;pred+=req*N*64;noise+=req*32*256;words+=req*N;id+=req*N;first+=req*N;stream+=req*32*(L+3);hist+=req*32*B*80;
    bool local=m==0||m==5;
    if(m==0||m==10)m=2;
    const Real*rnd=noise+256*t;
    __shared__ Real reach[64];__shared__ int stop[64],output[64],parent[64],depth[64];
    if(!i){reach[0]=1.;depth[0]=0;}
    __syncwarp();
    for(int node=0;node<B;node++){
        int c=first[node],k=(node+1<B?first[node+1]:N)-c;
        if(k==0){
            Real*log=hist+(t*B+node)*80;
            if(!i){stop[node]=rnd[64+node]<reach[node]?node:-1;log[66]=reach[node];log[74]=0.;log[76]=c;log[64]=log[65]=log[72]=-1.;}
            __syncwarp();
            continue;
        }
        int a=id[c],b=k>1?id[c+1]:-1,f=k>2?id[c+2]:-1;
        const float*dr=draft+64*node;const float*row=pred+64*node;
        double q=proposal(probability(dr),k==1||m==2||m==1||m==5?2:4),p=0.,v=probability(row),outside=v;
        int tok=int(dr[i]),dst=int(row[i]);
        #pragma unroll
        for(int l=0;l<32;l++){
            int token=lane(dst,l),did=lane(tok,l);Real val=lane(v,l);
            if(tok==token)p=val;
            if(dst==did)outside=0.;
        }
        Real u=reach[node],x=u*p,ox=u*reduce(outside);
        Real pa=0.,pb=0.,pc=0.,res=0.;
        if(k==1){pa=cap(lane(x,a)/lane(q,a));res=pos(x-q);}
        else if(m==2){
            int last=k==2?b:f;
            double tail=i<k-1?0.:q;tail/=reduce(tail);
            double sampled=cap(lane(x,last)/lane(tail,last));
            double d=pos(x-tail),norm=1.-u+ox+reduce(d);
            pa=norm>0.?lane(x,a)*(1.-sampled)/norm:0.;
            if(k==2)pb=sampled;
            else{pb=norm>0.?lane(x,b)*(1.-sampled)/norm:0.;pc=sampled;}
            res=i<k-1?0.:d;
        }else if(m==1 || m==5){
            // Successive draws without replacement. Rejection removes the
            // accepted overlap at this step. Outside and virtual atoms remain.
            double tail=q, rem=x, survive=1.;
            for(int j=0;j<k;j++){
                int key=j==0?a:(j==1?b:f);
                double law=j?tail/reduce(tail):q;
                double mass=j?reduce(rem)+ox+(1.-u):1.;
                double den=mass*lane(law,key),num=lane(rem,key);
                double accept=den>0.?cap(num/den):0.;
                if(j==0)pa=survive*accept;
                if(j==1)pb=survive*accept;
                if(j==2)pc=survive*accept;
                survive*=1.-accept;
                rem=pos(rem-mass*law);
                if(i==key)tail=0.;
            }
            res=rem;
        }else if(m==13 && k==3){
            double law=q*ex2(q);law/=reduce(law);
            pa=cap(at(x,a)/at(law,a));
            double rest=pos(x-law);
            if(i==a)rest=0.;
            double norm=reduce(rest)+ox+(1.-u);
            if(norm>0. && pa<1.){
                double z=i==a?0.:q;z/=reduce(z);
                double Z=reduce(z*exsum(z));
                S sol=pair_plan(z,rest/norm*Z);
                int ia=__ffs(__ballot_sync(ALL,sol.id==b))-1;
                int ib=__ffs(__ballot_sync(ALL,sol.id==f))-1;
                double ar=mark(sol,ia),br=mark(sol,ib);
                double win=cap(reduce(ar*psum(br)));
                double keep=sol.rem>0.?sol.p/(sol.rem+sol.p):1.;
                pb=(1.-pa)*win*at(keep,ia);pc=(1.-pa)*(1.-win)*at(keep,ib);
                double rem=pos(-sol.rem)*norm/Z;
                #pragma unroll
                for(int l=0;l<32;l++){
                    int j=lane(sol.id,l);double y=lane(rem,l);if(i==j)res=y;
                }
            }
        }else if(m==13 && k==2){
            Real Z=reduce(q*complement(q));
            S s=pair_plan(q,x*Z);
            int ca=__ffs(__ballot_sync(ALL,s.id==a))-1,cb=__ffs(__ballot_sync(ALL,s.id==b))-1;
            Real ar=mark(s,ca),br=mark(s,cb);
            Real win=cap(reduce(ar*psum(br)));
            Real keep=s.rem>0.?s.p/(s.rem+s.p):1.;
            pa=win*lane(keep,ca);pb=(1.-win)*lane(keep,cb);
            Real rem=pos(-s.rem)/Z;
            #pragma unroll
            for(int l=0;l<32;l++){
                int j=lane(s.id,l);Real y=lane(rem,l);
                if(i==j)res=y;
            }
        }else if(u>0.){
            pathsolve(m==21,q,x,k,a,b,f,pa,pb,pc,res);
        }
        Real R=reduce(res)+ox;
        Real back=(u==1.?1.:(R>0?R/(R+1.-u):0.));
        bool fall=rnd[64+node]<back;
        Real cut=psum(res);ui mask=__ballot_sync(ALL,cut>rnd[128+node]*R);
        int other=pick(outside,rnd[192+node]);
        int y=mask?__ffs(mask)-1:32;
        int next=mask?int(dr[y]):int(row[other]);
        Real*log=hist+(t*B+node)*80;
        log[i]=q;log[i+32]=p;
        if(!i){
            for(int j=0;j<k;j++){parent[c+j]=node;depth[c+j]=depth[node]+1;}
            reach[c]=cap(pa);
            if(k>1)reach[c+1]=pa<1.?cap(pb/(1.-pa)):0.;
            if(k>2)reach[c+2]=pa+pb<1.?cap(pc/(1.-pa-pb)):0.;
            if(local){
                // RRSw and Hu Greedy choose at the current node. Only the
                // selected path continues, with a fresh unscaled target.
                double coin=rnd[64+node];
                int chosen=coin<pa?0:(coin<pa+pb?1:(coin<pa+pb+pc?2:-1));
                for(int j=0;j<k;j++)reach[c+j]=(u>0. && j==chosen)?1.:0.;
                fall=u>0. && chosen<0;
            }
            stop[node]=fall?node:-1;output[node]=next;
            log[71]=0;
            log[64]=a;log[65]=b;log[66]=u;log[67]=pa;log[68]=pb;log[69]=back;
            log[70]=R;log[72]=f;log[73]=pc;log[74]=k;
            log[75]=next;log[76]=c;log[77]=reach[c];log[78]=k>1?reach[c+1]:0.;
        }
        __syncwarp();
    }
    if(!i){
        for(int j=B;j<N;j++)stop[j]=rnd[64+j]<reach[j]?j:-1;
        for(int j=B-1;j>=0;j--){
            int c=first[j],last=j+1<B?first[j+1]:N;
            for(int r=c;r<last;r++)if(stop[r]>=0){stop[j]=stop[r];break;}
        }
    }
    __syncwarp();
    int n=stop[0],h=depth[n],next;
    if(n>=B||first[n]==(n+1<B?first[n+1]:N)){
        const float*row=pred+64*n;
        Real pv=probability(row);next=int(row[pick(pv,rnd[255])]);
    }else next=output[n];
    if(!i){
        hist[t*B*80+79]=n;
        ll*log=stream+t*(L+3);
        for(int j=h-1;j>=0;j--){
            state[5+j]=n;log[j]=words[n];state[5+2*L-h+j]=words[n];n=parent[n];
        }
        log[h]=next;log[L+1]=h;log[L+2]=state[0];
        state[5+2*L]=next;state[0]+=1+h;state[1]=next;state[2]++;state[3]=h;
    }
}
