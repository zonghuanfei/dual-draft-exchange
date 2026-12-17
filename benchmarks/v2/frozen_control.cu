// One 32-token distribution per warp. Input probabilities are normalized before invocation.
// Four independent proposals. The output 32 is shorthand for a target draw outside draft support.
#define ALL 0xffffffffu
#define I __device__ __forceinline__
typedef unsigned int ui;
typedef double Real;
template<typename T> I T lane(T a,int i){return __shfl_sync(ALL,a,i);}
I int idx(){return threadIdx.x&31;}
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
    Real t=p/q+(distinct?q:0.);int i=idx();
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
// Upper concave envelope of cumulative excess. Merge runs of inverted slopes in parallel.
I Real pava(Real X,Real Y,Real q,Real d){
    int i=idx();ui mask=ALL;Real num,den;bool single;
    #pragma unroll 1
    for(int t=0;t<32;t++){
        int a=31-__clz(mask&((1u<<i)-1)),b=__ffs(mask&(ALL<<i))-1;
        Real x=lane(X,a&31),y=lane(Y,a&31),top=lane(Y,b),right=lane(X,b);
        single=(b==a+1);num=single?d:(top-(a<0?0:y));den=single?q:(right-(a<0?0:x));
        Real other=lane(num,(i+1)&31),width=lane(den,(i+1)&31);
        ui v=__ballot_sync(ALL,i<31 && num*width<other*den)&mask;
        if(!v)break;
        mask &= ~v;
    }
    return single?d:q*(num/den);
}
// Second implementation, parallel tests of hull membership by comparing cross products.
I Real hull(Real X,Real Y,Real q,Real diff){
    int i=idx();Real a=Y,b=X,c=-1.,d=0.;
    #pragma unroll
    for(int j=0;j<32;j++){
        Real dx=lane(X,j)-X,dy=lane(Y,j)-Y;
        if(j<i && (-dy)*b<(-dx)*a){a=-dy;b=-dx;}
        if(j>i && dy*d>dx*c){c=dy;d=dx;}
    }
    ui flag=__ballot_sync(ALL,a*d>=b*c||i==31);
    int l=31-__clz(flag&((1u<<i)-1)),r=__ffs(flag&(ALL<<i))-1;
    Real x=lane(X,l&31),y=lane(Y,l&31);
    Real val=(lane(Y,r)-(l<0?0:y))/(lane(X,r)-(l<0?0:x));
    return r==l+1?diff:q*val;
}
struct S {int id,other;Real q,p,rem,e;};
template<int method>
I S construct(Real q,Real p,int k){
    int i=idx(),id=i;
    sort(q,p,id,method==5||method==6);
    Real x=psum(q),a=x-q;
    Real h=k==2?x+a:k==3?x*x+a*x+a*a:(x+a)*(x*x+a*a),excess=(method==5||method==6)?(q*2.*a-p):q*h-p;
    Real Y=psum(excess),rem,U,R;
    if(method==6){S ret={id,i,q,p,excess,0.};return ret;}
    if(method==0||method==5){
        Real lost=pmax(pos(Y));
        Real dl=lost-prev(lost);
        R=psum(pos(-excess));
        U=psum(pos(excess-dl));
        Real missing=pos(R-lane(U,31));
        rem=dl-(missing-prev(missing));
    }else{
        rem=(method==1?pava(x,Y,q,excess):hull(x,Y,q,excess));
        Real v=excess-rem;
        U=psum(pos(v));R=psum(pos(-v));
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
I void put(S s,Real*T){
    int i=idx();
    T[i]=s.id;T[32+i]=s.other;T[64+i]=s.q;T[96+i]=s.p;T[128+i]=s.rem;T[160+i]=s.e;
}
I S loadS(Real*T){
    int i=idx();S s={int(T[i]),int(T[32+i]),T[64+i],T[96+i],T[128+i],T[160+i]};return s;
}
I int play(S s,const int *sample,const Real*r,int k){
    int i=idx();int top=-1,best=0;
    #pragma unroll
    for(int j=0;j<k;j++){
        int cand=__ffs(__ballot_sync(ALL,s.id==sample[j]))-1;
        Real cdf=psum((i==cand||s.other==cand)?s.e:0.);
        Real y=r[j]*lane(s.q,cand);
        ui b=__ballot_sync(ALL,cdf>y);
        int edge=__ffs(b)-1;int swap=lane(s.other,edge&31);
        int rank=b?(cand==edge?swap:edge):cand;
        if(rank>top){top=rank;best=cand;}
    }
    Real a=lane(s.p,best),w=lane(s.rem,best);
    int id=lane(s.id,best);
    if(w<=0||r[4]*(a+w)<a)return id;
    Real fallback=psum(pos(-s.rem)),loss=reduce(pos(s.rem));
    ui mask=__ballot_sync(ALL,fallback>r[5]*loss);
    int fallback_id=lane(s.id,(__ffs(mask)-1)&31);
    return mask?fallback_id:32;
}
template<int method>
I int simple(Real q,Real p,const int* sample,const Real* u,int k){
    Real w=1.,x=p;
    if(method==3){
        Real lo=1.,hi=Real(k);
        #pragma unroll 1
        for(int j=0;j<28;j++){
            Real b=(hi+lo)*.5;
            Real r=1.-reduce(fmin(q,p/b));Real h=k==2?1.+r:k==3?1.+r*(1.+r):(1.+r)*(1.+r*r);
            if(h>b)lo=b;else hi=b;
        }
        Real step=fmin(q,p/hi);
        #pragma unroll
        for(int j=0;j<k;j++){
            if(u[j]*lane(q,sample[j])<lane(step,sample[j]))return sample[j];
        }
        Real a=1.-reduce(step);x=pos(p-step*(k==2?1.+a:k==3?1.+a*(1.+a):(1.+a)*(1.+a*a)));w=k==2?a*a:k==3?a*a*a:a*a*a*a;
    }else{
        #pragma unroll
        for(int j=0;j<k;j++){
            if(u[j]*w*lane(q,sample[j])<lane(x,sample[j]))return sample[j];
            Real use=fmin(x,q*w);x-=use;w=pos(w-reduce(use));
        }
    }
    Real part=psum(x);ui b=__ballot_sync(ALL,part>u[5]*w);return b?__ffs(b)-1:32;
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

// Graph fixed shape. Slot 0 is the committed root. Expand unique sampled children
// by cumulative log draft probability. Decisions look only at ancestor samples.
extern "C" __global__ void selectp(const Real*score,const ll*words,int*chosen,int prev,int n,int k,int b){
    int i=idx(),slot=prev+i;
    Real r=i<n?score[slot]:-1e100;
    int token=i<n?int(words[slot]):-1;
    for(int j=0;j<k;j++){
        int u=lane(token,i/k*k+j);
        if(j<i%k && u==token)r=-1e100;
    }
    for(int j=0;j<b;j++){
        Real top=r;
        for(int h=16;h;h>>=1)top=fmax(top,__shfl_xor_sync(ALL,top,h));
        int win=__ffs(__ballot_sync(ALL,top==r))-1;
        if(!i)chosen[j]=top>-1.e90?prev+win:-1;
        if(i==win)r=-1.e100;
    }
}
// Methods 4 to 7 draw two distinct tokens. Method 4 uses the original q.
// Method 5 and its controls use odds weights, with an explicit safety mixture near degeneracy.
I bool distinct(int m){return m==3||m==4||m==6||m==7||m==8||m==9||m==10;}
I Real complement(Real q){
    Real tail=reduce(idx()==0?0.:q);
    return idx()==0?tail:pos(1.-q);
}
I Real proposal(Real q,int m){
    if(m==3||m==4||m==8||m==9||m==10){
        Real w=q/fmax(complement(q),1.e-150);
        q=w/reduce(w);
    }

    if(distinct(m)){
        Real qmax=lane(q,0);
        if(qmax>.999999){
        if(m==10){
            Real rem=reduce(idx()==0?0.:q);
            q=idx()==0?1.-1.e-6:q*(1.e-6/rem);
        }else q=(1.-1.e-6)*q+1.e-6/32.;
    }
    }
    return q;
}
extern "C" __global__ void grow(const ll*state,const float* logits,const Real*noise,ll*words,int*id,int*first,Real*score,unsigned char*tree,const int*chosen,int prev,int start,int k,int N,int path){
    int i=idx(),g=blockIdx.x%path,req=blockIdx.x/path;
    state+=req*24;logits+=req*N*64;noise+=req*32*256;words+=req*N;id+=req*N;first+=req*N;score+=req*N;tree+=req*N*N;
    int pa=start==1?0:prev+g;
    int s=start+g*k;
    const float*row=logits+64*max(0,pa);
    int m=state[4];Real raw=probability(row);
    if(m==11)m=lane(raw,0)>=.5?2:4;
    Real q=proposal(raw,m);
    if(!i && pa>=0)first[pa]=s;
    bool greedy=m==0||m==2;
    Real v=greedy && i<k-1?0.:q;
    if(distinct(m))v=q*complement(q);
    for(int j=0;j<k;j++){
        int a=pick(v,noise[state[2]*256+s+j]);
        if(greedy && j<k-1)a=j;
        if(!greedy)v=i==a?0.:q;
        Real h=lane(q,a);
        if(!i){
            words[s+j]=ll(row[a]);id[s+j]=a;
            score[s+j]=pa<0?-1.e100:score[pa]+log(h);
        }
        for(int u=i;u<N;u+=32)
            tree[(s+j)*N+u]=u==(s+j)||(pa>0 && tree[pa*N+u]);
    }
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
// Balanced tree, breadth-first storage, deterministic left-to-right postorder.
extern "C" __global__ void walk(ll*state,const float*draft,const float*pred,const Real*noise,const ll*words,const int*id,const int*first,ll*stream,Real*hist,int L,int K,int path){
    int req=blockIdx.x;state+=req*24;
    int i=idx(),t=state[2],m=state[4],B=(1<<L)-1,N=2*B+1;
    draft+=req*N*64;pred+=req*N*64;noise+=req*32*256;words+=req*N;id+=req*N;first+=req*N;stream+=req*32*(L+3);hist+=req*32*B*80;
    bool vertical=m==1||m==2||m==4||m==6||m==9||m==10||m==11;
    const Real*rnd=noise+256*t;
    __shared__ Real reach[63];__shared__ int stop[63],output[63];
    if(!i)reach[0]=1.;
    __syncwarp();
    for(int node=0;node<B;node++){
        int c=2*node+1,a=id[c],b=id[c+1];
        const float*dr=draft+64*node;const float*row=pred+64*node;
        Real raw=probability(dr);
        int m=state[4];
        if(m==11)m=lane(raw,0)>=.5?2:4;
        Real q=proposal(raw,m),p=0.,v=probability(row),outside=v;
        int tok=int(dr[i]),dst=int(row[i]);
        #pragma unroll
        for(int l=0;l<32;l++){
            int token=lane(dst,l),did=lane(tok,l);Real val=lane(v,l);
            if(tok==token)p=val;
            if(dst==did)outside=0.;
        }
        Real u=reach[node],x=u*p,ox=u*reduce(outside);
        Real pa=0.,pb=0.,res=0.;
        if(m==0||m==2){
            // Hu Greedy when u=1. Otherwise UniVer v2 equations 3-7.
            Real tail=i==a?0.:q;tail/=reduce(tail);
            pb=cap(lane(x,b)/lane(tail,b));
            Real d=pos(x-tail);Real norm=1.-u+ox+reduce(d);
            Real fixed=lane(x,a);
            pa=norm>0.?fixed*(1.-pb)/norm:0.;
            res=i==a?0.:d;
        }else if(m==1||m==5){
            // Left-to-right Traversal Verification (RRSw conditional on earlier rejection).
            pa=cap(lane(x,a)/lane(q,a));
            Real rest=pos(x-q),mass=1.-u+ox+reduce(rest);
            Real next=i==a?0.:q;next/=reduce(next);
            Real num=lane(rest,b),den=mass*lane(next,b);
            pb=den>0.?(1.-pa)*cap(num/den):0.;
            res=pos(rest-mass*next);
        }else{
            // Conditional Poisson + exchange with target scaled by prefix probability.
            // Marginalize independent rank draws, so no branch is pruned by a rank toss.
            Real Z=reduce(q*complement(q));
            S s=(m==8||m==9)?construct<6>(q,x*Z,2):construct<5>(q,x*Z,2);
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
        }
        // If the post-correction draw lands on the other candidate, credit it.
        // This gives the ablated policy the full benefit of accidental matches.
        if(m==8||m==9){
            Real mass=reduce(res)+ox+(1.-u);
            Real f=mass>0.?pos(1.-pa-pb)/mass:0.;
            pa+=f*lane(res,a);pb+=f*lane(res,b);
            if(i==a||i==b)res=0.;
        }
        Real R=reduce(res)+ox;
        Real back=(u==1.?1.:(R>0?R/(R+1.-u):0.));
        Real left=cap(pa),right=(pa<1.)?cap(pb/(1.-pa)):0.;
        bool fall;
        if(vertical){
            fall=rnd[64+node]<back;
        }else{
            Real y=rnd[64+node];
            left=y<pa;right=!left&&y<pa+pb;fall=u>0.&&!(left||right);
        }
        Real cut=psum(res);ui mask=__ballot_sync(ALL,cut>rnd[128+node]*R);
        int other=pick(outside,rnd[192+node]);
        int y=mask?__ffs(mask)-1:32;
        int next=mask?int(dr[y]):int(row[other]);
        Real*log=hist+(t*B+node)*80;
        log[i]=q;log[i+32]=p;
        if(!i){
            reach[c]=left;reach[c+1]=right;
            stop[node]=fall?node:-1;output[node]=next;
            log[64]=a;log[65]=b;log[66]=u;log[67]=pa;log[68]=pb;log[69]=back;
            log[70]=R;log[71]=y;log[72]=raw;log[73]=words[c];log[74]=words[c+1];
            log[75]=next;log[76]=first[node];log[77]=left;log[78]=right;
        }
        __syncwarp();
    }
    if(!i){
        for(int j=B;j<N;j++)stop[j]=rnd[64+j]<reach[j]?j:-1;
        for(int j=B-1;j>=0;j--){
            int a=stop[2*j+1],b=stop[2*j+2];
            stop[j]=a>=0?a:(b>=0?b:stop[j]);
        }
    }
    __syncwarp();
    int n=stop[0],h=31-__clz(n+1);
    int next;
    if(n>=B){
        const float*row=pred+64*n;
        Real pv=probability(row);next=int(row[pick(pv,rnd[255])]);
    }else next=output[n];
    if(!i){
        hist[t*B*80+79]=n;
        ll*log=stream+t*(L+3);
        for(int j=h-1;j>=0;j--){
            state[5+j]=n;log[j]=words[n];state[5+2*L-h+j]=words[n];n=(n-1)/2;
        }
        log[h]=next;log[L+1]=h;log[L+2]=state[0];
        state[5+2*L]=next;
        state[0]+=1+h;state[1]=next;state[2]++;
        state[3]=h;
    }
}
