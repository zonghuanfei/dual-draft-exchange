#define MASK 0xffffffffu
#define I __device__ __forceinline__
using ui=unsigned;
I int idx(){return threadIdx.x;}
template<class T> I T at(T v,int a){return __shfl_sync(MASK,v,a&31);}
I double sum(double x) {
    #pragma unroll
    for(int j=16;j;j>>=1)x+=__shfl_xor_sync(MASK,x,j);
    return x;
}
template<bool rev=false> I double pref(double x) {
    #pragma unroll
    for(int j=1;j<32;j*=2){
        int k=idx()+(rev?j:-j); double y=at(x,k);
        if(k>=0 && k<32)x+=y;
    }
    return x;
}
I double before(double v){double t=at(v,idx()-1);return idx()?t:0.;}
I void rank_sort(double& q,double& p,int& z) {
    int i=idx();double t=p/q;
    #pragma unroll
    for(int n=2;n<=32;n*=2) {
        #pragma unroll
        for(int s=n/2;s>0;s/=2) {
            int j=i^s;double u=at(t,j),r=at(q,j),v=at(p,j);int l=at(z,j);
            if(((u<t)||(u==t && l<z))==(((i&s)==0)==((i&n)==0))) {t=u;q=r;p=v;z=l;}
        }
    }
}
// Parallel PAV on the projection slopes, summing local blocks directly.
I void project(double q,double p,double b,double& v,double& slack,double& step) {
    int i=idx();ui last=MASK;double d=b-p,avg=0.;int a=0,e=0;
    double x=pref(q),y=pref(d);
    #pragma unroll 1
    for(int t=0;t<32;t++) {
        a=32-__clz(last&((1u<<i)-1));e=__ffs(last&(MASK<<i))-1;
        double y0=at(y,a-1),x0=at(x,a-1),y1=at(y,e),x1=at(x,e);
        double num=(a==e)?d:(y1-(a?y0:0.)),den=(a==e)?q:(x1-(a?x0:0.));
        // Avoid loss of tiny weights when a narrow block follows a large one.
        if(__any_sync(MASK,den<1e-6 && a!=e)){
            double dn=0.,dd=0.;
            #pragma unroll 1
            for(int j=0;j<32;j++){
                double qj=at(q,j),dj=at(d,j);
                if(j>=a&&j<=e){dn+=dj;dd+=qj;}
            }
            num=dn;den=dd;
        }
        avg=num/den;
        double rn=at(num,i+1),rd=at(den,i+1);
        ui viol=last & __ballot_sync(MASK,i<31 && num*rd<rn*den);
        if(!viol)break;
        last &= ~viol;
    }
    v=a==e?b:fmax(0.,p+q*avg);
    double delta=v-b;
    #pragma unroll
    for(int j=1;j<32;j*=2){
        double left=at(delta,i-j);
        if(i-j>=a)delta+=left;
    }
    slack=i==e?0.:fmax(0.,delta);
    step=fmax(0.,at(p/q,i+1)-p/q);
}
// L_i=q_i+d_{i-1} L_{i-1}/(d_{i-1}+g_{i-1} L_{i-1}).
// Compose fractional-linear maps by warp prefix products, also from the right.
template<bool rev> I double message(double q,double d,double g) {
    int i=idx(),j=i+(rev?0:-1);
    double u=at(d,j),w=at(g,j);
    if((rev?i==31:i==0) || u<=0.){u=1.;w=0.;}
    double m=1./fmax(u,w); u*=m; w*=m;
    double a=u+q*w,b=q*u,c=w,h=u;
    double edge=at(d,j);
    if((rev?i==31:i==0)||edge<=0.) {a=0.;b=q;c=0.;h=1.;}
    #pragma unroll
    for(int k=1;k<32;k*=2) {
        int t=i+(rev?k:-k);
        double x=at(a,t),y=at(b,t),z=at(c,t),r=at(h,t);
        if(t>=0&&t<32){
            double A=a*x+b*z,B=a*y+b*r,C=c*x+h*z,H=c*y+h*r;
            double norm=1./fmax(fmax(A,B),fmax(C,H));
            a=A*norm;b=B*norm;c=C*norm;h=H*norm;
        }
    }
    return b/h;
}
// Rank-space interval contribution. L and R are common tridiagonal messages.
// Each lane corresponds to one possible left endpoint; the largest observed
// rank j is shared across the warp. Modes 0, 1, 2 select path, interval and factored evaluation.
template<int mode>
I double addition(double q, double ell, double rho, double L, double R, ui S) {
    int i=idx();
    int j=31-__clz(S);
    bool in=(S&(1u<<i))!=0;
    double scale=1./(at(L,j)+at(R-q,j));
    double part=i<j?ell:1.;
    #pragma unroll
    for(int t=1;t<32;t*=2){
        double h=at(part,i+t);
        if(i+t<32)part*=h;
    }
    double a=part*scale,jump=a-before(a);
    double unseen=pref<true>((!in && i<j)?q:0.);
    double extra;
    if(mode==0){
        // Integrate out the right endpoint using its message.
        extra=unseen+at(R-q,j);
    }else if(mode==1){
        // Explicit interval sum. Within each [l,h] redistribute the sum
        // of unobserved weights evenly over the selected ranks.
        double surv=1.,later=0.,weighted=0.;
        #pragma unroll 1
        for(int h=j;h<32;h++){
            double step=at(rho,h);
            double weight=surv*(1.-step);
            weighted+=weight*(unseen+later);
            if(step==0.)break;
            later+=at(q,h+1);
            surv*=step;
        }
        extra=weighted;
    }else{
        // Factor the interval weights, then compute the mean right-hand
        // contribution by a parallel prefix product and a warp reduction.
        double prev=at(rho,i-1);
        double survive=i>j?prev:1.;
        #pragma unroll
        for(int t=1;t<32;t*=2){
            double h=at(survive,i-t);
            if(i>=t)survive*=h;
        }
        extra=unseen+sum(i>j?q*survive:0.);
    }
    double rem=pref(i<=j?jump*extra/double(__popc(S&(MASK<<i))):0.);
    return in?(a*q+rem):0.;
}
