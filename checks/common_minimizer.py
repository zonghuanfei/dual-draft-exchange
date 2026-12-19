"""Exact tests of the equality condition in Appendix A.5."""
from fractions import Fraction as F
from itertools import product

def verify():
    zero=F(0)
    masks=list(product((0,1),repeat=2))
    catalog=[(F(j,4),1-F(j,4)) for j in range(5)]
    def entries(m,x,q,p):
        return [m*(1-sum(a*b for a,b in zip(h,q)))+x*sum(a*b for a,b in zip(h,p)) for h in masks]
    states=[(F(i,4),F(j,4)) for i in range(5) for j in range(i+1)]
    strict=equal=0
    for q,p in product(catalog,repeat=2):
        for left,right in product(states,repeat=2):
            a,b=entries(*left,q,p),entries(*right,q,p)
            has_common=any(s==min(a) and t==min(b) for s,t in zip(a,b))
            flip=any((left[0]*qi-left[1]*pi)*(right[0]*qi-right[1]*pi)<zero
                     for qi,pi in zip(q,p))
            for w in (F(1,2),F(3,8)):
                m,x=(w*l+(1-w)*r for l,r in zip(left,right))
                gap=min(entries(m,x,q,p))-w*min(a)-(1-w)*min(b)
                assert gap>=zero and (gap==zero)==has_common and (gap>zero)==flip
                if gap>zero:
                    strict+=1
                else:
                    equal+=1
    print("Two-token checks of Appendix A.5:", strict,"strict and",equal,"equal.")
if __name__=="__main__":
    verify()
