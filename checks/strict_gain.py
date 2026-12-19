"""Exact reconstruction of the path, the three rows and the ordered child problem."""
from fractions import Fraction as F
from itertools import combinations, product

def solve(B):
    """Invert a matrix over the rationals by elimination."""
    n=len(B)
    X=[list(r)+[F(i==j) for j in range(n)] for i,r in enumerate(B)]
    for i in range(n):
        X[i]=[x/X[i][i] for x in X[i]]
        for j in range(n):
            if j!=i:
                X[j]=[x-X[j][i]*y for x,y in zip(X[j],X[i])]
    return [r[n:] for r in X]

def value(m,x,q,p):
    # Explicit enumeration of every subset of the two real child tokens.
    return min(m*(1-sum(q[j]*take[j] for j in range(2)))+
               x*sum(p[j]*take[j] for j in range(2))
               for take in product([0,1],repeat=2))

def check():
    A=solve([[F(t,3) for t in r] for r in [[2,-1,0],[-1,3,-1],[0,-1,2]]])
    def read(l,r):
        return A[l][r] if l>=0 and r<3 else F(0)
    pairs=list(combinations(range(3),2))
    means=[]
    for pair in pairs:
        j=max(pair)
        weights={}
        for l in range(j+1):
            for r in range(j,3):
                b=read(l,r)-read(l-1,r)-read(l,r+1)+read(l-1,r+1)
                prob=b*F(r-l+1,3)
                assert prob>=0
                a=F(1,2) if min(pair)>=l else F(0)
                weights[a]=weights.get(a,F(0))+prob
        assert sum(weights.values())==1
        avg=sum(x*w for x,w in weights.items())
        means.append(avg)
        if pair==(0,2): law=weights
    assert means==[F(5,16),F(3,16),F(5,16)]
    assert law=={F(0):F(5,8),F(1,2):F(3,8)}
    det=[F(1),F(0)]
    mix=[F(1,4),F(3,4)]
    def both(q,p,reverse):
        def objective(a):
            m=a if reverse else 1
            return value(m,a,q,p)+value(1 if reverse else 1-a,1-a,det,det)
        return sum(w*objective(a) for a,w in law.items()),objective(means[1])
    assert both(mix,det,False)==(F(29,32),1)
    assert both(mix,det,True)==(F(55,64),F(55,64))
    assert both(det,mix,False)==(F(55,64),F(55,64))
    print("Ordered children 1 then 3: sampled 29/32, integrated 1, gain 3/32.")
    print("Reversing the order or swapping the first child's laws: both 55/64.")
if __name__=="__main__":
    check()
