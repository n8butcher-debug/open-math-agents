"""Exact lattice hull, centroid, and vertical stretching certificates."""
import json

# New lattice width and pyramid certificates.
def lattice_examples():
    from itertools import combinations as choose
    from fractions import Fraction as Q
    from math import isqrt

    def sub(p,q):
        return tuple(x-y for x,y in zip(p,q))

    def dot(p,q):
        return sum(x*y for x,y in zip(p,q))

    def det(p,q,r):
        a,b,c=p
        d,e,f=q
        g,h,i=r
        return a*(e*i-f*h)+b*(f*g-d*i)+c*(d*h-e*g)

    def check(v,pyramid=False):
        n=len(v)
        I=range(n)
        facets=set()
        for i,j,k in choose(I,3):
            b,c=sub(v[j],v[i]),sub(v[k],v[i])
            signs=[det(b,c,sub(a,v[i])) for a in v]
            assert any(signs)
            if max(signs)<=0 or min(signs)>=0:
                facets.add(tuple(x for x in I if signs[x]==0))
        if pyramid:
            base=[i for i in I if i!=5]
            rim=list(zip(base,base[1:]+base[:1]))
            assert facets=={tuple(base)} | {tuple(sorted((i,j,5))) for i,j in rim}
            triangles=[(5,j,k) for j,k in rim]+[(base[0],j,k) for j,k in rim[1:-1]]
        else:
            assert len(facets)==24 and all(len(t)==3 for t in facets)
            triangles=list(facets)
        assert all(sum(i in f for f in facets)>=3 for i in I)
        # Cone each boundary triangle to the vertex mean.
        o=tuple(Q(sum(a),n) for a in zip(*v))
        s=0
        m=[0]*3
        for t in triangles:
            w=abs(det(*(sub(v[i],o) for i in t)))
            assert w>0
            s+=w
            for j in range(3):
                m[j]+=w*(o[j]+sum(v[i][j] for i in t))
        g=tuple(x/(4*s) for x in m)
        if pyramid:
            assert g[2]==Q(1,4)
            area=0
            num=[0,0]
            for i,j in rim:
                d=v[i][0]*v[j][1]-v[i][1]*v[j][0]
                area+=d
                for r in range(2):
                    num[r]+=d*(v[i][r]+v[j][r])
            assert area==s
            assert all(4*g[r]==Q(num[r],area)+v[5][r] for r in range(2))
        print(n,'vertices,',len(facets),'faces, six-volume',s,'centroid',*g)
        # q is squared vertical stretch. Enumerate all affine slopes.
        limits=[]
        for i in I:
            signs=[]
            for j in I:
                if i==j:
                    continue
                u=sub(v[i],g)
                e=sub(v[j],v[i])
                a=dot(u[:2],e[:2])
                b=u[2]*e[2]
                assert a+b
                if a+b>0:
                    signs.append(j)
                if pyramid:
                    assert b<=0 and a and (a>0)==(a+b>0)
                    if b<0 and a>0:
                        limits.append((-a/b,i,j))
            assert len(signs)==int(i!=0)
            if pyramid and i:
                assert signs==[i-1 if i<=4 else (i+1)%n]
        if pyramid:
            (q,i,j),=limits
            floor=isqrt((q.numerator*10**18)//q.denominator)
            assert (i,j)==(5,6) and floor==35049929760
            print('critical height squared',q,'height in nanounits rounded down',floor)
        else:
            assert [max(a)-min(a) for a in zip(*v)]==[112,120,2]
            assert sum(a[2]==0 for a in v)==10
            # No integer direction can have width one.
            x,y,z=v[0],v[1],v[2]
            assert det(sub(x,z),sub(y,z),(0,0,1))
            assert all(sum(1 for k in v if k[2]==r)>=2 for r in (-1,1))
            assert all(det(sub(v[i],v[k]),sub(v[j],v[k]),(0,0,1))
                       for i,j,k in choose([i for i in I if v[i][2]==0],3))
        return n

    slim=((26, 0, 0), (75, 10, 0), (97, 26, 0), (109, 46, 0), (112, 67, 0), (107, 86, -1), (98, 99, 1), (65, 119, -1), (52, 120, 1), (33, 116, 0), (17, 105, 0), (6, 89, 0), (0, 67, 0), (3, 41, 0))
    flat=((538,729,0),(4725,0,0),(6955,566,0),(8605,1876,0),
          (9487,3855,0),(8871,7616,1),(8343,8428,0),(7376,9319,0),
          (6188,9850,0),(4892,10000,0),(3582,9765,0),(2344,9146,0),
          (1262,8140,0),(432,6723,0),(0,4793,0))
    assert check(flat,True)==15
    return check(slim)

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    n = lattice_examples()
    print(json.dumps({"interval":["7",str(n)]}))
