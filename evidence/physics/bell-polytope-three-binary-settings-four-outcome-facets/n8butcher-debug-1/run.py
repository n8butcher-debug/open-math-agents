"""Facet classification opposite three binary Bob settings, with no party exchange.
For the (3,3,4,2) count and the ridge graph, see also PRs 231823 and 285438.
No precomputed list is needed. See README.md for derivations and credits.
"""
# Adapted by n8butcher-debug with Codex GPT-6 from 7fff-zip,
# PR #296057, d72c81f64704aaa433109bc4589fa7724ff689da (Apache-2.0).
# Add exact nonsignalling vertex enumeration and local visibility tests.
import argparse
import json
import sys
from collections import Counter
from functools import cache, reduce
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, gcd, perm, prod
from operator import or_

cube = tuple((1, i & 1, i >> 1 & 1, i >> 2 & 1) for i in range(8))


def bits(i):
    return tuple(j for j in range(8) if i >> j & 1)


def bitmask(S):
    return sum(1 << j for j in S)


def symmetries():
    for perm0 in permutations(range(3)):
        for t in range(8):
            act = [t ^ sum(c[p + 1] << i for i, p in enumerate(perm0)) for c in cube]
            yield tuple(bitmask(act[i] for i in bits(m)) for m in range(256))


rot = tuple(symmetries())


def image(row, g):
    return tuple(sorted(g[m] for m in row))


def move(rows, g):
    return tuple(sorted(image(row, g) for row in rows))


def canonical(rows):
    return min(move(rows, g) for g in rot)


def normalize(row, orient=False):
    a = gcd(*row)
    if not a:
        return row
    if orient and next(t for t in row if t) < 0:
        a = -a
    return tuple(x // a for x in row)


def triangular(M):
    piv = {}
    for v in M:
        if not any(v):
            continue
        for i in range(len(v)):
            if not v[i]:
                continue
            if i not in piv:
                piv[i] = normalize(v, True)
                break
            u = piv[i]
            v = tuple(u[i] * a - v[i] * b for a, b in zip(v, u))
    return piv


def ray(M, n):
    """Primitive generator for nullity one, or None."""
    P = triangular(M)
    if len(P) != n - 1:
        return
    v = [int(i not in P) for i in range(n)]
    for i in sorted(P, reverse=True):
        p = P[i]
        t = -sum(a * b for a, b in zip(p, v))
        v = [x * p[i] for x in v]
        v[i] = t
    return normalize(tuple(v))


@cache
def det(M):
    if len(M) == 1:
        return M[0][0]
    return sum(
        (-1) ** i * a * det(tuple(t[:i] + t[i + 1 :] for t in M[1:]))
        for i, a in enumerate(M[0])
        if a
    )


def basis_table(S):
    # For every affine basis, twice the coordinates of each cube point in it.
    for B in combinations(S, 4):
        M = tuple(cube[i] for i in B)
        d = det(M)
        if not d:
            continue
        assert 2 % d == 0
        C = tuple(tuple(2 * det(M[:i] + (u,) + M[i + 1 :]) // d for i in range(4)) for u in cube)
        yield B, C


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def parts(n):
    if n == 1:
        yield ((0,),)
        return
    for p in parts(n - 1):
        yield p + ((n - 1,),)
        for i in range(len(p)):
            yield p[:i] + (p[i] + (n - 1,),) + p[i + 1 :]


class Case:
    def __init__(self, m):
        self.m = m
        self.S = bits(m)
        self.off = bits(255 ^ m)
        tables = list(basis_table(self.S))
        self.base = tables[0][0]
        self.D = [j for j in self.S if j not in self.base]
        self.d = len(self.D)
        self.bases = {}
        self.eqs = set()
        self.stabilizer = [g for g in rot if g[m] == m]
        for B, C in tables:
            # E[i] * h evaluates twice the interpolating affine form at i.
            E = tuple(tuple(t[B.index(j)] if j in B else 0 for j in self.D) for t in C)
            H = {
                i: tuple(t - 2 * (i == j) for j, t in zip(self.D, E[i]))
                for i in self.S
                if i not in B
            }
            self.bases[bitmask(B)] = (E, H)
            self.eqs.update(normalize(v, True) for v in H.values())
        self.planes = {}
        self.cls = set()
        self.possible = {}

    def upper(self, h):
        # mask -> (equalities on the height, twice the values at all sites)
        if h in self.planes:
            return self.planes[h]
        result = {}
        for mask, (E, H) in self.bases.items():
            eq = []
            for j, t in H.items():
                a = dot(t, h)
                if a < 0:
                    break
                if a == 0:
                    mask |= 1 << j
                    eq.append(t)
            else:
                if mask not in result:
                    result[mask] = (tuple(eq), tuple(dot(u, h) for u in E))
        self.planes[h] = result
        return result

    def rays(self):
        candidates = set()
        for subset in combinations(sorted(self.eqs), self.d - 1):
            v = ray(subset, self.d)
            if v:
                candidates.add(v)
                candidates.add(tuple(-x for x in v))
        # Necessary test for extremality in some setting cone.
        for h in sorted(candidates):
            all_eq = [q for eq, t in self.upper(h).values() for q in eq]
            if len(triangular(all_eq)) == self.d - 1:
                yield h

    def choices(self, h):
        # A non-simplicial cone can have interior points on a diagonal.
        # Keep every cover, determining the actual nullity separately.
        if h in self.possible:
            return self.possible[h]
        U = self.upper(h)
        ans = []
        for k in range(2, len(U) + 1):
            for cells in combinations(sorted(U), k):
                if reduce(or_, cells) != self.m:
                    continue
                ans.append((cells, tuple(min(U[c][1][i] for c in cells) for i in self.off)))
        self.possible[h] = ans
        return ans

    def moved(self, h, g):
        value = [0] * 8
        for j, t in zip(self.D, h):
            value[g[1 << j].bit_length() - 1] = t
        E = self.base
        _, C = next(basis_table(self.base))
        return normalize(tuple(2 * value[i] - dot(C[i], [value[j] for j in E]) for i in self.D))

    def nullity(self, rows):
        size = self.d * len(rows)
        R = [tuple(int(i % self.d == j) for i in range(size)) for j in range(self.d)]
        for i, row in enumerate(rows):
            for m in row:
                H = next(H for B, (_, H) in self.bases.items() if m & B == B)
                for j, q in H.items():
                    if (m >> j) & 1:
                        R.append((0,) * (self.d * i) + q + (0,) * (size - (i + 1) * self.d))
        return size - len(triangular(R))

    def solve(self):
        rayset = tuple(self.rays())
        actions = tuple(
            tuple(rayset.index(self.moved(h, g)) for h in rayset) for g in self.stabilizer
        )
        covered = set()
        num = 0
        blocks = 0
        for size in range(2, self.d + 2):
            for ids in combinations(range(len(rayset)), size):
                if ids in covered:
                    continue
                V = tuple(rayset[k] for k in ids)
                w = ray(zip(*V), size)
                if not w or min(w) <= 0:
                    continue
                num += 1
                covered.update(tuple(sorted(p[k] for k in ids)) for p in actions)
                for groups in parts(size):
                    if len(groups) < 2:
                        continue
                    options = []
                    for indices in groups:
                        h = tuple(sum(w[k] * V[k][i] for k in indices) for i in range(self.d))
                        opt = self.choices(h)
                        if not opt:
                            break
                        options.append(opt)
                    else:
                        blocks += 1
                        for picks in product(*options):
                            if any(sum(t) <= 0 for t in zip(*(p[1] for p in picks))):
                                continue
                            rows = tuple(sorted(p[0] for p in picks))
                            if rows not in self.cls and self.nullity(rows) == 1:
                                self.cls.add(canonical(rows))
        print(
            f"S={self.m:02x} d={self.d} rays={len(rayset)} circuits={num} partitions={blocks} cores={len(self.cls)}",
            file=sys.stderr,
            flush=True,
        )
        return self.cls


def enumerate_cores():
    if not __debug__:
        raise SystemExit("Run without -O.")
    assert len(set(rot)) == 48
    result = set()
    for m in range(256):
        if m.bit_count() < 5 or any(g[m] < m for g in rot):
            continue
        found = Case(m).solve()
        assert result.isdisjoint(found)
        result.update(found)
    return sorted(result)


def cycles(row, g, period):
    left = set(row)
    result = []
    while left:
        m = min(left)
        k = 0
        while m in left:
            left.remove(m)
            for _ in range(period):
                m = g[m]
            k += 1
        result.append(k)
    return tuple(sorted(result))


def cycle_structure(rows, g):
    # Nonzero settings in a core always have different mask sets.
    assert len(set(rows)) == len(rows)
    todo = set(rows)
    out = []
    while todo:
        r = row = min(todo)
        period = 0
        while row in todo:
            todo.remove(row)
            period += 1
            row = image(row, g)
        assert r == row
        out.append(cycles(r, g, period))
    return tuple(sorted(out))


@cache
def fixed(cyc, A):
    # One common positive integer multiplicity per cycle.
    ways = [1] + [0] * A
    for d in cyc:
        ways = [0] * d + ways[: max(0, A + 1 - d)]
        for t in range(d, A + 1):
            ways[t] += ways[t - d]
    return ways[A]


def onto(n, k):
    return sum((-1) ** (k - j) * comb(k, j) * j**n for j in range(k + 1))


@cache
def action(rows):
    return tuple(cycle_structure(rows, g) for g in rot if move(rows, g) == rows)


def statistics(cores, X, A):
    assert X >= 1 and A >= 2
    reps = 1
    num = 6 * A * X
    for rows in cores:
        if len(rows) > X or max(map(len, rows)) > A:
            continue
        H = action(rows)
        count = sum(prod(fixed(cyc, A) for cyc in item) for item in H)
        labels = 48 * perm(X, len(rows)) * prod(onto(A, len(row)) for row in rows)
        assert count % len(H) == labels % len(H) == 0
        reps += count // len(H)
        num += labels // len(H)
    return reps, num


def expanded(cores, X, A):
    # Slower check for small scenarios. No Burnside computation.
    pos = ((15,) + (255,) * (A - 1),) + ((255,) * A,) * (X - 1)
    result = {canonical(pos)}
    for rows in cores:
        if len(rows) > X or max(map(len, rows)) > A:
            continue
        S = reduce(or_, rows[0])
        opts = [
            tuple(r for r in combinations_with_replacement(row, A) if set(r) == set(row))
            for row in rows
        ]
        for R in product(*opts):
            result.add(canonical(R + ((S,) * A,) * (X - len(rows))))
    return result


# A 40-coordinate vertex with Alice's fourth outcome used as reference.
def vertex(f, i):
    b = cube[i]
    return b + tuple(t * int(a == j) for a in f for j in range(3) for t in b)


def certify(R, listed=False):
    tight = []
    other = []
    indices = []
    for f in product(range(4), repeat=3):
        m = R[0][f[0]] & R[1][f[1]] & R[2][f[2]]
        for i in range(8):
            v = vertex(f, i)
            if (m >> i) & 1:
                tight.append(v)
                indices.append((f[0] * 16 + f[1] * 4 + f[2]) * 8 + i)
            else:
                other.append(v)
    c = ray(tight, 40)
    assert c and other
    if dot(c, other[0]) < 0:
        c = tuple(-t for t in c)
    assert all(dot(c, v) == 0 for v in tight)
    assert all(dot(c, v) > 0 for v in other)
    if listed:
        print(json.dumps({"masks": R, "coeff": c, "tight": indices}))
    return c


@cache
def restrictions(m):
    # Affine restrictions to sites m. A relation uses at most five sites.
    S = bits(m)
    P = triangular(cube[i] for i in S)
    basis = []
    for i in S:
        if len(triangular([cube[j] for j in basis] + [cube[i]])) > len(basis):
            basis.append(i)
    assert len(basis) == len(P)
    annih = []
    for i in S:
        if i not in basis:
            B = basis + [i]
            v = ray(zip(*(cube[j] for j in B)), len(B))
            assert v
            # A cube dependence is determined by coordinates on sites 3,5,6,7.
            annih.append(tuple(v[B.index(t)] if t in B else 0 for t in (3, 5, 6, 7)))
    return 4 - len(P), tuple(annih)


@cache
def arrangements(row):
    return tuple(sorted(set(permutations(row))))


@cache
def matches(first, second):
    # Group by intersection up to a row permutation in the rank test.
    # Retain ALL original labellings for the optional adjacency map.
    groups = {}
    for b in arrangements(second):
        meet = tuple(sorted(x & y for x, y in zip(first, b)))
        lower = sum(restrictions(m)[0] for m in meet)
        if lower <= 2:
            groups.setdefault((lower, meet), []).append(b)
    return tuple(
        sorted((d, meet, reduce(or_, meet), tuple(labs)) for (d, meet), labs in groups.items())
    )


@cache
def local_rank(row, S):
    deficit = 0
    relations = []
    for m in row:
        n, L = restrictions(m & S)
        deficit += n
        if deficit > 2:
            return 3, ()
        relations.extend(L)
    return deficit, tuple(triangular(relations).values())


@cache
def span_dimension(P, Q):
    # Dimension of the sum of two families of affine dependences.
    return len(triangular(P + Q))


@cache
def meet_rank(P, Q, R):
    # Rank of [(P,0),(0,Q),(R,R)] = |P|+|Q|+|R| - dim(P intersect Q intersect R).
    if not P:
        return len(Q) + len(R)
    if span_dimension(P, Q) == len(P) + len(Q):
        return len(P) + len(Q) + len(R)
    F = [p + (0,) * 4 for p in P] + [(0,) * 4 + q for q in Q] + [r + r for r in R]
    return len(triangular(F))


def adjacent(x, y, z):
    S = x[2] & y[2] & z[2]
    n = S.bit_count()
    if n < 4 or restrictions(S)[0]:
        return False
    a, P = local_rank(x[1], S)
    if a > 2:
        return False
    b, Q = local_rank(y[1], S)
    if a + b > 2:
        return False
    c, R = local_rank(z[1], S)
    df = a + b + c
    if df > 2:
        return False
    P, Q, R = sorted((P, Q, R), key=len)
    # P,Q,R are sets of independent restrictions on h0,h1,-(h0+h1).
    return 2 * (n - 4) + df - meet_rank(P, Q, R) == 2


def prepare(classes):
    orientation = {}
    for i, F in enumerate(classes):
        for g in rot:
            for H in set(permutations(move(F, g))):
                assert orientation.setdefault(H, i) == i
    records = sorted(orientation.items())
    size = Counter()
    # Inverted index of oriented rows at each setting, as Python bit sets.
    inv = [{} for _ in range(3)]
    for j, (rows, i) in enumerate(records):
        size[i] += prod(len(arrangements(r)) for r in rows)
        for k, r in enumerate(rows):
            inv[k][r] = inv[k].get(r, 0) | (1 << j)
    return records, size, inv


def candidates(F, records, inv):
    # Test the sum of three lower bounds before expanding any outcomes.
    good = [(1 << len(records)) - 1, 0, 0]
    for k, r in enumerate(F):
        hits = [0, 0, 0]
        for s, b in inv[k].items():
            options = matches(r, s)
            if options:
                hits[options[0][0]] |= b
        good = [reduce(or_, (good[q] & hits[t - q] for q in range(t + 1))) for t in range(3)]
    todo = reduce(or_, good)
    while todo:
        t = todo.bit_length() - 1
        todo ^= 1 << t
        H, i = records[t]
        A, B, C = [matches(a, b) for a, b in zip(F, H)]
        for x in A:
            for y in B:
                remaining = 2 - x[0] - y[0]
                if remaining < 0:
                    break
                for z in C:
                    if z[0] > remaining:
                        break
                    yield i, x, y, z


def adjacency(classes, listing=-1):
    records, size, inv = prepare(classes)
    counts = []
    tested = 0
    accepted = 0
    for i, F in enumerate(classes):
        row = Counter()
        for j, x, y, z in candidates(F, records, inv):
            tested += 1
            if adjacent(x, y, z):
                accepted += 1
                row[j] += len(x[3]) * len(y[3]) * len(z[3])
                if i == listing:
                    print(json.dumps({"target": j, "settings": [x[3], y[3], z[3]]}))
        counts.append(row)
        if i % 20 == 0:
            print("ridge audit", i, "tested", tested, "pass", accepted, file=sys.stderr, flush=True)
    for i, row in enumerate(counts):
        assert row
        for j, n in row.items():
            assert size[i] * n == size[j] * counts[j][i]
    total = sum(size[i] * sum(row.values()) for i, row in enumerate(counts))
    assert total % 2 == 0
    print("labelled", sum(size.values()), "ridges", total // 2, file=sys.stderr)
    return sum(size.values()), total // 2


def verify_core(rows, emit=False):
    # Use full vertices, independently of the interpolation rank formula.
    counts = tuple(map(len, rows))
    dim = 4 * (1 + sum(a - 1 for a in counts))
    columns = []
    off = []
    for f in product(*(range(a) for a in counts)):
        sites = reduce(or_, rows[0])
        for r, y in zip(rows, f):
            sites &= r[y]
        for i, b in enumerate(cube):
            v = b + tuple(
                t * int(k == j) for k, a in zip(f, counts) for j in range(a - 1) for t in b
            )
            (columns if (sites >> i) & 1 else off).append(v)
    n = ray(columns, dim)
    assert n and off
    if dot(n, off[0]) < 0:
        n = tuple(-t for t in n)
    assert all(dot(n, v) == 0 for v in columns) and all(dot(n, v) > 0 for v in off)
    if emit:
        print(json.dumps({"outcomes": counts, "masks": rows, "coeff": n}))

    return n

# Nonsignalling vertices and white-noise thresholds.
def coords():
    planes = sorted(set(v for T in combinations(cube, 3) if (v := ray(T, 4))))
    points = set()
    for T in combinations(planes, 3):
        v = ray(T, 4)
        if not v or not v[0]:
            continue
        h,x,y,z = normalize(v,True)
        if 0 <= x <= y <= z <= h//2:
            points.add((2*h,2*x,2*y,2*z))
    return sorted(points)


def subset_columns(w, s):
    # One and only one strictly split outcome in this column.
    for j in range(len(w)):
        for t in product(range(2),repeat=len(w)-1):
            parts = [a*b for a,b in zip(w,t[:j]+(0,)+t[j:])]
            parts[j] = s - sum(parts)
            if 0 < parts[j] < w[j]:
                yield tuple(parts)


def row_types(q):
    D = q[0]
    rows = {}
    for free in range(8):
        F = tuple(i+1 for i in range(3) if free>>i&1)
        J = tuple(i for i in range(4) if i not in F)
        corners = sorted(set(tuple(u[j] for j in J) for u in cube))
        for m in range(1,len(J)+1):
            for T in combinations(corners,m):
                for cols in combinations(range(len(J)),m):
                    M = tuple(tuple(u[j] for j in cols) for u in T)
                    if det(M):
                        break
                else:
                    continue
                target = tuple(q[J[j]] for j in cols)
                numer = tuple(det(M[:i]+(target,)+M[i+1:]) for i in range(m))
                assert all(u % det(M)==0 for u in numer)
                w = tuple(u//det(M) for u in numer)
                if min(w) <= 0 or any(dot(w,c)!=q[j] for c,j in zip(zip(*T),J)):
                    continue
                fixed = {j:tuple(a*b for a,b in zip(w,t)) for j,t in zip(J,zip(*T))}
                for split in product(*(subset_columns(w,q[i]) for i in F)):
                    col = fixed | dict(zip(F,split))
                    items = tuple(zip(*(col[i] for i in range(4))))
                    row = tuple(sorted(items+((0,)*4,)*(4-m)))
                    equations = []
                    for j in range(len(J)):
                        if j in cols:
                            continue
                        ids = cols+(j,)
                        rel = ray([tuple(u[k] for k in ids) for u in T],m+1)
                        assert rel
                        eq = [0]*4
                        for k,v in zip(ids,rel):
                            eq[J[k]] = v
                        assert dot(eq,q)==0
                        equations.append(tuple(eq[1:]))
                    assert row not in rows
                    rows[row] = tuple(equations)
    return sorted(rows),rows


def bit_move(q,p,b):
    return (q[0],)+tuple(q[0]-q[k] if b>>i&1 else q[k] for i,k in enumerate(p))


def ns_classes(q):
    rows,rel = row_types(q)
    index = {r:i for i,r in enumerate(rows)}
    actions = []
    for p,b in product(permutations((1,2,3)),range(8)):
        if bit_move(q,p,b) != q:
            continue
        perm = [index[tuple(sorted(bit_move(t,p,b) for t in r))] for r in rows]
        assert sorted(perm)==list(range(len(rows)))
        actions.append(perm)
    counts = {}
    sizes = [len(arrangements(r)) for r in rows]
    reps = []
    for i,j,k in combinations_with_replacement(range(len(rows)),3):
        triple = i,j,k
        eq = tuple(v for a in triple for v in rel[rows[a]])
        if len(eq)<3:
            continue
        if eq not in counts:
            counts[eq] = len(triangular(eq))==3
        if not counts[eq]:
            continue
        orbit = {tuple(sorted((p[i],p[j],p[k]))) for p in actions}
        if triple != min(orbit):
            continue
        multiplicity = (48//len(actions))*len(orbit)*len(set(permutations(triple)))*sizes[i]*sizes[j]*sizes[k]
        reps.append((triple,multiplicity))
    return rows,reps


def noise_test(normals, rows, triples):
    # Each affine normal acts on vectors in 40 homogeneous coordinates.
    # Enumerate the 48 Bob actions on each such vector and take the best
    # Alice labelling by assignment, separately for each orientation.
    from fractions import Fraction as Q
    import numpy as np
    C = np.asarray(normals, dtype=np.int64)
    assert int(abs(C).max()) < 100
    first = C[:,:4]
    body = np.zeros((len(C),3,4,4),dtype=np.int64)
    body[:,:,:3] = C[:,4:].reshape(-1,3,3,4)
    U = (first @ [8,4,4,4]) + body.sum(axis=(1,2)) @ [2,1,1,1]
    assert 0 < U.min() and U.max() <= 256

    def rotate(a,p,b):
        return tuple(sorted(bit_move(t,p,b) for t in a))
    G = tuple(product(permutations((1,2,3)),range(8)))
    allrows = sorted({rotate(a,p,b) for a in rows for p,b in G})
    idx = {r:i for i,r in enumerate(allrows)}
    where = np.array([[idx[rotate(a,p,b)] for p,b in G] for a in rows])
    R = np.asarray(allrows,dtype=np.int64)
    marg = R.sum(axis=1)
    D = int(marg[0,0])
    assert 1 <= D <= 8 and (marg[:,0] == D).all()
    perm4 = list(permutations(range(4)))
    B = body.reshape(-1,16).T
    def values(X):
        terms = (X[:,perm4,:].reshape(-1,16) @ B).reshape(len(X),24,len(C),3)
        base = X.sum(axis=1) @ first.T
        return terms,base
    P,h = values(R * D)
    M,k = values(R[:,:,:1]*marg[:,None,:])
    assert (h==k).all()
    assert max(int(abs(t).max()) for t in (P,M,h)) <= 2**16

    def envelope(triple):
        # Max over labelled inequalities of -(P + z M)/U, including zero.
        sel = where[list(triple)]
        loc,inv = np.unique(sel,return_inverse=True)
        inv = inv.reshape(sel.shape)
        a,b = P[loc],M[loc]
        root = h[sel[0]]
        @cache
        def worst(z):
            n,d=z.numerator,z.denominator
            assert 0 <= n <= 2**28 and 1 <= d <= 2**28
            bestrows = (a*d + b*n).min(axis=1)[inv]
            best = min_assignment(bestrows) + (d+n)*root
            # Find largest ratio of violation to white slack.
            score = -best.min(axis=0)
            j = max(range(len(C)),key=lambda j: Q(int(score[j]),int(U[j])))
            if score[j] <= 0:
                return 0,0,1
            g = int(best[:,j].argmin())
            order = min(permutations(range(3)),key=lambda o:sum(int(bestrows[t,g,j,x]) for t,x in enumerate(o)))
            L=K=int(root[g,j])
            for t,x in enumerate(order):
                i=inv[t,g]
                u=int((a[i,:,j,x]*d+b[i,:,j,x]*n).argmin())
                L+=int(a[i,u,j,x])
                K+=int(b[i,u,j,x])
            assert K>=0 and L*d+K*n==-int(score[j])
            return -L,K,int(U[j])

        def pair(o):
            l,m,u=o
            return Q(8*l,D*D*u),Q(8*m,D*D*u)
        start=pair(worst(Q(0)))
        end=(Q(0),Q(0))
        def trace(A,B):
            if A==B:return []
            assert A[1]>B[1]
            z=(A[0]-B[0])/(A[1]-B[1])
            F=pair(worst(z))
            v=A[0]-z*A[1]
            assert F[0]-z*F[1]>=v>=0
            if F[0]-z*F[1]==v:
                return [(z,v)]
            return trace(A,F)+trace(F,B)
        turns=[(Q(0),start[0])]+trace(start,end)
        assert turns[-1][1]==0
        return list(dict.fromkeys(turns))

    def min_assignment(v):
        return np.minimum.reduce([v[0,:,:,i]+v[1,:,:,j]+v[2,:,:,k]
                                  for i,j,k in permutations(range(3))])
    return [envelope(t) for t,m in triples]


def report_ns(normals,show):
    from fractions import Fraction as Q
    number=total=0
    patterns=Counter()
    for q in coords():
        rows,reps=ns_classes(q)
        curves=noise_test(normals,rows,reps)
        size=sum(n for t,n in reps)
        print("Marginal",q,"row types",len(rows),"orbits",len(reps),"labelled",size,file=sys.stderr)
        total+=size
        for (t,m),turn in zip(reps,curves):
            number+=1
            patterns[tuple(turn)]+=1
            if show:
                print(json.dumps(dict(index=number,q=q,reps=[rows[i] for i in t],size=m,curve=[[str(a),str(b)] for a,b in turn])))
            print(number,m,1/(1+turn[0][1]),1/(1+turn[-1][0]),' '.join(f'{x}:{y}' for x,y in turn),file=sys.stderr)
    assert number==19 and total==10548224
    assert patterns=={
        ((0,0),):1,
        ((0,1),(1,0)):5,
        ((0,Q(4,3)),(1,0)):1,
        ((0,Q(16,15)),(1,0)):7,
        ((0,Q(8,9)),(Q(6,7),0)):3,
        ((0,Q(4,5)),(Q(2,5),Q(2,5)),(Q(6,7),0)):2,
    }


@cache
def marginals():
    return tuple(sorted({bit_move(q,p,b) for q in coords()
                         for p in permutations((1,2,3)) for b in range(8)}))


@cache
def bary(q):
    # q is twice a primitive vector. Basic distributions on Bob's cube.
    result=set()
    for B,_ in basis_table(range(8)):
        M=tuple(cube[j] for j in B)
        d=det(M)
        w=tuple(det(M[:j]+(q,)+M[j+1:])//d for j in range(4))
        assert all(dot(w,t)==s for t,s in zip(zip(*M),q))
        if min(w)>=0:
            result.add(tuple(w[B.index(i)] if i in B else 0 for i in range(8)))
    return tuple(sorted(result))


def uniform(cores):
    from fractions import Fraction as Q
    points=marginals()
    assert len(points)==35
    lines=[]
    for index,(rows,normal) in enumerate(cores):
        constant=normal[:4]
        small=dot(constant,(2,1,1,1))
        excess=0
        off=4
        tab=[]
        for row in rows:
            cs=[normal[off+4*j:off+4*j+4] for j in range(len(row)-1)] + [(0,0,0,0)]
            off+=4*(len(row)-1)
            avg=[dot(c,(2,1,1,1)) for c in cs]
            small+=min(avg)
            excess+=sum(t-min(avg) for t in avg)
            tab.append(tuple(min(dot(c,u) for c in cs) for u in cube))
        assert off==len(normal) and small>=0 and excess>=0
        def evaluate(q):
            return Q(dot(constant,q)+sum(min(dot(t,w) for w in bary(q)) for t in tab),q[0])
        L=min(map(evaluate,points))
        assert L<0
        lines.append((len(rows),max(map(len,rows)),Q(small,-2*L),Q(excess,-2*L),index))
    # For each x the feasible cores stabilize at four outcomes.
    for x in range(2,6):
        def values_at(t,a):
            return [(u+t*v,i) for s,k,u,v,i in lines if s<=x and k<=a]
        def target(t):
            if x==2:
                return min(Q(1), Q(3,4)*(1+t), Q(1,2)+2*t)
            return Q(1,2)+t if x==3 else (1+4*t)/3
        for a in (2,3):
            t=Q(1,a)
            ratio,index=min(values_at(t,a))
            assert ratio==target(t)
            print('uniform',x,a,'core',index,'visibility',ratio/(1+ratio),file=sys.stderr)
        knots=[Q(0),Q(1,5),Q(1,4)] if x==2 else [Q(0),Q(1,4)]
        for s,t in zip(knots,knots[1:]):
            def optimal_indices(w):
                v=values_at(w,4)
                assert min(v)[0]==target(w)
                return {i for r,i in v if r==target(w)}
            shared=optimal_indices(s)&optimal_indices(t)
            assert shared
            print('uniform',x,'1/A range',s,t,'extremal cores',sorted(shared),file=sys.stderr)
        ratio=target(Q(1,4))
        if x==3:
            assert ratio/(1+ratio)==Q(3,7)


def main():
    if not __debug__:
        raise SystemExit("Run without -O.")
    opt = argparse.ArgumentParser()
    opt.add_argument("--cores", action="store_true")
    opt.add_argument("--facets", action="store_true")
    opt.add_argument("--neighbors", type=int, default=-1, metavar="INDEX")
    opt.add_argument("--count", nargs=2, type=int, metavar=("X", "A"))
    opt.add_argument("--boxes", action="store_true")
    args = opt.parse_args()
    cores = enumerate_cores()
    assert len(cores) == 41
    uniform([(c, verify_core(c, args.cores)) for c in cores])
    if args.count:
        X, A = args.count
        assert X >= 1 and A >= 2
        print(json.dumps({"X": X, "A": A, "classes_and_labelled": statistics(cores, X, A)}))
    F = sorted(expanded(cores, 3, 4))
    assert -1 <= args.neighbors < len(F)
    n, labels = statistics(cores, 3, 4)
    assert len(F) == n
    normals=[certify(f, args.facets) for f in F]
    report_ns(normals,args.boxes)
    num, ridges = adjacency(F, args.neighbors)
    assert num == labels
    # Regression checks against the earlier ridge enumeration in PR 231823.
    assert (labels, ridges) == (23973264, 2877374232)
    print(json.dumps({"interval": [str(n)] * 2}))


if __name__ == "__main__":
    main()

