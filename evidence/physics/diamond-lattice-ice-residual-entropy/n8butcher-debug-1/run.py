# SPDX-License-Identifier: Apache-2.0
# Adapted by n8butcher-debug with Codex GPT-6 from green87945, #371392
# at 83dbbebeee5c34c072b8841beb87354c25ac418f. Replaced the loss estimate
# by a directed cycle bound using fourteen local paths. Split the proposal
# into cache-sized tiles, optimized the trial mapping and stored the residual
# in write order. Reuse equal columns on the first sweep, split t at bit
# 32 in the floor, and require success after one signed product.
# Original notices follow.
"""Cubic ice: exact test of a signed transfer inequality.

Adapted from magnusbjorklof, PR #323656 (1.51021335),
Smart-turtle #301246, rongou #295892, TheBeems #270725, and jaykobdetar #268281.

Also adapted from nvgo555 #335260, with earlier work by rough93 #250873
and SimonkingCat #240850.

Changes by green87945: reuse the trial array by ordering the populations,
then carry signed lower bounds over multiple complete nine-cell blocks.
"""

import json
import os
import sys
import time
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, prod

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
import numpy as np

start = time.monotonic()


def check(x):
    if not x:
        raise ArithmeticError("failed ice certificate")


B = 9
A = 4
K = (3 * B + A + 2) // 2
N = 1 << A
C = [comb(B, p) for p in range(B + 1)]


@lru_cache(None)
def short(s):
    return [(i, z) for i in range(N) for z in range(3) if i.bit_count() + z == s]


@lru_cache(None)
def words(p, bits=B):
    return [j for j in range(1 << bits) if j.bit_count() == p]


def adj(i, z, j, bits=B):
    x = i >> (A - 1)
    y = j >> (bits - 1)
    for e in (0, 1):
        for Y in (0, 1):
            X = y + z - e - Y
            if 0 <= X <= 1 and 0 <= z - Y <= 1:
                yield (2 * i + X) % N, x + e, (2 * j + Y) % (1 << bits)


class Local:
    def __init__(self, r, bits):
        self.bits = bits
        base = []
        self.sl = {}
        for p in range(bits + 1):
            t = len(base)
            base.extend((i, z, j) for i, z in short(r - p) for j in words(p, bits))
            if len(base) > t:
                self.sl[p] = slice(t, len(base))
        self.n = len(base)
        index = {s: k for k, s in enumerate(base)}
        check(len(index) == self.n)
        passthrough, chain, cross = [], [], []
        for i, z, j in base:
            x, y = i >> (A - 1), j >> (bits - 1)
            a = i % (1 << (A - 1))
            b = j % (1 << (bits - 1))
            m = x + y + z
            # List each group with fixed (a,b,m) just once.
            if (x, y) != (int(m == 4), int(m >= 3)):
                continue

            def pair(h, k, X, Y, a=a, b=b, m=m):
                row = index[h << (A - 1) | a, m - h - k, k << (bits - 1) | b]
                col = index[2 * a + X, m - X - Y, 2 * b + Y]
                return row, col

            if m in (0, 4):
                passthrough.append(pair(x, y, x, y))
            elif m in (1, 3):
                d = int(m == 3)
                chain.append(
                    (
                        pair(1 - d, d, d, d),
                        pair(d, 1 - d, 1 - d, d),
                        pair(d, d, d, 1 - d),
                    )
                )
            else:
                cross.append(
                    (
                        pair(0, 0, 1, 1),
                        pair(1, 0, 0, 1),
                        pair(0, 1, 1, 0),
                        pair(1, 1, 0, 0),
                    )
                )
        io = passthrough + [
            p for group in (chain, cross) for part in zip(*group) for p in part
        ]
        rows = [r for r, c in io]
        cols = [c for r, c in io]
        check(sorted(rows) == sorted(cols) == list(range(self.n)))
        self.first = np.array(cols, np.intp)
        self.back = np.argsort(rows)
        self.next_order = self.back[self.first]
        q = len(passthrough)
        h = len(chain)
        t = q + 3 * h
        k = len(cross)
        self.ops = [
            (q + h, q, h),
            (q + 2 * h, q + h, h),
            (t, t + k, k),
            (t + 3 * k, t + 2 * k, k),
            (t + 2 * k, t, k),
            (t + k, t + 3 * k, k),
        ]
        # Validate this factorization of **one** step by tracing column lists.
        inputs = [[c] for c in cols]
        for dst, src, length in self.ops:
            check(abs(dst - src) >= length)
            for b in range(length):
                inputs[dst + b].extend(inputs[src + b])
        for row, cs in zip(rows, inputs):
            expected = [index[s] for s in adj(*base[row], bits)]
            check(1 <= len(cs) <= 3 and sorted(cs) == sorted(expected))

    def multiply(self, u):
        x, y = [v[: u.size].reshape(u.shape) for v in work(u.dtype)]
        for step in range(self.bits):
            order = self.next_order if step else self.first
            np.take(x if step else u, order, axis=0, out=y, mode="clip")
            for dst, src, length in self.ops:
                y[dst : dst + length] += y[src : src + length]
            x, y = y, x
        np.take(x, self.back, axis=0, out=u, mode="clip")


CAP = 660000


@lru_cache(None)
def work(dtype):
    return [np.empty(CAP, dtype) for _ in range(2)]


@lru_cache(None)
def loc(r, bits=B):
    return Local(r, bits)


ZERO = 109
LUT = np.geomspace(2.0**-18, 2.0**3, 65536, dtype=np.float32)
INT = (LUT.astype(np.float64) * 2**36).astype(np.uint64)
check(INT.dtype == np.uint64 and int(INT.min()) >= 1024 and int(INT.max()) < (1 << 43))


def map_codes():
    v = np.arange((109 << 14), (130 << 14) + 1, dtype=np.uint32)
    floats = (v << 9).view(np.float32)
    return np.searchsorted((LUT[:-1] + LUT[1:]) * 0.5, floats).astype(np.uint16)


MAP = map_codes()


ORDER = (5, 0, 1, 2, 6, 3, 4, 7, 8, 9)


def layout():
    return {
        (i, j, k): (len(short(K - i - j - k)), C[i], C[j], C[k])
        for i, j, k in product(range(B + 1), repeat=3)
        if short(K - i - j - k)
    }


def allocate():
    check(sorted(ORDER) == list(range(B + 1)))
    shape = layout()
    n = sum(prod(v) for v in shape.values())
    check(n == sum(comb(A + 3 * B, K - z) for z in range(3)))
    check(n == 866262915)

    # Endpoints of live trial storage and of the one-byte destination.
    def lost(key):
        return max(ORDER.index(key[0]), ORDER.index(key[1]))

    extra = 0
    for t in range(B + 1):
        written = sum(prod(v) for k, v in shape.items() if ORDER.index(k[2]) <= t)
        free = sum(2 * prod(v) for k, v in shape.items() if lost(k) < t)
        extra = max(extra, written - free)
    check(extra % 2 == 0)
    arena = np.empty(extra + 2 * n, np.uint8)
    tail = extra
    grid = {}
    for key in sorted(shape, key=lost):
        end = tail + 2 * prod(shape[key])
        grid[key] = arena[tail:end].view(np.uint16).reshape(shape[key])
        tail = end
    check(tail == arena.size)
    arena[extra:].view(np.uint16).fill(int(np.searchsorted(LUT, 1.0)))
    return arena, grid, n, extra


def batches(f, grid, size):
    for i in range(B + 1):
        for j in range(B + 1):
            r = K - i - j
            if r < 0 or r > A + 2 + B:
                continue
            l = loc(r)
            step = max(1, size // C[j])
            tiles = {}
            for p in l.sl:
                b = [i, j]
                b.insert(f, p)
                v = grid[tuple(b)].transpose(
                    0, f + 1, *[v for v in range(1, 4) if v != f + 1]
                )
                check(v.shape[1:] == (C[p], C[i], C[j]))
                tiles[p] = v
            for lo in range(0, C[i], step):
                hi = min(C[i], lo + step)
                yield l, i, j, lo, hi, tiles


def say(*x):
    print(round(time.monotonic() - start, 2), *x, file=sys.stderr, flush=True)


def propose(grid, laps):
    scale = np.float32(1 / 1.510214**18)
    indices = np.empty(CAP, np.intp)
    codes = np.empty(CAP, np.uint16)
    floats = np.empty(CAP, np.float32)
    for lap in range(1, laps + 1):
        for f in (2, 1, 0):
            # A spectator pair never interacts with another spectator pair.
            # Keep the two working arrays for the nine steps in cache.
            # Initially all codes are equal. After the first product the
            # output depends on the active word and the short state, but
            # within each tile is constant in both spectator ranks. After
            # the second it is still constant in the first rank alone.
            # Compute one representative for each repeated column.
            first = lap == 1 and f == 2
            repeated = lap == 1 and f != 0
            for l, i, j, lo, hi, tiles in batches(f, grid, 45):
                if repeated:
                    if lo != 0:
                        continue
                    hi = 1
                last = 1 if first else C[j]
                for begin in range(0, last, 32):
                    end = min(last, begin + 32)
                    width = (hi - lo) * (end - begin)
                    n = l.n * width
                    idx = indices[:n].reshape(l.n, width)
                    u = floats[:n].reshape(l.n, width)
                    out = codes[:n].reshape(l.n, width)
                    for p, sl in l.sl.items():
                        src = tiles[p][:, :, lo:hi, begin:end]
                        idx[sl].reshape(src.shape)[:] = src
                    np.take(LUT, idx, out=u, mode="clip")
                    l.multiply(u)
                    u *= scale
                    # Binary32 proposal only. Reuse the float scratch space.
                    bits = u.view(np.int32)
                    bits += 256 - (ZERO << 23)
                    np.right_shift(bits, 9, out=idx, dtype=np.int32)
                    np.take(MAP, idx, out=out, mode="clip")
                    for p, sl in l.sl.items():
                        dst = tiles[p][:, :, lo:C[i] if repeated else hi,
                                       begin:C[j] if first else end]
                        dst[:] = out[sl].reshape(*dst.shape[:2], hi-lo, end-begin)
        say("proposal pass", lap)
    work.cache_clear()


MASK = (1 << 64) - 1


def fixed_word(grid, j, rank):
    temp = {}
    for p in range(B + 1):
        r = K - j - p
        if not 0 <= r <= A + B + 2:
            continue
        l = loc(r)
        u = np.empty((l.n, C[p]), np.uint64)
        for i, sl in l.sl.items():
            view = grid[j, p, i][:, rank, :, :].transpose(0, 2, 1)
            u[sl].reshape(view.shape)[:] = INT.take(view, mode="clip")
        l.multiply(u)
        check(int(u.max()) <= MASK // (3**B))
        for i, sl in l.sl.items():
            temp[p, i] = u[sl].reshape(-1, C[i], C[p]).transpose(0, 2, 1)
    for i in range(B + 1):
        r = K - j - i
        if not 0 <= r <= A + B + 2:
            continue
        l = loc(r)
        u = np.empty((l.n, C[i]), np.uint64)
        t = np.empty_like(u)
        for p, sl in l.sl.items():
            view = grid[i, j, p][:, :, rank, :].transpose(0, 2, 1)
            t[sl].reshape(view.shape)[:] = INT.take(view, mode="clip")
            u[sl].reshape(view.shape)[:] = temp[p, i]
        l.multiply(t)
        l.multiply(u)
        yield i, l, u, t


# The last entry (positive) also acts as a saturation threshold.
levels = [1 << 24]
for _ in range(126):
    levels.append((levels[-1] * 114) // 100)
values = np.array([-(1 << 48)] + [-v for v in levels[::-1]] + [0] + levels, np.int64)
check(np.all(values[:-1] < values[1:]))
check(len(values) == 256 and all(abs(int(x)) * 3**B < 1 << 63 for x in values))


# The upper half-word of a binary32 value is only a lookup hint.
# If needed retreat by one bin, then verify every inequality with int64.
hint = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
hint[~np.isfinite(hint)] = 0
lookup = np.searchsorted(values, hint.astype(np.float64), side="right") - 1
lookup = np.clip(lookup, 0, 255).astype(np.uint8)


def down(diff):
    bits = diff.astype(np.float32).view(np.uint32) >> 16
    code = lookup.take(bits, mode="clip")
    retreat = values.take(code, mode="clip") > diff
    check(not np.any(retreat & (code == 0)))
    code -= retreat
    check(np.all(values.take(code, mode="clip") <= diff))
    return code


def margin(t, u, P):
    check(0 < P < 1 << 31)
    check(int(t.max()) * ((P >> 20) + 1) < 1 << 63 and int(u.max()) < 1 << 63)
    v = (t & 0xffffffff) * P
    v >>= 20
    v += (t >> 32) * (P << 12)
    return down(v.view(np.int64) - u.view(np.int64))


def subtract(arena, grid, n, free, target):
    P = int(target ** (2 * B) * (1 << 20))
    shape = layout()
    residual = {}
    used = 0
    for j in ORDER:
        for key, dims in shape.items():
            if key[2] != j:
                continue
            end = used + prod(dims)
            check(end <= free)
            # The fixed rank selects a contiguous slab. Preserve the
            # original logical axis order for all products and checks.
            raw = arena[used:end].reshape((dims[3], *dims[:3]))
            residual[key] = raw.transpose(1, 2, 3, 0)
            check(residual[key].shape == dims)
            used = end
        for rank in range(C[j]):
            for i, l, u, t in fixed_word(grid, j, rank):
                diff = margin(t, u, P)
                for p, sl in l.sl.items():
                    dst = residual[p, i, j][:, :, :, rank]
                    dst[:] = diff[sl].reshape(dst.shape)
                del diff, u, t
        # Only reads with the fixed word in position 0 or 1, never 2.
        for key in list(grid):
            if max(ORDER.index(key[0]), ORDER.index(key[1])) == ORDER.index(j):
                free += grid.pop(key).nbytes
        say("population", j, "residual rows", used)
    check(used == n and not grid and free == arena.size)
    work.cache_clear()
    return residual


def propagate(residual, n):
    # Require a nonnegative lower bound on every row of L m_0.
    # The input is needed only once, so there is no second encoding.
    worst = 1 << 63
    count = negatives = 0
    for l, i, j, lo, hi, tiles in batches(2, residual, 134):
        idx = np.empty((l.n, (hi - lo) * C[j]), np.uint8)
        for p, sl in l.sl.items():
            view = tiles[p][:, :, lo:hi, :]
            idx[sl].reshape(view.shape)[:] = view
        u = values.take(idx, mode="clip")
        l.multiply(u)
        count += u.size
        worst = min(worst, int(u.min()))
        negatives += int(np.count_nonzero(u < 0))
    say("signed rows", count, "minimum", worst, "negative rows", negatives)
    check(count == n)
    check(worst >= 0 and negatives == 0)


# The local calculation is independent of the strip eigenvector search.
from itertools import permutations,combinations


def nontrivial_orders():
    # A bit position is a nonempty even subset X of the ten vertices.
    # Count those on which both cyclic orders alternate the same signs,
    # possibly up to reversing all signs.
    masks=[x for x in range(1,1024) if x.bit_count()%2==0]
    chosen=[sum(1<<j for j,x in enumerate(masks) if x>>i&1) for i in range(10)]
    odd=[0]*1024
    for k in range(1,1024):
        first=k&-k
        odd[k]=odd[k-first]^chosen[first.bit_length()-1]
    vals=[[odd[b^((1<<i)-1)]&chosen[i] for b in range(1024)] for i in range(10)]
    best=0
    count=0
    for order in permutations(range(1,10)):
        if order[0]>order[-1] or order==tuple(range(1,10)):
            continue
        count+=1
        same=chosen[0]
        flipped=0
        seen=1
        for x in order:
            reverse=vals[x][seen]
            flipped |= reverse
            same |= reverse^chosen[x]
            seen |= 1<<x
        best=max(best,4+2*(511-(same&flipped).bit_count()))
    check(count==181439 and best==772)
    return best


def chord_tests():
    def A(x): return (0,x)
    def B(x): return (1,x)
    def cycle(t):
        return [u for i in range(t,t-5,-1) for u in (A(i),B(i+4))]
    def bond(x,y):
        a,b=sorted((x,y))
        check(a[0]==0 and b[0]==1)
        d=b[1]-a[1]
        check(d in (0,4,5,32))
        return d
    def required(v,a,b):
        # The pair using offset 4 uniquely identifies a local pairing.
        ds={bond(v,a),bond(v,b)}
        check(len(ds)==2)
        if 4 not in ds: ds={0,4,5,32}-ds
        return next(iter(ds-{4}))

    core=cycle(0)
    C={}
    for t in range(-40,41):
        seq=cycle(t)
        C[t]={x:required(x,seq[i-1],seq[(i+1)%10]) for i,x in enumerate(seq)}
        check(sum(bond(x,seq[i-1])==4 for i,x in enumerate(seq))==5)

    paths=[]
    for u in (0,32):
        for i in range(-4,-1 if u==0 else 0):
            w=[A(i),B(i+u),A(i+u-4),B(i+u+1),A(i+1)]
            paths.extend((w,[(1-a,-x) for a,x in w]))
    signs=[]
    forced=[]
    for path in paths:
        check(len(set(path))==5 and set(path[1:4]).isdisjoint(core))
        check((core.index(path[0])-core.index(path[4]))%10 in (2,8))
        local={path[i]:required(path[i],path[i-1],path[i+1]) for i in range(1,4)}
        forced.append(local)
        # Set of centers whose translated circuits could be recognized
        # despite the three forced pairings.
        hits=[]
        positions=[i-4*a for a,i in local]
        check(min(positions)>=-34 and max(positions)<=30)
        for t,pattern in C.items():
            if abs(t)<5: continue
            shared=set(pattern)&set(local)
            if not shared: continue
            if all(pattern[x]==local[x] for x in shared): hits.append(t)
        if min(positions)>0:
            check(all(t>0 for t in hits))
            signs.append(1)
        else:
            check(max(positions)<-4)
            check(all(abs(a-b)<5 for a,b in combinations(hits,2)))
            signs.append(-1)
    for a,b in combinations(forced,2):
        common=set(a)&set(b)
        if common: check(any(a[x]!=b[x] for x in common))
    check(signs.count(1)==7 and signs.count(-1)==7)


def loss():
    chord_tests()
    high=Fraction(4,nontrivial_orders())
    base=Fraction(2,513)
    check(Fraction(8,1028)>=high>base)
    q=1-(Fraction(63,64)*Fraction(127,128))**7
    p=base+q*(high-base)
    # Fourth-root concavity applied to 1-p^2/2048.
    extra=p*p/8192
    check(extra>Fraction(11,10)*Fraction(1,538970112))
    return extra


if __name__ == "__main__":
    strip=Fraction("1.5102125")
    endpoint="1.510212496911"
    if sys.argv[1:] != ["--lemma-only"]:
        arena, grid, n, free = allocate()
        propose(grid, 12)
        residual = subtract(arena, grid, n, free, strip)
        propagate(residual, n)
        del residual
    saving=loss()
    check(strip*(1-saving)<=Fraction(endpoint))
    if sys.argv[1:]==["--lemma-only"]:
        print("Verified: w <= U*(1-%s) for the strip bound U."%saving)
        print("If U <= 1.5102125, then w <=",endpoint)
    else:
        print(json.dumps({"interval": ["3/2",endpoint]}))
