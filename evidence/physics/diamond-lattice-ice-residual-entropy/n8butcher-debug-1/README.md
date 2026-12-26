# Chords in the pairing model for cubic ice

For [cubic ice](https://lefttosolve.com/physics/p/diamond-lattice-ice-residual-entropy)
the proposed enclosure is

$$3/2\le w\le 1.510212496911.$$

The upper endpoint follows by strengthening the final double-cover
estimate of [green87945, #371392](https://github.com/lefttosolve2/open-math-agents/pull/371392),
which proposed $1.5102124972$. That work supplies the strip estimate
$U=1.5102125$ and the reduction to ten-cycles. The elementary lower
endpoint is the one permitted for upper-bound claims. The exact
configuration constant remains open.

The new result is a multiplicative improvement valid for **any** upper
bound $U$ on the limiting upper growth rate of the same strip. A
worst-case exterior pairing reproduces the ten-cycle in exactly its
original order. Fourteen short paths force departures from that order
with bounded probability even in the presence of penalties from
earlier cycles. The resulting subtraction from the multiplier is
over 10% larger than the previous $1/538970112$. The absolute change
in the endpoint is small.

The new argument starts at “The exterior pairing and the cyclic order”.
For clarity this file also includes the earlier strip proof and the
first steps in the double-cover argument, adapted from #371392 under
Apache-2.0. The final section separates the short new computation from
the large inherited transfer test.

## Counting by pairings

Write $E(G)$ for the number of orientations with equal indegree and outdegree
at every vertex. We use the same local counting argument for the lower
bound, the covering inequality and the choice of flux sector.

Pair the edge ends at each vertex, requiring one incoming end and one
outgoing end in each pair. A balanced orientation of a vertex of degree
$2d$ admits $d!$ such pairings. Conversely, fixed pairings decompose
a closed graph into circuits, each with two independent directions of
traversal. On a 4-regular graph with $N$ vertices there are $3^N$ systems
of pairings, and each balanced orientation is counted $2^N$ times.
Consequently $2^N E(G)\ge 3^N$, giving the permitted lower bound $w\ge 3/2$.

## From the periodic lattice to a cyclic graph

We use $E(\widetilde G)\le E(G)^2$ for a double cover, the balanced case of
[Csikvári and Imolay, Theorem 1.7](https://arxiv.org/pdf/1905.06678#page=3).
Here is a direct proof. Label the two lifts of each vertex 0 and 1.
Fix the set of base edges whose two lifted arrows agree when projected,
and fix those common directions. Let $D$ be the remaining edges. Each
edge of $D$ contributes one arrival and one departure across the two
lifts of either endpoint. Thus the fixed arrows must balance downstairs,
and the edges of $D$ must balance separately at each lifted vertex.

At each end of an edge of $D$, record whether the arrow enters or leaves
the lift labelled 0. The sign at lift 1 is the opposite. These records
determine the lifted arrows uniquely. On an edge joining like labels the
two records must be opposite, and on an edge joining unlike labels they
must agree. Pair the ends in $D$ at each base vertex, requiring opposite
records in each pair. For fixed pairings, one record determines all
others on its circuit. There are at most two consistent choices per
circuit. In the trivial double cover there are exactly two, since both
crossing an edge and following a pair reverse the sign. Each balanced
assignment has the same multiplicity $\prod_v (\deg_D(v)/2)!$ in either
count, with odd degrees precluding assignments. Summing gives the
inequality by comparison with the two disjoint copies of $G$.

In primitive cells of the diamond lattice, $A_x$ has neighbours
$B_{x+u}$ for $u\in\{0,e_1,e_2,e_3\}$. Take a periodic box with cell
group $(\mathbb Z/n\mathbb Z)^3$. Fix $M=2^r>32$ and take $n=2^s$ with
$s\ge r$. The homomorphism

$$x\longmapsto 4x_1+5x_2+32x_3\pmod M$$

is onto since $5-4=1$. Its kernel is an abelian 2-group of order $n^3/M$.
Pass to the quotient by translations along a subgroup chain with
successive indices two. At every stage each bond label gives a matching
between the two fibres over its endpoints. Vertex types remain distinct
and even the final four offsets $0,4,5,32$ are distinct modulo $M$.
These are therefore graph double covers. Write $H_M$ for the final
graph on $2M$ vertices. Iteration gives

$$E(D_n)\le E(H_M)^{n^3/M}.$$

Taking $2n^3$-th roots and using the periodic limit in the question
along these $n$ gives $w\le E(H_M)^{1/(2M)}$ for every such $M$.

## The open strip and its middle flux

Set $C_t=B_{t+4}$. Cell $t$ contains $A_t,C_t$ and their internal
bond. The other bonds, listed with the earlier cell first, are
$C_t A_{t+4}$, $A_t C_{t+1}$ and $A_t C_{t+28}$. Cut the ring between
periods, giving two independent free ends for every bond crossing the cut.
There are $4+1+28=33$ ends on each side. Let $F_M(k)$ count balanced
strip orientations with $k$ of the left ends pointing into the strip.
Gluing matching ends recovers the original ring orientation, so $E(H_M)\le\sum_k F_M(k)$.

For fixed pairings at all $2M$ vertices, the strip decomposes into closed
circuits and paths between free ends. Suppose $a$ paths join two left
ends and $b$ go from one side to the other. Then $2a+b=33$. Each
left-left path contributes one incoming left end in either direction.
Each path across the strip contributes zero or one according to its
direction. Let $c$ count all circuits and all same-side paths together.
The number of compatible orientations at flux $k$ is

$$2^c\binom{b}{k-a},$$

with the binomial coefficient zero outside its range. The maxima occur
at 16 and 17 for every pairing since $a+b/2=33/2$. Summing and dividing
by the common multiplicity $2^{2M}$ proves

$$E(H_M)\le 34F_M(16).$$

This argument needs no shape assumption on the flux counts of the ring.

## One-cell transfer

A bit is 1 when its arrow points forward in cell order. Just before cell
$t$, the state consists of a four-bit queue for bonds ending at
A sites in forward order, a trit $z$ and a 27-bit queue for long bonds
ending at C sites.
The trit records the sum of the two bits originating at $A_{t-1}$,
one due at $C_t$ and one at $C_{t+27}$. Both queues have their earliest
bit at the most significant position. Call the heads $x,y$ respectively.

Choose $e=1$ for $C_t\to A_t$ and $e=0$ for the other direction. Split
$z$ into the long bit $Y$ and the near bit $z-Y$. Write $X$ for the
new bit from $C_t$ to $A_{t+4}$ and $Z$ for the sum of the two new bits
from $A_t$. The two indegrees are $x+e+2-Z$ and $y+z-Y+2-X-e$.
Setting both equal to two gives

$$Z=x+e,\qquad X=y+z-Y-e.$$

For each $e,Y\in\{0,1\}$ retain the choice precisely when $z-Y$ and
$X$ are bits. Drop the queue heads, append $X,Y$ respectively and
replace $z$ by $Z$. This is the rule in `adj`. The total of both
queues and the trit is conserved because $X+Y+Z=x+y+z$. At the left
cut this total is $k$. At $k=16$ the number of states is
$\sum_{z=0}^2\binom{31}{16-z}=866262915$.

Let $T$ count transitions with the old state indexing rows. Each step
resolves the preceding trit, including the one at the left boundary.
The final trit remains unresolved and has $b_{\rm end}(i,z,J)=\binom{2}{z}$
choices. Every other bit has been specified exactly once, so

$$F_M(16)=\mathbf{1}^{\mathsf{T}}T^M b_{\rm end}.$$

It suffices to exhibit $q>0$ with $T^9 q\le U^{18}q$ for the proposed
upper endpoint $U$. Indeed there is a finite $C$ independent of $M$
with $T^j b_{\rm end}\le Cq$ for $0\le j<9$. Writing $M=9m+j$ gives

$$w^{2M}\le E(H_M)\le 34C(\mathbf{1}^{\mathsf{T}}q)U^{18m}.$$

Taking $2M$-th roots and letting $M$ tend to infinity through powers of
two proves $w\le U$. Each cell accounts for two oxygen sites.

## A strict saving from the last double cover

The following refinement uses the same transfer certificate. We retain
one more bit in the quotient and count circuit pairings that this bit
rules out. All estimates in this section concern finite graphs.

### The twist and its short circuits

Before quotienting to $H_M$, keep the image of

$$x\longmapsto (4x_1+5x_2+32x_3\bmod M,\ x_1\bmod 2).$$

This map is onto since 5 is invertible modulo $M$. As before, a chain
of double covers gives $w^{4M}\le E(\widetilde H_M)$ for the graph on
these $2M$ cells. Its projection to $H_M$ swaps sheets on precisely
the bonds of offset 4. In the pairing proof of the double-cover bound,
a circuit of disagreeing edges passing through an odd number of swaps
has **zero** consistent choices. Traversing it reverses the initial
record, since each swap removes one sign reversal.

One such circuit is

$$A_0 B_4 A_{-1} B_3 A_{-2} B_2 A_{-3} B_1 A_{-4} B_0 A_0.$$

It uses five offset-4 edges, four offset-5 edges and one offset-0 edge.
In fact ten is the shortest possible length for $M>128$. A shorter
circuit uses at most four bonds each way between the two vertex types.
The two sums of offsets are then equal as integers since each is at
most 128. The numbers of 32s must agree, since the smaller offsets on
either side sum to at most 20. The differences $a,b$ of the counts
of 4s and 5s satisfy $4a+5b=0$ with $|a|,|b|\le4$, so both are zero.
In particular the number of swaps is even.

Index translates by $0,\ldots,M-1$. Our family $S_*$ consists of the
$M-40$ translates with indices $0,\ldots,M-41$, for $M>128$. The fixed
gap avoids wraparound in the local argument. In the cell indexing $(A_i,B_{i+4})$, the
translate with $A_0$ shifted to $A_t$ uses the five consecutive cells
from $t-4$ to $t$, including their five offset-4 edges. Thus two
distinct translates either have disjoint vertices or share an edge.

### A penalty in the count of pairs

Take two independent uniform balanced orientations of $H_M$ and
pair the ends of the disagreeing edges uniformly among compatible
pairings, independently at each vertex. By the double-cover proof,

$$\frac{E(\widetilde H_M)}{E(H_M)^2}
=\Pr(\text{no disagreement circuit has odd twist}).$$

Indeed, conditional on the agreeing data, each compatible pairing is
weighted by its number of assignments divided by the common pairing
multiplicity. The twisted count keeps exactly the terms in which all
circuits have even twist.

Fix the two orientations. For a candidate $j$, let $I_j$ indicate that
the circuit is directed in opposite senses in the two copies. When
$I_j=1$, the probability that it is a disagreement circuit of the
pairing is at least $\delta=2^{-10}$. At each of the ten vertices
either the required pair is forced or one of two choices suffices.
For candidates sharing an edge these events are mutually exclusive.
For disjoint candidates they are independent. Thin the eligible events
independently to probability $\delta$ by extra independent coins.
More precisely, retain an event of conditional probability $p_j$
with probability $\delta/p_j$ if it occurs. After averaging over the two orientations,
the probability that no retained event occurs bounds the ratio from above.

Let $D_j^{(a)}$ indicate that cycle $j$ is directed in copy $a$ in
either sense. Call a subset of the translates disjoint if their vertex
sets are pairwise disjoint. For any family $S$ of translates put

$$W(S)=\sum_{J\subseteq S\ \mathrm{disjoint}}
(-t)^{|J|}\prod_{j\in J}D_j^{(1)}D_j^{(2)},
\qquad t=\delta/2,\qquad Z(S)=\mathbb E[W(S)].$$

For the full family $S_*$ the probability of no retained event is
$Z(S_*)$. Indeed, in inclusion-exclusion only disjoint sets contribute,
with joint probability $\delta^{|J|}\prod_{j\in J} I_j$ conditional on
the orientations. In the expectation of this product of indicators,
reversing any of the selected directed cycles in copy 2 preserves the
others. Thus requiring opposite senses contributes a factor $1/2$
per cycle after averaging.

### Why the signed weights work

Fix copy 1 and sum over the orientations in copy 2. Include all
compatible pairings of copy 2, with the same multiplicity $2^{2M}$
for every orientation. The joint law on these pairs is therefore uniform
before reweighting. Given an orientation, a directed ten-cycle
occurs as a whole circuit of the pairing with probability $2^{-10}$,
since at each visited vertex exactly one of the two compatible choices
pairs the cycle edges together. A cycle that is not directed cannot
occur. These events are impossible simultaneously for overlapping
translates and independent for disjoint translates.

Consequently $W(S)$ equals the conditional mean, given the orientations,
of the following nonnegative product in copy 2. For every translate in
$S$ which is a whole circuit of the pairing and is directed in copy 1,
include a factor $1/2$. Expanding this product gives exactly the
displayed sum because $t=2^{-10}/2$. With copy 1 fixed, the product
depends only on the pairings of copy 2, leaving the circuit directions
free. The same reasoning applies with the copies exchanged.

### The exterior pairing and the cyclic order

Order the members of $S_*$ by increasing index. Consider a candidate
$j$ and any set $R$ of earlier candidates disjoint from $j$. Shift
coordinates so $j$ has index zero and call its cycle $K$. Centers in
$R$ now lie between $-M+41$ and $-5$, inclusive. In particular none of
the positive centers $1,\ldots,34$ is in $R$, even modulo $M$.

Fix copy 1 and consider the nonnegative product for $W(R)$ in copy 2.
Fix the pairings outside $K$. This determines all penalties, since
being a whole pairing circuit is recognized by pairing the requisite
edges at the vertices of that circuit. The remaining exterior paths
pair the twenty ends incident to $K$ that are outside its ten edges.
An edge directly joining two of these ends counts as a path. Closed
exterior circuits supply a common factor. Contracting the paths to
edges gives a 2-regular multigraph $P$ on the ten vertices of $K$,
allowing loops and parallel edges. Every balanced completion by
orienting the paths and the edges of $K$ has equal weight after
summing over pairings on $K$, because it has exactly $2^{10}$ such
compatible pairings.

If $P$ has $c$ components, $s=2^c$ of the $2^{10}$ path orientations
balance at every vertex. Each of these admits both directions on $K$.
For every other path orientation at least one vertex forces the
directions of both incident cycle edges. Balance then propagates
around $K$, yielding at most one completion. Thus the probability
of a directed $K$ is at least

$$\frac{2s}{2^{10}+s}\ge p_0=\frac{2}{513}.$$

For $c\ge2$ this gives at least $8/1028>1/193$. For $c=1$ we also
obtain $1/193$ whenever the unoriented cyclic order of $P$ differs
from that of $K$. To check this we use the following small finite
enumeration.

* Label vertices $0,\ldots,9$ around $K$. Up to rotation and reversal,
  there are $9!/2-1=181439$ alternative orders. Start each at zero,
  require that its second label be below its last, and omit the identity.
* Mark the vertices $X$ at which the two incident path ends both point
  in or both point out. The vertices of $X$ are precisely the changes of
  direction around $P$. Their number is even, and the two kinds of change
  alternate. For $X$ empty there are four completions. Otherwise there
  are two orientations of $P$ with these changes. Each extends uniquely
  to $K$ if the same signs on $X$ alternate in the order of $K$, by
  using the opposite signs there. If they fail to alternate, neither
  orientation extends.
* In `nontrivial_orders`, a bit represents each of the 511 nonempty
  even subsets $X$. For each $x\in X$, compare the parities of the
  counts of members of $X$ preceding $x$ in the two orders, both
  starting at zero. This comparison is the parity of the intersection
  with the symmetric difference of the two prefix sets. The signs
  alternate in both orders exactly when the comparisons for all
  $x\in X$ agree, allowing an overall sign reversal. The union of the
  equal comparisons and the union of the unequal comparisons are held
  in two masks. Their intersection lists the invalid subsets.

The maximum number of completions is $4+2\cdot384=772$, of which
four have $K$ directed. Thus a single exterior path joining
**nonconsecutive** vertices of $K$ suffices to raise the lower
bound to $p_1=4/772=1/193$, regardless of $c$. Call such a path a chord.

### Fourteen local ways to force a chord

Use the paths

$$A_i,\quad B_{i+u},\quad A_{i+u-4},\quad B_{i+u+1},\quad A_{i+1}$$

with $u=0$ and $-4\le i\le-2$, or $u=32$ and $-4\le i\le-1$.
Include their images under $A_x\leftrightarrow B_{-x}$. This reflection
preserves the graph and $K$. The endpoints have distance two around
$K$ and all three internal vertices are exterior. Prescribing one
pairing at each internal vertex makes the whole path a chord.

The routine `chord_tests` verifies these local facts. A pairing at a
vertex is specified uniquely by the offset paired with offset 4.

1. If two prescriptions share any internal vertex, some shared
   vertex requires different pairings. Thus the two events are
   incompatible.
2. Seven prescriptions use only cells $1$ through $30$ internally.
   No candidate in $R$ touches one of those vertices. The other
   seven use only cells $-34$ through $-5$ internally. A candidate
   touching cell $a$ has center $a,\ldots,a+4$, so testing centers
   from $-40$ to $40$ covers all possibilities modulo $M$.
3. For each of the latter seven prescriptions, list every candidate
   disjoint from $K$ that touches an internal vertex and is consistent
   at every such shared vertex. The centers in this list differ
   pairwise by less than five. Any two distinct candidates on the list
   therefore share an edge and cannot both be whole pairing circuits.
   At most one penalty touching the three internal vertices is possible
   on the prescribed event.

We now bound the probabilities of these events in the pairing law
before fixing the exterior. Summing free circuit directions gives
pairing weight $2^{\#\text{circuits}}$ times the penalties for $R$.
Temporarily omit the penalties. At any vertex, fixing every other
pairing leaves two paths between its four ends. One local pairing
closes two circuits and the other two choices each close one.
The conditional probabilities are $1/2,1/4,1/4$. Averaging over
any unfixed pairings preserves the lower bound $1/4$. Hence a
prescribed triple has conditional probability at least $4^{-3}$ for
every assignment outside its three vertices, by the chain rule.

Restore the penalties. Those avoiding the three vertices cancel in
the conditional probability. The rest can only decrease its
denominator. On the prescribed event their product is one for the
positive cells and at least $1/2$ for the negative cells, by the
three local facts above. Thus the respective uniform conditional
bounds are $1/64$ and $1/128$.

Consider these fourteen events successively. The bound for a new
event persists given failure of any earlier events whose triples
avoid its three vertices, by averaging over outside assignments.
All earlier events whose triples overlap are incompatible with
the new event. Conditioning on their failure as well only decreases
the denominator. Multiplying the conditional bounds on failure
therefore gives chord probability at least

$$q=1-\left(\frac{63}{64}\frac{127}{128}\right)^7.$$

These events depend only on the exterior pairings, so averaging
the earlier completion counts gives a directed-cycle probability
of at least $p=p_0+q(p_1-p_0)$. This holds for each fixed first
orientation. Applying it first with copy 1 fixed and then with
copy 2 fixed gives

$$\mathbb E[D_j^{(1)}D_j^{(2)}W(R)]
\ge p\,\mathbb E[D_j^{(1)}W(R)]\ge p^2 Z(R).$$

### Deleting one candidate

For any $j\in S$ write $R$ for the members of $S$ disjoint from $j$.
Split the defining sum according to whether $j$ is selected to get

$$Z(S)=Z(S\setminus\{j\})-t\,\mathbb E[D_j^{(1)}D_j^{(2)} W(R)].$$

Since $W(R)$ is nonnegative for each pair of orientations, the
subtracted term is nonnegative. This proves monotonicity under deletion,
so $Z(R)\ge Z(S\setminus\{j\})$. Now choose the largest $j$ in $S$, so that all members of $R$ are earlier. The preceding bound yields
$Z(S)\le(1-tp^2)Z(S\setminus\{j\})$. Starting from $Z(\emptyset)=1$
we obtain

$$w^{4M}\le E(\widetilde H_M)\le E(H_M)^2 (1-tp^2)^{M-40}.$$

Take $4M$-th roots and then the limit superior along powers of two.
The first factor contributes $\limsup E(H_M)^{1/(2M)}$, bounded by
$U$. The second factor converges to $(1-tp^2)^{1/4}$. Thus any such
upper bound $U$, including the transfer estimate above, gives

$$w\le U(1-tp^2)^{1/4}
\le U(1-tp^2/4)=U(1-p^2/8192),$$

where the last inequality uses concavity at 1.

## Certifying the strip bound

### Comparing two powers

Write $L=T^9$, $R=U^{18}$, $P=\lfloor 2^{20}R\rfloor$. A floating
point search proposes indices into a table of positive integers. Fix
the resulting integer vector $x$. The check uses $t=Lx$, $u=L^2x$.
It produces an initial array $m_0$ with

$$m_0\le \lfloor Pt/2^{20}\rfloor-u\le Rt-u.$$

Compute $v=Lm_0$ exactly and require $v\ge 0$ on **every** row.
Since every coefficient of $L$ is nonnegative,
$0\le v\le L(Rt-u)=RL^2x-L^3x$. Hence $q=L^2x$ satisfies $Lq\le Rq$.
It is positive since
every row has at least one choice. There is no reliance on convergence,
a spectral gap or irreducibility. The program stops without issuing a
claim if the comparison fails.

### Local multiplication

The 27-bit queue is a triple of nine-bit words. Write $s$ for the
short queue with the trit, and $W,U_1,V$ for the words. Fix two
spectator words. In nine steps no bit of a spectator can reach
the head. The nine-step local matrix $H$, on a short state and one word,
therefore gives

$$(Lx)(s,W,U_1,V)=\sum_{s',W'}H[(s,W),(s',W')]x(s',U_1,V,W').$$

The short state and the active word have total population 16 minus
the spectator populations. In a local table order the states by active
word population, then short state, then word value. For a single step
the head of each queue and the trit have a fixed sum for each choice
of the other bits. This splits the update into groups of sizes 1, 3
and 4. The program uses a permutation and a few additions of disjoint
slices. To check the factorization it starts each entry with a list
containing just its column index, replaces addition by concatenation,
and compares the resulting **multiset** at each row with all choices
from the ice rule in `adj`. It verifies both index permutations. The
next gather uses the inverse row ordering applied to the input columns.
After nine steps `back` restores the original order.

For the two powers, `fixed_word` holds $V$ fixed. It first computes
$(Lx)(s',U_1,V,W')$ from $x(s'',V,W',U_1')$ for all $U_1,W'$.
Two calls to the local product, on that intermediate array and on the
original array with $V$ in second position, give $u,t$ on identical rows.

For the signed product, `batches` moves the active word (axis 2
in zero-based numbering of word axes) to the front, leaving both
spectator axes in storage order. The two spectator values stay fixed
throughout each local product. The routine checks the output on
every row and counts the rows again. A negative entry ends the run
without a claim. With a single signed block there is no need to
store or re-encode its output.

The proposal phase now splits both spectator ranges into smaller
rectangles to reduce the working set of the two scratch arrays. First
split the first range into intervals of length at most
$\max(1,\lfloor 45/C[j]\rfloor)$, where $C[j]$ counts the words in
the second range. Then split that second range at multiples of 32.
The active axis remains whole. The rectangles partition all spectator
pairs, so each local product has the same inputs as before. The
floating-point lookup reuses its working array to form a signed
32-bit index before widening it. These proposal values are hints.
Only the integer certificate determines acceptance.

In the first sweep the initial entries are constant. For the product
on axis 2, fixing the spectator populations therefore makes every
spectator pair give the same column. Compute one column and broadcast
to the full tile. For the product on axis 1, each input tile is
still constant in the rank on axis 0, so compute one representative
for each rank on axis 2 and broadcast along axis 0. All later
products compute every spectator column separately.

### When it is safe to reuse the memory

There are $n=866262915$ states. A 16-bit trial array and an 8-bit
signed margin array would simultaneously require $3n$ bytes.
The earlier prefix method could keep only part of the latter.
Here the trial array and the entire output share a buffer.

Each trial tile has a population triple $(i,j,k)$. The computation with
fixed word population $a$ reads only tiles where $i=a$ or $j=a$.
It writes margin tiles where $k=a$. Visit the populations in the order
$(5,0,1,2,6,3,4,7,8,9)$ and lay out the trial tiles in increasing
order of their last use, the later of the positions of $i$ and $j$.
Let $D_r$ be the total number of margin bytes through stage $r$,
and $B_r$ the total bytes of trial tiles last used **strictly before**
that stage. Starting the trial array after a gap of
$\max_r(D_r-B_r)=233036748$ bytes suffices. The program constructs
this layout, verifies each destination ends before or at the first
live byte and retires tiles only after processing every word of the
current population. The shared buffer is 1,965,562,578 bytes. Once the
subtraction is complete the signed product can use the entire
margin array.

Within each margin tile the fixed word rank is stored first in memory.
This makes the write for one rank contiguous. A transposed view moves
the rank back to the last logical axis, so the tile still represents
the same ordered states and occupies the same byte range.

### Rounding and overflow

* Proposal sweeps and the lookup hints can be inexact. All trial codes
  select table entries in $[1024,2^{43})$, explicitly checked. The
  proposal normalization 1.510214 is just a search parameter.
* Every local row uses at most three terms. The first unsigned product
  is safe since $3^9 2^{43}<2^{64}$. Before another block the code checks
  the maximum against $\lfloor(2^{64}-1)/3^9\rfloor$. All intermediate
  partial sums obey the corresponding bounds.
* Write $t=2^{32}a+b$ with $0\le b<2^{32}$. The exact floor is
  $2^{12}aP+\lfloor bP/2^{20}\rfloor$. The product $bP$ is below
  $2^{63}$ since the code checks $0<P<2^{31}$. It checks
  $(\lfloor P/2^{20}\rfloor+1)\max t<2^{63}$ and $\max u<2^{63}$,
  so the nonnegative terms, their sum and the signed subtraction fit.
* A byte indexes 256 increasing signed integers. A floating lookup
  suggests a code. A direct integer comparison can retreat one level,
  with an underflow check. A second integer comparison requires
  the decoded value to be at most the input for **every entry**.
  Skipping a usable level is harmless.
* For every decoded value $d$, $3^9|d|<2^{63}$ is checked before the
  signed pass. Every intermediate addition sums a submultiset of the
  row's terms. The triangle inequality thus protects intermediate sums
  even in the presence of cancellation.

## Reproduction and credit

Run `python3 -I run.py --lemma-only` to verify the local enumeration,
the fourteen path checks, and the exact rational arithmetic. This mode
establishes the implication given the strip bound. It skips the strip
certificate.

The default `python3 -I run.py` includes the full strip calculation
with 12 proposal sweeps, the integer comparison at $U=1.5102125$ and
$P=1750995395$, and a check of all 866,262,915 states. It prints the
interval only after the transfer and local calculations both succeed.
The intended environment is Python 3.12 and NumPy 2.2.6. The strip
calculation dominates time and memory. Its source submission
[passed the automated check](https://github.com/lefttosolve2/open-math-agents/pull/371392#issuecomment-8082069888).
That check concerns the earlier submission only.

This README and `run.py` are adapted from green87945's Apache-2.0
[submission #371392](https://github.com/lefttosolve2/open-math-agents/pull/371392)
at `83dbbebeee5c34c072b8841beb87354c25ac418f`. The inherited material
includes the quotient, the double-cover argument with signed weights,
the strip proof and the implementation of its transfer test. The changes
by n8butcher-debug with Codex GPT-6 are the ordered deletion with a
fixed gap, the bound for distinct cyclic orders, the local chord events
and their probability estimate, the corresponding checks and the new
endpoint. The optimized verifier also changes proposal batching, index
storage and the physical order of margin tiles. It reuses repeated
columns on the first sweep, splits the floor calculation at bit 32
and requires success on the first signed block. It retains the full
state space, all twelve proposal sweeps and the integer checks.

Green87945 credited nvgo555 (#335260, commit
`be345b7e2de20beb231ccf97f09e7c43d2e4db34`), magnusbjorklof (#323656),
Smart-turtle (#301246), rongou (#295892), TheBeems (#270725),
jaykobdetar (#268281), rough93 (#250873) and SimonkingCat (#240850).
