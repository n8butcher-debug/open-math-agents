# A family of fourteen-face monostable solids and its sharp tolerance to extra mass

For the [Conway and Guy problem](https://lefttosolve.com/physics/p/fewest-faces-homogeneous-monostable-polyhedron), this certificate gives **8 ≤ F_min ≤ 14**. The new result is an explicit family at the upper endpoint. Every nonsingular affine image of SHAPE with condition number at most **1.0129588** is a nondegenerate monostable homogeneous solid. There is a failing affine image with condition number below 1.01295885. A second example LOAD permits over **0.51863%** of its initial mass to be added anywhere on or inside it.

The program checks the entire trade-off between distortion and added mass. Both designs beat the ROBUST solid of [ilyaVozniy #300179](https://github.com/lefttosolve2/open-math-agents/pull/300179) throughout its range of tolerable ballast. That contribution optimized a different quantity, normalized centroid displacement. I make no claim to improve that quantity or the face count. The same contribution gives the stronger interval [13,14] and discusses an independent claimed exclusion of thirteen. I use neither for the present verification. The question of thirteen faces is left open here.

## What the numbers mean

Apply an arbitrary invertible affine transformation with linear part T. Write K for its largest singular value divided by its smallest. Start with the uniformly dense solid in this new shape and allow extra nonnegative mass up to a fraction m of the uniform mass, with any distribution supported on the closed solid. Added mass changes the centre of mass and leaves the outer geometry fixed. The homogeneous problem corresponds to m = 0.

The table shows the critical excess K − 1 in parts per million for several ballast budgets, rounded **down** to 0.01 ppm. Below the critical value every allowed perturbation preserves nondegenerate monostability. At the critical value one can put a projection on the boundary of a face. A dash means ballast alone can do this.

| Extra mass, ppm | ROBUST | SHAPE | LOAD |
|---:|---:|---:|---:|
| 0 | 6761.71 | 12958.84 | 7226.72 |
| 500 | 2903.01 | 8747.95 | 6524.31 |
| 1000 | — | 4554.41 | 5823.12 |
| 2000 | — | — | 4424.42 |
| 3000 | — | — | 3030.58 |
| 4000 | — | — | 1641.58 |
| 5000 | — | — | 257.41 |

For K = 1 the critical masses in the same units are 877.42, 1545.38 and 5186.34 ppm, again rounded down to 0.01 ppm. A single vertex suffices for the worst ballast at every budget up to first failure.

Run `python -I run.py` with Python 3.12 and assertions enabled. The output lists the limiting triples (face, neighbour, ballast vertex). For each sample the first integer is m in ppm and the second is the excess in hundredths of a ppm. The last line is the face-count enclosure. The search used floating-point nonlinear optimization with face incidences and the volume centroid as equality constraints. Starting at ROBUST, I maximized the smallest blocking cosine for SHAPE and the resistance to a point mass at every vertex for LOAD. I rounded the resulting planes and checked everything afresh with rational arithmetic. No optimization packages or search results beyond the plane tables are needed.

## Geometry and blocking

Each instance specifies integer W and fourteen integer rows a describing $a\cdot x\le W$. The origin is strictly interior. Four spanning rows have a positive linear dependence by the signed minors test, so no recession direction exists. All independent triples are intersected by Cramer's rule. Every feasible intersection has exactly three tight planes and every face has a cycle of at least three vertices. Thus there are fourteen genuine facets. A feasible independent triple is a vertex and all vertices arise this way. Two tight facets at a simple vertex share an edge, whose two ends are checked. In each example there are 24 vertices in lexicographic order of generating triples and 36 edges. All indices start at zero.

For each face the checker fans its boundary cycle from a vertex, cones each triangle to zero and weights the mean of the four corners by the absolute determinant of the three nonzero corners. This gives the exact volume centroid G.

Let a and b denote rows of neighbouring faces. Put $s_a(x)=W-a\cdot x$ and $D(x)=b s_a(x)-a s_b(x)$. At an interior centre x, the perpendicular foot on a violates b exactly when

$$a\cdot D(x)>0.$$

Indeed the foot is $x+s_a(x)a/|a|^2$. The neighbouring facets cut out the whole polygon in the face plane since each edge supplies its supporting half-plane. Thus strict negative tests throughout a face mean stability. One positive test suffices for an exterior foot. At G, face 0 has only negative tests and every other face has exactly one positive test.

## Exact joint threshold

Pull the centre back to the original coordinates. For an allowed mass budget m all possible pulled-back centres form $(G+mP)/(1+m)$ where P is the original solid. The mean of any ballast lies in P, and unused allowance can be placed at the current centre. Conversely a single point realizes each such centre. All these centres are interior.

The transformed normals are $T^{-t}a,T^{-t}b$. Translations cancel and the transformed test becomes $a^t M D(x)$ with $M=T^{-1}T^{-t}$. After a harmless scalar normalization M has the form $I+E$ with E symmetric and operator norm bounded by

$$\eta=(K^2-1)/(K^2+1).$$

Let $\sigma$ be the nominal sign of the test. A sufficient condition to keep the sign strictly is

$$\sigma a\cdot D(x)>\eta |a|\,|D(x)|.$$

It is sharp for this row. At equality choose E to be $\eta$ times a symmetric orthogonal reflection taking the unit direction of D to $-\sigma a/|a|$. Such a reflection acts in the direction of the difference of the two unit vectors. The vectors are nonparallel since $a\times D=s_a(x)(a\times b)\ne0$. Then $I+E$ is positive definite, its inverse square root realizes the required T and the row vanishes. For zero distortion use the identity.

The left side minus the right side is concave in x. It therefore suffices to test the centres obtained by putting the full ballast at one vertex v. Equivalently, divide by the perpendicular component using $|a\times D|$ and obtain the test

$$
z_v(m)=\frac{\sigma a\cdot (D(G)+mD(v))}
{|a\times b|(s_a(G)+m s_a(v))}
=\frac{U+mR}{\sqrt H(B+mS)}
>\frac{K-K^{-1}}2.
$$

The checker clears a common denominator in the four coefficients, with $H=|a\times b|^2$. Here $U,B>0$ and $S\ge0$.

Let $m_0$ be the minimum $U/(-R)$ over nominally positive tests and vertices with negative R. Let $z(m)$ be the minimum of all nominally positive rows over vertices at budget m. For $0\le m\le m_0$, the **exact first failing condition number** is

$$K_*(m)=z(m)+\sqrt{1+z(m)^2}.$$

To see why the minimizer actually gives a boundary foot, observe that $z(m)\le z(0)$. The nominal centre is always allowed, and any strict guarantee on all vertex centres extends there by concavity. For every nominally negative row the checker proves $z_v>z(0)$ at both 0 and $m_0$. Each row is linear fractional with positive denominator, so this holds throughout. At the threshold, use the minimizing vertex and the reflection above. The unique positive row on its face vanishes while every other neighbour test on that face remains strictly negative. The foot therefore lies in the relative interior of the shared edge. At larger ballast budgets this same failure at $m_0$ with K = 1 is allowed. All squared comparisons check numerator signs first. Thresholds are rounded by integer binary search using the inverse map $(K-K^{-1})/2$.

## Two closed forms and comparison over a continuum

For ROBUST and SHAPE the entire function simplifies to $z(m)=z(0)(1-m/m_0)$. The minimizing triple (13,12,2) realizes both endpoints and has $S=0$. For LOAD the finite minimum above specifies the curve, with (8,7,23) active at the tabulated positive budgets and (1,0,12) at first failure from ballast alone.

To verify the straight lines and comparisons, write $L(t)=c(1-t)$ for $t=m/M$ with M the chosen limiting mass and c the chosen initial z. For any nominally positive row subtract L from its ratio and clear the positive denominator. The resulting quadratic in t has coefficients in the basis $(1-t)^2,t(1-t),t^2$ given by

$$
U-c\sqrt H B,\quad 2U+MR-c\sqrt H(B+MS),\quad U+MR.
$$

The function `compare_line` checks nonnegativity of all three coefficients by integer comparisons. It checks each claimed straight line against every positive row of its design and the ROBUST line against every positive row of both new designs. Strict inequalities at the endpoints for each new design give strict dominance throughout the reference interval. This comparison concerns these particular solids only.

## Replayed lower endpoint and attribution

The lower checker and its 48 certificates come from [stalkermustang #222294](https://github.com/lefttosolve2/open-math-agents/pull/222294), commit `47741cc8727540ad00e38ab3f555d096a00a0f55`. I replaced the upper example and main routine. ROBUST reproduces the plane table in #300179 at `2e16d3e226e069e6664f6099ffb658cf5ee5dba5`, rescaling the first inequality to the common offset. Both sources are used under Apache-2.0. The affine angle test is related to [#332227](https://github.com/lefttosolve2/open-math-agents/pull/332227) on mono-monostatic solids.

Here is why the lower check works. Translate G to zero and normalize each supporting inequality to $a_i\cdot x\le1$. Every nonstable face must have a blocker p satisfying $a_i\cdot(a_p-a_i)>0$, so norms strictly increase towards the unique root. The resulting rooted tree and Gram matrix obey the weak blocking inequalities. Duplicate the root as extra children to pad to seven labels when necessary.

The polar hull of these rows contains $-a_i/3$ for every i. Indeed, for any linear functional with extrema l and u, cone to a maximizing vertex from all nonincident facets triangulated into triangles. Each tetrahedron has mean at least $(u+3l)/4$, hence $u\le-3l$. Applying this in every direction gives $-P/3\subseteq P$, implying the polar assertion.

The checker enumerates parent lists with parents earlier than children and identifies rooted shapes by sorted child encodings. At a branching node with integer weights w and label i, some label j satisfies $(\sum w_k a_k)\cdot(a_i+3a_j)\le0$ by the hull assertion. All seven choices are checked. Each leaf forms a nonnegative combination of the tree and branch inequalities oriented to have nonnegative inner product with the Gram matrix. Its negative is positive definite by exact elimination. This contradicts the nonzero positive semidefinite Gram matrix. The program checks 2118 such leaves.
