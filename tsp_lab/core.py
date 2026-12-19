"""Toy-scale simulation of arXiv:2612.27184,
"A Subexponential-Time Algorithm for the Traveling Salesperson Problem"
(Jabal Ameli, Mohrin, Nederlof, Wang, submitted 16 Dec 2026).

The paper proves (Theorem 1.2) a randomized O*(2^{O(n log log n /
(log n)^{1/36})}) algorithm for directed TSP with binary-encoded integer
weights, assuming the refutation of ETH (subexponential 3-SAT / sparse
Boolean CSP, Theorem 2.1).  Its new ingredient (Theorem 1.1) reduces a
*weighted* sparse CSP to the unweighted one by revealing weight bits one
round at a time and representing the approximately-optimal assignments
A_j by a short list of K-fold sumset vectors.  Sparsification (Section 3)
keeps, for every pair (A, B), only linkages whose connectivity vectors
are linearly independent over F_2 in increasing weight order; every
proper subset of a minimum tour survives (Claim 3.5).

This module implements the mechanisms exactly at toy scale:

* brute-force and Held-Karp oracles (the 1960s O*(2^n) baseline);
* the bit-revelation bookkeeping of Section 2 (w^(j), OPT_j, A_j,
  Lemma 2.2, the 3N weight window, the modulus P = 2KN + N + 1 of
  Lemma 2.4, Lemma 2.3's KN slack) on the family F of tour incidence
  vectors and on general small CSP families;
* representations R_E(a, k), k-fold sumsets, and exact greedy
  compression of A_j into few representing vectors;
* Algorithm 1 end-to-end with exact represent/compress oracles,
  counting the unweighted decision calls it would make;
* the Section 3 linkage family S(A, B) with greedy F_2-independence.
  The paper uses the Bodlaender et al. factorisation vectors a_P of
  dimension 2^{k-1} (Theorem 3.3); here a_P is the row of the
  connectivity matrix H itself, which keeps Claim 3.5's proof valid
  verbatim but weakens the size bound |S(A,B)| <= 2^{k-1} to k!.
  We also compute rank_{F_2}(H) and check it against 2^{k-1};
* classical heuristics (nearest neighbour, directed 2-opt / Or-opt,
  simulated annealing, greedy edge insertion) as practice baselines;
* the exponent arithmetic: how large n must be before the paper's
  parameters t = (log N)^{1/18}, r = (log n)^{1/36} even leave 2.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict

INF = float("inf")


# ----------------------------------------------------------------------
# Instances
# ----------------------------------------------------------------------

def random_directed(n, rng, wmax=100, missing=0.0, symmetric=False):
    """Random directed weight matrix; INF = missing edge, diag INF."""
    w = [[INF] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if symmetric and j < i:
                w[i][j] = w[j][i]
                continue
            if rng.random() < missing:
                continue
            w[i][j] = rng.randint(1, wmax)
    return w


def euclidean(n, rng, scale=1000):
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    w = [[INF] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                w[i][j] = round(scale * math.dist(pts[i], pts[j]))
    return w


def planted(n, rng, wmax=100, plant_w=1):
    """Random weights with a planted cheap tour (permutation order)."""
    w = random_directed(n, rng, wmax=wmax)
    perm = list(range(n))
    rng.shuffle(perm)
    for a, b in zip(perm, perm[1:] + perm[:1]):
        w[a][b] = plant_w
    return w, perm


def tour_cost(w, tour):
    return sum(w[a][b] for a, b in zip(tour, tour[1:] + tour[:1]))


def all_tours(n):
    """All directed tours with vertex 0 fixed first: (n-1)! tours."""
    for rest in itertools.permutations(range(1, n)):
        yield (0,) + rest


# ----------------------------------------------------------------------
# Oracles: brute force and Held-Karp (Bellman / Held-Karp, O*(2^n))
# ----------------------------------------------------------------------

def brute_force(w):
    n = len(w)
    best, best_tour = INF, None
    for tour in all_tours(n):
        c = tour_cost(w, tour)
        if c < best:
            best, best_tour = c, tour
    return best, best_tour


def held_karp(w, count_ops=False):
    """Exact DP over subsets.  Returns (opt, tour[, states, transitions])."""
    n = len(w)
    if n == 1:
        return (0, (0,), 1, 0) if count_ops else (0, (0,))
    # dp[mask][j]: min cost of path 0 -> ... -> j visiting exactly mask
    size = 1 << n
    dp = [[INF] * n for _ in range(size)]
    par = [[-1] * n for _ in range(size)]
    dp[1][0] = 0
    states = transitions = 0
    for mask in range(size):
        if not mask & 1:
            continue
        for j in range(n):
            cur = dp[mask][j]
            if cur == INF:
                continue
            states += 1
            row = w[j]
            for k in range(n):
                if mask >> k & 1 or row[k] == INF:
                    continue
                transitions += 1
                nm = mask | (1 << k)
                if cur + row[k] < dp[nm][k]:
                    dp[nm][k] = cur + row[k]
                    par[nm][k] = j
    full = size - 1
    best, last = INF, -1
    for j in range(1, n):
        if dp[full][j] + w[j][0] < best:
            best, last = dp[full][j] + w[j][0], j
    if last < 0 or best == INF:
        return (INF, None, states, transitions) if count_ops else (INF, None)
    tour, mask, j = [], full, last
    while j != 0:
        tour.append(j)
        pj = par[mask][j]
        mask ^= 1 << j
        j = pj
    tour.append(0)
    tour.reverse()
    if count_ops:
        return best, tuple(tour), states, transitions
    return best, tuple(tour)


def count_optimal_tours(w):
    n = len(w)
    best = INF
    cnt = 0
    for tour in all_tours(n):
        c = tour_cost(w, tour)
        if c < best:
            best, cnt = c, 1
        elif c == best:
            cnt += 1
    return best, cnt


# ----------------------------------------------------------------------
# Section 2: bit revelation over a family F of {0,1}^N assignments
# ----------------------------------------------------------------------

def tour_family(w):
    """F = incidence vectors of all finite tours, variables = edges.

    Returns (F, weights, edges): F a list of frozensets of variable
    indices (sparse representation), weights per variable, edge list.
    """
    n = len(w)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j]
    idx = {e: k for k, e in enumerate(edges)}
    weights = [w[i][j] for (i, j) in edges]
    F = []
    for tour in all_tours(n):
        es = [(a, b) for a, b in zip(tour, tour[1:] + tour[:1])]
        if all(w[a][b] < INF for a, b in es):
            F.append(frozenset(idx[e] for e in es))
    return F, weights, edges


def prefix_weights(weights, ell):
    """w^(j) for j = 0..ell: first j bits (MSB first), zero padded."""
    out = []
    for j in range(ell + 1):
        shift = ell - j
        out.append([x >> shift for x in weights])
    return out


def family_weight(x, wj):
    return sum(wj[i] for i in x)


def bit_rounds(F, weights):
    """OPT_j, A_j (as index lists into F) for every round j.

    Weights must be non-negative integers; ell = bit length of max.
    A_j = {x in F : w^(j)(x) <= OPT_j + N} with N = number of variables
    (paper, Section 2).  Returns dict with ell, N, opts, approx (lists
    of indices), and the per-round weight lists of every x.
    """
    N = len(weights)
    W = max(weights) if weights else 0
    ell = max(1, W.bit_length())
    prefixes = prefix_weights(weights, ell)
    opts, approx, all_w = [], [], []
    for j in range(ell + 1):
        ws = [family_weight(x, prefixes[j]) for x in F]
        opt = min(ws) if ws else INF
        opts.append(opt)
        approx.append([i for i, v in enumerate(ws) if v <= opt + N])
        all_w.append(ws)
    return {"ell": ell, "N": N, "opts": opts, "approx": approx,
            "weights_by_round": all_w, "prefixes": prefixes}


def check_lemma_2_2(rounds):
    """Verify 2 OPT_j <= OPT_{j+1} <= 2 OPT_j + N and A_{j+1} <= A_j."""
    N, opts, approx = rounds["N"], rounds["opts"], rounds["approx"]
    ok_bounds = all(2 * opts[j] <= opts[j + 1] <= 2 * opts[j] + N
                    for j in range(len(opts) - 1))
    ok_nested = all(set(approx[j + 1]) <= set(approx[j])
                    for j in range(len(approx) - 1))
    return ok_bounds, ok_nested


def weight_window(rounds, j):
    """Weights w^(j+1)(x) for x in A_j: paper says they lie in
    [2 OPT_j, 2 OPT_j + 3N], so at most 3N+1 distinct values."""
    ws = rounds["weights_by_round"][j + 1]
    vals = [ws[i] for i in rounds["approx"][j]]
    return vals


# ----------------------------------------------------------------------
# Representations: k-fold sumsets and R_E(a, k)
# ----------------------------------------------------------------------

def vec_of(x, N):
    v = [0] * N
    for i in x:
        v[i] = 1
    return tuple(v)


def kfold_sumset(F, N, k):
    """kF as a set of tuples (coordinate-wise sums of k members)."""
    vecs = [vec_of(x, N) for x in F]
    cur = {tuple([0] * N)}
    for _ in range(k):
        cur = {tuple(a[i] + b[i] for i in range(N))
               for a in cur for b in vecs}
    return cur


def represented(a, F, N, k):
    """Indices i with F[i] in R_F(a, k): a - x in (k-1)F.

    Enumerates decompositions of a into k members of F by backtracking
    on the first positive coordinate (memoised); R_F(a, k) is exactly
    the set of members appearing in some decomposition.
    """
    by_elem = defaultdict(list)
    for idx, x in enumerate(F):
        for v in x:
            by_elem[v].append(idx)
    memo = {}
    empty_idx = next((i for i, x in enumerate(F) if not x), None)

    def solve(rest, depth):
        if depth == 0:
            return frozenset() if all(r == 0 for r in rest) else None
        if all(r == 0 for r in rest):
            # pad the remaining summands with the empty assignment
            return frozenset({empty_idx}) if empty_idx is not None else None
        key = (rest, depth)
        if key in memo:
            return memo[key]
        i = next((t for t, r in enumerate(rest) if r > 0), None)
        if i is None:
            memo[key] = None
            return None
        acc = None
        for idx in by_elem.get(i, ()):
            x = F[idx]
            if all(rest[v] >= 1 for v in x):
                nxt = list(rest)
                for v in x:
                    nxt[v] -= 1
                sub = solve(tuple(nxt), depth - 1)
                if sub is not None:
                    acc = (acc or frozenset()) | sub | {idx}
        memo[key] = acc
        return acc

    res = solve(tuple(a), k)
    return sorted(res) if res else []


def compress_greedy(target_idx, F, N, k, rng=None, max_cand=6000):
    """Greedy set cover: few a in kF_target representing all of target.

    target_idx indexes into F; candidate vectors are sums of k target
    members (the paper's A'_j subseteq K A_j), sampled when the full
    k-fold sumset is too large -- mirroring the randomized sampling in
    the paper's represent/compress (Lemmas 2.5-2.6).  Returns (chosen
    list of a vectors, coverage dict a -> represented target indices).
    """
    target = [F[i] for i in target_idx]
    if len(target) ** k <= max_cand:
        cand = kfold_sumset(target, N, k)
    else:
        rng = rng or random.Random(0)
        vecs = [vec_of(x, N) for x in target]
        cand = set()
        # sums anchored at each target member plus random partners,
        # so every target member is representable by construction
        for v in vecs:
            for _ in range(max(1, max_cand // max(1, len(vecs)))):
                a = list(v)
                for _ in range(k - 1):
                    u = rng.choice(vecs)
                    for i in range(N):
                        a[i] += u[i]
                cand.add(tuple(a))
    target_set = set(target_idx)
    cover = {}
    for a in cand:
        rep = [i for i in represented(a, F, N, k)
               if i in target_set]
        if rep:
            cover[a] = rep
    uncovered = set(target_idx)
    chosen = []
    while uncovered:
        best_a = max(cover, key=lambda a: len(set(cover[a]) & uncovered))
        gain = set(cover[best_a]) & uncovered
        if not gain:
            break
        chosen.append(best_a)
        uncovered -= gain
    return chosen, cover


def lemma_2_3_slack(a, F, N, k, wj, opt_j):
    """Max over x in R_F(a,k) of w^(j)(x) - OPT_j; paper bounds by KN
    whenever w^(j)(a) <= K(OPT_j + N)."""
    rep = represented(a, F, N, k)
    if not rep:
        return None, 0
    return max(family_weight(F[i], wj) - opt_j for i in rep), len(rep)


# ----------------------------------------------------------------------
# Algorithm 1 end-to-end with exact oracles
# ----------------------------------------------------------------------

def algorithm1_exact(F, weights, K=4, max_cand=6000):
    """Simulate Algorithm 1: each round, for each representing vector a,
    binary/linear search r in [0, N] with an exact 'sat' oracle
    (existence of represented x with w^(j+1)(x) <= 2 OPT_j + r), then
    compress A_{j+1}.  Counts decision calls: paper uses <= N+1 tests
    per vector.  Returns OPT_ell and per-round diagnostics.
    """
    N = len(weights)
    rounds = bit_rounds(F, weights)
    ell, opts = rounds["ell"], rounds["opts"]
    prefixes = rounds["prefixes"]
    # A'_0 = {star}: represents all of F.
    reps = None  # None encodes star
    log = []
    opt_prime = 0
    total_calls = 0
    for j in range(ell):
        w_next = prefixes[j + 1]
        # represented sets for this round
        if reps is None:
            rep_sets = [list(range(len(F)))]
        else:
            rep_sets = [represented(a, F, N, K) for a in reps]
        best_r = None
        calls = 0
        for rep in rep_sets:
            # linear search r = 0..N exactly as Line 4 (min feasible r)
            ws = [family_weight(F[i], w_next) for i in rep]
            r_a = None
            for r in range(N + 1):
                calls += 1
                if any(v <= 2 * opt_prime + r for v in ws):
                    r_a = r
                    break
            if r_a is not None and (best_r is None or r_a < best_r):
                best_r = r_a
        total_calls += calls
        opt_prime = 2 * opt_prime + best_r
        entry = {"round": j + 1, "opt_prime": opt_prime,
                 "opt_true": opts[j + 1], "vectors": len(rep_sets),
                 "calls": calls, "approx_size": len(rounds["approx"][j + 1])}
        log.append(entry)
        if j < ell - 1:
            chosen, _ = compress_greedy(rounds["approx"][j + 1], F, N, K, max_cand=max_cand)
            reps = chosen
            entry["compressed_to"] = len(chosen)
    return opt_prime, log, total_calls


# ----------------------------------------------------------------------
# Section 3: linkage family S(A, B) with F_2 independence
# ----------------------------------------------------------------------

def perfect_matchings(X, Y):
    """All perfect matchings between lists X, Y as frozenset of pairs."""
    return [frozenset(zip(X, perm)) for perm in itertools.permutations(Y)]


def compatible(P, M):
    """P union M (multigraph) is a single cycle on X union Y."""
    adj = defaultdict(list)
    for a, b in list(P) + list(M):
        adj[a].append(b)
        adj[b].append(a)
    verts = list(adj)
    seen, stack = set(), [verts[0]]
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        stack.extend(adj[v])
    return len(seen) == len(verts)


def connectivity_matrix(k):
    """H[P][M] for X = {0..k-1}, Y = {k..2k-1}; rows/cols matchings."""
    X, Y = list(range(k)), list(range(k, 2 * k))
    ms = perfect_matchings(X, Y)
    H = [[1 if compatible(P, M) else 0 for M in ms] for P in ms]
    return ms, H


def gf2_rank(rows):
    rows = [row[:] for row in rows if any(row)]
    if not rows:
        return 0
    rank, col = 0, 0
    ncols = len(rows[0])
    while col < ncols and rank < len(rows):
        piv = next((r for r in range(rank, len(rows)) if rows[r][col]), None)
        if piv is None:
            col += 1
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r][col]:
                rows[r] = [a ^ b for a, b in zip(rows[r], rows[rank])]
        rank += 1
        col += 1
    return rank


def linkage_matching(S):
    """Endpoint matching M_S of a linkage S (set of directed edges).

    Returns frozenset of (start, end) path endpoint pairs, or None if S
    is not a linkage (degree > 1 or a directed cycle)."""
    out_e, in_e = {}, {}
    for u, v in S:
        if u in out_e or v in in_e:
            return None
        out_e[u], in_e[v] = v, u
    starts = [u for u in out_e if u not in in_e]
    pairs = []
    visited = set()
    for s in starts:
        v = s
        while v in out_e:
            visited.add(v)
            v = out_e[v]
        visited.add(v)
        pairs.append((s, v))
    if len(visited) != len(set(out_e) | set(in_e)):
        return None  # a directed cycle component exists
    return frozenset(pairs)


def linkage_family(w, max_j=None):
    """Compute S(A, B) for all |A| = |B| = j <= max_j exactly as in
    Section 3, with a_{M_S} := row of H indexed by M_S (see module
    docstring).  Candidates processed in increasing w(S); keep S iff
    its vector is F_2-independent of those kept so far for (A, B).

    Returns (S_by_pair, all_S): dict (A,B) -> list of edge frozensets,
    and the union as a set.
    """
    n = len(w)
    if max_j is None:
        max_j = n - 1
    edges = [(i, j) for i in range(n) for j in range(n)
             if i != j and w[i][j] < INF]
    # candidates grouped by (A, B): all linkages with tails A, heads B
    cand = defaultdict(list)
    for j in range(1, max_j + 1):
        for S in itertools.combinations(edges, j):
            A = frozenset(u for u, _ in S)
            B = frozenset(v for _, v in S)
            if len(A) != j or len(B) != j:
                continue
            if A == B:
                continue  # paper: S(A, A) = empty for A nonempty
            M = linkage_matching(frozenset(S))
            if M is None:
                continue
            cand[(A, B)].append(frozenset(S))
    S_by_pair = {(frozenset(), frozenset()): [frozenset()]}
    # process by increasing j so deletion condition (5) can be checked
    for j in range(1, max_j + 1):
        for (A, B), lst in list(cand.items()):
            if len(A) != j:
                continue
            X = sorted(A - B)
            Y = sorted(B - A)
            k = len(X)
            ms = perfect_matchings(X, Y) if k else [frozenset()]
            ms_index = {m: i for i, m in enumerate(ms)}
            # H rows for this (X, Y)
            rows = {}
            for P in ms:
                rows[P] = [1 if compatible(P, M) else 0 for M in ms]
            good = []
            for S in lst:
                # condition (5): every one-edge deletion in S(A\{u}, B\{v})
                ok = True
                for (u, v) in S:
                    sub = S - {(u, v)}
                    key = (A - {u}, B - {v})
                    if sub not in S_by_pair.get(key, []):
                        ok = False
                        break
                if ok:
                    good.append(S)
            good.sort(key=lambda S: sum(w[u][v] for u, v in S))
            kept, kept_rows = [], []
            for S in good:
                M = linkage_matching(S)
                row = rows[M]
                if gf2_rank(kept_rows + [row]) > gf2_rank(kept_rows):
                    kept.append(S)
                    kept_rows.append(row)
            S_by_pair[(A, B)] = kept
    all_S = set()
    for lst in S_by_pair.values():
        all_S.update(lst)
    return S_by_pair, all_S


# ----------------------------------------------------------------------
# Heuristic baselines
# ----------------------------------------------------------------------

def nearest_neighbour(w, start=0):
    n = len(w)
    tour, seen = [start], {start}
    while len(tour) < n:
        nxt = min((w[tour[-1]][j], j) for j in range(n) if j not in seen)[1]
        tour.append(nxt)
        seen.add(nxt)
    return tour


def two_opt_directed(w, tour):
    """Directed 2-opt: reversing a segment flips its internal edges."""
    n = len(w)
    tour = list(tour)
    improved = True
    while improved:
        improved = False
        base = tour_cost(w, tour)
        for i in range(n):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                cand = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
                if tour_cost(w, cand) < base:
                    tour, improved = cand, True
                    break
            if improved:
                break
    return tour


def or_opt(w, tour, max_seg=3):
    n = len(w)
    tour = list(tour)
    improved = True
    while improved:
        improved = False
        base = tour_cost(w, tour)
        for seg_len in range(1, max_seg + 1):
            for i in range(n):
                seg = [tour[(i + t) % n] for t in range(seg_len)]
                rest = [v for v in tour if v not in seg]
                for pos in range(len(rest) + 1):
                    cand = rest[:pos] + seg + rest[pos:]
                    if cand[0] != 0:
                        k = cand.index(0)
                        cand = cand[k:] + cand[:k]
                    if tour_cost(w, cand) < base:
                        tour, improved = cand, True
                        break
                if improved:
                    break
            if improved:
                break
    return tour


def greedy_edges(w):
    """Cheapest-edge insertion avoiding degree > 1 and subtours."""
    n = len(w)
    edges = sorted((w[i][j], i, j) for i in range(n) for j in range(n)
                   if i != j and w[i][j] < INF)
    out_e, in_e = {}, {}
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    chosen = []
    for c, i, j in edges:
        if i in out_e or j in in_e:
            continue
        if find(i) == find(j) and len(chosen) < n - 1:
            continue
        out_e[i], in_e[j] = j, i
        parent[find(i)] = find(j)
        chosen.append((i, j))
        if len(chosen) == n:
            break
    tour, v = [0], out_e[0]
    while v != 0:
        tour.append(v)
        v = out_e[v]
    return tour


def simulated_annealing(w, rng, steps=20000, t0=None):
    n = len(w)
    tour = nearest_neighbour(w)
    cur = tour_cost(w, tour)
    best, best_cost = tour[:], cur
    if t0 is None:
        t0 = max(1.0, cur / n)
    for s in range(steps):
        temp = t0 * (1 - s / steps) + 1e-9
        i, j = sorted(rng.sample(range(1, n), 2))
        cand = tour[:]
        if rng.random() < 0.5:
            cand[i], cand[j] = cand[j], cand[i]
        else:
            cand[i:j + 1] = cand[i:j + 1][::-1]
        c = tour_cost(w, cand)
        if c <= cur or rng.random() < math.exp(-(c - cur) / temp):
            tour, cur = cand, c
            if c < best_cost:
                best, best_cost = cand[:], c
    return best


# ----------------------------------------------------------------------
# Exponent arithmetic of the paper's bounds
# ----------------------------------------------------------------------

def paper_params(n=None, log2n=None):
    """t, K, r and the exponent of Theorem 1.2 at size n (log base 2).

    Pass log2n directly for astronomically large n."""
    if log2n is None:
        if n is None or n < 16:
            return None
        lg = math.log2(n)
    else:
        lg = float(log2n)
    t = max(2, math.ceil(lg ** (1 / 18)))
    r = max(2, math.floor(lg ** (1 / 36)))
    ratio = math.log2(lg) / lg ** (1 / 36)
    return {"log2n": lg, "t": t, "K": t * t, "r": r,
            "exponent": (2.0 ** lg) * ratio if lg < 1000 else INF,
            "exponent_over_n": ratio}


def n_for_log_power(power, value):
    """Smallest n with (log2 n)^{1/power} >= value, i.e. n = 2^{value^power}."""
    return 2.0 ** (value ** power)
