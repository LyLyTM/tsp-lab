"""Benchmarks for tsp-lab: 15 tables probing the mechanisms of
arXiv:2612.27184 at toy scale.  Run: python3 benchmarks/bench_tsp.py
"""

import itertools
import math
import random
import statistics
import time

from tsp_lab.core import (
    INF, algorithm1_exact, bit_rounds, brute_force, check_lemma_2_2,
    compress_greedy, connectivity_matrix, count_optimal_tours, euclidean,
    family_weight, gf2_rank, greedy_edges, held_karp, lemma_2_3_slack,
    linkage_family, nearest_neighbour, or_opt, paper_params, planted,
    random_directed, represented, simulated_annealing, tour_cost,
    tour_family, two_opt_directed, weight_window,
)


def table(title):
    print(f"\n=== {title} ===")


def main():
    rng = random.Random(20261219)
    t_start = time.time()

    # 1. Oracle agreement + Held-Karp operation counts vs n^2 2^n
    table("1. Held-Karp vs brute force; states/transitions vs n^2 2^n")
    print(f"{'n':>3} {'agree':>10} {'states':>9} {'trans':>10} "
          f"{'n^2 2^n':>10} {'trans/(n^2 2^n)':>15}")
    for n in range(5, 15):
        agree = trials = 0
        states = trans = 0
        for _ in range(30 if n <= 9 else 6):
            w = random_directed(n, rng, wmax=100)
            opt, _, st, tr = held_karp(w, count_ops=True)
            states, trans = st, tr
            if n <= 9:
                trials += 1
                agree += opt == brute_force(w)[0]
        bound = n * n * 2 ** n
        print(f"{n:>3} {agree:>4}/{trials:<5} {states:>9} {trans:>10} "
              f"{bound:>10} {trans / bound:>15.3f}")

    # 2. Held-Karp wall time scaling (the 2^n wall)
    table("2. Held-Karp wall time (mean of 3), fitted base per vertex")
    prev = None
    for n in range(10, 19, 2):
        ts = []
        for _ in range(3):
            w = random_directed(n, rng, wmax=100)
            t0 = time.time()
            held_karp(w)
            ts.append(time.time() - t0)
        med = statistics.median(ts)
        base = (med / prev) ** 0.5 if prev else float("nan")
        print(f"n={n:>2}  {med * 1000:9.1f} ms   growth/vertex x{base:.2f}")
        prev = med

    # 3. Bit-revelation rounds on the tour family
    table("3. Bit rounds (n=7 tours, N=42 vars, weights < 256): "
          "|A_j|/|F|, slack usage (OPT_{j+1}-2OPT_j)/N")
    for trial in range(3):
        w = random_directed(7, rng, wmax=255)
        F, weights, _ = tour_family(w)
        rounds = bit_rounds(F, weights)
        ok = check_lemma_2_2(rounds)
        frac = [len(a) / len(F) for a in rounds["approx"]]
        slack = [(rounds["opts"][j + 1] - 2 * rounds["opts"][j])
                 / rounds["N"] for j in range(rounds["ell"])]
        print(f"trial {trial}: lemma2.2={ok} |F|={len(F)}")
        print("  |A_j|/|F| =", " ".join(f"{x:.3f}" for x in frac))
        print("  slack/N   =", " ".join(f"{x:.3f}" for x in slack))

    # 4. Weight window: distinct values vs 3N+1 cap and full range
    table("4. Distinct w^(j+1) values on A_j vs cap 3N+1 (n=7, 5 trials)")
    for j in range(8):
        distinct, full = [], []
        for _ in range(5):
            w = random_directed(7, rng, wmax=255)
            F, weights, _ = tour_family(w)
            rounds = bit_rounds(F, weights)
            distinct.append(len(set(weight_window(rounds, j))))
            full.append(len(set(rounds["weights_by_round"][j + 1])))
        print(f"round {j}->j+1: distinct on A_j mean "
              f"{statistics.mean(distinct):6.1f} (cap {3 * 42 + 1}), "
              f"on all F mean {statistics.mean(full):6.1f}")

    # 5. Compression: |A_j| -> #representing vectors for K = 2, 4, 6
    table("5. Greedy compression of A_j (n=6 tours, N=30, |F|=120)")
    w = random_directed(6, rng, wmax=255)
    F, weights, _ = tour_family(w)
    rounds = bit_rounds(F, weights)
    for j in (3, 4, 5, 6):
        target = rounds["approx"][j]
        row = []
        for K in (2, 4, 6):
            chosen, cover = compress_greedy(target, F, 30, K,
                                            max_cand=3000)
            per = statistics.mean(len(cover[a]) for a in chosen)
            row.append(f"K={K}: {len(chosen)} vec, {per:.1f} rep/vec")
        print(f"j={j} |A_j|={len(target):>4}  " + " | ".join(row))

    # 6. Lemma 2.3 actual slack vs KN bound
    table("6. Lemma 2.3: max represented slack vs KN (n=6, K=4)")
    for j in (4, 5, 6):
        target = rounds["approx"][j]
        chosen, _ = compress_greedy(target, F, 30, 4, max_cand=3000)
        wj = rounds["prefixes"][j]
        slacks = [lemma_2_3_slack(a, F, 30, 4, wj, rounds["opts"][j])[0]
                  for a in chosen]
        slacks = [s for s in slacks if s is not None]
        print(f"j={j}: max slack {max(slacks):>4}  KN={4 * 30}  "
              f"ratio {max(slacks) / 120:.3f}  (mean {statistics.mean(slacks):.1f})")

    # 7. Algorithm 1 end-to-end, decision-call count
    table("7. Algorithm 1 exact-oracle simulation (n=6 tours, K=4)")
    for trial in range(2):
        w = random_directed(6, rng, wmax=255)
        F6, weights6, _ = tour_family(w)
        opt, log, calls = algorithm1_exact(F6, weights6, K=4,
                                           max_cand=2500)
        vecs = [e["vectors"] for e in log]
        print(f"trial {trial}: OPT={opt} (true {held_karp(w)[0]}) "
              f"calls={calls} vectors/round={vecs} "
              f"calls/vector/round<={max(e['calls'] / e['vectors'] for e in log):.1f} (cap N+1=31)")

    # 8. Algorithm 1 on a non-TSP weighted CSP (assignment family)
    table("8. Algorithm 1 on assignment CSP (K_{5,5} matchings, N=25)")
    m = 5
    weights_a = [rng.randint(0, 255) for _ in range(m * m)]
    Fa = [frozenset(i * m + p[i] for i in range(m))
          for p in itertools.permutations(range(m))]
    opt, log, calls = algorithm1_exact(Fa, weights_a, K=4, max_cand=2500)
    true_opt = min(family_weight(x, weights_a) for x in Fa)
    print(f"|F|={len(Fa)} OPT={opt} true={true_opt} calls={calls} "
          f"vectors/round={[e['vectors'] for e in log]}")

    # 9. Rank of connectivity matrix H vs 2^{k-1} and k!
    table("9. rank_F2(H) vs Theorem 3.3 dimension 2^{k-1} vs k!")
    for k in range(1, 7):
        ms, H = connectivity_matrix(k)
        print(f"k={k}: matchings={len(ms):>5} rank={gf2_rank(H):>3} "
              f"2^(k-1)={2 ** (k - 1):>3} k!={math.factorial(k):>5}")

    # 10. Linkage family S: sizes, Claim 3.5, per-pair bound
    table("10. Linkage family S(A,B) (Section 3), Claim 3.5 check")
    for n in (5, 6):
        w = random_directed(n, rng, wmax=50)
        t0 = time.time()
        S_by_pair, all_S = linkage_family(w)
        opt, tour = held_karp(w)
        te = [(a, b) for a, b in zip(tour, tour[1:] + tour[:1])]
        missing = sum(1 for r in range(n)
                       for sub in itertools.combinations(te, r)
                       if frozenset(sub) not in all_S)
        by_j = {}
        max_pair = {}
        for (A, B), lst in S_by_pair.items():
            by_j[len(A)] = by_j.get(len(A), 0) + len(lst)
            max_pair[len(A)] = max(max_pair.get(len(A), 0), len(lst))
        print(f"n={n}: |S|={len(all_S)} by_j={dict(sorted(by_j.items()))} "
              f"max|S(A,B)| by j={dict(sorted(max_pair.items()))} "
              f"missing opt subsets={missing} ({time.time() - t0:.1f}s)")

    # 11. Sparsification counting bound |S_{<=ell}| < d^ell
    table("11. |S_{<=ell}| vs d^ell bound, ell=floor(n/r), "
          "d=36 ceil(n/ell)^2 (Lemma 3.1 proof)")
    for n, r in ((6, 2), (7, 2), (7, 3)):
        w = random_directed(n, rng, wmax=50)
        _, all_S = linkage_family(w)
        ell = n // r
        d = 36 * math.ceil(n / ell) ** 2
        cnt = sum(1 for S in all_S if len(S) <= ell)
        print(f"n={n} r={r} ell={ell} d={d}: |S_<=ell|={cnt} "
              f"d^ell={d ** ell} ratio={cnt / d ** ell:.2e} "
              f"edges/instance<=2*ell*d={2 * ell * d} (vs n^2={n * n})")

    # 12. Heuristic gaps vs OPT, three instance families
    table("12. Heuristic gap vs OPT (n=12, 20 trials each, mean/max %)")
    fams = {
        "asymmetric": lambda: random_directed(12, rng, wmax=100),
        "euclidean": lambda: euclidean(12, rng),
        "planted": lambda: planted(12, rng, wmax=100)[0],
    }
    for name, gen in fams.items():
        gaps = {k: [] for k in ("NN", "greedy", "2opt", "oropt", "SA")}
        for _ in range(20):
            w = gen()
            opt, _ = held_karp(w)
            tours = {
                "NN": nearest_neighbour(w),
                "greedy": greedy_edges(w),
                "2opt": two_opt_directed(w, nearest_neighbour(w)),
                "oropt": or_opt(w, two_opt_directed(w, nearest_neighbour(w))),
                "SA": simulated_annealing(w, rng, steps=6000),
            }
            for k, t in tours.items():
                gaps[k].append(100 * (tour_cost(w, t) - opt) / opt)
        print(name + ": " + " | ".join(
            f"{k} {statistics.mean(v):.1f}/{max(v):.1f}"
            for k, v in gaps.items()))

    # 13. Heuristics at larger n (no OPT): cost relative to best found
    table("13. Larger n: cost / best-of-all (euclidean, 5 trials)")
    for n in (30, 60, 100):
        rel = {k: [] for k in ("NN", "2opt", "oropt", "SA")}
        for _ in range(5):
            w = euclidean(n, rng)
            tours = {
                "NN": nearest_neighbour(w),
                "2opt": two_opt_directed(w, nearest_neighbour(w)),
                "SA": simulated_annealing(w, rng, steps=20000),
            }
            tours["oropt"] = or_opt(w, tours["2opt"]) if n <= 60 else tours["2opt"]
            costs = {k: tour_cost(w, t) for k, t in tours.items()}
            best = min(costs.values())
            for k, c in costs.items():
                rel[k].append(c / best)
        print(f"n={n}: " + " | ".join(
            f"{k} {statistics.mean(v):.3f}" for k, v in rel.items()))

    # 14. Exponent arithmetic: when does 2^{o(n)} beat 2^n?
    table("14. Theorem 1.2 exponent/n = loglog n/(log n)^{1/36}; "
          "t=(log N)^{1/18}, r=(log n)^{1/36}")
    for lg in (10, 20, 36, 100, 1000, 2 ** 18, 2 ** 36, 2 ** 180,
               2 ** 360, 2 ** 720):
        p = paper_params(log2n=lg)
        print(f"log2 n={lg:>12.4g}  t={p['t']} K={p['K']} r={p['r']}  "
              f"exponent/n={p['exponent_over_n']:.3f}")
    print("t leaves 2 when log2 N > 2^18 = 262144; "
          "r leaves 2 when log2 n > 2^36 ~ 6.9e10")

    # 15. Sparse / missing edges: feasibility and tour count
    table("15. Missing edges: P(no tour), #tours, Held-Karp states")
    for n, miss in ((8, 0.3), (8, 0.5), (10, 0.5), (10, 0.7)):
        infeasible = tours_found = states = 0
        trials = 40
        for _ in range(trials):
            w = random_directed(n, rng, wmax=100, missing=miss)
            opt, _, st, _ = held_karp(w, count_ops=True)
            states += st
            if opt == INF:
                infeasible += 1
            F, _, _ = tour_family(w) if n <= 8 else (None, None, None)
            if F is not None:
                tours_found += len(F)
        msg = (f"n={n} missing={miss}: infeasible {infeasible}/{trials}, "
               f"mean states {states / trials:.0f}")
        if n <= 8:
            msg += f", mean #tours {tours_found / trials:.1f} of {math.factorial(n - 1)}"
        print(msg)

    print(f"\ntotal benchmark time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
