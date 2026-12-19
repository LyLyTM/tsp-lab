import itertools
import math
import random
import unittest

from tsp_lab.core import (
    INF, algorithm1_exact, bit_rounds, brute_force, check_lemma_2_2,
    compress_greedy, connectivity_matrix, count_optimal_tours, euclidean,
    family_weight, gf2_rank, greedy_edges, held_karp, kfold_sumset,
    lemma_2_3_slack, linkage_family, linkage_matching, nearest_neighbour,
    or_opt, paper_params, planted, random_directed, represented,
    simulated_annealing, tour_cost, tour_family, two_opt_directed,
    vec_of, weight_window,
)


class TestOracles(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(42)

    def test_held_karp_matches_brute_force(self):
        for n in range(3, 9):
            for _ in range(15):
                w = random_directed(n, self.rng, wmax=60)
                self.assertEqual(brute_force(w)[0], held_karp(w)[0])

    def test_held_karp_tour_is_valid(self):
        w = random_directed(9, self.rng, wmax=60)
        opt, tour = held_karp(w)
        self.assertEqual(sorted(tour), list(range(9)))
        self.assertEqual(tour_cost(w, tour), opt)

    def test_missing_edges(self):
        w = random_directed(7, self.rng, wmax=60, missing=0.4)
        self.assertEqual(brute_force(w)[0], held_karp(w)[0])

    def test_no_tour(self):
        w = [[INF] * 4 for _ in range(4)]
        self.assertEqual(held_karp(w)[0], INF)
        self.assertIsNone(held_karp(w)[1])

    def test_negative_weights_shift(self):
        # paper: adding a constant to every edge changes nothing
        w = random_directed(7, self.rng, wmax=60)
        w2 = [[x - 100 if x < INF else INF for x in row] for row in w]
        self.assertEqual(held_karp(w)[0] - 700, held_karp(w2)[0])
        self.assertEqual(held_karp(w)[1], held_karp(w2)[1])

    def test_planted_optimum(self):
        w, perm = planted(9, self.rng, wmax=100, plant_w=1)
        self.assertEqual(held_karp(w)[0], 9)

    def test_symmetric(self):
        w = random_directed(8, self.rng, wmax=60, symmetric=True)
        opt, cnt = count_optimal_tours(w)
        self.assertEqual(opt, held_karp(w)[0])
        self.assertEqual(cnt % 2, 0)  # reverse tour pairs up


class TestBitRevelation(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(3)
        self.w = random_directed(6, self.rng, wmax=255)
        self.F, self.weights, _ = tour_family(self.w)
        self.rounds = bit_rounds(self.F, self.weights)

    def test_family_size(self):
        self.assertEqual(len(self.F), 120)       # (6-1)!
        self.assertEqual(len(self.weights), 30)  # N = n(n-1)

    def test_final_opt_is_tsp_opt(self):
        self.assertEqual(self.rounds["opts"][-1], held_karp(self.w)[0])
        self.assertEqual(self.rounds["opts"][0], 0)

    def test_lemma_2_2(self):
        ok_bounds, ok_nested = check_lemma_2_2(self.rounds)
        self.assertTrue(ok_bounds)
        self.assertTrue(ok_nested)

    def test_weight_window(self):
        N, opts = self.rounds["N"], self.rounds["opts"]
        for j in range(self.rounds["ell"]):
            vals = weight_window(self.rounds, j)
            self.assertTrue(all(2 * opts[j] <= v <= 2 * opts[j] + 3 * N
                                for v in vals))
            self.assertLessEqual(len(set(vals)), 3 * N + 1)

    def test_modulus_recovers_weight(self):
        # Lemma 2.4: P = 2KN + N + 1 makes w^(j+1)(x) - 2 OPT_j
        # recoverable from its residue for represented x.
        K, N = 4, self.rounds["N"]
        P = 2 * K * N + N + 1
        j = self.rounds["ell"] - 2
        opts = self.rounds["opts"]
        for i in self.rounds["approx"][j]:
            v = self.rounds["weights_by_round"][j + 1][i] - 2 * opts[j]
            self.assertEqual(v % P, v)  # 0 <= v < P, no wrap-around

    def test_approx_shrinks_to_optima(self):
        last = self.rounds["approx"][-1]
        opt, cnt = count_optimal_tours(self.w)
        self.assertGreaterEqual(len(last), cnt)


class TestRepresentation(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(5)
        self.w = random_directed(6, self.rng, wmax=255)
        self.F, self.weights, _ = tour_family(self.w)
        self.N = len(self.weights)

    def test_complement_example(self):
        # paper: if F is closed under complement, R_F(1, 2) = F
        N = 6
        F = [frozenset(s) for s in
             [set(c) for r in range(3) for c in itertools.combinations(range(N), r)]]
        F += [frozenset(set(range(N)) - set(x)) for x in list(F)]
        F = list(dict.fromkeys(F))
        rep = represented(tuple([1] * N), F, N, 2)
        self.assertEqual(len(rep), len(F))

    def test_represented_contains_summands(self):
        a = tuple(x + y for x, y in zip(vec_of(self.F[0], self.N),
                                        vec_of(self.F[1], self.N)))
        rep = represented(a, self.F, self.N, 2)
        self.assertIn(0, rep)
        self.assertIn(1, rep)

    def test_kfold_sumset_size(self):
        small = self.F[:8]
        s2 = kfold_sumset(small, self.N, 2)
        self.assertLessEqual(len(s2), 64)
        self.assertGreater(len(s2), 8)

    def test_compress_covers(self):
        rounds = bit_rounds(self.F, self.weights)
        target = rounds["approx"][5]
        chosen, cover = compress_greedy(target, self.F, self.N, 4,
                                        max_cand=2500)
        covered = set()
        for a in chosen:
            covered |= set(cover[a]) & set(target)
        self.assertEqual(covered, set(target))
        self.assertLess(len(chosen), len(target))

    def test_lemma_2_3_slack(self):
        rounds = bit_rounds(self.F, self.weights)
        j, K = 5, 4
        target = rounds["approx"][j]
        chosen, _ = compress_greedy(target, self.F, self.N, K,
                                    max_cand=2500)
        wj = rounds["prefixes"][j]
        for a in chosen:
            # a in K A_j implies w^(j)(a) <= K(OPT_j + N)
            wa = sum(wj[i] * a[i] for i in range(self.N))
            self.assertLessEqual(wa, K * (rounds["opts"][j] + self.N))
            slack, cnt = lemma_2_3_slack(a, self.F, self.N, K, wj,
                                         rounds["opts"][j])
            if cnt:
                self.assertLessEqual(slack, K * self.N)


class TestAlgorithm1(unittest.TestCase):
    def test_end_to_end_tours(self):
        rng = random.Random(11)
        for _ in range(2):
            w = random_directed(6, rng, wmax=255)
            F, weights, _ = tour_family(w)
            opt, log, calls = algorithm1_exact(F, weights, K=4,
                                               max_cand=2500)
            self.assertEqual(opt, held_karp(w)[0])
            for entry in log:
                self.assertEqual(entry["opt_prime"], entry["opt_true"])
                # at most N+1 decision calls per representing vector
                self.assertLessEqual(entry["calls"],
                                     entry["vectors"] * (len(weights) + 1))

    def test_end_to_end_assignment_family(self):
        # weighted CSP that is not TSP: perfect matchings in K_{5,5}
        rng = random.Random(13)
        m = 5
        weights = [rng.randint(0, 255) for _ in range(m * m)]
        F = []
        for perm in itertools.permutations(range(m)):
            F.append(frozenset(i * m + perm[i] for i in range(m)))
        opt, log, calls = algorithm1_exact(F, weights, K=4,
                                           max_cand=2500)
        true_opt = min(family_weight(x, weights) for x in F)
        self.assertEqual(opt, true_opt)


class TestLinkageFamily(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(17)

    def test_rank_connectivity_matrix(self):
        # Theorem 3.3 bound 2^{k-1} is exactly tight for k <= 6
        for k in range(1, 7):
            ms, H = connectivity_matrix(k)
            self.assertEqual(len(ms), math.factorial(k))
            self.assertEqual(gf2_rank(H), 2 ** (k - 1))

    def test_linkage_matching_rejects_cycle(self):
        self.assertIsNone(linkage_matching(frozenset({(0, 1), (1, 0)})))
        self.assertIsNone(linkage_matching(frozenset({(0, 1), (0, 2)})))
        m = linkage_matching(frozenset({(0, 1), (1, 2), (3, 4)}))
        self.assertEqual(m, frozenset({(0, 2), (3, 4)}))

    def test_claim_3_5_all_proper_subsets_survive(self):
        for n in (5, 6):
            w = random_directed(n, self.rng, wmax=50)
            _, all_S = linkage_family(w)
            opt, tour = held_karp(w)
            te = [(a, b) for a, b in zip(tour, tour[1:] + tour[:1])]
            for r in range(n):
                for sub in itertools.combinations(te, r):
                    self.assertIn(frozenset(sub), all_S)

    def test_downward_closed_and_size_bound(self):
        n = 6
        w = random_directed(n, self.rng, wmax=50)
        S_by_pair, all_S = linkage_family(w)
        for S in all_S:
            for e in S:
                self.assertIn(S - {e}, all_S)
        for (A, B), lst in S_by_pair.items():
            # paper eq. (6): |S(A,B)| <= 2^{|A|} with their vectors;
            # with H-rows the bound is rank(H) <= 2^{k-1}, k = |A\B|
            k = len(A - B)
            if k:
                self.assertLessEqual(len(lst), 2 ** (k - 1) if k > 1 else 1)


class TestHeuristics(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(19)

    def test_heuristics_valid_and_not_better_than_opt(self):
        w = random_directed(11, self.rng, wmax=100)
        opt, _ = held_karp(w)
        tours = [nearest_neighbour(w), greedy_edges(w),
                 two_opt_directed(w, nearest_neighbour(w)),
                 or_opt(w, nearest_neighbour(w)),
                 simulated_annealing(w, self.rng, steps=4000)]
        for t in tours:
            self.assertEqual(sorted(t), list(range(11)))
            self.assertGreaterEqual(tour_cost(w, t), opt)

    def test_two_opt_improves_euclidean(self):
        w = euclidean(25, self.rng)
        nn = tour_cost(w, nearest_neighbour(w))
        t2 = tour_cost(w, two_opt_directed(w, nearest_neighbour(w)))
        self.assertLessEqual(t2, nn)


class TestExponentArithmetic(unittest.TestCase):
    def test_params_stay_at_floor(self):
        # t = ceil((log N)^{1/18}) = 2 until log2 N > 2^18
        p = paper_params(2 ** 1000)
        self.assertEqual(p["t"], 2)
        self.assertEqual(p["K"], 4)
        self.assertEqual(p["r"], 2)

    def test_exponent_eventually_sublinear(self):
        # exponent/n = loglog n / (log n)^{1/36} -> 0, but slowly
        # log2 n itself must be doubly-exponentially large before
        # loglog n / (log n)^{1/36} drops below 1
        ratios = [paper_params(log2n=2.0 ** e)["exponent_over_n"]
                  for e in (360, 540, 720)]
        self.assertTrue(all(a > b for a, b in zip(ratios, ratios[1:])))
        self.assertLess(ratios[-1], 1.0)


if __name__ == "__main__":
    unittest.main()
