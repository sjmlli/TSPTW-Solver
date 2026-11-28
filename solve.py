"""
solve.py - Phase 4 (Optional Bonus - 25 Points): Final Competitive Solver
=========================================================================
Objective:
    Design a high-performance hybrid solver combining advanced ideas from recent
    literature (e.g., Adaptive Large Neighborhood Search (ALNS), Beam Search, or
    Proactive Infeasibility Prevention / multi-step look-ahead masking inspired by
    PIP - Bi et al., NeurIPS 2024) to achieve near-zero Failure Rate and minimal
    Gap to LKH3.

Note:
    This file exposes the standardized `solve(instance, time_limit, seed)` entry point
    used by `ablation.py` and the class Leaderboard evaluator.
"""

import time
import random
from typing import List
from utils import TSPTWInstance, is_feasible, DEFAULT_TIME_LIMIT
from phase2 import solve_csp_backtracking
from phase3 import simulated_annealing


def ruin_and_recreate_lns(
    instance: TSPTWInstance,
    tour: List[int],
    destroy_size: int,
    rng: random.Random,
) -> List[int]:
    """
    Large Neighborhood Search (LNS) Ruin-and-Recreate Operator:
      1. Destroy: Remove `destroy_size` customers from `tour` (e.g., randomly or
         correlated/worst-cost customers).
      2. Repair: Re-insert removed customers one by one into the position that
         minimizes insertion cost while preserving time-window feasibility (e.g.,
         Regret-2 or Greedy Best Insertion).

    Returns:
        A repaired feasible tour if successful, otherwise the original `tour`.
    """
    n_len = len(tour)
    if n_len <= 3:
        return tour[:]

    remove_size = min(destroy_size, n_len - 2)
    indices = sorted(rng.sample(range(1, n_len - 1), remove_size), reverse=True)
    partial = tour[:]
    removed = [partial.pop(idx) for idx in indices]

    tw = instance.time_windows
    dist = instance.dist_matrix
    # Re-insert tighter time-window customers first for higher feasibility
    removed.sort(key=lambda node: tw[node][1] - tw[node][0])

    for node in removed:
        best_cost = float("inf")
        best_pos = -1
        m = len(partial)
        # Precompute prefix times and distances along `partial`
        prefix_time = [0.0] * m
        prefix_dist = [0.0] * m
        t_curr = tw[0][0]
        d_curr = 0.0
        for idx in range(m - 1):
            u, v = partial[idx], partial[idx + 1]
            tr = dist[u][v]
            d_curr += tr
            arr = t_curr + tr
            l_v = tw[v][0]
            t_curr = l_v if l_v > arr else arr
            prefix_time[idx + 1] = t_curr
            prefix_dist[idx + 1] = d_curr

        l_node, u_node = tw[node]
        for pos in range(1, m):
            prev_u = partial[pos - 1]
            tr_in = dist[prev_u][node]
            arr_node = prefix_time[pos - 1] + tr_in
            if arr_node > u_node + 1e-6:
                continue
            t_sim = l_node if l_node > arr_node else arr_node
            d_sim = prefix_dist[pos - 1] + tr_in

            # Simulate from `node` -> partial[pos] -> ... -> 0
            tr_out = dist[node][partial[pos]]
            d_sim += tr_out
            arr_next = t_sim + tr_out
            l_next, u_next = tw[partial[pos]]
            if arr_next > u_next + 1e-6:
                continue
            t_sim = l_next if l_next > arr_next else arr_next

            feasible_tail = True
            for k in range(pos, m - 1):
                u, v = partial[k], partial[k + 1]
                tr = dist[u][v]
                d_sim += tr
                arr = t_sim + tr
                l_v, u_v = tw[v]
                if arr > u_v + 1e-6:
                    feasible_tail = False
                    break
                t_sim = l_v if l_v > arr else arr

            if feasible_tail and d_sim < best_cost:
                best_cost = d_sim
                best_pos = pos

        if best_pos == -1:
            return tour[:]
        partial.insert(best_pos, node)

    valid, _ = is_feasible(instance, partial)
    return partial if valid else tour[:]


def solve(
    instance: TSPTWInstance,
    time_limit: float = DEFAULT_TIME_LIMIT,
    seed: int = 42,
    use_fc: bool = True,
    use_mrv: bool = True,
    use_ls: bool = True,
    use_lns: bool = True,
) -> List[int]:
    """
    Final Hybrid TSPTW Solver Entry Point.

    Parameters `use_fc`, `use_mrv`, `use_ls`, and `use_lns` allow systematic
    component toggling during the Phase 4 Ablation Study (`ablation.py`).
    IMPORTANT: Even if you upgrade the constructive phase (e.g., Beam Search or
    PIP look-ahead), make sure it still honors `use_fc` and `use_mrv` so that
    `ablation.py` accurately measures each component's contribution!

    Args:
        instance: TSPTWInstance object.
        time_limit: Fixed CPU budget in seconds.
        seed: Random seed for reproducibility across multi-seed evaluation.
        use_fc: Enable Forward Checking in the constructive CSP phase.
        use_mrv: Enable MRV/Slack heuristic in the constructive CSP phase.
        use_ls: Enable Simulated Annealing / Local Search refinement.
        use_lns: Enable Large Neighborhood Search (or advanced Phase 4 component).

    Returns:
        Best feasible tour [0, ..., 0] found within `time_limit`, or [] on failure.
    """
    start_t = time.process_time()
    rng = random.Random(seed)

    import math
    from phase3 import generate_random_neighbor

    csp_budget = time_limit * 0.75 if (use_ls or use_lns) else time_limit
    tour = solve_csp_backtracking(
        instance,
        time_limit=csp_budget,
        use_fc=use_fc,
        use_mrv=use_mrv,
    )
    valid, best_cost = is_feasible(instance, tour)
    if not valid:
        return []

    if not use_ls and not use_lns:
        return tour

    remaining = max(0.05, time_limit - (time.process_time() - start_t))
    if use_ls and not use_lns:
        tour, _ = simulated_annealing(instance, tour, remaining, rng)
        return tour

    best_tour = tour[:]
    curr_tour = best_tour[:]
    curr_cost = best_cost
    T = 40.0
    alpha = 0.995
    t_min = 0.01
    step = 0
    stagnant = 0

    while time.process_time() - start_t < time_limit:
        if use_ls and use_lns:
            do_lns = (stagnant >= 40) or (step % 25 == 0 and step > 0)
        else:
            do_lns = True

        if not do_lns:
            cand = generate_random_neighbor(curr_tour, rng)
            v, c = is_feasible(instance, cand)
            if v:
                d = c - curr_cost
                if d < 0 or rng.random() < math.exp(-d / T):
                    curr_tour = cand
                    curr_cost = c
                    if curr_cost < best_cost - 1e-6:
                        best_tour = curr_tour[:]
                        best_cost = curr_cost
                        stagnant = 0
                    else:
                        stagnant += 1
                else:
                    stagnant += 1
            else:
                stagnant += 1

            if step % 25 == 0:
                T = max(t_min, T * alpha)
                if T <= t_min + 1e-9:
                    T = 10.0
        else:
            destroy_k = rng.randint(2, 5)
            base_tour = best_tour if (step % 2 == 0) else curr_tour
            cand = ruin_and_recreate_lns(instance, base_tour, destroy_k, rng)
            v, c = is_feasible(instance, cand)
            if v:
                d = c - curr_cost
                if d < 0 or rng.random() < math.exp(-d / T):
                    curr_tour = cand
                    curr_cost = c
                if c < best_cost - 1e-6:
                    best_tour = cand[:]
                    best_cost = c
                    curr_tour = cand[:]
                    curr_cost = c
                    stagnant = 0
                else:
                    stagnant = 0
            else:
                stagnant = 0

        step += 1

    return best_tour
