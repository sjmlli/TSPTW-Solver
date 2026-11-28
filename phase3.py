"""
phase3.py - Phase 3 (Mandatory - 50 Points): Local Search & Simulated Annealing
===============================================================================
Objective:
    Take a feasible initial tour (e.g., from Phase 2) and minimize total tour distance
    using neighborhood operators (2-Opt, Swap, Relocate) and Simulated Annealing
    while strictly preserving time-window feasibility at every accepted move.

Acceptance Criteria:
    - Zero degradation in Failure Rate compared to Phase 2.
    - At least 10% - 15% reduction in average tour length compared to Phase 2 initial tours.
    - Average Gap to LKH3 reduced below 10%.
"""

import time
import math
import random
import argparse
from typing import List, Tuple
from utils import (
    TSPTWInstance,
    load_dataset,
    is_feasible,
    compute_tour_cost,
    evaluate_solver_on_dataset,
    DEFAULT_TIME_LIMIT,
)
from phase2 import solve_csp_backtracking


# =============================================================================
# Neighborhood Operators (Must keep depot 0 fixed at tour[0] and tour[-1])
# =============================================================================

def apply_relocate(tour: List[int], i: int, j: int) -> List[int]:
    """
    Relocate (Or-Opt-1) Move:
    Removes customer at index `i` (1 <= i <= n) and inserts it at index `j` (1 <= j <= n).
    """
    new_tour = tour[:]
    node = new_tour.pop(i)
    new_tour.insert(j, node)
    return new_tour


def apply_swap(tour: List[int], i: int, j: int) -> List[int]:
    """
    Swap Move:
    Exchanges the customers at positions `i` and `j` (1 <= i < j <= n).
    """
    new_tour = tour[:]
    new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
    return new_tour


def apply_2opt(tour: List[int], i: int, j: int) -> List[int]:
    """
    2-Opt Move:
    Reverses the sub-segment tour[i : j + 1] (1 <= i < j <= n).
    Note: In TSPTW, reversing long segments often violates time windows; in your
    neighbor generator, consider restricting (j - i) to small windows (e.g., <= 5)
    for higher feasibility acceptance rates!
    """
    return tour[:i] + tour[i : j + 1][::-1] + tour[j + 1 :]


def generate_random_neighbor(tour: List[int], rng: random.Random) -> List[int]:
    """
    Randomly samples a neighbor tour using one of {Relocate, Swap, 2-Opt}.
    """
    n_len = len(tour)
    if n_len <= 3:
        return tour[:]
    op = rng.choice(["relocate", "swap", "2opt"])
    if op == "relocate":
        i = rng.randint(1, n_len - 2)
        j = rng.randint(1, n_len - 2)
        while i == j:
            j = rng.randint(1, n_len - 2)
        return apply_relocate(tour, i, j)
    elif op == "swap":
        i, j = sorted(rng.sample(range(1, n_len - 1), 2))
        return apply_swap(tour, i, j)
    else:
        i = rng.randint(1, n_len - 3)
        max_j = min(n_len - 2, i + 5)
        j = i + 1 if max_j <= i else rng.randint(i + 1, max_j)
        return apply_2opt(tour, i, j)


# =============================================================================
# Metaheuristic Search Engines: Hill Climbing & Simulated Annealing
# =============================================================================

def hill_climbing(
    instance: TSPTWInstance,
    initial_tour: List[int],
    time_limit: float,
    rng: random.Random,
    track_history: bool = False,
) -> Tuple[List[int], List[Tuple[float, float]]]:
    """
    First-Improvement / Stochastic Hill Climbing:
    Repeatedly samples neighbors and accepts moves ONLY if:
      1. `is_feasible(instance, candidate)` is True, AND
      2. `new_cost < current_cost`.

    Returns:
        (best_tour, history) where history is a list of (elapsed_time, best_cost) tuples.
    """
    start_time = time.process_time()
    best_tour = initial_tour[:]
    _, best_cost = is_feasible(instance, best_tour)
    history = [(0.0, best_cost)] if track_history else []
    step = 0

    while time.process_time() - start_time < time_limit:
        candidate = generate_random_neighbor(best_tour, rng)
        valid, cand_cost = is_feasible(instance, candidate)
        if valid and cand_cost < best_cost:
            best_tour = candidate
            best_cost = cand_cost
            if track_history:
                history.append((time.process_time() - start_time, best_cost))
        step += 1
        if track_history and step % 500 == 0:
            history.append((time.process_time() - start_time, best_cost))

    return best_tour, history


def simulated_annealing(
    instance: TSPTWInstance,
    initial_tour: List[int],
    time_limit: float,
    rng: random.Random,
    t_init: float = 50.0,
    alpha: float = 0.995,
    t_min: float = 0.01,
    track_history: bool = False,
) -> Tuple[List[int], List[Tuple[float, float]]]:
    """
    Simulated Annealing (SA) with Metropolis Acceptance Criterion:
      1. Generate a candidate neighbor tour.
      2. Verify feasibility via `is_feasible(instance, candidate)`. If infeasible, reject immediately.
      3. Let delta = new_cost - current_cost.
         - If delta < 0: accept unconditionally.
         - If delta >= 0: accept with probability P = exp(-delta / T).
      4. Update best_tour whenever current_cost < best_cost.
      5. Cool temperature T = max(t_min, T * alpha) periodically until `time_limit` expires.

    Returns:
        (best_tour, history) where history is a list of (elapsed_time, best_cost) tuples.
    """
    start_time = time.process_time()
    current_tour = initial_tour[:]
    best_tour = initial_tour[:]
    _, current_cost = is_feasible(instance, current_tour)
    best_cost = current_cost
    history = [(0.0, best_cost)] if track_history else []
    T = t_init
    step = 0

    while time.process_time() - start_time < time_limit:
        candidate = generate_random_neighbor(current_tour, rng)
        valid, cand_cost = is_feasible(instance, candidate)
        if valid:
            delta = cand_cost - current_cost
            if delta < 0 or rng.random() < math.exp(-delta / T):
                current_tour = candidate
                current_cost = cand_cost
                if current_cost < best_cost:
                    best_tour = current_tour[:]
                    best_cost = current_cost
                    if track_history:
                        history.append((time.process_time() - start_time, best_cost))
        step += 1
        if step % 25 == 0:
            T = max(t_min, T * alpha)
            if T <= t_min + 1e-9:
                T = t_init * 0.25
        if track_history and step % 500 == 0:
            history.append((time.process_time() - start_time, best_cost))

    return best_tour, history


def plot_convergence(
    instance: TSPTWInstance,
    time_limit: float = DEFAULT_TIME_LIMIT,
    seed: int = 42,
    save_path: str = "phase3_convergence.png",
) -> None:
    """
    Helper utility for Phase 3 report deliverable:
    Runs Hill Climbing and Simulated Annealing on a single instance with `track_history=True`
    and saves a convergence curve comparing tour length over CPU time.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    init_tour = solve_csp_backtracking(instance, time_limit=time_limit * 0.75, use_fc=True, use_mrv=True)
    valid, init_cost = is_feasible(instance, init_tour)
    if not valid:
        print(f"[Plot] Could not find initial feasible tour for {instance.name} within {time_limit * 0.75:.2f}s.")
        print("[Plot] Tip: Try running with a larger --time_limit (e.g., --time_limit 5.0).")
        return

    budget = max(0.25, time_limit * 0.25)
    _, hc_hist = hill_climbing(instance, init_tour, budget, random.Random(seed), track_history=True)
    _, sa_hist = simulated_annealing(instance, init_tour, budget, random.Random(seed), track_history=True)

    plt.figure(figsize=(8, 4.5))
    if hc_hist:
        plt.plot([t for t, _ in hc_hist], [c for _, c in hc_hist], label="Hill Climbing", linewidth=2)
    if sa_hist:
        plt.plot([t for t, _ in sa_hist], [c for _, c in sa_hist], label="Simulated Annealing", linewidth=2)
    if instance.lkh3_best:
        plt.axhline(instance.lkh3_best, color="green", linestyle="--", label=f"LKH3 Reference ({instance.lkh3_best:.1f})")
    plt.title(f"Phase 3 Convergence Curve on {instance.name} (Init Cost = {init_cost:.1f})")
    plt.xlabel("CPU Time (s)")
    plt.ylabel("Best Feasible Tour Distance")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[Plot] Saved convergence curve to '{save_path}'.")


def solve_phase3(
    instance: TSPTWInstance,
    time_limit: float = DEFAULT_TIME_LIMIT,
    seed: int = 42,
    method: str = "sa",
) -> List[int]:
    """
    End-to-end Phase 3 Pipeline:
      1. Allocate up to 75% of `time_limit` to Phase 2 CSP solver to find an initial
         feasible tour (it exits immediately once a tour is found, leaving remaining
         time for local search).
      2. If a feasible tour is found, spend the remaining CPU budget optimizing it
         with Simulated Annealing (`method="sa"`) or Hill Climbing (`method="hc"`).
    """
    start_t = time.process_time()
    rng = random.Random(seed)

    # Step 1: Obtain initial feasible tour from Phase 2
    csp_budget = time_limit * 0.75
    init_tour = solve_csp_backtracking(instance, time_limit=csp_budget, use_fc=True, use_mrv=True)
    valid, _ = is_feasible(instance, init_tour)
    if not valid:
        return []

    # Step 2: Optimize tour using remaining CPU time
    remaining_budget = max(0.05, time_limit - (time.process_time() - start_t))
    if method == "hc":
        best_tour, _ = hill_climbing(instance, init_tour, remaining_budget, rng)
    else:
        best_tour, _ = simulated_annealing(instance, init_tour, remaining_budget, rng)

    return best_tour
def main():
    parser = argparse.ArgumentParser(description="Phase 3: Local Search & Simulated Annealing")
    parser.add_argument("--data_dir", type=str, default="data", help="Root directory of datasets")
    parser.add_argument("--time_limit", type=float, default=DEFAULT_TIME_LIMIT, help="Total CPU time per instance")
    parser.add_argument("--method", type=str, default="sa", choices=["hc", "sa"], help="Local search engine")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--plot", action="store_true", help="Save a sample convergence plot (phase3_convergence.png)")
    args = parser.parse_args()

    for split in ["050_medium", "050_hard"]:
        dataset_path = f"{args.data_dir}/{split}"
        instances = load_dataset(dataset_path)
        metrics = evaluate_solver_on_dataset(
            solve_phase3,
            instances,
            time_limit=args.time_limit,
            seed=args.seed,
            method=args.method,
        )
        print(f"=== Phase 3 ({args.method.upper()}) Results on {split} ===")
        print(f"  Feasible Tours : {metrics['feasible_count']}/{metrics['total_instances']}")
        print(f"  Failure Rate   : {metrics['failure_rate']:.2f}%")
        print(f"  Average Cost   : {metrics['avg_cost']}")
        print(f"  Gap to LKH3    : {metrics['avg_gap']}%")
        print(f"  Avg CPU Time   : {metrics['avg_time']:.4f}s\n")

    if args.plot:
        med_instances = load_dataset(f"{args.data_dir}/050_medium")
        if med_instances:
            plot_convergence(med_instances[0], time_limit=args.time_limit, seed=args.seed)


if __name__ == "__main__":
    main()
