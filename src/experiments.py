from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_prep import build_queue_snapshot
from solvers import (
    CostWeights,
    MatchmakingProblem,
    SolverResult,
    solve_genetic_algorithm,
    solve_greedy_fifo,
    solve_hill_climbing,
    solve_simulated_annealing,
    teams_units_to_players,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
SAMPLES_OUT_DIR = OUTPUTS_DIR / "samples"


def load_pickled_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int, int], list[dict[str, Any]]]]:
    """Load preprocessed player pool, real match history, and queue instances"""
    with open(PROCESSED_DIR / "player_pool.pkl", "rb") as f:
        pool_df = pickle.load(f)
    with open(PROCESSED_DIR / "real_matches.pkl", "rb") as f:
        matches_df = pickle.load(f)
    with open(PROCESSED_DIR / "instances.pkl", "rb") as f:
        instances = pickle.load(f)
    return pool_df, matches_df, instances


def format_matchup_table(problem: MatchmakingProblem, result: SolverResult) -> pd.DataFrame:
    """Format formed matches into a readable DataFrame showing teams, MMRs, and regions"""
    teams_players = teams_units_to_players(problem, result.best_teams_units)
    rows: list[dict[str, Any]] = []
    for m in range(problem.n_matches):
        ta = teams_players[2 * m]
        tb = teams_players[2 * m + 1]
        mmr_a = [problem.players[p]["mmr"] for p in ta]
        mmr_b = [problem.players[p]["mmr"] for p in tb]
        all_mmr = mmr_a + mmr_b
        rows.append(
            {
                "match": m + 1,
                "team_a": ", ".join(
                    f"{problem.players[p]['name']}({int(problem.players[p]['mmr'])},{problem.players[p]['region']}"
                    + (f",{problem.players[p]['party_id']}" if problem.players[p]["party_id"] else "")
                    + ")"
                    for p in ta
                ),
                "team_b": ", ".join(
                    f"{problem.players[p]['name']}({int(problem.players[p]['mmr'])},{problem.players[p]['region']}"
                    + (f",{problem.players[p]['party_id']}" if problem.players[p]["party_id"] else "")
                    + ")"
                    for p in tb
                ),
                "avg_mmr_a": round(float(np.mean(mmr_a)), 1),
                "avg_mmr_b": round(float(np.mean(mmr_b)), 1),
                "mmr_gap": round(abs(float(np.mean(mmr_a)) - float(np.mean(mmr_b))), 1),
                "lobby_spread": round(max(all_mmr) - min(all_mmr), 1),
            }
        )
    return pd.DataFrame(rows)


def interpolate_history(history: list[tuple[int, float]], grid: np.ndarray) -> np.ndarray:
    if not history:
        return np.full_like(grid, np.nan, dtype=float)
    evals = np.array([h[0] for h in history], dtype=float)
    vals = np.array([h[1] for h in history], dtype=float)
    out = np.empty_like(grid, dtype=float)
    idx = 0
    for i, g in enumerate(grid):
        while idx + 1 < len(evals) and evals[idx + 1] <= g:
            idx += 1
        out[i] = vals[idx]
    return out


def run_experiment_1(
    instances: dict[tuple[str, int, int], list[dict[str, Any]]],
    eval_budget: int = 12000,
    modes: tuple[str, ...] = ("1v1", "2v2", "3v3"),
    sizes: tuple[int, ...] = (24, 60, 120),
    seeds: range = range(10),
) -> tuple[pd.DataFrame, dict[tuple[str, int, str], np.ndarray]]:
    """Run main benchmark across modes, queue sizes, and 10 seeds under fixed eval budget"""
    weights = CostWeights()
    records: list[dict[str, Any]] = []
    grid = np.linspace(100, eval_budget, 60, dtype=int)
    traces: dict[tuple[str, int, str], list[np.ndarray]] = {}

    for mode in modes:
        for n in sizes:
            for s in seeds:
                players = instances[(mode, n, s)]
                prob = MatchmakingProblem.from_players(players)

                r_greedy = solve_greedy_fifo(prob, weights)
                r_hc = solve_hill_climbing(prob, weights, eval_budget=eval_budget, seed=s)
                r_sa = solve_simulated_annealing(
                    prob, weights, eval_budget=eval_budget, t_initial=60.0, cooling_rate=0.985, seed=s
                )
                r_ga = solve_genetic_algorithm(
                    prob,
                    weights,
                    eval_budget=eval_budget,
                    pop_size=40,
                    crossover_rate=0.85,
                    mutation_rate=0.25,
                    seed=s,
                )

                for res in [r_greedy, r_hc, r_sa, r_ga]:
                    records.append(
                        {
                            "mode": mode,
                            "N": n,
                            "M": prob.n_matches,
                            "seed": s,
                            "algorithm": res.algorithm,
                            "evaluations": res.evaluations,
                            "wall_time_s": res.wall_time_s,
                            **res.metrics,
                        }
                    )
                    if res.algorithm != "Greedy_FIFO":
                        traces.setdefault((mode, n, res.algorithm), []).append(
                            interpolate_history(res.history, grid)
                        )
            print(f"[Exp1] Completed mode={mode}, N={n}")

    df = pd.DataFrame(records)
    avg_traces = {k: np.mean(v, axis=0) for k, v in traces.items()}
    return df, avg_traces


def run_experiment_2_sweeps(
    instances: dict[tuple[str, int, int], list[dict[str, Any]]],
    eval_budget: int = 12000,
    n_size: int = 60,
    seeds: range = range(5),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hyperparameter sensitivity sweeps for GA and SA across 1v1, 2v2, and 3v3"""
    weights = CostWeights()
    ga_rows: list[dict[str, Any]] = []
    sa_rows: list[dict[str, Any]] = []

    for mode in ["1v1", "2v2", "3v3"]:
        for s in seeds:
            prob = MatchmakingProblem.from_players(instances[(mode, n_size, s)])

            # GA sweep: pop_size x crossover_rate x mutation_rate
            for pop in [30, 60]:
                for pc in [0.7, 0.9]:
                    for pm in [0.10, 0.35]:
                        res = solve_genetic_algorithm(
                            prob,
                            weights,
                            eval_budget=eval_budget,
                            pop_size=pop,
                            crossover_rate=pc,
                            mutation_rate=pm,
                            seed=s,
                        )
                        ga_rows.append(
                            {
                                "mode": mode,
                                "N": n_size,
                                "seed": s,
                                "pop_size": pop,
                                "crossover_rate": pc,
                                "mutation_rate": pm,
                                **res.metrics,
                                "wall_time_s": res.wall_time_s,
                            }
                        )

            # SA sweep: t_initial x cooling_rate
            for t0 in [30.0, 80.0, 150.0]:
                for alpha in [0.95, 0.99]:
                    res = solve_simulated_annealing(
                        prob,
                        weights,
                        eval_budget=eval_budget,
                        t_initial=t0,
                        cooling_rate=alpha,
                        seed=s,
                    )
                    sa_rows.append(
                        {
                            "mode": mode,
                            "N": n_size,
                            "seed": s,
                            "t_initial": t0,
                            "cooling_rate": alpha,
                            **res.metrics,
                            "wall_time_s": res.wall_time_s,
                        }
                    )
        print(f"[Exp2] Completed sweeps for mode={mode}")

    return pd.DataFrame(ga_rows), pd.DataFrame(sa_rows)


def run_experiment_3_tradeoffs(
    pool_df: pd.DataFrame,
    instances: dict[tuple[str, int, int], list[dict[str, Any]]],
    eval_budget: int = 12000,
    n_size: int = 60,
    seeds: range = range(5),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment 3: (a) Party density impact in 2v2/3v3 and (b) Objective weight trade-offs"""
    # (a) Party density sweep
    party_rows: list[dict[str, Any]] = []
    weights = CostWeights()
    for mode in ["2v2", "3v3"]:
        for party_frac in [0.0, 0.25, 0.45]:
            for s in seeds:
                players = build_queue_snapshot(
                    pool_df, mode=mode, n_players=n_size, seed=5000 + 100 * s + int(party_frac * 100), party_frac=party_frac
                )
                prob = MatchmakingProblem.from_players(players)
                for fn, extra in [
                    (solve_greedy_fifo, {}),
                    (solve_hill_climbing, {"eval_budget": eval_budget, "seed": s}),
                    (solve_simulated_annealing, {"eval_budget": eval_budget, "seed": s}),
                    (solve_genetic_algorithm, {"eval_budget": eval_budget, "pop_size": 40, "seed": s}),
                ]:
                    res = fn(prob, weights, **extra) if extra else fn(prob, weights)
                    party_rows.append(
                        {
                            "mode": mode,
                            "party_frac": party_frac,
                            "seed": s,
                            "algorithm": res.algorithm,
                            "evaluations": res.evaluations,
                            **res.metrics,
                        }
                    )

    # (b) Objective weight presets on 2v2 and 3v3
    presets = {
        "Balanced": CostWeights(w_gap=1.0, w_spread=0.5, w_ping=1.0, w_style=20.0, w_wait=0.25),
        "Skill_First": CostWeights(w_gap=2.5, w_spread=1.2, w_ping=0.2, w_style=5.0, w_wait=0.05),
        "Network_First": CostWeights(w_gap=0.4, w_spread=0.2, w_ping=3.0, w_style=5.0, w_wait=0.10),
        "Fast_Queue_Wait": CostWeights(w_gap=0.4, w_spread=0.2, w_ping=0.4, w_style=5.0, w_wait=1.5),
    }
    weight_rows: list[dict[str, Any]] = []
    for mode in ["2v2", "3v3"]:
        for pname, w in presets.items():
            for s in seeds:
                prob = MatchmakingProblem.from_players(instances[(mode, n_size, s)])
                res_sa = solve_simulated_annealing(prob, w, eval_budget=eval_budget, seed=s)
                res_ga = solve_genetic_algorithm(prob, w, eval_budget=eval_budget, pop_size=40, seed=s)
                for res in [res_sa, res_ga]:
                    weight_rows.append(
                        {
                            "mode": mode,
                            "preset": pname,
                            "seed": s,
                            "algorithm": res.algorithm,
                            **res.metrics,
                        }
                    )

    print("[Exp3] Completed party density & weight trade-off experiments")
    return pd.DataFrame(party_rows), pd.DataFrame(weight_rows)


def generate_plots(
    pool_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    exp1_df: pd.DataFrame,
    avg_traces: dict[tuple[str, int, str], np.ndarray],
    ga_sweep: pd.DataFrame,
    sa_sweep: pd.DataFrame,
    party_df: pd.DataFrame,
    weight_df: pd.DataFrame,
    eval_budget: int = 12000,
) -> None:
    """Create and save publication-ready figures into outputs/figures/"""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Real Data EDA: Player MMR distribution & Real Match Gap vs Close Game rate
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for mode, color in [("1v1", "#1f77b4"), ("2v2", "#ff7f0e"), ("3v3", "#2ca02c")]:
        sub = pool_df[pool_df["mode"] == mode]["mmr"]
        axes[0].hist(sub, bins=18, alpha=0.45, label=f"{mode} (n={len(sub)})", color=color)
    axes[0].set_title("Real Rocket League Player MMR Distribution")
    axes[0].set_xlabel("Approximate MMR (from Ballchasing Rank Tier/Div)")
    axes[0].set_ylabel("Players")
    axes[0].legend()

    matches_df = matches_df.copy()
    bins = [0, 30, 80, 1000]
    labels = ["Tight\n(<=30)", "Moderate\n(30-80)", "Wide\n(>80)"]
    matches_df["spread_bin"] = pd.cut(matches_df["lobby_spread"], bins=bins, labels=labels, include_lowest=True)
    counts = matches_df.groupby("spread_bin", observed=False)["replay_id"].count()
    pcts = counts / len(matches_df) * 100.0
    bars = axes[1].bar(pcts.index.astype(str), pcts.values, color=["#2ca02c", "#ff7f0e", "#d62728"])
    for bar, cnt in zip(bars, counts.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"n={cnt}", ha="center", fontsize=9)
    axes[1].set_title("Lobby MMR Spread in Real Ballchasing Replays")
    axes[1].set_ylabel("Share of Real Matches (%)")
    axes[1].set_ylim(0, 90)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_real_data_eda.png", dpi=180)
    plt.close(fig)

    # 2. Exp 1 Main Benchmark: Cost across modes & queue sizes
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=False)
    algos = ["Greedy_FIFO", "Hill_Climbing", "Simulated_Annealing", "Genetic_Algorithm"]
    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"]
    for ax, mode in zip(axes, ["1v1", "2v2", "3v3"]):
        sub = exp1_df[exp1_df["mode"] == mode]
        piv = sub.groupby(["N", "algorithm"])["cost"].mean().unstack("algorithm")[algos]
        x = np.arange(len(piv.index))
        w = 0.19
        for i, (alg, col) in enumerate(zip(algos, colors)):
            ax.bar(x + (i - 1.5) * w, piv[alg].values, width=w, label=alg.replace("_", " "), color=col)
        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in piv.index])
        ax.set_title(f"Mode: {mode}")
        ax.set_ylabel("Mean Objective Cost (Lower = Better)")
        if mode == "1v1":
            ax.legend(fontsize=8)
    fig.suptitle("Experiment 1: Total Matchmaking Cost across Algorithms, Modes, and Queue Sizes", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_exp1_cost_benchmark.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Convergence curves for N=60 across 1v1, 2v2, 3v3
    grid = np.linspace(100, eval_budget, 60, dtype=int)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for ax, mode in zip(axes, ["1v1", "2v2", "3v3"]):
        greedy_mean = exp1_df[(exp1_df["mode"] == mode) & (exp1_df["N"] == 60) & (exp1_df["algorithm"] == "Greedy_FIFO")]["cost"].mean()
        ax.axhline(greedy_mean, linestyle="--", color="#7f7f7f", label="Greedy FIFO")
        for alg, col in [("Hill_Climbing", "#1f77b4"), ("Simulated_Annealing", "#ff7f0e"), ("Genetic_Algorithm", "#2ca02c")]:
            ax.plot(grid, avg_traces[(mode, 60, alg)], label=alg.replace("_", " "), color=col, linewidth=2)
        ax.set_title(f"Convergence (N=60, {mode})")
        ax.set_xlabel("Objective Evaluations")
        ax.set_ylabel("Best Cost")
        if mode == "1v1":
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_convergence_N60.png", dpi=180)
    plt.close(fig)

    # 4. Exp 2 Hyperparameter Sensitivity (GA & SA across modes)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ga_grp = ga_sweep.groupby(["mode", "crossover_rate", "mutation_rate"])["cost"].mean().reset_index()
    ga_grp["cfg"] = ga_grp.apply(lambda r: f"Pc={r['crossover_rate']}, Pm={r['mutation_rate']}", axis=1)
    piv_ga = ga_grp.pivot(index="cfg", columns="mode", values="cost")[["1v1", "2v2", "3v3"]]
    piv_ga.plot(kind="bar", ax=axes[0])
    axes[0].set_title("GA Hyperparameter Sensitivity (N=60)")
    axes[0].set_ylabel("Mean Cost")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)

    sa_grp = sa_sweep.groupby(["mode", "t_initial", "cooling_rate"])["cost"].mean().reset_index()
    sa_grp["cfg"] = sa_grp.apply(lambda r: f"T0={int(r['t_initial'])}, a={r['cooling_rate']}", axis=1)
    piv_sa = sa_grp.pivot(index="cfg", columns="mode", values="cost")[["1v1", "2v2", "3v3"]]
    piv_sa.plot(kind="bar", ax=axes[1])
    axes[1].set_title("SA Hyperparameter Sensitivity (N=60)")
    axes[1].set_ylabel("Mean Cost")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_exp2_hyperparameters.png", dpi=180)
    plt.close(fig)

    # 5. Exp 3: Party Density & Objective Weight Trade-offs
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    p_sub = party_df[party_df["mode"] == "3v3"].groupby(["party_frac", "algorithm"])["cost"].mean().unstack("algorithm")[algos]
    p_sub.plot(kind="bar", ax=axes[0], color=colors)
    axes[0].set_title("3v3 Cost vs. Party/Duo Density (N=60)")
    axes[0].set_xlabel("Fraction of Players in Duos")
    axes[0].set_ylabel("Mean Cost")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(fontsize=8)

    w_sub = weight_df[(weight_df["mode"] == "2v2") & (weight_df["algorithm"] == "Simulated_Annealing")]
    w_grp = w_sub.groupby("preset")[["mean_mmr_gap", "mean_ping_ms", "mean_wait_spread"]].mean()
    offsets = {
        "Skill_First": (0.6, 0.3),
        "Balanced": (0.6, 0.3),
        "Network_First": (0.6, 0.3),
        "Fast_Queue_Wait": (-6.8, -1.2),
    }
    for preset, row in w_grp.iterrows():
        axes[1].scatter(row["mean_mmr_gap"], row["mean_ping_ms"], s=110, label=preset)
        dx, dy = offsets.get(str(preset), (0.5, 0.4))
        axes[1].annotate(str(preset), (row["mean_mmr_gap"] + dx, row["mean_ping_ms"] + dy), fontsize=8.5)
    axes[1].set_xlim(w_grp["mean_mmr_gap"].min() - 2.5, w_grp["mean_mmr_gap"].max() + 4.0)
    axes[1].set_ylim(w_grp["mean_ping_ms"].min() - 2.0, w_grp["mean_ping_ms"].max() + 2.5)
    axes[1].set_title("Objective Trade-off: MMR Gap vs. Cross-Region Ping (2v2 SA)")
    axes[1].set_xlabel("Mean Team MMR Gap (Lower = Fairer)")
    axes[1].set_ylabel("Mean Ping Penalty ms (Lower = Better Network)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_exp3_party_and_tradeoffs.png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_OUT_DIR.mkdir(parents=True, exist_ok=True)

    pool_df, matches_df, instances = load_pickled_data()
    eval_budget = 15000

    exp1_df, avg_traces = run_experiment_1(instances, eval_budget=eval_budget)
    ga_sweep, sa_sweep = run_experiment_2_sweeps(instances, eval_budget=eval_budget)
    party_df, weight_df = run_experiment_3_tradeoffs(pool_df, instances, eval_budget=eval_budget)

    exp1_df.to_csv(OUTPUTS_DIR / "exp1_benchmark.csv", index=False)
    ga_sweep.to_csv(OUTPUTS_DIR / "exp2_ga_sweep.csv", index=False)
    sa_sweep.to_csv(OUTPUTS_DIR / "exp2_sa_sweep.csv", index=False)
    party_df.to_csv(OUTPUTS_DIR / "exp3_party_density.csv", index=False)
    weight_df.to_csv(OUTPUTS_DIR / "exp3_weight_presets.csv", index=False)

    # Save readable sample matchmaking outputs for Drive submission
    for mode in ["1v1", "2v2", "3v3"]:
        prob = MatchmakingProblem.from_players(instances[(mode, 24, 0)])
        res_g = solve_greedy_fifo(prob)
        res_sa = solve_simulated_annealing(prob, eval_budget=eval_budget, seed=0)
        res_ga = solve_genetic_algorithm(prob, eval_budget=eval_budget, pop_size=60, seed=0)
        format_matchup_table(prob, res_g).to_csv(SAMPLES_OUT_DIR / f"sample_{mode}_N24_greedy.csv", index=False)
        format_matchup_table(prob, res_sa).to_csv(SAMPLES_OUT_DIR / f"sample_{mode}_N24_sa.csv", index=False)
        format_matchup_table(prob, res_ga).to_csv(SAMPLES_OUT_DIR / f"sample_{mode}_N24_ga.csv", index=False)
        with open(SAMPLES_OUT_DIR / f"sample_{mode}_N24_summary.json", "w") as f:
            json.dump(
                {
                    "mode": mode,
                    "N": 24,
                    "greedy": res_g.metrics,
                    "sa": res_sa.metrics,
                    "ga": res_ga.metrics,
                },
                f,
                indent=2,
            )

    generate_plots(pool_df, matches_df, exp1_df, avg_traces, ga_sweep, sa_sweep, party_df, weight_df, eval_budget)
    print("\nAll experiments, CSVs, sample outputs, and figures saved to:", OUTPUTS_DIR)


if __name__ == "__main__":
    main()
