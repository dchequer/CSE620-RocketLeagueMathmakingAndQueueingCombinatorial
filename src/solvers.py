"""Combinatorial optimization solvers for 1v1 / 2v2 / 3v3 matchmaking

Implements:
  1. Greedy / FIFO Queue Baseline
  2. Hill Climbing with Random Restarts
  3. Simulated Annealing (geometric cooling)
  4. Genetic Algorithm (unit permutation + duo-safe decoder, OX crossover, elitism)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Region latency penalty matrix (ms added above same-region baseline).
ALL_REGIONS = ["USC", "USE", "USW", "EU", "SAM", "OCE", "ME", "ASC", "ASM", "JPN", "IND", "SAF", "OTHER"]
REG_TO_IDX = {r: i for i, r in enumerate(ALL_REGIONS)}

STYLE_LIST = ["Striker", "Playmaker", "Anchor"]
STYLE_TO_IDX = {s: i for i, s in enumerate(STYLE_LIST)}


def _build_latency_matrix() -> list[list[float]]:
    """Construct approximate extra inter-region ping (ms) relative to same-region (0 ms)"""
    n = len(ALL_REGIONS)
    mat = [[130.0] * n for _ in range(n)]
    for i in range(n):
        mat[i][i] = 0.0

    def set_sym(a: str, b: str, val: float) -> None:
        ia, ib = REG_TO_IDX[a], REG_TO_IDX[b]
        mat[ia][ib] = val
        mat[ib][ia] = val

    # North America internal
    set_sym("USE", "USC", 25.0)
    set_sym("USC", "USW", 30.0)
    set_sym("USE", "USW", 55.0)
    # Transatlantic & Americas
    set_sym("USE", "EU", 80.0)
    set_sym("USC", "EU", 100.0)
    set_sym("USW", "EU", 125.0)
    set_sym("USE", "SAM", 95.0)
    set_sym("USC", "SAM", 110.0)
    set_sym("USW", "SAM", 120.0)
    # Europe <-> Middle East / Africa
    set_sym("EU", "ME", 65.0)
    set_sym("EU", "SAF", 140.0)
    # Asia-Pacific cluster
    for r1 in ["ASC", "ASM", "JPN", "IND"]:
        for r2 in ["ASC", "ASM", "JPN", "IND"]:
            if r1 != r2:
                set_sym(r1, r2, 45.0)
        set_sym(r1, "OCE", 95.0)
        set_sym(r1, "USW", 115.0)
    return mat


LATENCY_MATRIX = _build_latency_matrix()


@dataclass(frozen=True)
class CostWeights:
    """Weights for the five components of the matchmaking cost function"""
    
    w_gap: float = 1.0
    w_spread: float = 0.5
    w_ping: float = 1.0
    w_style: float = 20.0
    w_wait: float = 0.25


@dataclass
class Unit:
    """A unit is either a solo player or a duo party, pre-indexed for fast evaluation"""
    
    unit_id: int
    player_indices: tuple[int, ...]
    size: int
    avg_mmr: float
    max_wait: float


@dataclass
class MatchmakingProblem:
    """A matchmaking problem instance, preprocessed for fast evaluation and search"""
    
    players: list[dict[str, Any]]
    mode: str
    team_size: int
    n_players: int
    n_matches: int
    n_teams: int
    mmrs: list[float]
    reg_indices: list[int]
    style_indices: list[int]
    waits: list[float]
    units: list[Unit]
    duo_units: list[Unit]
    solo_units: list[Unit]

    @classmethod
    def from_players(cls, players: list[dict[str, Any]]) -> MatchmakingProblem:
        n_players = len(players)
        team_size = int(players[0]["team_size"])
        mode = str(players[0]["mode"])
        if n_players % (2 * team_size) != 0:
            raise ValueError(f"N={n_players} not divisible by 2*team_size={2*team_size}")
        n_matches = n_players // (2 * team_size)
        n_teams = 2 * n_matches

        mmrs = [float(p["mmr"]) for p in players]
        reg_indices = [REG_TO_IDX.get(str(p["region"]), REG_TO_IDX["OTHER"]) for p in players]
        style_indices = [STYLE_TO_IDX.get(str(p.get("playstyle", "Playmaker")), 1) for p in players]
        waits = [float(p["wait_time"]) for p in players]

        party_groups: dict[str, list[int]] = {}
        units: list[Unit] = []
        for idx, p in enumerate(players):
            pid = p.get("party_id")
            if pid is None:
                units.append(
                    Unit(
                        unit_id=len(units),
                        player_indices=(idx,),
                        size=1,
                        avg_mmr=mmrs[idx],
                        max_wait=waits[idx],
                    )
                )
            else:
                party_groups.setdefault(str(pid), []).append(idx)

        for pid, idxs in party_groups.items():
            if len(idxs) > team_size:
                raise ValueError(f"Party {pid} has size {len(idxs)} > team_size {team_size}")
            t_idxs = tuple(idxs)
            units.append(
                Unit(
                    unit_id=len(units),
                    player_indices=t_idxs,
                    size=len(t_idxs),
                    avg_mmr=sum(mmrs[i] for i in t_idxs) / len(t_idxs),
                    max_wait=max(waits[i] for i in t_idxs),
                )
            )

        units = [
            Unit(i, u.player_indices, u.size, u.avg_mmr, u.max_wait)
            for i, u in enumerate(units)
        ]
        duo_units = [u for u in units if u.size == 2]
        solo_units = [u for u in units if u.size == 1]

        return cls(
            players=players,
            mode=mode,
            team_size=team_size,
            n_players=n_players,
            n_matches=n_matches,
            n_teams=n_teams,
            mmrs=mmrs,
            reg_indices=reg_indices,
            style_indices=style_indices,
            waits=waits,
            units=units,
            duo_units=duo_units,
            solo_units=solo_units,
        )


def decode_unit_permutation(problem: MatchmakingProblem, perm: list[int]) -> list[list[int]]:
    """Decode a unit permutation into a feasible team assignment, preserving duos and parties"""
    k = problem.team_size
    n_teams = problem.n_teams
    teams_units: list[list[int]] = [[] for _ in range(n_teams)]
    free = [k] * n_teams
    has_duo = [False] * n_teams
    unplaced_duos = len(problem.duo_units)
    teams_space_2 = n_teams if k >= 2 else 0

    for uid in perm:
        u = problem.units[uid]
        if u.size == 2:
            placed = False
            for t in range(n_teams):
                if not has_duo[t] and free[t] >= 2:
                    teams_units[t].append(uid)
                    free[t] -= 2
                    has_duo[t] = True
                    unplaced_duos -= 1
                    teams_space_2 -= 1
                    placed = True
                    break
            if not placed:
                raise RuntimeError("Decoder failed to place duo unit")
        else:
            placed = False
            for t in range(n_teams):
                if free[t] == 0:
                    continue
                # Check if placing a solo in team t would break remaining duo capacity
                would_drop_space_2 = (not has_duo[t]) and (free[t] == 2)
                if would_drop_space_2 and (teams_space_2 - 1 < unplaced_duos):
                    continue
                teams_units[t].append(uid)
                if would_drop_space_2:
                    teams_space_2 -= 1
                free[t] -= 1
                placed = True
                break
            if not placed:
                raise RuntimeError("Decoder failed to place solo unit")
    return teams_units


def teams_units_to_players(problem: MatchmakingProblem, teams_units: list[list[int]]) -> list[list[int]]:
    """Expand team unit IDs into player index lists"""
    out: list[list[int]] = []
    for t_units in teams_units:
        plist: list[int] = []
        for uid in t_units:
            plist.extend(problem.units[uid].player_indices)
        out.append(plist)
    return out


def verify_solution(problem: MatchmakingProblem, teams_players: list[list[int]]) -> None:
    """Assert partition completeness, team sizes, and 100% duo/party integrity"""
    assert len(teams_players) == problem.n_teams
    seen: list[int] = []
    player_to_team: dict[int, int] = {}
    for t_idx, plist in enumerate(teams_players):
        assert len(plist) == problem.team_size, f"Team {t_idx} size {len(plist)} != {problem.team_size}"
        for p in plist:
            seen.append(p)
            player_to_team[p] = t_idx
    assert sorted(seen) == list(range(problem.n_players)), "Partition missing or duplicating players"
    for u in problem.duo_units:
        t0 = player_to_team[u.player_indices[0]]
        for p in u.player_indices[1:]:
            assert player_to_team[p] == t0, "Duo split across teams!"


def _evaluate_with_match_costs(
    problem: MatchmakingProblem,
    teams_units: list[list[int]],
    weights: CostWeights,
) -> tuple[float, dict[str, float], list[float]]:
    """Compute weighted matchmaking cost, detailed metrics, and per-match costs"""
    mmrs = problem.mmrs
    regs = problem.reg_indices
    styles = problem.style_indices
    waits = problem.waits
    k = problem.team_size
    m_count = problem.n_matches

    total_gap = 0.0
    total_spread = 0.0
    total_ping = 0.0
    total_style_pen = 0.0
    total_wait_spread = 0.0
    per_match_costs: list[float] = []

    for m in range(m_count):
        t_a_units = teams_units[2 * m]
        t_b_units = teams_units[2 * m + 1]

        team_a = [p for uid in t_a_units for p in problem.units[uid].player_indices]
        team_b = [p for uid in t_b_units for p in problem.units[uid].player_indices]
        lobby = team_a + team_b

        # 1. Team MMR gap
        avg_a = sum(mmrs[p] for p in team_a) / k
        avg_b = sum(mmrs[p] for p in team_b) / k
        gap = abs(avg_a - avg_b)

        # 2. Lobby MMR spread
        l_mmrs = [mmrs[p] for p in lobby]
        spread = max(l_mmrs) - min(l_mmrs)

        # 3. Optimal host server region latency penalty
        l_regs = [regs[p] for p in lobby]
        unique_regs = set(l_regs)
        if len(unique_regs) == 1:
            ping = 0.0
        else:
            best_ping = min(
                sum(LATENCY_MATRIX[r][host] for r in l_regs) for host in unique_regs
            )
            ping = best_ping / (2 * k)

        # 4. Playstyle diversity penalty (for 2v2 and 3v3)
        if k >= 2:
            s_a = len({styles[p] for p in team_a})
            s_b = len({styles[p] for p in team_b})
            pen_a = 1.0 if s_a == 1 else 0.0
            pen_b = 1.0 if s_b == 1 else 0.0
            style_pen = 0.5 * (pen_a + pen_b)
        else:
            style_pen = 0.0

        # 5. Wait-time spread inside match
        l_waits = [waits[p] for p in lobby]
        wait_spread = max(l_waits) - min(l_waits)

        m_cost = (
            weights.w_gap * gap
            + weights.w_spread * spread
            + weights.w_ping * ping
            + weights.w_style * style_pen
            + weights.w_wait * wait_spread
        )
        per_match_costs.append(m_cost)

        total_gap += gap
        total_spread += spread
        total_ping += ping
        total_style_pen += style_pen
        total_wait_spread += wait_spread

    mean_gap = total_gap / m_count
    mean_spread = total_spread / m_count
    mean_ping = total_ping / m_count
    mean_style_pen = total_style_pen / m_count
    mean_wait_spread = total_wait_spread / m_count

    cost = sum(per_match_costs) / m_count
    sat = 100.0 * math.exp(-cost / 150.0)
    metrics = {
        "cost": float(cost),
        "mean_mmr_gap": float(mean_gap),
        "mean_lobby_spread": float(mean_spread),
        "mean_ping_ms": float(mean_ping),
        "playstyle_diversity_pct": float(100.0 * (1.0 - mean_style_pen)),
        "mean_wait_spread": float(mean_wait_spread),
        "satisfaction_score": float(sat),
    }
    return float(cost), metrics, per_match_costs


def evaluate_solution(
    problem: MatchmakingProblem,
    teams_units: list[list[int]],
    weights: CostWeights,
) -> tuple[float, dict[str, float]]:
    """Compute weighted matchmaking cost and detailed quality metrics"""
    cost, metrics, _ = _evaluate_with_match_costs(problem, teams_units, weights)
    return cost, metrics


@dataclass
class SolverResult:
    """Container for solver outputs, convergence trace, and quality metrics"""

    algorithm: str
    best_cost: float
    best_teams_units: list[list[int]]
    metrics: dict[str, float]
    evaluations: int
    wall_time_s: float
    history: list[tuple[int, float]] = field(default_factory=list)


def _clone_teams(teams_units: list[list[int]]) -> list[list[int]]:
    return [list(t) for t in teams_units]


def _propose_valid_swap(
    problem: MatchmakingProblem,
    teams_units: list[list[int]],
    rng: np.random.Generator,
) -> tuple[int, int, tuple[int, ...], tuple[int, ...]] | None:
    """Sample a random feasibility-preserving unit swap between two different teams.

    Returns (t1, t2, idxs_in_t1, idxs_in_t2) or None if no valid move exists.
    """
    n_teams = problem.n_teams
    if n_teams < 2:
        return None

    for _ in range(50):
        t1, t2 = int(rng.integers(0, n_teams)), int(rng.integers(0, n_teams))
        if t1 == t2:
            continue
        u1 = teams_units[t1]
        u2 = teams_units[t2]

        solos1 = [i for i, uid in enumerate(u1) if problem.units[uid].size == 1]
        solos2 = [i for i, uid in enumerate(u2) if problem.units[uid].size == 1]
        duos1 = [i for i, uid in enumerate(u1) if problem.units[uid].size == 2]
        duos2 = [i for i, uid in enumerate(u2) if problem.units[uid].size == 2]

        can_solo_swap = bool(solos1 and solos2)
        duo_moves: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        if duos1 and duos2:
            duo_moves.append(((int(rng.choice(duos1)),), (int(rng.choice(duos2)),)))
        if duos1 and len(solos2) >= 2:
            chosen = rng.choice(solos2, size=2, replace=False)
            duo_moves.append(((int(duos1[0]),), (int(chosen[0]), int(chosen[1]))))
        if duos2 and len(solos1) >= 2:
            chosen = rng.choice(solos1, size=2, replace=False)
            duo_moves.append(((int(chosen[0]), int(chosen[1])), (int(duos2[0]),)))

        if duo_moves and (not can_solo_swap or rng.random() < 0.30):
            i1s, i2s = duo_moves[int(rng.integers(0, len(duo_moves)))]
            return t1, t2, i1s, i2s
        if can_solo_swap:
            return t1, t2, (int(rng.choice(solos1)),), (int(rng.choice(solos2)),)
    return None


def _apply_swap(
    teams_units: list[list[int]],
    move: tuple[int, int, tuple[int, ...], tuple[int, ...]],
) -> tuple[int, int, tuple[int, ...], tuple[int, ...]]:
    """Apply a unit swap in-place and return the exact inverse move to revert it"""
    t1, t2, i1s, i2s = move
    out1 = [teams_units[t1][i] for i in i1s]
    out2 = [teams_units[t2][i] for i in i2s]
    for idx in sorted(i1s, reverse=True):
        teams_units[t1].pop(idx)
    for idx in sorted(i2s, reverse=True):
        teams_units[t2].pop(idx)
    start1 = len(teams_units[t1])
    start2 = len(teams_units[t2])
    teams_units[t1].extend(out2)
    teams_units[t2].extend(out1)
    rev_i1s = tuple(range(start1, len(teams_units[t1])))
    rev_i2s = tuple(range(start2, len(teams_units[t2])))
    return (t1, t2, rev_i1s, rev_i2s)


def solve_greedy_fifo(
    problem: MatchmakingProblem,
    weights: CostWeights = CostWeights(),
) -> SolverResult:
    """Greedy / FIFO queue baseline.

    Processes waiting units in descending wait_time order. Each match is seeded by
    the longest-waiting available unit, then greedily filled with remaining feasible
    units minimizing the partial lobby/team MMR + ping + wait mismatch.
    """
    t0 = time.perf_counter()
    k = problem.team_size
    m_count = problem.n_matches

    # Order units FIFO (longest waiter first)
    remaining = sorted(
        range(len(problem.units)),
        key=lambda uid: (-problem.units[uid].max_wait, uid),
    )
    remaining_set = set(remaining)
    teams_units: list[list[int]] = [[] for _ in range(problem.n_teams)]

    evals = 0
    for m in range(m_count):
        t_a = 2 * m
        t_b = 2 * m + 1
        free_a, free_b = k, k
        has_duo_a, has_duo_b = False, False

        # seed Team A with longest-waiting remaining unit
        while remaining and remaining[0] not in remaining_set:
            remaining.pop(0)
        seed_uid = remaining.pop(0)
        remaining_set.remove(seed_uid)
        teams_units[t_a].append(seed_uid)
        free_a -= problem.units[seed_uid].size
        if problem.units[seed_uid].size == 2:
            has_duo_a = True

        # fill Team A and Team B greedily from candidate pool
        while free_a > 0 or free_b > 0:
            # determine which team to fill next (prefer team with more free slots)
            target_t = t_a if free_a >= free_b else t_b
            target_free = free_a if target_t == t_a else free_b
            target_has_duo = has_duo_a if target_t == t_a else has_duo_b

            # count duos remaining to avoid stranding a duo without a 2-slot team
            duos_left = sum(1 for uid in remaining_set if problem.units[uid].size == 2)
            # approximate remaining 2-slot teams after this match
            rem_teams_after = (m_count - m - 1) * 2

            # anchor MMR/region for scoring candidate fit
            cur_lobby_players = [
                p
                for u_id in teams_units[t_a] + teams_units[t_b]
                for p in problem.units[u_id].player_indices
            ]
            anchor_mmr = sum(problem.mmrs[p] for p in cur_lobby_players) / len(cur_lobby_players)
            anchor_reg = problem.reg_indices[cur_lobby_players[0]]

            best_uid = None
            best_score = float("inf")
            for uid in remaining:
                if uid not in remaining_set:
                    continue
                u = problem.units[uid]
                if u.size > target_free:
                    continue
                if u.size == 2 and target_has_duo:
                    continue
                # reserve space if duos left would exceed future empty/2-slot capacity
                if u.size == 1 and target_free == 2 and not target_has_duo:
                    other_free = free_b if target_t == t_a else free_a
                    other_duo = has_duo_b if target_t == t_a else has_duo_a
                    avail_2_slots = rem_teams_after + (1 if (other_free >= 2 and not other_duo) else 0)
                    if duos_left > avail_2_slots:
                        continue

                evals += 1
                u_mmr = u.avg_mmr
                u_reg = problem.reg_indices[u.player_indices[0]]
                ping = LATENCY_MATRIX[u_reg][anchor_reg]
                score = (
                    weights.w_gap * abs(u_mmr - anchor_mmr)
                    + weights.w_ping * ping
                    - 0.05 * u.max_wait
                )
                if score < best_score:
                    best_score = score
                    best_uid = uid

            if best_uid is None:
                raise RuntimeError("Greedy FIFO could not find a feasible unit")

            remaining_set.remove(best_uid)
            teams_units[target_t].append(best_uid)
            u_sz = problem.units[best_uid].size
            if target_t == t_a:
                free_a -= u_sz
                if u_sz == 2:
                    has_duo_a = True
            else:
                free_b -= u_sz
                if u_sz == 2:
                    has_duo_b = True

    cost, metrics = evaluate_solution(problem, teams_units, weights)
    evals += 1
    verify_solution(problem, teams_units_to_players(problem, teams_units))
    return SolverResult(
        algorithm="Greedy_FIFO",
        best_cost=cost,
        best_teams_units=teams_units,
        metrics=metrics,
        evaluations=evals,
        wall_time_s=time.perf_counter() - t0,
        history=[(1, cost)],
    )


def solve_hill_climbing(
    problem: MatchmakingProblem,
    weights: CostWeights = CostWeights(),
    eval_budget: int = 20000,
    stagnation_limit: int = 600,
    seed: int = 0,
) -> SolverResult:
    """Stochastic Hill Climbing with Random Restarts over unit-swap neighborhood"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_units = len(problem.units)

    best_global_cost = float("inf")
    best_global_teams: list[list[int]] = []
    best_global_metrics: dict[str, float] = {}
    history: list[tuple[int, float]] = []
    evals = 0

    while evals < eval_budget:
        perm = rng.permutation(n_units).tolist()
        cur_teams = decode_unit_permutation(problem, perm)
        cur_cost, cur_metrics = evaluate_solution(problem, cur_teams, weights)
        evals += 1
        if cur_cost < best_global_cost:
            best_global_cost = cur_cost
            best_global_teams = _clone_teams(cur_teams)
            best_global_metrics = cur_metrics
            history.append((evals, best_global_cost))

        no_improve = 0
        while evals < eval_budget and no_improve < stagnation_limit:
            move = _propose_valid_swap(problem, cur_teams, rng)
            if move is None:
                break
            rev_move = _apply_swap(cur_teams, move)
            new_cost, new_metrics = evaluate_solution(problem, cur_teams, weights)
            evals += 1

            if new_cost < cur_cost:
                cur_cost = new_cost
                cur_metrics = new_metrics
                no_improve = 0
                if cur_cost < best_global_cost:
                    best_global_cost = cur_cost
                    best_global_teams = _clone_teams(cur_teams)
                    best_global_metrics = cur_metrics
                    history.append((evals, best_global_cost))
            else:
                _apply_swap(cur_teams, rev_move)
                no_improve += 1

    verify_solution(problem, teams_units_to_players(problem, best_global_teams))
    return SolverResult(
        algorithm="Hill_Climbing",
        best_cost=best_global_cost,
        best_teams_units=best_global_teams,
        metrics=best_global_metrics,
        evaluations=evals,
        wall_time_s=time.perf_counter() - t0,
        history=history,
    )


def solve_simulated_annealing(
    problem: MatchmakingProblem,
    weights: CostWeights = CostWeights(),
    eval_budget: int = 20000,
    t_initial: float = 80.0,
    t_final: float = 0.5,
    cooling_rate: float = 0.99,
    seed: int = 0,
) -> SolverResult:
    """Simulated Annealing with geometric cooling over the unit-swap neighborhood"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_units = len(problem.units)

    perm = rng.permutation(n_units).tolist()
    cur_teams = decode_unit_permutation(problem, perm)
    cur_cost, cur_metrics = evaluate_solution(problem, cur_teams, weights)
    evals = 1

    best_cost = cur_cost
    best_teams = _clone_teams(cur_teams)
    best_metrics = cur_metrics
    history: list[tuple[int, float]] = [(1, best_cost)]

    temp = float(t_initial)
    n_coolings = max(1, int(math.log(max(t_final, 1e-4) / max(t_initial, 1e-4)) / math.log(cooling_rate)))
    steps_per_temp = max(1, (eval_budget - 1) // n_coolings)
    step_in_epoch = 0

    while evals < eval_budget:
        move = _propose_valid_swap(problem, cur_teams, rng)
        if move is None:
            break
        rev_move = _apply_swap(cur_teams, move)
        new_cost, new_metrics = evaluate_solution(problem, cur_teams, weights)
        evals += 1

        delta = new_cost - cur_cost
        if delta <= 0 or (temp > 1e-9 and rng.random() < math.exp(-delta / temp)):
            cur_cost = new_cost
            cur_metrics = new_metrics
            if cur_cost < best_cost:
                best_cost = cur_cost
                best_teams = _clone_teams(cur_teams)
                best_metrics = new_metrics
                history.append((evals, best_cost))
        else:
            _apply_swap(cur_teams, rev_move)

        step_in_epoch += 1
        if step_in_epoch >= steps_per_temp:
            temp = max(temp * cooling_rate, t_final)
            step_in_epoch = 0

    verify_solution(problem, teams_units_to_players(problem, best_teams))
    return SolverResult(
        algorithm="Simulated_Annealing",
        best_cost=best_cost,
        best_teams_units=best_teams,
        metrics=best_metrics,
        evaluations=evals,
        wall_time_s=time.perf_counter() - t0,
        history=history,
    )


def _gga_crossover(
    problem: MatchmakingProblem,
    t1: list[list[int]],
    mc1: list[float],
    t2: list[list[int]],
    mc2: list[float],
    rng: np.random.Generator,
) -> list[list[int]]:
    """Grouping Genetic Algorithm (GGA) crossover preserving best disjoint matches"""
    m_count = problem.n_matches
    cand: list[tuple[float, list[int], list[int]]] = []
    for m in range(m_count):
        cand.append((mc1[m] + float(rng.normal(0.0, 5.0)), t1[2 * m], t1[2 * m + 1]))
        cand.append((mc2[m] + float(rng.normal(0.0, 5.0)), t2[2 * m], t2[2 * m + 1]))
    cand.sort(key=lambda x: x[0])

    kept_teams: list[list[int]] = []
    used: set[int] = set()
    for _, ta, tb in cand:
        uids = set(ta) | set(tb)
        if not (uids & used):
            kept_teams.append(list(ta))
            kept_teams.append(list(tb))
            used.update(uids)
            if len(kept_teams) >= 2 * m_count:
                return kept_teams

    rem_units = [uid for uid in range(len(problem.units)) if uid not in used]
    rng.shuffle(rem_units)
    rem_t = 2 * m_count - len(kept_teams)
    k = problem.team_size
    rem_teams: list[list[int]] = [[] for _ in range(rem_t)]
    free = [k] * rem_t
    has_duo = [False] * rem_t
    unplaced_duos = sum(1 for uid in rem_units if problem.units[uid].size == 2)
    space2 = rem_t if k >= 2 else 0

    for uid in rem_units:
        u = problem.units[uid]
        if u.size == 2:
            for ti in range(rem_t):
                if not has_duo[ti] and free[ti] >= 2:
                    rem_teams[ti].append(uid)
                    free[ti] -= 2
                    has_duo[ti] = True
                    unplaced_duos -= 1
                    space2 -= 1
                    break
        else:
            for ti in range(rem_t):
                if free[ti] == 0:
                    continue
                drop2 = (not has_duo[ti]) and (free[ti] == 2)
                if drop2 and (space2 - 1 < unplaced_duos):
                    continue
                rem_teams[ti].append(uid)
                if drop2:
                    space2 -= 1
                free[ti] -= 1
                break
    return kept_teams + rem_teams


def solve_genetic_algorithm(
    problem: MatchmakingProblem,
    weights: CostWeights = CostWeights(),
    eval_budget: int = 20000,
    pop_size: int = 40,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.25,
    tournament_k: int = 3,
    elitism_k: int = 2,
    seed: int = 0,
) -> SolverResult:
    """Grouping Genetic Algorithm (GGA) with match-preserving crossover and duo-safe swaps"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_units = len(problem.units)

    population: list[list[list[int]]] = [
        decode_unit_permutation(problem, rng.permutation(n_units).tolist())
        for _ in range(pop_size)
    ]
    costs: list[float] = []
    metrics_pop: list[dict[str, float]] = []
    match_costs_pop: list[list[float]] = []

    evals = 0
    best_cost = float("inf")
    best_teams: list[list[int]] = []
    best_metrics: dict[str, float] = {}
    history: list[tuple[int, float]] = []

    for teams in population:
        if evals >= eval_budget:
            break
        c, m, mc = _evaluate_with_match_costs(problem, teams, weights)
        evals += 1
        costs.append(c)
        metrics_pop.append(m)
        match_costs_pop.append(mc)
        if c < best_cost:
            best_cost = c
            best_teams = _clone_teams(teams)
            best_metrics = m
            history.append((evals, best_cost))

    while evals < eval_budget:
        ranked_idx = sorted(range(len(costs)), key=lambda i: costs[i])
        next_pop: list[list[list[int]]] = [_clone_teams(population[i]) for i in ranked_idx[:elitism_k]]
        next_costs: list[float] = [costs[i] for i in ranked_idx[:elitism_k]]
        next_metrics: list[dict[str, float]] = [metrics_pop[i] for i in ranked_idx[:elitism_k]]
        next_mc: list[list[float]] = [list(match_costs_pop[i]) for i in ranked_idx[:elitism_k]]

        def select_parent_idx() -> int:
            cand = rng.choice(len(costs), size=min(tournament_k, len(costs)), replace=False)
            return int(min(cand, key=lambda idx: costs[idx]))

        while len(next_pop) < pop_size and evals < eval_budget:
            i1 = select_parent_idx()
            i2 = select_parent_idx()
            if rng.random() < crossover_rate:
                child = _gga_crossover(
                    problem, population[i1], match_costs_pop[i1],
                    population[i2], match_costs_pop[i2], rng
                )
            else:
                child = _clone_teams(population[i1])

            if rng.random() < mutation_rate:
                n_swaps = 2 if (n_units >= 20 and rng.random() < 0.4) else 1
                for _ in range(n_swaps):
                    mv = _propose_valid_swap(problem, child, rng)
                    if mv is not None:
                        _apply_swap(child, mv)

            c, m, mc = _evaluate_with_match_costs(problem, child, weights)
            evals += 1
            next_pop.append(child)
            next_costs.append(c)
            next_metrics.append(m)
            next_mc.append(mc)
            if c < best_cost:
                best_cost = c
                best_teams = _clone_teams(child)
                best_metrics = m
                history.append((evals, best_cost))

        population = next_pop
        costs = next_costs
        metrics_pop = next_metrics
        match_costs_pop = next_mc

    verify_solution(problem, teams_units_to_players(problem, best_teams))
    return SolverResult(
        algorithm="Genetic_Algorithm",
        best_cost=best_cost,
        best_teams_units=best_teams,
        metrics=best_metrics,
        evaluations=evals,
        wall_time_s=time.perf_counter() - t0,
        history=history,
    )
