"""Ingest real Rocket League player & match metadata from Ballchasing API.

Pulls ranked 1v1 (ranked-duels), 2v2 (ranked-doubles), and 3v3 (ranked-standard)
replays across multiple rank tiers (mixing the user's uploaded replays and
public ranked replays), extracts player MMR, region, and playstyle telemetry,
generates reproducible queue snapshot instances, and saves both fast `.pkl`
caches and human-readable `.csv`/`.json` files.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

BASE_URL = "https://ballchasing.com/api"
ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
SAMPLES_DIR = PROCESSED_DIR / "sample_instances"

PLAYLIST_MAP = {
    "ranked-duels": ("1v1", 1),
    "ranked-doubles": ("2v2", 2),
    "ranked-standard": ("3v3", 3),
}

# Approximate Rocket League competitive MMR center per tier (tiers 1..22).
# Based on standard Rocket League tier thresholds (Bronze I -> SSL).
TIER_BASE_MMR = {
    1: 140,   # Bronze I
    2: 200,   # Bronze II
    3: 260,   # Bronze III
    4: 320,   # Silver I
    5: 380,   # Silver II
    6: 440,   # Silver III
    7: 500,   # Gold I
    8: 560,   # Gold II
    9: 620,   # Gold III
    10: 695,  # Platinum I
    11: 775,  # Platinum II
    12: 855,  # Platinum III
    13: 935,  # Diamond I
    14: 1015, # Diamond II
    15: 1095, # Diamond III
    16: 1195, # Champion I
    17: 1315, # Champion II
    18: 1435, # Champion III
    19: 1555, # Grand Champion I
    20: 1695, # Grand Champion II
    21: 1835, # Grand Champion III
    22: 1960, # Supersonic Legend
}

# Region ping latency matrix (ms) used to compute realistic cross-region penalties.
REGION_GROUPS = {
    "USE": "NA_EAST",
    "USC": "NA_CENTRAL",
    "USW": "NA_WEST",
    "EU": "EUROPE",
    "SAM": "SOUTH_AMERICA",
    "OCE": "OCEANIA",
    "ME": "MIDDLE_EAST",
    "ASC": "ASIA",
    "ASM": "ASIA",
    "JPN": "ASIA",
    "IND": "ASIA",
    "SAF": "AFRICA",
}


def tier_div_to_mmr(tier: int, division: int | None) -> float:
    """Map Rocket League rank (tier 1..22, division 1..4) to approximate MMR"""
    base = TIER_BASE_MMR.get(int(tier), 900)
    div = int(division) if division is not None else 2
    # Each tier spans roughly 60-120 MMR across 4 divisions.
    step = 18.0 if tier < 10 else (20.0 if tier < 16 else 30.0)
    return float(base + (div - 1) * step)


def api_get(
    session: requests.Session,
    path: str,
    params: dict[str, Any] | None = None,
    sleep_s: float = 0.32,
) -> dict[str, Any]:
    """Rate-limit-safe GET wrapper for Ballchasing API (Diamond tier = 4 req/s)"""
    url = f"{BASE_URL}{path}"
    for attempt in range(5):
        time.sleep(sleep_s)
        resp = session.get(url, params=params, timeout=20)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            retry_after = float(resp.headers.get("Retry-After", 2.0))
            time.sleep(max(retry_after, 1.5))
            continue
        resp.raise_for_status()
    raise RuntimeError(f"Failed GET {url} after retries")


def has_all_ranks(replay_summary: dict[str, Any]) -> bool:
    """Check that every player on both teams in a replay summary has rank metadata"""
    blue = replay_summary.get("blue", {}).get("players", [])
    orange = replay_summary.get("orange", {}).get("players", [])
    if not blue or len(blue) != len(orange):
        return False
    return all(p.get("rank") and p["rank"].get("tier") for p in blue + orange)


def collect_replay_ids(session: requests.Session) -> list[tuple[str, str]]:
    """Collect (replay_id, source_tag) pairs across 1v1, 2v2, 3v3 and rank tiers"""
    selected: dict[str, str] = {}

    # mix in some of my own replays
    for playlist in PLAYLIST_MAP:
        data = api_get(
            session,
            "/replays",
            params={"uploader": "me", "playlist": playlist, "count": 40},
        )
        added = 0
        for item in data.get("list", []):
            if has_all_ranks(item) and item["id"] not in selected:
                selected[item["id"]] = "user_upload"
                added += 1
            if added >= 25:
                break

    # sample public ranked replays across rank bands (Bronze-Gold, Platinum-Diamond, Champion-SSL)
    rank_bands = [
        ("bronze-1", "gold-3"),
        ("platinum-1", "diamond-3"),
        ("champion-1", "supersonic-legend"),
    ]
    for playlist in PLAYLIST_MAP:
        target_per_band = 32 if playlist == "ranked-duels" else 22
        for min_r, max_r in rank_bands:
            after_cursor = None
            added = 0
            pages = 0
            while added < target_per_band and pages < 4:
                params: dict[str, Any] = {
                    "playlist": playlist,
                    "min-rank": min_r,
                    "max-rank": max_r,
                    "count": 50,
                }
                if after_cursor:
                    params["after"] = after_cursor
                data = api_get(session, "/replays", params=params)
                items = data.get("list", [])
                if not items:
                    break
                for item in items:
                    if has_all_ranks(item) and item["id"] not in selected:
                        selected[item["id"]] = "public"
                        added += 1
                        if added >= target_per_band:
                            break
                next_url = data.get("next")
                if not next_url or "after=" not in next_url:
                    break
                after_cursor = next_url.split("after=")[-1].split("&")[0]
                pages += 1

    return list(selected.items())


def assign_playstyle(row: pd.Series) -> str:
    """Derive a discrete playstyle role from Rocket League positioning & core stats"""
    off = row["pct_offensive_third"]
    defn = row["pct_defensive_third"]
    assists = row["assists_per_game"]
    goals = row["goals_per_game"]
    if off - defn >= 4.0 or goals >= assists + 0.45:
        return "Striker"
    if defn >= 42.0 or row["saves_per_game"] >= 1.5:
        return "Anchor"
    return "Playmaker"


def ingest_ballchasing() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch replay details and return normalized player_pool and real_matches DataFrames"""
    load_dotenv(ROOT_DIR / ".env")
    token = os.getenv("BALLCHASING_TOKEN")
    if not token:
        raise RuntimeError("BALLCHASING_TOKEN missing in .env")

    session = requests.Session()
    session.headers.update({"Authorization": token})

    replay_refs = collect_replay_ids(session)
    print(f"Selected {len(replay_refs)} ranked replays with full player ranks. Fetching details...")

    player_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []

    for idx, (rid, source_tag) in enumerate(replay_refs, start=1):
        try:
            d = api_get(session, f"/replays/{rid}")
        except Exception as exc:
            print(f"  Skipping {rid}: {exc}")
            continue

        pl_id = d.get("playlist_id")
        if pl_id not in PLAYLIST_MAP:
            continue
        mode, team_size = PLAYLIST_MAP[pl_id]
        region = (d.get("server") or {}).get("region") or "UNKNOWN"
        if region == "UNKNOWN":
            continue

        blue_players = (d.get("blue") or {}).get("players", [])
        orange_players = (d.get("orange") or {}).get("players", [])
        if len(blue_players) != team_size or len(orange_players) != team_size:
            continue

        blue_mmrs: list[float] = []
        orange_mmrs: list[float] = []
        valid_match = True

        for team_name, plist, mmr_bucket in [
            ("blue", blue_players, blue_mmrs),
            ("orange", orange_players, orange_mmrs),
        ]:
            for p in plist:
                rank = p.get("rank") or {}
                tier = rank.get("tier")
                if not tier:
                    valid_match = False
                    break
                div = rank.get("division")
                mmr = tier_div_to_mmr(tier, div)
                mmr_bucket.append(mmr)

                pid_obj = p.get("id") or {}
                uid = f"{pid_obj.get('platform', 'unk')}:{pid_obj.get('id', p.get('name', 'anon'))}"
                stats = p.get("stats") or {}
                core = stats.get("core") or {}
                pos = stats.get("positioning") or {}

                player_rows.append(
                    {
                        "player_uid": uid,
                        "name": p.get("name", "Player"),
                        "mode": mode,
                        "team_size": team_size,
                        "source": source_tag,
                        "replay_id": rid,
                        "region": region,
                        "tier": int(tier),
                        "division": int(div) if div is not None else 2,
                        "rank_name": rank.get("name", ""),
                        "mmr": mmr,
                        "goals": float(core.get("goals", 0)),
                        "assists": float(core.get("assists", 0)),
                        "saves": float(core.get("saves", 0)),
                        "shots": float(core.get("shots", 0)),
                        "score": float(core.get("score", 0)),
                        "pct_offensive_third": float(pos.get("percent_offensive_third", 30.0)),
                        "pct_defensive_third": float(pos.get("percent_defensive_third", 38.0)),
                    }
                )
            if not valid_match:
                break

        if not valid_match:
            continue

        all_mmrs = blue_mmrs + orange_mmrs
        b_goals = sum(float((p.get("stats") or {}).get("core", {}).get("goals", 0)) for p in blue_players)
        o_goals = sum(float((p.get("stats") or {}).get("core", {}).get("goals", 0)) for p in orange_players)
        match_rows.append(
            {
                "replay_id": rid,
                "mode": mode,
                "team_size": team_size,
                "source": source_tag,
                "region": region,
                "overtime": bool(d.get("overtime", False)),
                "duration": int(d.get("duration", 300)),
                "blue_avg_mmr": float(np.mean(blue_mmrs)),
                "orange_avg_mmr": float(np.mean(orange_mmrs)),
                "mmr_gap": float(abs(np.mean(blue_mmrs) - np.mean(orange_mmrs))),
                "lobby_spread": float(max(all_mmrs) - min(all_mmrs)),
                "goal_diff": float(abs(b_goals - o_goals)),
            }
        )

        if idx % 40 == 0:
            print(f"  Processed {idx}/{len(replay_refs)} replays...")

    raw_players = pd.DataFrame(player_rows)
    matches_df = pd.DataFrame(match_rows)

    # deduplicate players per (mode, player_uid) by aggregating across appearances
    pool_df = (
        raw_players.groupby(["mode", "team_size", "player_uid"], as_index=False)
        .agg(
            name=("name", "last"),
            source=("source", "first"),
            region=("region", lambda s: s.mode().iloc[0]),
            tier=("tier", "median"),
            division=("division", "median"),
            rank_name=("rank_name", "last"),
            mmr=("mmr", "mean"),
            goals_per_game=("goals", "mean"),
            assists_per_game=("assists", "mean"),
            saves_per_game=("saves", "mean"),
            shots_per_game=("shots", "mean"),
            score_per_game=("score", "mean"),
            pct_offensive_third=("pct_offensive_third", "mean"),
            pct_defensive_third=("pct_defensive_third", "mean"),
            games_observed=("replay_id", "nunique"),
        )
    )
    pool_df["mmr"] = pool_df["mmr"].round(1)
    pool_df["playstyle"] = pool_df.apply(assign_playstyle, axis=1)
    return pool_df, matches_df


def build_queue_snapshot(
    pool_df: pd.DataFrame,
    mode: str,
    n_players: int,
    seed: int,
    party_frac: float = 0.25,
) -> list[dict[str, Any]]:
    """Sample a reproducible player queue snapshot from the real player pool"""
    rng = np.random.default_rng(seed)
    sub = pool_df[pool_df["mode"] == mode].reset_index(drop=True)
    replace = len(sub) < n_players
    picked = sub.sample(n=n_players, replace=replace, random_state=seed).reset_index(drop=True)

    # simulate realistic queue arrival wait times (seconds, skewed toward 10-180s)
    wait_times = np.clip(rng.exponential(scale=55.0, size=n_players), 5.0, 240.0).round(1)

    # assign duo parties in 2v2 and 3v3 (none in 1v1)
    team_size = int(picked["team_size"].iloc[0])
    party_ids = [None] * n_players
    if team_size >= 2 and party_frac > 0.0:
        n_duos = int((n_players * party_frac) // 2)
        
        # prefer pairing players from the same region and similar MMR for realism
        available = set(range(n_players))
        duo_counter = 1
        order = rng.permutation(n_players)
        for idx in order:
            if duo_counter > n_duos:
                break
            if idx not in available:
                continue
            candidates = [
                j
                for j in available
                if j != idx
                and picked.loc[j, "region"] == picked.loc[idx, "region"]
                and abs(picked.loc[j, "mmr"] - picked.loc[idx, "mmr"]) <= 250
            ]
            if not candidates:
                candidates = [
                    j
                    for j in available
                    if j != idx and abs(picked.loc[j, "mmr"] - picked.loc[idx, "mmr"]) <= 350
                ]
            if candidates:
                partner = int(rng.choice(candidates))
                pid = f"duo_{duo_counter}"
                party_ids[idx] = pid
                party_ids[partner] = pid

                # a party shares the same wait time
                shared_wait = float(max(wait_times[idx], wait_times[partner]))
                wait_times[idx] = shared_wait
                wait_times[partner] = shared_wait
                available.remove(idx)
                available.remove(partner)
                duo_counter += 1

    players: list[dict[str, Any]] = []
    for i, row in picked.iterrows():
        players.append(
            {
                "idx": int(i),
                "player_uid": row["player_uid"],
                "name": row["name"],
                "mode": mode,
                "team_size": team_size,
                "mmr": float(row["mmr"]),
                "rank_name": row["rank_name"],
                "region": row["region"],
                "playstyle": row["playstyle"],
                "wait_time": float(wait_times[i]),
                "party_id": party_ids[i],
            }
        )
    return players


def generate_all_instances(pool_df: pd.DataFrame) -> dict[tuple[str, int, int], list[dict[str, Any]]]:
    """Generate benchmark instances across modes (1v1, 2v2, 3v3), N in {24, 60, 120}, 10 seeds"""
    instances: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for mode in ["1v1", "2v2", "3v3"]:
        p_frac = 0.0 if mode == "1v1" else 0.25
        for n in [24, 60, 120]:
            for seed in range(10):
                instances[(mode, n, seed)] = build_queue_snapshot(
                    pool_df, mode=mode, n_players=n, seed=1000 * seed + n, party_frac=p_frac
                )
    return instances


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    pool_df, matches_df = ingest_ballchasing()
    instances = generate_all_instances(pool_df)

    # save using pickle for fast reload in notebook
    with open(PROCESSED_DIR / "player_pool.pkl", "wb") as f:
        pickle.dump(pool_df, f)
    with open(PROCESSED_DIR / "real_matches.pkl", "wb") as f:
        pickle.dump(matches_df, f)
    with open(PROCESSED_DIR / "instances.pkl", "wb") as f:
        pickle.dump(instances, f)

    pool_df.to_csv(PROCESSED_DIR / "player_pool.csv", index=False)
    matches_df.to_csv(PROCESSED_DIR / "real_matches.csv", index=False)
    for mode in ["1v1", "2v2", "3v3"]:
        sample_path = SAMPLES_DIR / f"sample_queue_{mode}_N24_seed0.json"
        with open(sample_path, "w") as f:
            json.dump(instances[(mode, 24, 0)], f, indent=2)

    print("\n--- Ingestion Complete ---")
    print("Unique players per mode:\n", pool_df.groupby("mode")["player_uid"].count())
    print("Regions per mode:\n", pool_df.groupby("mode")["region"].nunique())
    print("Real matches recorded:", len(matches_df))
    print("Saved pickles and CSVs to:", PROCESSED_DIR)


if __name__ == "__main__":
    main()
