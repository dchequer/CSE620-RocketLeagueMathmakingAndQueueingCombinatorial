"""Quick spike script to inspect Ballchasing API responses for matchmaking attributes"""

import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("BALLCHASING_TOKEN")
if not TOKEN:
    raise RuntimeError("BALLCHASING_TOKEN not found in .env")

HEADERS = {"Authorization": TOKEN}
BASE_URL = "https://ballchasing.com/api"


def main() -> None:
    # 1. Check auth & account type
    r = requests.get(f"{BASE_URL}/", headers=HEADERS, timeout=15)
    print("GET / status:", r.status_code, r.json())

    # 2. Sample user's own uploaded replays across ranked playlists
    for label, params in [
        ("my_replays", {"uploader": "me", "count": 10}),
        ("public_1v1", {"playlist": "ranked-duels", "count": 5}),
        ("public_2v2", {"playlist": "ranked-doubles", "count": 5}),
        ("public_3v3", {"playlist": "ranked-standard", "count": 5}),
    ]:
        resp = requests.get(f"{BASE_URL}/replays", headers=HEADERS, params=params, timeout=15)
        print(f"\n--- {label} (status={resp.status_code}) ---")
        if resp.status_code != 200:
            print(resp.text[:300])
            continue
        items = resp.json().get("list", [])
        print(f"Returned {len(items)} replays")
        for item in items[:3]:
            blue_p = item.get("blue", {}).get("players", [])
            orange_p = item.get("orange", {}).get("players", [])
            print(
                f"  id={item.get('id')} playlist={item.get('playlist_id')} "
                f"min_rank={item.get('min_rank')} max_rank={item.get('max_rank')} "
                f"blue_ranks={[p.get('rank') for p in blue_p]} "
                f"orange_ranks={[p.get('rank') for p in orange_p]}"
            )
            print("    sample blue player keys:", list(blue_p[0].keys()) if blue_p else None)

        # Fetch full detail for the first replay to check server/rank/stats fields
        if items:
            rid = items[0]["id"]
            detail = requests.get(f"{BASE_URL}/replays/{rid}", headers=HEADERS, timeout=15)
            if detail.status_code == 200:
                d = detail.json()
                b0 = (d.get("blue", {}).get("players") or [{}])[0]
                print(
                    f"  Detail[{rid}]: server={d.get('server')} "
                    f"min_rank={d.get('min_rank')} max_rank={d.get('max_rank')} "
                    f"b0.rank={b0.get('rank')} b0.keys={list(b0.keys())}"
                )


if __name__ == "__main__":
    main()
