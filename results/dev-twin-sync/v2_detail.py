"""dev-twin-sync V2 detail: the largest pose / yaw / timer differences between the twin's one-interval continuation
from Unity's snapshot j and Unity's snapshot j + 1, and the sub-states the snapshots covered (check_unity.py step
reports pass / fail only)."""
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                  # noqa: E402
import check_unity as cu                                            # noqa: E402
from des_twin.engine import TwinConfig                              # noqa: E402
from des_twin.sync import snapshot_of, twin_from_snapshot           # noqa: E402

d, pair = sys.argv[1], tuple(sys.argv[2].split("-"))
pos = yaw = tim = rem = 0.0
cover = Counter()
for log, snaps in cu.episodes(d):
    floor, jobs, cfg = cu.twin_inputs(log, snaps)
    for s in snaps:
        for a in s["agvs"]:
            flags = [k for k in ("at_pickup", "at_dropoff", "picked_flag", "delivered_flag", "waiting") if a.get(k)]
            cover[a["state"] + (":" + flags[0] if flags else "")] += 1
        for m in s["machines"]:
            for k in ("almost_flag", "finished_flag"):
                cover["machine:" + k] += bool(m[k])
            cover["machine:busy"] += not m["idle"]
    for s, nxt in zip(snaps, snaps[1:]):
        tw = twin_from_snapshot(floor, jobs, TwinConfig(**cfg), s)
        tw.pause_at(nxt["tick"] * tw.dt)
        gen = tw.agent_decisions()
        y = gen.send(None)
        while y.kind != "pause":
            y = gen.send(pair)
        p = snapshot_of(tw, nxt["tick"])
        for a, b in zip(p["agvs"], nxt["agvs"]):
            pos = max(pos, math.dist(a["pos"], b["pos"]))
            yaw = max(yaw, abs((a["yaw"] - b["yaw"] + 180) % 360 - 180))
            for k, at in (("pickup_timer", "at_pickup"), ("dropoff_timer", "at_dropoff")):
                if a[at] or b[at]:
                    tim = max(tim, abs(float(np.float32(a[k])) - float(np.float32(b[k]))))
        for a, b in zip(p["machines"], nxt["machines"]):
            if not a["idle"] and not b["idle"]:
                rem = max(rem, abs(float(np.float32(a["remaining"])) - float(np.float32(b["remaining"]))))
print(f"V2 detail {d}: max AGV position difference {pos:.3g} m, yaw {yaw:.3g} deg, handshake timer {tim:.3g} s, "
      f"machine remaining {rem:.3g} s")
print(f"  sub-states in the snapshots: {dict(sorted(cover.items()))}")
