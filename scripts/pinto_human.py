"""Parse the Pinto Super Mario Bros dataset into per-episode summaries.

    python -I scripts/pinto_human.py

Dataset: R.C. Pinto, "Super Mario Bros. Gameplay Dataset", GitHub
rafaelcp/smbdataset (CC-BY-4.0). One human player, 280 episodes (one episode =
one attempt at one level), every frame at 60 FPS with the buttons held and a
2048-byte RAM snapshot. Extracted into data/external/pinto_smb/frames/.

Every quantity is computed with the same RAM addresses and the same rules as
`mario.env.MarioEnv`, sampled every 4th frame (our agents act every 4 frames),
so the human and the agents are measured by one instrument:

  x            Mario's level position, page * 256 + offset (0x006D, 0x0086)
  margin       distance to the nearest drawn enemy (0x000F, 0x006E, 0x0087, 0x00CF)
  near miss    a sampled frame with margin <= 24 px
  death        player state 0x0B (dying) or 0x06 (dead), or below the screen
               (0x00B5 > 1), as gym-super-mario-bros defines it
  gap death    at the death frame: below the floor line (y > 200), off the
               bottom of the screen, or no floor tile under Mario
  flag         float state 0x001D == 3, the flagpole slide
  buttons      from the filename, every frame

RAM is read with the fix from the dataset's issue #4: the collector wrote each
0x0D byte as 0x0D 0x0A, so the block is cut out between its markers, the pairs
are folded back, and only exact 2048-byte results are used.

Output: results/tables/pinto_human_episodes.json
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path("data/external/pinto_smb/frames")
FOLDER = re.compile(r"^(?P<user>[^_]+)_(?P<sess>[^_]+)_e(?P<ep>\d+)_(?P<w>\d)-(?P<l>\d)_(?P<out>win|fail)$")
FRAME = re.compile(r"_f(?P<f>\d+)_a(?P<a>\d+)_(?P<dt>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})\.(?:win|fail)\.png$")
BTN = {"A": 128, "up": 64, "left": 32, "B": 16, "start": 8, "right": 4, "down": 2, "select": 1}
NEAR_PX, PIT_Y = 24.0, 200


def read_ram(path: Path):
    c = path.read_bytes()
    s, e = c.find(b"tEXtRAM"), c.find(b"tEXtBP1")
    if s < 0 or e < 0:
        return None
    ram = c[s + len(b"tEXtRAM") + 1:e - 8].replace(b"\r\n", b"\r")
    return np.frombuffer(ram, np.uint8) if len(ram) == 2048 else None


def mario(r):
    return int(r[0x6D]) * 256 + int(r[0x86]), int(r[0xCE])


def margin(r, mx, my):
    d = [np.hypot(int(r[0x6E + i]) * 256 + int(r[0x87 + i]) - mx, int(r[0xCF + i]) - my)
         for i in range(5) if int(r[0x0F + i]) != 0]
    return float(min(d)) if d else 999.0


def floor_under(r, mx):
    col = mx // 16
    base = 0x500 + ((col // 16) % 2) * 208
    return any(int(r[base + row * 16 + col % 16]) != 0 for row in (11, 12))


def dying(r):
    return int(r[0x0E]) in (0x0B, 0x06) or int(r[0xB5]) > 1


def episode(folder: Path) -> dict | None:
    m = FOLDER.match(folder.name)
    if not m:
        return None
    frames = []
    for p in folder.iterdir():
        g = FRAME.search(p.name)
        if g:
            frames.append((int(g["f"]), int(g["a"]), g["dt"], p))
    frames.sort()
    if not frames or len(frames) != frames[-1][0]:
        return None          # empty, or only partly extracted: frames 1..N must all be there
    bad = 0
    xs, near, mins, traj = [], 0, 999.0, []
    end_f, death, power0, coins0, r_last = None, None, None, None, None
    for f, a, dt, p in frames:
        if f % 4 and f != frames[-1][0]:
            continue
        r = read_ram(p)
        if r is None:
            bad += 1
            continue
        mx, my = mario(r)
        if power0 is None:
            power0, coins0 = int(r[0x756]), int(r[0x75E])
        if dying(r):
            if end_f is None and m["out"] == "fail":
                end_f = f
                gap = int(r[0xB5]) > 1 or my > PIT_Y or not floor_under(r, mx)
                death = {"type": "gap" if gap else "enemy", "x": mx, "power": int(r[0x756])}
            continue
        if int(r[0x1D]) == 3 and end_f is None:        # flagpole: play is over
            end_f = f
        if end_f is not None:
            continue
        xs.append(mx)
        mg = margin(r, mx, my)
        near += mg <= NEAR_PX
        mins = min(mins, mg)
        if f % 60 == 0:
            traj.append((f, mx))
        r_last = r
    if not xs:
        return None
    end_f = end_f or frames[-1][0]
    play = [(f, a) for f, a, _, _ in frames if f <= end_f]
    acts = np.array([a for _, a in play], dtype=np.int64)
    held = {k: float(((acts & v) > 0).mean()) for k, v in BTN.items()}
    held["nothing"] = float((acts == 0).mean())
    a_on = (acts & BTN["A"]) > 0
    presses = int((a_on[1:] & ~a_on[:-1]).sum() + a_on[0])
    runs, cur = [], 0
    for on in a_on:
        if on:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    t0 = datetime.strptime(frames[0][2], "%Y-%m-%d_%H-%M-%S")
    t1 = datetime.strptime(frames[-1][2], "%Y-%m-%d_%H-%M-%S")
    return {"session": m["sess"], "episode": int(m["ep"]), "level": f"{m['w']}-{m['l']}",
            "outcome": m["out"], "frames": frames[-1][0], "play_frames": int(end_f),
            "x_max": int(max(xs)), "near_miss_frames": int(near), "min_margin": round(mins, 1),
            "death": death, "power_start": power0,
            "coins": int(r_last[0x75E]) - coins0 if r_last is not None else 0,
            "buttons": held, "jumps": presses,
            "jump_hold_frames": float(np.mean(runs)) if runs else 0.0,
            "t_first": t0.isoformat(), "t_last": t1.isoformat(),
            "trajectory": traj, "bad_ram": bad}


def main():
    t0 = time.time()
    folders = sorted(p for p in ROOT.iterdir() if p.is_dir())
    eps = []
    for i, d in enumerate(folders):
        e = episode(d)
        if e:
            eps.append(e)
        if i % 20 == 0:
            print(f"  {i}/{len(folders)} episodes  ({time.time() - t0:.0f}s)", flush=True)
    out = Path("results/tables/pinto_human_episodes.json")
    out.write_text(json.dumps({"source": "Pinto 2021, github.com/rafaelcp/smbdataset, CC-BY-4.0",
                               "episodes": eps}, indent=1), encoding="utf-8")
    bad = sum(e["bad_ram"] for e in eps)
    print(f"{len(eps)} episodes parsed, {bad} unreadable RAM snapshots, written {out}  "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
