"""Ad-hoc: does the paper's epsilon=0.7 explain the training collapses?"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, yaml
from flappy.algos import TrainerConfig
from flappy.config import PRESETS
from flappy.trainer import Trainer

blocks = yaml.safe_load(Path("configs/ppo.yaml").read_text(encoding="utf-8"))
out = {}
for eps in (0.2, 0.7):
    for seed in (0, 1):
        cfg = TrainerConfig.from_dict(blocks["brain_4"])
        cfg.epsilon = eps; cfg.max_steps = 400_000; cfg.summary_freq = 40_000; cfg.seed = seed
        t = Trainer(cfg, game=PRESETS["vanilla"], run_dir=Path(f"results/runs/_eps{eps}_s{seed}"))
        s = t.train(verbose=False)
        curve = [h["mean_score"] for h in t.history if "mean_score" in h]
        s["curve"] = curve
        s["collapses"] = sum(1 for a, b in zip(curve, curve[1:]) if b < 0.25 * a and a > 1)
        out[f"eps{eps}_seed{seed}"] = s
        print(f"eps={eps} seed={seed}  final={s['final_mean_score']:>6.2f}  "
              f"best={s['best_score']:>4}  collapses={s['collapses']}  curve={[round(c,1) for c in curve]}",
              flush=True)
Path("results/eps_check.json").write_text(json.dumps(out, indent=2))
