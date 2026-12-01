"""Lab 6, tasks 1 and 7: YAML-driven training script with checkpoints and MLflow.

Examples (run from lab06/):
  python src/train.py                                   # train with src/config.yaml
  python src/train.py --set train.epochs=10 train.scheduler=cosine
  python src/train.py --stop-after-epoch 3              # simulate an interruption after epoch 3
  python src/train.py --resume results/checkpoints/last.pt   # continue from the checkpoint
"""
import argparse
from pathlib import Path

from pipeline import apply_overrides, load_config, run_training

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent / "config.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="overrides such as train.epochs=3")
    ap.add_argument("--stop-after-epoch", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()

    cfg = apply_overrides(load_config(a.config), a.set)
    res = run_training(cfg, run_name=a.run_name, stop_after_epoch=a.stop_after_epoch,
                       resume_from=a.resume, log_mlflow=not a.no_mlflow)
    if "test_acc" in res:
        print(f"Test accuracy: {res['test_acc'] * 100:.2f}% | peak memory {res['peak_mem_mb']:.0f} MB")
