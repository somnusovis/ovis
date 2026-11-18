"""Phase 9 正式训练驱动(exp_large_001)。

用法:
    python -m ldm.training.exp_train --config ldm/configs/small_model.yaml --out runs/exp_large_001

产出:
    runs/exp_large_001/
    ├── config.yaml        训练使用的完整配置(副本)
    ├── train.log          每 epoch JSON 日志(prepare/epoch_done)
    ├── checkpoints/       best.pt(按 valid_loss)/ last.pt
    └── metrics.json       参数量/数据规模/损失曲线/每 epoch 全套指标
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import yaml

from ldm.model.decision_model import ModelConfig
from ldm.training.dataset.loader import load_split
from ldm.training.hard_examples.store import HardExampleStore
from ldm.training.trainer.bc import BCTrainer, build_model


def count_parameters(model) -> int:
    return sum(p.numel() for name in ("entity_encoder", "backbone", "action_head", "target_head", "args_head")
               for p in getattr(model, name).parameters())


def main() -> int:
    ap = argparse.ArgumentParser(prog="exp_train")
    ap.add_argument("--config", default="ldm/configs/small_model.yaml")
    ap.add_argument("--out", default="runs/exp_large_001")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--hard-examples", default=None,
                    help="错题回灌文件(HardExampleStore JSONL,如 runs/<prev>/hard_examples_round1.jsonl)")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config.yaml")
    data = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg = ModelConfig.from_dict(data["model"])
    tr = dict(data.get("training") or {})
    torch.set_num_threads(args.threads)
    torch.manual_seed(int(tr.get("seed", 20260919)))

    model = build_model(cfg)
    n_params = count_parameters(model)
    print(f"model parameters = {n_params:,}", flush=True)

    train_path = str(tr.get("train_data", "data/train.jsonl"))
    valid_path = str(tr.get("valid_data", "data/valid.jsonl"))
    train = load_split(train_path)
    valid = load_split(valid_path)
    dataset_meta = {
        "train_file": train_path, "valid_file": valid_path,
        "train_steps": len(train), "valid_steps": len(valid),
        "train_episodes": len({e.scenario_id for e in train}),
        "valid_episodes": len({e.scenario_id for e in valid}),
    }
    print(json.dumps(dataset_meta), flush=True)

    best = {"valid_loss": float("inf")}

    def on_epoch(report, stats: dict) -> None:
        if stats.get("valid_loss", float("inf")) < best["valid_loss"]:
            best["valid_loss"] = stats["valid_loss"]
            trainer.save(out / "checkpoints" / "best.pt")
        trainer.save(out / "checkpoints" / "last.pt")

    trainer = BCTrainer(
        model,
        batch_size=int(tr.get("batch_size", 64)),
        epochs=int(tr.get("epochs", 4)),
        hard_ratio=float(tr.get("hard_ratio", 0.0)),
        seed=int(tr.get("seed", 20260919)),
        log_path=out / "train.log",
        on_epoch=on_epoch,
    )
    hard_examples = HardExampleStore(args.hard_examples).all() if args.hard_examples else []
    print(json.dumps({"hard_examples": len(hard_examples),
                      "hard_ratio": float(tr.get("hard_ratio", 0.0))}), flush=True)
    report = trainer.train(train, hard_examples=hard_examples, valid_examples=valid)

    metrics = {
        "model": {
            "arch": cfg.arch if hasattr(cfg, "arch") else "relation_transformer",
            "layers": cfg.layers, "hidden_size": cfg.hidden_size, "num_heads": cfg.num_heads,
            "ffn_multiplier": cfg.ffn_multiplier, "hash_buckets": cfg.hash_buckets,
            "parameters": n_params,
            "tool_ids": list(cfg.tool_ids),
        },
        "loss_weights": {
            "action": 1.0, "target": cfg.bc_target_weight, "args_key": cfg.bc_args_weight,
        },
        "training_config": {**tr, "batch_size": int(tr.get("batch_size", 64)),
                            "epochs": int(tr.get("epochs", 4)), "seed": int(tr.get("seed", 20260919))},
        "dataset": dataset_meta,
        "train_report": report.summary(),
        "epoch_stats": report.epoch_stats,
        "loss_curve_last10": report.loss_curve[-10:],
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print(json.dumps(report.summary(), ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
