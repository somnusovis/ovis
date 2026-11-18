"""行为克隆(BC)训练器:第一阶段"Agent 教模型"的落地。

输入:DatasetExample 列表(context → 教师正确动作)。
输出:训练后的 TorchDecisionModel + TrainReport(每 epoch 损失曲线与全套指标)。

- 支持外部指定验证集(valid_examples,Phase 9 用独立 valid.jsonl,
  防同 episode/同场景泄漏);未指定时退回按场景切分;
- 每 epoch 记录 train_loss / valid_loss / action / target / argument /
  exact_decision / invalid_action_rate;
- 按 level 课程分批,每批混入困难样本;
- checkpoint 保存/恢复配置与全部子模块权重。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ldm.model.decision_model import ARG_KEYS, ModelConfig, TorchDecisionModel
from ldm.training.dataset.dataset import DatasetExample
from ldm.training.sampler.sampler import CurriculumSampler


@dataclass
class TrainReport:
    epochs: int
    steps: int
    loss_curve: list[float] = field(default_factory=list)          # 每 step 训练损失
    epoch_train_loss: list[float] = field(default_factory=list)    # 每 epoch 平均训练损失
    valid_loss_curve: list[float] = field(default_factory=list)    # 每 epoch 验证损失
    val_action_accuracy: list[float] = field(default_factory=list)
    epoch_stats: list[dict[str, float]] = field(default_factory=list)
    train_examples: int = 0
    val_examples: int = 0
    hard_examples_used: int = 0
    elapsed_seconds: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs,
            "steps": self.steps,
            "final_loss": self.loss_curve[-1] if self.loss_curve else None,
            "final_train_loss": self.epoch_train_loss[-1] if self.epoch_train_loss else None,
            "final_valid_loss": self.valid_loss_curve[-1] if self.valid_loss_curve else None,
            "final_val_action_accuracy": self.val_action_accuracy[-1] if self.val_action_accuracy else None,
            "final_epoch_stats": self.epoch_stats[-1] if self.epoch_stats else None,
            "train_examples": self.train_examples,
            "val_examples": self.val_examples,
            "hard_examples_used": self.hard_examples_used,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
        }


def decision_metrics(pred: dict[str, Any], label: dict[str, Any], context: dict[str, Any]) -> dict[str, bool]:
    """单步对比:action / target / arguments / exact + 有效性。"""
    pred_tool = pred.get("tool_id") if pred.get("action_type") == "tool_call" else None
    label_tool = label.get("tool_id") if label.get("action_type") == "tool_call" else None
    action_ok = (pred.get("action_type") == label.get("action_type")) and (pred_tool == label_tool)
    if label.get("action_type") == "tool_call":
        target_ok = pred.get("target_id") == label.get("target_id")
        args_ok = (pred.get("arguments") or {}) == (label.get("arguments") or {})
    else:
        target_ok = True
        args_ok = True
    invalid = False
    if pred.get("action_type") == "tool_call":
        tools = context.get("tools") or []
        if pred_tool not in tools:
            invalid = True
        elif pred.get("target_id") is not None:
            entities = (context.get("state") or {}).get("entities") or []
            if entities and pred["target_id"] not in {e.get("id") for e in entities}:
                invalid = True
        if any(k not in ARG_KEYS for k in (pred.get("arguments") or {})):
            invalid = True
    return {
        "action_ok": action_ok,
        "target_ok": target_ok,
        "args_ok": args_ok,
        "exact_ok": action_ok and target_ok and args_ok,
        "invalid": invalid,
    }


class BCTrainer:
    def __init__(
        self,
        model: TorchDecisionModel,
        batch_size: int = 16,
        epochs: int = 3,
        hard_ratio: float = 0.3,
        val_ratio: float = 0.2,
        seed: int = 0,
        log_path: str | Path | None = None,
        on_epoch: Any = None,
    ):
        self.model = model
        self.batch_size = batch_size
        self.epochs = epochs
        self.hard_ratio = hard_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.log_path = Path(log_path) if log_path else None
        self.on_epoch = on_epoch

    # -- 日志 -----------------------------------------------------------------
    def _log(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=True)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        print(line, flush=True)

    # -- 评估 -----------------------------------------------------------------
    def evaluate_examples(self, examples: list[DatasetExample], batch_size: int = 128) -> dict[str, float]:
        """离线逐步指标:action/target/argument/exact 准确率 + 无效率。"""
        model = self.model
        n = len(examples)
        counts = {"action": 0, "target": 0, "args": 0, "exact": 0, "invalid": 0, "total": 0}
        for start in range(0, n, batch_size):
            chunk = examples[start:start + batch_size]
            preds = model.decode_batch([e.context for e in chunk])
            for pred, example in zip(preds, chunk):
                m = decision_metrics(pred, example.label, example.context)
                counts["total"] += 1
                counts["action"] += int(m["action_ok"])
                counts["target"] += int(m["target_ok"])
                counts["args"] += int(m["args_ok"])
                counts["exact"] += int(m["exact_ok"])
                counts["invalid"] += int(m["invalid"])

        def ratio(k: str) -> float:
            return round(counts[k] / counts["total"], 4) if counts["total"] else 0.0

        return {
            "action_accuracy": ratio("action"),
            "target_accuracy": ratio("target"),
            "argument_accuracy": ratio("args"),
            "exact_decision_accuracy": ratio("exact"),
            "invalid_action_rate": ratio("invalid"),
            "examples": counts["total"],
        }

    def _valid_loss(self, valid_examples: list[DatasetExample], batch_size: int = 128) -> float:
        model = self.model
        total, n = 0.0, 0
        for start in range(0, len(valid_examples), batch_size):
            chunk = valid_examples[start:start + batch_size]
            prepared = [model.label_indices(e.context, e.label) for e in chunk]
            total += model.evaluate_loss(prepared) * len(chunk)
            n += len(chunk)
        return round(total / max(1, n), 4)

    # -- 训练 -----------------------------------------------------------------
    def train(
        self,
        examples: list[DatasetExample],
        hard_examples: list[DatasetExample] | None = None,
        valid_examples: list[DatasetExample] | None = None,
    ) -> TrainReport:
        t0 = time.time()
        hard_examples = hard_examples or []
        sampler = CurriculumSampler(batch_size=self.batch_size, hard_ratio=self.hard_ratio, seed=self.seed)
        if valid_examples is not None:
            train_set, val_set = list(examples), list(valid_examples)
        else:
            train_set, val_set = sampler.split(examples, val_ratio=self.val_ratio)

        report = TrainReport(
            epochs=self.epochs,
            steps=0,
            train_examples=len(train_set),
            val_examples=len(val_set),
            hard_examples_used=len(hard_examples),
        )
        if not train_set:
            return report

        # 特征只构建一次并跨 epoch 复用(tokenization 是主要 CPU 开销)
        self._log({"event": "prepare_features", "train": len(train_set), "valid": len(val_set)})
        prepared_by_id = {id(e): {**self.model.label_indices(e.context, e.label), "_example": e}
                          for e in train_set}
        for e in hard_examples:
            prepared_by_id[id(e)] = {**self.model.label_indices(e.context, e.label), "_example": e}

        import torch

        torch.manual_seed(self.seed)
        for epoch in range(1, self.epochs + 1):
            epoch_losses: list[float] = []
            n_batches = 0
            for batch in sampler.curriculum_batches(train_set, hard_examples, epochs=1):
                prepared = [prepared_by_id[id(e)] for e in batch]
                loss = self.model.train_prepared(prepared)
                epoch_losses.append(loss)
                report.loss_curve.append(loss)
                report.steps += 1
                n_batches += 1
            epoch_mean = round(sum(epoch_losses) / max(1, len(epoch_losses)), 4)
            report.epoch_train_loss.append(epoch_mean)

            stats: dict[str, float] = {"epoch": epoch, "train_loss": epoch_mean, "batches": n_batches}
            if val_set:
                v_loss = self._valid_loss(val_set)
                metrics = self.evaluate_examples(val_set)
                report.valid_loss_curve.append(v_loss)
                report.val_action_accuracy.append(metrics["action_accuracy"])
                stats.update({"valid_loss": v_loss, **metrics})
            report.epoch_stats.append(stats)
            self._log({"event": "epoch_done", **stats})
            if self.on_epoch is not None:
                self.on_epoch(report, stats)

        report.elapsed_seconds = time.time() - t0
        return report

    def _action_accuracy(self, examples: list[DatasetExample]) -> float:
        """验证集上的工具选择准确率(方案 10 节指标)。"""
        return self.evaluate_examples(examples)["action_accuracy"]

    # -- checkpoint -------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        import torch

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), out)

    def load(self, path: str | Path) -> None:
        import torch

        self.model.load_state_dict(torch.load(Path(path), weights_only=False))


def build_model(config: ModelConfig | None = None) -> TorchDecisionModel:
    """便捷工厂(torch 不可用时给出可读错误)。"""
    try:
        return TorchDecisionModel(config)
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("BC 训练需要 torch: pip install torch") from exc
