"""课程采样器:按难度分级训练 + 困难样本按比例混入(用户设计中的 Level 1→8 渐进)。

- curriculum_batches:按 level 升序产出批次,小模型先学会单步选择,
  再逐步上难度,避免一开始被随机长尾淹没;
- 每批混入 hard_ratio 比例的困难样本(来自 HardExampleStore),
  让错题持续参与训练。
"""

from __future__ import annotations

import random
from typing import Iterator, Sequence

from ldm.training.dataset.dataset import DatasetExample

SOURCE_HARD = "hard_example"


class CurriculumSampler:
    def __init__(self, batch_size: int = 32, hard_ratio: float = 0.3, seed: int = 0):
        self.batch_size = batch_size
        self.hard_ratio = hard_ratio
        self._rng = random.Random(seed)

    def curriculum_batches(
        self,
        examples: Sequence[DatasetExample],
        hard_examples: Sequence[DatasetExample] = (),
        epochs: int = 1,
    ) -> Iterator[list[DatasetExample]]:
        """按 level 升序逐级产出训练批次;每批按 hard_ratio 混入困难样本。"""
        by_level: dict[int, list[DatasetExample]] = {}
        for example in examples:
            by_level.setdefault(example.level or 0, []).append(example)
        hard = [e for e in hard_examples if e.source == SOURCE_HARD] or list(hard_examples)

        for _ in range(max(1, epochs)):
            for level in sorted(by_level):
                pool = list(by_level[level])
                self._rng.shuffle(pool)
                for start in range(0, len(pool), self.batch_size):
                    batch = pool[start : start + self.batch_size]
                    if hard and self.hard_ratio > 0:
                        n_hard = max(1, int(len(batch) * self.hard_ratio))
                        batch = batch + [self._rng.choice(hard) for _ in range(min(n_hard, len(hard)))]
                    yield batch

    def split(self, examples: Sequence[DatasetExample], val_ratio: float = 0.2) -> tuple[list[DatasetExample], list[DatasetExample]]:
        """按场景切分训练/验证集(同场景样本不跨集,防泄漏)。"""
        by_scenario: dict[str, list[DatasetExample]] = {}
        for example in examples:
            by_scenario.setdefault(example.scenario_id or "_", []).append(example)
        scenario_ids = sorted(by_scenario)
        self._rng.shuffle(scenario_ids)
        n_val = int(len(scenario_ids) * val_ratio)
        val_ids = set(scenario_ids[:n_val])
        train: list[DatasetExample] = []
        val: list[DatasetExample] = []
        for sid in scenario_ids:
            (val if sid in val_ids else train).extend(by_scenario[sid])
        return train, val
