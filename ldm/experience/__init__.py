"""Experience Layer(Phase 11):推理侧经验记忆。

经验 = 结构化策略,推理时检索并编译为 logits 偏置注入,模型权重不动。
与训练侧的 `ldm.training.hard_examples` 互补而非替代:

- `hard_examples`  :失败 → 训练样本 → **改权重**(训练侧)
- `experience`     :失败 → 策略 → **推理时注入**(推理侧)

流水线:
    collect        → 冻结策略在新 episode 上的完整轨迹
    failure_classifier → 闸门:REAL_FAILURE / SYNTHETIC_PROTOCOL_MISMATCH / TOOL_FAILURE / LABEL_AMBIGUITY
    extractor      → REAL_FAILURE 聚合为结构化 Experience
    store          → JSONL 持久化
    retriever      → canonical_key 精确匹配
    compile        → Experience → BiasPair(logits 后处理)
"""

from ldm.experience.collect import collect, load_policy, rollout_with_trace
from ldm.experience.compile import BiasPair, compile_all, compile_experience
from ldm.experience.extractor import mine
from ldm.experience.failure_classifier import classify_all, classify_failure, summarize
from ldm.experience.inject import Injector
from ldm.experience.retriever import Retriever
from ldm.experience.schema import Experience, ExperienceThen, ExperienceWhen
from ldm.experience.store import ExperienceStore

__all__ = [
    # schema
    "Experience",
    "ExperienceWhen",
    "ExperienceThen",
    # pipeline
    "load_policy",
    "rollout_with_trace",
    "collect",
    "classify_failure",
    "classify_all",
    "summarize",
    "mine",
    "ExperienceStore",
    "Retriever",
    "Injector",
    # injection
    "BiasPair",
    "compile_experience",
    "compile_all",
]
