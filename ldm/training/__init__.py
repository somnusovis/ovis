"""训练子系统(自改进闭环)。

依赖方向(关键设计约束):
    Agent/Teacher → Trajectory → Dataset → Trainer → Model → Agent
训练代码只依赖 core 协议与轨迹格式,不反向依赖任何具体 Agent 实现;
Teacher 可替换为规则引擎/LLM/人工专家/多模型集成,产出同一种 Trajectory。

子包:
    teacher/       教师 Agent(协议 + 规则实现 + 集成 + LLM 扩展点)
    generator/     场景生成器(合成 World State / 工作区 / 模拟工具)与运行器
    dataset/       轨迹 → 训练样本
    sampler/       课程分级 + 困难样本过采样
    reward/        奖励函数(episode 打分,过滤失败轨迹,后续 RL 复用)
    trainer/       行为克隆训练器
    hard_examples/ 错题集存储(评估失败样本回灌)
    pipeline.py    生成→教学→训练→评估→错题回灌 的自改进闭环

SelfImprovementPipeline 惰性导出(避免与 evaluation 包的循环导入)。
"""

from typing import Any


def __getattr__(name: str) -> Any:
    if name == "SelfImprovementPipeline":
        from ldm.training.pipeline import SelfImprovementPipeline

        return SelfImprovementPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["SelfImprovementPipeline"]
