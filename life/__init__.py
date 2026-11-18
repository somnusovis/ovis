"""life —— 自适应行为模型(Adaptive Behavior Model)。

LDM 的升级,不是替代:
  | LDM            | life(本层)        |
  |----------------|-------------------|
  | 完成任务       | 维持存在          |
  | 工具调用       | 行为选择          |
  | 成功率         | fitness(生存适应度)|
  | Teacher 轨迹   | 环境选择压力      |
  | trajectory     | life history      |
  | dataset        | evolution record  |

模块对应:
  config      —— 行为空间 / 宿主 / 个体 / 适应度 配置
  host        —— Host Environment Simulator(可 tick 的闭环)
  organism    —— Internal State(能量/健康/风险/认知/适应/副本/姿态)
  env         —— 闭环驱动(Gym 风格)
  fitness     —— Fitness Evaluator(生存评分)
  policies    —— 基线控制器(验证模拟器非退化)
  controller  —— 神经控制器(模块 3,参数化可演化)
  evolution   —— 演化引擎(模块 5,population → 选择 → 变异)
"""

from life.config import (
    ACTION_INDEX,
    BEHAVIORS,
    BEHAVIOR_SPECS,
    N_ACTIONS,
    N_POSTURES,
    POSTURES,
    FitnessConfig,
    HostConfig,
    LifeConfig,
    OrganismConfig,
)
from life.controller import (
    BaseController,
    LinearController,
    MLPController,
    make_controller,
)
from life.env import LifeEnv, random_policy, rollout
from life.evolution import (
    EvoConfig,
    EvoResult,
    evaluate,
    evaluate_per_seed,
    run_cem,
    run_es,
    run_evolution,
    save_results,
)
from life.fitness import EpisodeStats, compute_fitness
from life.host import HostSim, HostState
from life.organism import OBS_DIM, Organism, OrganismState
from life.policies import (
    AlwaysPolicy,
    EnergyOnlyPolicy,
    HeuristicPolicy,
    MonitorBlindRobustPolicy,
    RandomPolicy,
    ScriptedPolicy,
    default_baselines,
)

__all__ = [
    "ACTION_INDEX", "BEHAVIORS", "BEHAVIOR_SPECS", "N_ACTIONS", "N_POSTURES", "POSTURES",
    "FitnessConfig", "HostConfig", "LifeConfig", "OrganismConfig",
    "LifeEnv", "random_policy", "rollout",
    "EpisodeStats", "compute_fitness",
    "HostSim", "HostState",
    "OBS_DIM", "Organism", "OrganismState",
    "AlwaysPolicy", "EnergyOnlyPolicy", "HeuristicPolicy", "MonitorBlindRobustPolicy",
    "RandomPolicy", "ScriptedPolicy", "default_baselines",
    "BaseController", "LinearController", "MLPController", "make_controller",
    "EvoConfig", "EvoResult", "evaluate", "evaluate_per_seed",
    "run_cem", "run_es", "run_evolution", "save_results",
]
