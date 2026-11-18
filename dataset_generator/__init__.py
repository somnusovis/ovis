"""dataset_generator — LDM 训练数据自动生成系统(Synthetic World -> Structured Decision)。

依赖方向(设计约束 25 节):
    schema <- world <- scenario_generator
    schema <- tools
    scenario + task + ground_truth -> teacher -> trajectory -> dataset
外部只依赖 ldm.core.schemas / ldm.world.entity 的协议模型(复用,不重复定义)。
"""

__version__ = "0.1.0"
