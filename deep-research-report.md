# 执行摘要

本文提出一个**低耦合、模块化的本地决策模型（Local Decision Model，LDM）**技术方案，面向**10M–50M参数级别的轻量模型**，用于本机环境感知与工具调用。系统由**环境采集层、世界状态层、工具插件层、上下文构建层、决策模型接口、动作验证层、执行层和主循环**等模块组成，各模块之间通过**统一的JSON/Pydantic协议**交互，确保高度可替换和易扩展。每个模块职责清晰，接口定义明确，便于并行开发和测试，并留有训练接口以便未来迭代。方案中采用**结构化输入/输出**，放弃自然语言理解，使得模型只需处理结构化状态→动作决策问题，从而大幅降低对大规模预训练数据的依赖。

核心目标包括：**完整感知本机系统状态**（CPU、内存、网络、进程、文件等）、**高效可靠的工具调用**（如读写文件、系统命令、网络查询等）、**决策的正确性和安全性**（权限校验、操作沙箱化等）、**可观测和可测试的实现**（日志、快照、单元测试）、**训练数据导出和迭代能力**等。系统需满足的非功能要求包括：**安全隔离**（防止恶意代码执行）、**可观测性**（详尽日志和状态快照）、**可测试性**（模块化设计易于单元/集成测试）、**资源限制**（支持8GB显存或无GPU环境）、**性能指标**（决策延迟、吞吐量）等。

本文将按照模块分节详细阐述**协议定义、模块划分、接口示例、实现要点和验收测试**。同时给出**结构化决策模型的推荐架构**（实体/关系编码器+关系Transformer+多头输出）、**模型规模对比表**、**上下文构建流程的伪代码和流程图**、**状态存储设计**、**执行流程图**以及**开发里程碑表**等辅助材料。所有设计方案和接口均尽量参考官方文档和最佳实践，如PyTorch、Pydantic、ONNX Runtime等，以确保可实施性和稳定性。  

---

## 1. 关键目标与非功能需求

- **核心目标**：构建一个本地Agent决策系统，使模型能够根据**本机状态**决定**调用何种工具（以及参数）**。具体任务示例：读取配置文件、列目录、检查网络服务等。模型仅关注**状态→决策**流程，不处理自然语言。  
- **非功能要求**：  
  - **安全性**：所有工具调用必须经过权限校验和沙箱限制，禁止任意代码执行，避免敏感操作。  
  - **可观测性**：系统需记录详细日志，涵盖每个决策步骤、工具调用及结果、状态快照等，以便审计和调试。  
  - **可测试性**：模块化设计，保证每个组件（环境采集、世界状态、工具执行、决策模型等）都能单元测试，并支持模拟环境。  
  - **性能**：单步决策延迟目标**<100ms**（CPU/GPU上），工具调用并行度可配置。模型规模受限于可用资源（见下表）。  
  - **资源限制**：目标支持**无GPU**部署，也可在**8GB显存**GPU上运行。后续可支持GPU/ONNX加速。  

- **优先级与里程碑**：我们采用迭代方式开发和验证，各阶段以功能完整度为目标。关键里程碑包括环境采集稳定、状态存储有效、工具调用框架完成、基础决策回路可运行、集成可执行Agent、添加训练导出和完整测试。里程碑时间表将在第11节给出，并在下面表格中概览模型规模与资源匹配：  

  | 模型规模 (参数量) | 预估显存 (FP32) | 示例模型配置                    | 主要能力            |
  | :--------------: | :-------------: | :------------------------------ | :------------------ |
  | 10M（Tiny）      | **≤2GB**        | 6层 × 256 隐藏维度，4头           | 架构验证、简单工具调用 |
  | 20–30M（Small）  | **≤4GB**        | 8层 × 512 隐藏，8头             | 单步决策、少量工具  |
  | 50M（Medium）    | **≤6GB**        | 12层 × 768 隐藏，12头            | 多步决策、环境理解  |
  | 100M（Large, 选）| **≤8GB**        | 16层 × 1024 隐藏，16头           | 复杂场景验证        |

  *表：不同规模模型与显存需求（FP32）示例*。基于[15]，PyTorch 2.0+支持`torch.compile`加速，但初期不强依赖硬件优化，仅确保模型在上述资源下可稳定运行。

---

## 2. 核心协议与数据Schema

所有模块通过**JSON/Pydantic Schema**传输数据，确保低耦合和可替换性。以下定义五个关键协议，每个协议包含字段示例、类型和序列化示例，以及版本说明。

### 2.1 EnvironmentEvent / WorldState 协议

- **作用**：表示本机环境变化或快照。`EnvironmentEvent`记录一次采集结果（例如启动时、工具调用后）；`WorldState`保存系统当前各实体信息。
- **示例字段**（Pydantic示例）：  
  ```python
  class SystemState(BaseModel):
      os: str       # 操作系统名称
      version: str  # OS 版本
      arch: str     # 架构

  class HardwareState(BaseModel):
      cpu_count: int
      total_memory_gb: float

  class NetworkState(BaseModel):
      interfaces: List[str]    # 网络接口名列表
      ip_addresses: List[str]  # IP 地址列表

  class WorldState(BaseModel):
      system: SystemState
      hardware: HardwareState
      network: NetworkState
      cwd: str
      files: List[str]         # 目录下文件路径列表
      processes: List[int]     # 运行进程PID列表
      timestamp: datetime
      version: str = "1.0"
  ```
- **序列化示例**（JSON片段）：  
  ```json
  {
    "system": {"os": "linux", "version": "6.5.0", "arch": "x86_64"},
    "hardware": {"cpu_count": 8, "total_memory_gb": 31.5},
    "network": {"interfaces": ["eth0"], "ip_addresses": ["192.168.1.10"]},
    "cwd": "/home/user/project",
    "files": ["main.py","config.yaml","data/"],
    "processes": [1234, 2345],
    "timestamp": "2026-09-19T14:30:00Z",
    "version": "1.0"
  }
  ```
- **注意**：使用Pydantic可自动校验类型及生成JSON Schema；版本号字段用于后续协议演进。  

### 2.2 ToolSpec 协议

- **作用**：描述可用工具及其能力。  
- **示例字段**：  
  ```python
  class ToolParam(BaseModel):
      name: str
      type: str  # e.g., "string", "int", "list"
      description: str = ""
      required: bool = True

  class ToolSpec(BaseModel):
      tool_id: str             # 唯一标识，如 "filesystem.read"
      description: str         # 功能描述
      parameters: List[ToolParam]
      permissions: List[str]   # 需要的权限标签，如 ["read","system"]
      risk_level: str          # 安全级别，如 "low","high"
      version: str = "1.0"
  ```
- **序列化示例**：  
  ```json
  {
    "tool_id": "filesystem.read",
    "description": "Read a text file",
    "parameters": [{"name":"path","type":"string","description":"File path"}],
    "permissions": ["read"],
    "risk_level": "low",
    "version": "1.0"
  }
  ```
- **参考**：工具以JSON Schema形式注册，可参考Hugging Face的工具Schema设计。

### 2.3 Decision 协议

- **作用**：模型输出的决策结果。  
- **示例字段**：  
  ```python
  class Decision(BaseModel):
      action_type: str          # "tool_call" 或 "finish"
      tool_id: Optional[str]    # 调用工具ID
      target_id: Optional[str]  # 作用目标实体ID
      arguments: dict           # 工具参数
      version: str = "1.0"
  ```
- **序列化示例**：  
  ```json
  {
    "action_type": "tool_call",
    "tool_id": "filesystem.read",
    "target_id": "file:/home/user/project/config.yaml",
    "arguments": {"offset": 0, "limit": 4096},
    "version": "1.0"
  }
  ```
- **注意**：使用结构化字段（避免自由文本）保证解析可靠。`action_type="finish"`表示任务结束。

### 2.4 Observation 协议

- **作用**：工具执行结果或环境观察结果，用于更新状态或反馈给模型。  
- **示例字段**：  
  ```python
  class Observation(BaseModel):
      tool_id: str
      success: bool
      data: Optional[dict]     # 具体返回值，如文件内容、命令输出
      error: Optional[str]     # 错误信息（若有）
      timestamp: datetime
      version: str = "1.0"
  ```
- **序列化示例**：  
  ```json
  {
    "tool_id": "filesystem.read",
    "success": true,
    "data": {"content": "database: ..."},
    "error": null,
    "timestamp": "2026-09-19T14:30:05Z",
    "version": "1.0"
  }
  ```

### 2.5 Trajectory 记录协议

- **作用**：记录每一步完整轨迹，用于离线训练和评估。  
- **字段示例**：  
  ```python
  class TrajectoryStep(BaseModel):
      step: int
      state: dict        # WorldState 序列化
      context: dict      # 输入给模型的上下文
      decision: dict     # 模型输出的Decision
      observation: dict  # Observation结果
      next_state: dict   # 更新后的WorldState
  ```
- **示例**：每行一个JSON对象，如：  
  ```json
  {"step":1,"state":{...},"context":{...},"decision":{...},"observation":{...},"next_state":{...}}
  ```
- **保留与脱敏**：敏感信息（如用户凭证）应脱敏或摘要。使用版本字段实现协议演进兼容。

以上协议定义使各模块**低耦合交互**。只要协议格式不变，任何模块（Collector、数据库、模型、工具）都可替换升级。所有接口通过**Pydantic校验**确保字段完整和类型正确，方便在线调试。协议版本号字段用于未来演进。  

---

## 3. 模块划分与实现要点

系统分为下列模块，各自职责明晰、接口独立，便于并行开发和测试。所有模块间**仅传递上述协议格式的数据**。

### 3.1 环境采集器（Environment Collector）

- **职责**：从本机实时采集基础信息，填充`EnvironmentEvent/WorldState`。包括子模块：系统信息、硬件信息、文件系统、进程列表、网络配置、运行时环境。  
- **输入/输出**：无外部输入；输出标准化`WorldState` JSON。  
- **实现要点**：  
  - **System Collector**：使用`platform`, `os`模块获取OS、版本、架构、主机名、用户等。  
  - **Hardware Collector**：使用`psutil`获取CPU核数、内存、磁盘分区等。  
  - **Filesystem Collector**：使用`os`/`pathlib`扫描当前工作目录结构；注意限制深度或并行采集。  
  - **Process Collector**：使用`psutil.process_iter()`获取运行进程（PID、名称、用户、端口占用等）。  
  - **Network Collector**：使用`psutil.net_if_addrs/net_connections`和系统命令（如`ip`、`route`）采集网络接口、IP、路由、DNS、端口监听等。  
  - **Runtime Collector**：检测本机环境（Python版本、已安装工具、环境变量等）。  
- **替换实现**：Collector可以分为插件，如Linux/Windows差异化。输出**统一的JSON Schema**（见2.1）。  
- **验收标准**：`ldm inspect`等CLI应打印完整环境信息。测试覆盖不同OS/目录/网络配置，确保字段完整。

### 3.2 世界状态存储（World State）

- **职责**：维护结构化的本机状态模型。将Collector数据转为实体(Relation图)并提供查询接口。  
- **输入/输出**：输入Collector的`EnvironmentEvent` JSON；输出WorldState和查询结果。  
- **实现要点**：  
  - **实体建模**：定义**Entity**（Machine, User, File, Directory, Process, Socket, Port, Interface, IPAddress, Route, etc.）和**Relation**（例如File→Directory, Process→Socket, Socket→Port, etc）。实体用Pydantic模型表示，示例：  
    ```python
    class Entity(BaseModel):
        id: str       # 如 "file:/home/project/main.py"
        type: str     # "file", "process", ...
        attributes: dict  # 如 {"size":1024, "mtime":...}
        ...
    class Relation(BaseModel):
        source: str   # Entity ID
        name: str     # 关系名，如 "located_in","owns"
        target: str   # Entity ID
    ```  
  - **存储**：采用**SQLite**或轻量嵌入式DB保存实体和关系（参见3.7）。表设计简单：`entities(id, type, json_data)`、`relations(src, name, dst)`等。使用Pydantic的`.json()`作为存储值。  
  - **查询接口**：提供API如`get_entity(id)`, `find_entities(type=...)`, `find_relations(src=..., name=...)`等。所有调用通过**StateManager**抽象层访问。  
  - **状态快照与Diff**：每次工具调用前后生成快照，记录增删改。示例格式：  
    ```json
    {"added":[{"id":"file:/new.txt"}],"removed":[],"modified":[{"id":"proc:1234","attr":"status","old":"running","new":"stopped"}]}
    ```  
    用于观察和训练数据生成。  
- **验收标准**：能够回答状态查询（如“哪个进程监听8080端口？”、“当前工作目录下有哪些.py文件？”）。单元测试：插入测试实体检查查询正确性。

### 3.3 工具注册与插件系统（Tool Registry / Plugin）

- **职责**：动态管理可用工具插件并执行工具调用。  
- **输入/输出**：接收工具调用决策`Decision`，输出执行`Observation`。  
- **实现要点**：  
  - **Tool Registry**：扫描`tools/plugins/`目录下的插件定义，每个插件定义一个或多个`ToolSpec`实例，注册到统一`ToolCatalog`。例如：  
    ```python
    class ToolRegistry:
        def __init__(self): self.tools = {}
        def register(self, spec: ToolSpec, handler: Callable): ...
        def get_tool(self, tool_id) -> ToolSpec: ...
    ```  
    插件可以通过manifest（JSON/YAML）声明：`tool_id, version, params, permissions, risk`。例如：  
    ```json
    {"tool_id":"filesystem.read", "version":"1.0", "entry": "read_file_tool.py"}
    ```  
  - **插件示例**：  
    - `read_file`: 读文本文件内容，参数`path`。  
    - `list_dir`: 列出目录内容。  
    - `run_command`: 执行命令（需严格白名单或分割参数）。  
    - `get_process`: 查询进程详细信息（参数pid）。  
    - `get_network`: 获取网络连接状态。  
  - **权限与风险**：每工具定义权限标签和风险级别，如`read_file`需要`read`权限，低风险；`run_command`需要`execute`权限，高风险。作为Validator使用。  
  - **安全策略**：不使用`eval/exec`，命令执行严格拆解并白名单程序。使用子进程或sandox库（Docker/Seccomp）限制资源。  
- **替换实现**：通过插件机制，新增工具仅需放入插件目录，注册即可。核心代码无须修改。  
- **接口示例**：  
  ```python
  # 注册工具
  registry.register(ToolSpec(tool_id="filesystem.read", ...), handler=read_file_handler)
  # 执行工具
  spec = registry.get_tool("filesystem.read")
  result = spec.handler(**arguments)
  ```  
- **验收标准**：工具注册成功后，可通过Unit Test单独调用验证；例如`read_file(path)`返回正确内容。安全测试：非法路径或命令应被拒绝或异常。

### 3.4 上下文构建器（Context Builder）

- **职责**：从WorldState和任务信息中提取相关上下文，生成给模型的输入。  
- **输入**：`WorldState`、当前任务描述、可用工具列表、历史决策结果。  
- **输出**：结构化`DecisionContext` JSON，作为模型输入。  
- **实现要点**：  
  - **相关性筛选（Selection）**：根据任务类型和上下文过滤实体。例如任务为**“查找配置文件”**，只保留与项目目录相关的文件实体；任务为**“检查服务端口”**，保留对应进程和端口信息。  
  - **信息压缩（Compression）**：对大量数据进行摘要。例如对大文件只保留文件名+size，或对历史记录只保留最近几步；对网络连接只保留与任务相关的端口。  
  - **预算控制（Budget）**：限制输入规模（字符数或Token数），自动截断非关键信息。  
  - **格式化**：将筛选后的数据按照预定义JSON结构组织。例如：  
    ```json
    {
      "task": {"goal":"IDENTIFY_PORT_OWNER","parameters":{"port":8080}},
      "state": {
         "current_dir":"/home/user/project",
         "files":[{"path":"config.yaml","size":...",...}, ...],
         "processes":[{"pid":1234,"cmd":"python server.py"}, ...],
         "network":[{"port":8080,"status":"LISTEN","pid":1234}],
      },
      "tools":["filesystem.read","process.inspect","network.sockets"],
      "history":[ ... ]
    }
    ```  
  - **伪代码**示例：  

    ```python
    def build_context(world_state, task, tools, history):
        entities = relevance_filter(world_state, task)
        compressed = compress_entities(entities, budget=1024)
        return {
            "task": task.to_dict(),
            "state": compressed,
            "tools": [t.tool_id for t in tools],
            "history": history[-10:]
        }
    ```

  - **Mermaid流程图**（简示相关性与压缩流程）：

    ```mermaid
    flowchart TB
      A[World State] --> B{Relevance Scoring}
      B -->|High Score| C[Keep Entity]
      B -->|Low Score| D[Discard Entity]
      C --> E{Compress/Truncate}
      E --> F[Include in Context]
      D --> F
      F --> G[Format JSON Context]
    ```

- **验收标准**：对于给定任务，生成的Context包含充分相关信息，无关信息被过滤。测试：针对各种任务场景检查Context字段完整性和大小限制。  

### 3.5 决策模型接口（Decision Model Interface）

- **职责**：定义模型的输入输出接口并提供推理功能，模型本身仅依赖该接口。  
- **输入**：经过Context Builder的结构化`DecisionContext` JSON。  
- **输出**：`Decision` JSON（见2.3）。  
- **实现要点**：  
  - **模型结构**：建议**Decoder-only Transformer**，只使用结构化输入，不生成自然语言。包括：实体编码器、关系编码器、Transformer层、三个输出头（Action/Target/Arguments）。模型参数规模可配置（见第4节）。  
  - **输出格式**：模型输出`Decision`应严格匹配定义的Action/Tool/Target格式，最好采用`softmax`+`Beam Search`确保有效决策。  
  - **接口示例**：  
    ```python
    class DecisionModel:
        def decide(self, context: dict) -> dict:
            # context: dict from Context Builder
            # returns decision dict as per Decision schema
            ...
    model = MyDecisionModel(config)
    decision = model.decide(decision_context)
    ```  
  - **易替换**：只需符合`decide(context)`接口，允许使用Dummy策略、本地模型或远程API。  
- **验收标准**：使用Dummy/规则模型时能够驱动Agent Loop。模型接口通过单元测试返回合法Decision格式（工具ID在注册列表中，参数类型正确）。  

### 3.6 动作验证器（Validator）

- **职责**：校验模型提出的`Decision`是否合法、安全。拒绝非法动作并产生错误Observation。  
- **校验内容**：  
  - **工具合法性**：检查`tool_id`存在且已注册。  
  - **参数合法性**：参数字段符合工具Schema定义（类型、范围等）。  
  - **权限校验**：验证工具调用所需权限是否满足（如安全级别、目录读写权限）。  
  - **目标合法性**：`target_id`对应的实体在当前WorldState中存在，且符合工具预期（如读文件时目标应为文件实体）。  
- **失败策略**：对于不合法决策返回格式为：  
  ```json
  {"action_type":"invalid","reason":"PERMISSION_DENIED"}
  ```  
  Agent Loop检测到`invalid`后可终止或重试其他行动。  
- **实现要点**：使用Pydantic校验Decision结构，然后自定义逻辑检查。权限策略可基于预定义安全策略表。  
- **验收标准**：故意输入非法Decision，验证器正确拒绝并返回错误码。工具调用测试中参数错误时模型未执行操作。

### 3.7 执行器（Executor）

- **职责**：执行经过验证的工具调用并生成Observation。  
- **输入**：通过Validator后的`Decision`（含tool_id、parameters）。  
- **输出**：标准化`Observation` JSON。  
- **实现要点**：  
  - **调用处理**：根据`tool_id`选择相应handler执行。比如`filesystem.read`调用`with open(path)`, `run_command`使用`subprocess.run`。  
  - **沙箱与超时**：所有执行设置超时和资源限制。比如使用`subprocess.run(..., timeout=T)`确保不会无限挂起；高风险命令在容器中执行；捕获异常。  
  - **结果格式**：无论成功或失败，都应返回`Observation.success`、`data`/`error`。例如读文件成功时返回文件内容到`data`；若文件不存在则`success=false`并在`error`字段说明原因。  
  - **示例日志JSON**：每次执行记录日志，例如：  
    ```json
    {
      "tool_id":"filesystem.read","status":"executing",
      "command":"open('/etc/config')"
    }
    {
      "tool_id":"filesystem.read","status":"completed",
      "success":true,"duration_ms":12
    }
    ```  
  - **流程图**（简示Executor流程）：
    ```mermaid
    sequenceDiagram
        Actor Model
        participant Validator
        participant Executor
        participant OS
        Model->>Validator: Decision (tool_call)
        Validator->>Executor: validated tool, args
        Executor->>OS: 执行System Call/子进程
        OS-->>Executor: 返回结果/错误
        Executor-->>Model: Observation (success/data/error)
    ```  
- **验收标准**：执行合法工具调用得到预期结果。例如对真实文件调用`read_file`返回文件内容；对非法路径或超时触发错误Observations。

### 3.8 Agent Loop

- **职责**：协调各模块，形成完整决策-执行循环。  
- **流程**：  
  1. 收集（Collector更新State）。  
  2. 构建Context → 调用DecisionModel → 得到Decision。  
  3. 通过Validator过滤 → 通过Executor执行 → 获取Observation。  
  4. 更新WorldState（添加Observation结果）→ 记录Snapshot/Diff。  
  5. 重复直至`Decision.action_type="finish"`或达到轮次上限。  
- **实现要点**：**主逻辑独立于模型**，保证模型替换灵活。示例伪代码：  
  ```python
  state = world_state.load_initial()
  for step in range(MAX_STEPS):
      context = context_builder.build(state, task, tools, history)
      decision = model.decide(context)
      decision_valid = validator.validate(decision)
      if not decision_valid.ok:
          log("Invalid action, retry or abort")
          continue
      obs = executor.execute(decision_valid)
      state = world_state.apply(obs)  # update state
      if decision_valid.action_type=="finish":
          break
  ```
- **验收标准**：使用Dummy模型运行一个完整任务示例（如“读取config”），能循环调用工具并最终完成任务，无须人工干预。

---

## 4. 模型设计

- **架构建议**：结构化的决策模型，不处理自然语言。可以采用如下组件：  
  - **实体/关系编码器**：对Context中的每个实体和关系进行编码（可用线性层嵌入）。  
  - **Relation-aware Transformer**：类似图神经网络，可引入RoPE位置编码和关系增强机制。  
  - **输出头**：分成三个Head，分别预测`action_type`、`target_id`、`arguments`。Action Head可是分类器（softmax over工具列表+finish），Target Head根据实体ID分类，Arguments Head对数值或字符串字段分类或直接输出索引。  
- **参数规模配置**：推荐表格如下，根据GPU资源选择：  

  | 规模 | 层数 | 隐藏尺寸 | 头数 | 参数量 (≈) |
  |:----:|:----:|:--------:|:----:|:---------:|
  | 小 (10M)  | 6   | 256  | 4   | ~10M  |
  | 中 (20M)  | 8   | 512  | 8   | ~25M  |
  | 大 (50M)  | 12  | 768  | 12  | ~50M  |

- **输入格式示例** (`DecisionContext` JSON)：  
  ```json
  {
    "task":{"goal":"CHECK_CONFIG","parameters":{}},
    "state": {
      "cwd":"/home/user/project",
      "files":[{"id":"file:1","path":"/home/user/project/config.yaml","ext":".yaml"}],
      "processes":[{"id":"proc:123","cmd":"python3 app.py"}],
      "network":[{"port":8080,"status":"LISTEN","pid":123}]
    },
    "tools":["filesystem.read","list_directory","run_command"],
    "history":[]
  }
  ```
- **输出 `Decision` 示例**：  
  ```json
  {
    "action_type":"tool_call",
    "tool_id":"filesystem.read",
    "target_id":"file:1",
    "arguments":{"offset":0,"limit":2048}
  }
  ```
- **训练友好策略**：模型输入输出已结构化，有利于监督学习。训练时每一步可导出`(state, decision, observation, next_state)`轨迹数据。可以使用批量训练（batching JSON结构数据），或行为克隆（BC）/强化学习接口。数据增强可模拟不同环境状态。训练接口：`model.train_batch(context_batch, action_batch)`接受批次结构化输入。输出层使用交叉熵等损失评估Action/Target预测精度。  

---

## 5. 工具插件化

- **插件Manifest/Schema**：每个工具插件包含一个`manifest.json`，声明`tool_id, version, entrypoint, permissions, schema`。例如：  
  ```json
  {
    "tool_id": "filesystem.list",
    "version": "1.0",
    "description": "List directory contents",
    "entry": "list_dir.py",
    "permissions": ["read"],
    "risk_level": "low",
    "schema": {
      "type": "object",
      "properties": {"path": {"type": "string"}},
      "required": ["path"]
    }
  }
  ```
- **加载流程**：启动时扫描`tools/plugins/`文件夹，读取`manifest.json`，动态导入工具代码，并注册为`ToolSpec`。比如：  
  ```python
  for plugin_dir in plugin_dirs:
      manifest = load_json(plugin_dir+"/manifest.json")
      spec = ToolSpec(**manifest)
      handler = import_module(plugin_dir+"/"+manifest["entry"]).run
      registry.register(spec, handler)
  ```
- **权限与风险分级**：为每工具定义如`read/write/system/execute`等权限标签，并分配风险`low/medium/high`。在决策前由Validator检查。例如读取文件为低风险；运行Shell命令高风险，需权限。  
- **沙箱执行**：对于高风险工具（如`run_command`），建议：  
  - 禁用shell特性（使用`subprocess.run(["cmd","arg"])`传递参数列表），避免注入。  
  - 对命令白名单限制，或在容器/虚拟环境中执行。  
  - 限制执行时间和输出大小。  
- **示例插件**：  
  - *read_file.py*: 读取文件内容。  
  - *list_dir.py*: 列表目录。  
  - *run_command.py*: 调用命令行（受限）。  
  - *get_process.py*: 返回进程信息。  
  - *get_network.py*: 返回网络连接。  
- **注册/注销API示例**：  
  ```python
  # 注册新工具
  ToolRegistry.register(ToolSpec(tool_id="custom.echo", ...), handler=echo_handler)
  # 注销工具
  ToolRegistry.unregister("custom.echo")
  ```
- **安全策略**：插件导入时强制静态检查或签名验证；运行时记录日志，拒绝高危操作。  

---

## 6. 上下文构建（Context Builder）

- **选择策略（Selection）**：为每个任务定义相关实体规则，如**基于关键字匹配或规则模型**。例如任务“检查Python版本”只需关心Python运行时相关实体。可以构建**相关性打分**机制，实体得分高则纳入。  
- **压缩策略（Compression）**：对筛选出的实体执行简化，如文本摘要或统计特征提取。对于长文件可只读文件头；对于进程列表只保留与任务相关的前几个。  
- **历史截断**：保留最近N步决策结果，避免上下文膨胀。  
- **预算控制**：总体字符数/Token数超限时，按优先级裁剪最不相关的信息。  
- **伪代码**：  
  ```python
  def relevance_filter(state, task):
      # 简单示例：基于任务类型匹配相关实体
      if task.goal=="FIND_FILE":
          return [file for file in state.files if file.endswith(task.parameters["suffix"])]
      ...
  ```
- **Mermaid流程**（简化版）：
  ```mermaid
  graph LR
    A[WorldState] --> B{Filter by Task}
    B -->|Relevant| C[Compress Info]
    B -->|Irrelevant| D[Drop]
    C --> E{Check Budget}
    E -->|OK| F[ContextJSON]
    E -->|Overflow| G[Truncate History]
    G --> F
  ```

---

## 7. 状态存储（State Store）

- **方案**：推荐使用**SQLite + Pydantic**实现持久化和查询。  
- **表结构示例**：  
  - `entities(id TEXT PRIMARY KEY, type TEXT, data JSON)`  
  - `relations(src TEXT, name TEXT, dst TEXT)`  
  - `snapshots(id INTEGER PRIMARY KEY, timestamp, changes JSON)`  
- **Pydantic示例**：  
  ```python
  class EntityModel(BaseModel):
      id: str
      type: str
      attributes: dict
  ```
  存储时可用`attributes`的`.json()`字段。  
- **查询API**：通过StateManager提供抽象接口，例如：  
  ```python
  def find_entities(type=None, attr_contains=None):
      # 返回实体列表
      ...
  def find_relations(source=None, target=None, name=None):
      ...
  ```  
  内部执行SQL查询或GraphQL。  
- **Snapshot/Diff格式**：如第3节所述，记录结构中“added/removed/modified”。可用Pydantic `dict()`存储为JSON。  
- **导出训练数据**：提供工具将State快照和决策记录导出为JSONL文件，每行一个`TrajectoryStep`（见2.5）。可选择压缩或加密敏感字段。  

---

## 8. Validator 与 Executor 流程

- **验证规则**：如第3.6节所述，定义检查列表。可分类验证错误为“ToolNotFound”、“InvalidParams”、“PermissionDenied”等。  
- **权限模型**：采用**基于角色/标签**的机制，每工具声明所需权限集合，系统根据用户或安全上下文授予标签。Validator拒绝不匹配权限的调用。  
- **拒绝策略**：合法性校验失败则返回`Observation.success=false`，并分类错误类型。例如权限不足返回`error:"permission_denied"`。模型可根据`action_type=invalid`选择其他行动或终止。  
- **错误分类**：包括：输入格式错误、工具不存在、参数类型不符、权限不足、执行超时等。  
- **重试策略**：对于临时失败（如超时、资源竞争），可设计循环尝试或替代方案，但需要防止无限循环。  
- **超时与资源限制**：执行时统一设置超时（如默认5s）。对读写大文件/命令执行等设置限制，如最大输出大小。  
- **执行流程图**：见3.7中的时序图，可扩展展示错误处理分支。  
- **JSON日志格式**：举例：  
  ```json
  {
    "timestamp": "2026-09-19T14:30:01Z",
    "step": 3,
    "decision": {"tool_id":"filesystem.read",...},
    "validator": {"status":"ok"},
    "execution": {"status":"success","tool_id":"filesystem.read","duration_ms":10},
    "observation": {...}
  }
  ```
  每次行动记录成日志条目，便于审计和调试。

---

## 9. 轨迹与数据导出

- **记录格式**：每步记录结构化数据，示例（JSONL格式，每行为一个对象）：  
  ```json
  {
    "episode_id": "task123",
    "step": 5,
    "state": { ...WorldState JSON... },
    "context": { ...DecisionContext JSON... },
    "decision": { ...Decision JSON... },
    "observation": { ...Observation JSON... },
    "next_state": { ...WorldState JSON... }
  }
  ```
- **保留与脱敏**：轨迹中可能包含私有文件名或IP地址，需要脱敏或用占位符替代。版本号字段可帮助跟踪协议变更。  
- **数据标注**：可结合简单脚本生成带评价标签的数据集，如标记正确决策。  
- **导出工具**：提供`Exporter`模块，遍历存储中的轨迹记录，导出标准JSONL，支持过滤时间范围或任务类型。

---

## 10. 测试与评估指标

- **自动化测试场景**：  
  - *环境边界情况*：无网络、多网卡、只读文件系统、符号链接、无进程等。  
  - *工具失败*：文件不存在、命令错误、超时、权限拒绝。  
  - *并发情况*：多个Agent实例同时读写状态库。  
  - *协议兼容*：升级协议后数据格式兼容测试。  
- **关键指标**：  
  - **工具选择准确率**：模型选取正确工具的比例。  
  - **参数准确率**：工具参数完全正确的比例。  
  - **有效行动率**：模型输出合法（通过Validator）的比率。  
  - **任务完成率**：能在规定步骤内完成任务的比例。  
  - **恢复率**：遇到工具错误时模型成功改正并完成任务的比例。  
- **评估阈值**（示例基准）：在初步阶段可设：工具选择准确率≥90%，任务完成率≥80%。持续集成时使用回归测试，保证性能稳定。

---

## 11. 开发计划与里程碑

项目按阶段迭代开发。下表概览各阶段目标、产物、时间、人力预估及风险缓解。

| Phase | 周数(人周) | 产物/目标                                    | 资源需求       | 风险 & 缓解                                       |
|:-----:|:---------:|:-------------------------------------------|:--------------|:-----------------------------------------------|
| 0. 骨架 | 1 (1)    | 项目初始化（代码结构、依赖管理、CI脚本）     | 本地电脑      | 无，可快速启动                                 |
| 1. 环境采集 | 2 (2)    | 实现`environment`模块，输出WorldState JSON   | 本地电脑      | 不同OS接口差异—采用psutil+平台判断兼容        |
| 2. 状态存储 | 2 (2)    | SQLite/Pydantic存储，实体/关系建模          | 本地电脑      | 设计不合理导致查询慢—先简单实现后优化         |
| 3. 工具插件 | 2 (2)    | 插件框架和基础工具（读文件、列目录等）      | 本地电脑      | 安全漏洞—设定白名单和严格测试                 |
| 4. Validator/Executor | 2 (2) | 实现验证和执行逻辑，集成工具                | 本地电脑      | 错误未处理—增加异常捕获和回退逻辑             |
| 5. Context Builder | 2 (2)    | 初版相关性过滤和格式化逻辑                   | 本地电脑      | 过度过滤丢信息—提供可配置策略               |
| 6. 决策接口+Dummy | 2 (2)    | 决策接口实现，Dummy策略跑通循环            | 本地电脑      | 错误未捕获—日志记录和检查点                  |
| 7. 集成Agent Loop | 2 (2)    | 运行完整Pipeline，记录轨迹                 | 1 GPU(或无)   | 效率低—调整批量和延时策略                    |
| 8. 测试/CI  | 1 (1)    | 完善单元测试、集成测试；部署CI               | 需要CI环境    | 涵盖率低—持续补充测试用例                     |

- **硬件需求**：开发阶段最低只需8GB RAM+1块CPU/GPU；测试与小规模训练可在24GB显存GPU（如RTX 3090/4090）上进行。  
- **风险**：错误设计会导致系统无法协同。缓解方法是尽早进行单元和集成测试，模块接口稳定后再并行开发。

---

## 12. 项目结构与模板

**目录示例**：

```text
ldm/
├── core/                 # 核心协议和接口定义
│   ├── schemas/
│   │   ├── world_state.py
│   │   ├── tool_spec.py
│   │   ├── decision.py
│   │   └── observation.py
│   └── protocols/
│       ├── collector.py
│       ├── model_interface.py
│       └── executor.py
│
├── environment/          # 环境采集模块
│   ├── system.py
│   ├── hardware.py
│   ├── filesystem.py
│   ├── process.py
│   ├── network.py
│   ├── runtime.py
│   └── manager.py
│
├── world/                # 世界状态存储
│   ├── store.py          # SQLite操作
│   ├── manager.py       # 高层API
│   ├── entity.py
│   └── relation.py
│
├── tools/
│   ├── registry.py
│   ├── executor.py
│   ├── plugins/
│   │   ├── read_file/
│   │   │   ├── manifest.json
│   │   │   ├── read_file.py
│   │   │   └── schema.json
│   │   ├── list_dir/
│   │   └── run_command/
│   └── capability.py
│
├── context/
│   ├── builder.py
│   ├── selector.py
│   └── compressor.py
│
├── model/               # 决策模型实现
│   ├── transformer.py
│   ├── embeddings.py
│   ├── heads.py
│   └── decision_model.py
│
├── agent/
│   ├── loop.py
│   ├── scheduler.py
│   └── termination.py
│
├── executor/
│   ├── validator.py
│   ├── executor.py
│   └── sandbox.py
│
├── data/               # 轨迹与评估
│   ├── trajectory.py
│   └── exporter.py
│
├── tests/
│   ├── test_environment.py
│   ├── test_world_state.py
│   ├── test_tools.py
│   ├── test_context.py
│   ├── test_model.py
│   └── test_agent_flow.py
│
├── configs/
│   ├── small_model.yaml
│   └── ... 
│
├── cli/
│   └── ldm_cli.py
└── README.md
```

**关键文件模板**：

- *schemas/tool_spec.py*：  
  ```python
  from pydantic import BaseModel
  class ToolParam(BaseModel):
      name: str
      type: str
      description: str = ""
      required: bool = True
  class ToolSpec(BaseModel):
      tool_id: str
      description: str
      parameters: list[ToolParam]
      permissions: list[str]
      risk_level: str
      version: str = "1.0"
  ```
- *plugins/read_file/manifest.json*：  
  ```json
  {
    "tool_id": "filesystem.read",
    "description": "读取文本文件内容",
    "version": "1.0",
    "entry": "read_file.py",
    "permissions": ["read"],
    "risk_level": "low",
    "schema": {
      "type": "object",
      "properties": {
        "path": {"type": "string"}
      },
      "required": ["path"]
    }
  }
  ```
- *context/builder.py*（伪代码示例）：  
  ```python
  def build_context(state, task, tools, history):
      relevant = selector.select(state, task)
      compressed = compressor.compress(relevant)
      return {"task": task, "state": compressed, "tools": tools, "history": history[-5:]}
  ```
- *DecisionContext 示例*：见第4节JSON示例。
- *Trajectory record 示例*:  
  ```json
  {"episode_id":"E1","step":1,"state":{...},"context":{...},"decision":{...},"observation":{...},"next_state":{...}}
  ```

**CI流程建议**：  
- **Lint/Format**：自动检查Python代码风格（如flake8/pylint、black）。  
- **单元测试**：pytest覆盖所有模块，环境模拟和Edge case。  
- **静态分析**：安全扫描Tool插件目录。  
- **构建发布**：版本化代码包，生成文档（可能自动从Pydantic模型）。  

---

## 13. 参考与注释

- PyTorch 2.0+引入了`torch.compile`来加速模型推理，适用于性能优化。  
- Pydantic用于数据验证与Schema生成，是强类型JSON数据处理利器。  
- Hugging Face Tokenizers提供了快速的文本→张量转换。  
- ONNX Runtime支持将模型导出为ONNX并加载推理，关键类为`InferenceSession`。  
- psutil是跨平台系统信息库，可获取CPU/内存/网络/进程等数据。  

文中多处设计与官方库功能呼应，确保方案可实施。例如，使用Pydantic定义JSON Schema便于校验和自动文档；采用ONNX Runtime可加速推理。总体架构旨在模块化、可测试、可迭代，可直接作为开发规范和任务分配依据。各组件提供示例代码、测试指标和里程碑计划，便于团队按图施工。