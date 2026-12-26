# 上传 GitHub 前安全审计(2026-11-18)

范围:<workspace> 全库。方法:体积清点 + 密钥/口令模式扫描 + 内网地址/个人路径扫描 + 凭据文件搜寻 + Git 跟踪面规划。

## 结论

**未发现任何可直接利用的凭据。** 发现 1 类需脱敏信息(内网地址与主机用户名),已处理。以下为逐项结果。

## 1. 密钥与口令(通过)

- 扫描模式:`BEGIN * PRIVATE KEY`、`api_key`/`secret`/`password` 赋值、GitHub PAT(`ghp_`)、OpenAI 风格 key(`sk-`)、AWS key(`AKIA`)。
- 结果:**0 命中**。
- 凭据类文件(`id_rsa*`、`*.pem`、`*.key`、`*.pfx`、`*.ppk`、`.env*`、`*.netrc`、`*.pgpass`、`known_hosts`、`*.ovpn`):**0 个**。
- SSH 脚本 `scripts/watch-vm*.ps1`、`artifacts/electronic-v1/vm-session.py` 均为**运行时交互输入**,不存储口令(已复核)。

## 2. 内网地址与主机标识(已脱敏)

原值:内网 IP `<vm-host>` + 主机用户名 `<vm-user>` + VM 主机名 `<host-name>`(见 `AGENTS.md`、VM 文档、监视脚本、交付记录)。

处理:替换为占位符 `<vm-host>` / `<vm-user>@<vm-host>` / `/home/<vm-user>/` / `<host-name>` / `<workspace>`。第一轮脱敏 39 个文件(8 个文档与脚本、1 个设计文档、30 个 artifacts 报告/XML/脚本);复审(§9)发现首轮遗漏真实 VM 主机名(见 §9),补充脱敏 26 个文件(与首轮重叠 3 个),**合计 62 个文件**。示例:

```
AGENTS.md
artifacts/electronic-v1/DELIVERY.md
artifacts/electronic-v1/vm-session.py
docs/electronic-vm.md
docs/v3/implementation-map.md
docs/v3/limitations.md
scripts/watch-vm-v2.ps1
scripts/watch-vm.ps1
```

语义未变(仍指向"目标 VM",只是不再暴露地址)。复核残留 = 0(私有目录 `.workbuddy-ai/` 除外,见 §4)。保留下来的 `192.168.1.10` 仅出现在 `deep-research-report.md` 与 `ldm/tests/test_world_state.py`,是合成示例值,非真实设施。如需还原,把占位符换回本机记录的地址即可。

## 3. 个人路径与用户名(已脱敏)

- `digital-organism-plan.md`:`C:\Users\<user>` → `<workspace>`;`pytest-of-<user>` → `pytest-of-<user>` 占位。
- `.digital-organism-py`:本机 Python 解释器指针(含本机绝对路径),**已 gitignore**。
- 复核:非私有目录内个人路径残留 = 0。
- 复审注:历史测试报告(`full-regression*.xml` 等)中残留 `python` 与 `<workspace>\...` 形式的路径——本机解释器位置与项目工作区路径,不含用户名/主机名,无身份泄露,保留。

## 4. 不进版本库的内容(已写入 `.gitignore`)

| 类别 | 路径 | 原因 |
|---|---|---|
| 私有 Agent 记忆 | `.workbuddy-ai/` | 含工作日志与内网信息 |
| 本机解释器指针 | `.digital-organism-py` | 机器本地配置 |
| 世界数据库 | `runs/`、`data*/`、`*.sqlite3` | 合计 ~3.1 GB;机器本地实验状态 |
| Rust 构建产物 | `ovis-v3/target/` | 可重建 |
| 逐 run 原始账本 | `studies/**/raw/*.jsonl`、`studies/v3/sweep/*/raw/` | 231 MB;`ucanary study` 可复现 |
| 临时目录 | `.tmp-*/`、`.tmp_pytest_*/`、`__pycache__/` | 缓存 |
| 可重建压缩包 | `artifacts/**/*.zip`、`artifacts/**/*.tgz` | 打包脚本可重建;复审(§9-6)确认 tgz 归档元数据与内部文件未脱敏,一并移出 |
| 旧一次性日志 | `runs_*.log` | 已被 studies/ 取代 |

保留(证据价值高、体积小):`studies/**/summaries/`、`report.md`、`manifest.json`、`raw/metrics-*.json`、`studies/v3-baseline/source-sha256-*.json`。

## 5. 内容侧提醒(非机密,但公开前请确认)

- `studies/v3/canary-groups/results.jsonl` 等含逐种子实验数据;全部为本机生成的合成结果,无第三方数据。
- `docs/` 与 `studies/` 中的效能数字、失败记录均为真实结果,含负面结论(SNN 未达基线)——按项目纪律应保留,不删改。
- 旧线 `life/`、`ldm/`、`dataset_generator/` 为历史研究代码,已确认无凭据;如不希望公开可移入单独私有仓库。

## 6. 上传前最后三步(建议在目标机执行)

1. `git status --short` 复核跟踪面(应仅含源码/配置/文档/汇总数据);
2. `git ls-files | xargs -I{} sha256sum {} > /tmp/pre-push.sha256` 留档;
3. 用 GitHub 的 secret scanning(推送后自动)再兜底一次。

## 7. 当前仓库状态(本地)

- 仓库已推送到公开远端 `https://github.com/somnusovis/ovis`(分支 `main`,首个提交 `Initial import`)。
- 跟踪文件 **712 个**;`.git` 体积(git gc 后实测)**pack 3.24 MiB / `.git` 目录共 3.38 MB**;`.gitignore` 排除约 3.3 GB 本地数据。
- `git grep` 全历史终查:内网 IP / 主机名(含 VM 主机名,见 §9)/ 用户名 / 私钥模式 **0 命中**。

## 8. 旧树完整性(脱敏后的诚实账)

以 `studies/v3-baseline/source-sha256-20261024.json` 为基线,与最新快照 `source-sha256-20261118.json` 比对:

- **代码目录改动:0**(`simulation/`、`life/`、`ldm/`、`dataset_generator/`、`bridge/`、`soft_environment/` 全部未变)。
- 变更 8 个文件,全部是 §2 的脱敏目标:`AGENTS.md`、`README.md`、`docs/electronic-v2-design.md`、`docs/electronic-v23.md`、`docs/electronic-v24.md`、`docs/electronic-vm.md`、`scripts/watch-vm.ps1`、`scripts/watch-vm-v2.ps1`。哈希变化是脱敏的预期结果,语义不变。
- 删除:0。新增:13(本轮文档与审计产物)。
- 结论:**没有一行运行代码被改动**;旧世界行为与测试基线不受影响(120 项 v3 测试、旧版 pytest 结论均与本次提交无关的改动隔离)。

## 9. 复审记录(第二轮与第三轮,推送前)

首轮完成后、首次推送前的独立复审发现并处理了以下问题:

1. **VM 主机名残留(已修复)**:首轮把 Windows 主机名脱敏为 `<host-name>`,但漏掉了真实 VM 主机名(残留在 26 个已跟踪文件:pytest XML 的 `hostname=` 属性、运行状态 JSON、交付文档)。已全部替换为 `<host-name>`,与首轮合计去重后共 **62 个文件**。
2. **审计报告自身泄密(已修复)**:本报告 §2 曾以明文写出原始 VM 用户名;已改为占位符 `<vm-user>`。教训:审计产物本身也要过一遍自己定的扫描模式。
3. **数字修正**:§7 跟踪文件数 713 → 715(首轮两次 amend 之间的漂移);`.git` 体积按 gc 后实测更新。
4. **本地悬空对象清理**:首轮 3 次 amend 使脱敏前的原始文件(含真实 IP/主机名/用户名)以不可达对象形式留在本地 `.git/objects`——`git push` 不会推送它们,但**整目录打包上传会带上**。已执行 `git reflog expire --expire=now --all` + `git gc --prune=now`,并以 `git fsck --unreachable` 复核为 0。
5. **补充核查(均通过)**:全量 IPv4 枚举(残留仅 127.0.0.1 / 0.0.0.0 / 合成 10.x / 合成 192.168.1.10)、MAC 地址(合成)、JSON `user`/`owner` 字段(数据集合成用户名)、URL 内嵌凭据、JWT、ssh 公钥、内网域名后缀、email、gitlink(嵌套仓库)、`.git/config` 与 `.git/info/exclude`、提交作者身份(`OVIS <ovis@local>`,无个人邮箱)。
6. **已跟踪二进制归档未脱敏(第三轮,已修复)**:`git grep` 只查文本,第三轮二进制普查发现 3 个已跟踪 `*.tgz` 结果归档泄露三重:tar 头元数据 owner=VM 用户名、内部文件 `/home/<vm-user>/...` 路径、XML `hostname="<host-name>"`。已按 zip 同政策(`.gitignore` + `git rm --cached`)移出跟踪面,归档保留在本地磁盘;归档内各文件的脱敏版均以单文件形式在树中,证据无损失。其余二进制仅 6 个公共 pip wheel,无用户数据。

## 10. 2026-12-26 复审修复记录(已推送)

针对公开仓库复审提出的 6 项,逐项处理:

1. **机制性泄漏修复(主机名/用户名)**:`simulation/host_privacy.py` 新增 `public_hostname()`(返回 `host-<sha256 前12位>` 伪名)与 `redact_sensitive()`;四个 runtime(`electronic/`、`electronic_v2/`、`electronic_v23/`、`electronic_v24/` 的 `measure()`)改用伪名;`scripts/electronic-preflight.py` 主机名改伪名、`executable` 只留文件名;`ldm/training/teacher/llm.py::build_prompt` 对 `task/state/history` 做深度脱敏(hostname→伪名、user→`<user>`、home 路径→`<path>`),并泛化了账号相关的 docstring。`ldm/privacy.py` 为同契约的本地实现。
2. **`.gitignore` 误伤修复**:`data/`、`runs/`、`data_v2/`、`data_v3_mine/` 改为根锚定 `/data/` 等;补回 `ldm/data/__init__.py`、`exporter.py`、`trajectory.py` 三个源码文件(此前被误忽略,导致 public 仓库 ldm CLI 导入失败)。
3. **manifest 哈希残留**:`analysis/old_tree_manifest.py` 的 `SOURCE_ROOT_FILES` 移除 `.digital-organism-py`;4 个 `source-sha256-*.json` 删除该键并更新 `file_count`。
4. **绝对路径**:跟踪面内 `D:\ovis1` → `<workspace>`、`D:\Python\python.exe` → `python`,共 13 个文本文件。
5. **推送前闸门**:新增 `scripts/privacy-scan.py`(扫描凭据/私钥模式、`C:\Users\<非占位>`、`/home/<非占位>`、`pytest-of-<非占位>`、私有 IP、`DESKTOP-` 主机名及当前机器 hostname/username;合成测试数据有显式 allowlist)与 `.githooks/pre-push`;本地已设 `git config core.hooksPath .githooks`。
6. **未在本轮处理的低风险项(如实记录)**:① 历史 `artifacts/` 中 Windows/WSL/Ubuntu 内核版本等环境指纹仍在(非身份信息);② `ldm` 采集器本身仍会读取本机 hostname/user 用于本地状态(仅外部 LLM 边界已脱敏);③ 旧 `ldm` 训练注释里的模型名已泛化,其余账号历史不留存。

验证:v3 `cargo test --workspace --offline` 120 项全绿;`ldm/tests/test_llm_teacher.py`、`test_training_teacher.py`、`simulation/tests/test_runtime.py`、`test_electronic_v24.py` 全通过;`scripts/privacy-scan.py` 输出 `privacy scan clean`。
