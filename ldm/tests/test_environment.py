"""环境采集模块测试(方案 3.1 验收:字段完整、序列化、边界情况)。"""

from ldm.environment.filesystem import FilesystemCollector
from ldm.environment.manager import EnvironmentManager
from ldm.core.schemas.world_state import EnvironmentEvent, WorldState


def test_collect_world_state(workspace):
    manager = EnvironmentManager()
    state = manager.collect()
    assert isinstance(state, WorldState)
    assert state.version == "1.0"
    assert state.system.os
    assert state.system.arch
    assert state.hardware.cpu_count > 0
    assert state.hardware.total_memory_gb > 0
    assert state.processes, "至少应采集到部分进程 PID"
    assert "config.yaml" in state.files
    assert "data/" in state.files
    assert state.cwd == str(workspace)
    assert state.network.interfaces  # 至少有回环接口


def test_collect_event_roundtrip(workspace):
    event = EnvironmentManager().collect_event("startup")
    assert event.event_type == "startup"
    parsed = EnvironmentEvent.model_validate_json(event.model_dump_json())
    assert parsed.state.system.os == event.state.system.os
    assert parsed.version == "1.0"


def test_filesystem_collector_depth2(workspace):
    collector = FilesystemCollector(cwd=str(workspace), depth=2)
    files = collector.collect()["files"]
    assert "data/nested.txt" in files
    assert "src/main.py" in files


def test_filesystem_collector_truncates(workspace):
    collector = FilesystemCollector(cwd=str(workspace), max_entries=2)
    files = collector.collect()["files"]
    assert len(files) == 3  # 2 条 + 截断标记
    assert files[-1] == "...(truncated)"


def test_collector_failure_degrades():
    """单个采集器异常不阻塞整体(方案 10 节环境边界情况)。"""

    class Broken:
        name = "broken"

        def collect(self):
            raise RuntimeError("boom")

    manager = EnvironmentManager(collectors=[Broken()])
    state = manager.collect()
    assert state.system.os == "unknown"  # system 片段缺失时回退默认值
    assert isinstance(state, WorldState)
