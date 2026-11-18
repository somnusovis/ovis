"""pytest 共享夹具:临时工作区(含配置文件、子目录),供环境/工具/Agent 测试使用。"""

from __future__ import annotations

from pathlib import Path

import pytest

CONFIG_CONTENT = "database:\n  host: localhost\n  port: 5432\n"


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch) -> Path:
    """创建演示工作区并切换进去:
    config.yaml / notes.md / data/nested.txt / src/main.py
    """
    (tmp_path / "config.yaml").write_text(CONFIG_CONTENT, encoding="utf-8")
    (tmp_path / "notes.md").write_text("# notes\nhello\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "nested.txt").write_text("nested\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path
