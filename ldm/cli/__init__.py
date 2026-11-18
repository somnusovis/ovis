"""命令行入口(方案 12 节 cli/ldm_cli.py)。

惰性导入 main,避免 `python -m ldm.cli.ldm_cli` 的双重导入警告。
"""

from typing import Any


def __getattr__(name: str) -> Any:
    if name == "main":
        from ldm.cli.ldm_cli import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main"]
