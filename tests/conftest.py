from __future__ import annotations

from pathlib import Path

import pytest

from config import Settings


@pytest.fixture
def isolated_settings(tmp_path: Path) -> Settings:
    """Settings pointed at a tmp Iceberg catalog + warehouse for integration tests."""
    data_dir = tmp_path / "data"
    cfg = Settings(
        data_dir=data_dir,
        iceberg_catalog_name="macro_copilot_test",
        iceberg_namespace="quant",
        iceberg_catalog_uri=f"sqlite:///{data_dir / 'iceberg' / 'catalog.db'}",
        iceberg_warehouse_uri=f"file://{data_dir / 'iceberg' / 'warehouse'}",
    )
    cfg.ensure_directories()
    return cfg
