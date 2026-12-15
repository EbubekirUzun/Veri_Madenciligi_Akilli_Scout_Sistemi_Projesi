"""
Depolama Katmanı: Parquet (hızlı analitik okuma-yazma) + SQLite / PostgreSQL (SQLAlchemy).
SQLAlchemy kurulu değilse standart kütüphane sqlite3 ile çalışır.
"""
from __future__ import annotations

import logging
import sqlite3

import pandas as pd

import config

log = logging.getLogger("scout.storage")


def save_parquet(df: pd.DataFrame, name: str) -> None:
    path = config.STORAGE_DIR / f"{name}.parquet"
    try:
        df.to_parquet(path, index=False)
    except Exception as err:  # noqa: BLE001 - karışık tipli sütunlar vb.
        log.warning("Parquet yazılamadı (%s): %s", path.name, err)


def load_parquet(name: str) -> pd.DataFrame | None:
    path = config.STORAGE_DIR / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def _engine():
    try:
        from sqlalchemy import create_engine

        return create_engine(config.DATABASE_URL)
    except ImportError:
        return None


def save_sql(df: pd.DataFrame, table: str, if_exists: str = "replace") -> None:
    """Basit (skaler) sütunları ilişkisel veritabanına yazar."""
    simple = df[[c for c in df.columns if df[c].map(lambda v: isinstance(v, (list, dict))).sum() == 0]]
    engine = _engine()
    if engine is not None:
        simple.to_sql(table, engine, if_exists=if_exists, index=False)
    else:
        with sqlite3.connect(config.SQLITE_PATH) as conn:
            simple.to_sql(table, conn, if_exists=if_exists, index=False)


def load_sql(query: str) -> pd.DataFrame:
    engine = _engine()
    if engine is not None:
        return pd.read_sql(query, engine)
    with sqlite3.connect(config.SQLITE_PATH) as conn:
        return pd.read_sql(query, conn)


def export_results(frames: dict[str, pd.DataFrame], basename: str) -> dict[str, str]:
    """Sonuçları CSV (her sayfa ayrı) ve tek bir Excel dosyası olarak dışa aktarır."""
    paths: dict[str, str] = {}
    for sheet, frame in frames.items():
        p = config.OUTPUT_DIR / f"{basename}_{sheet}.csv"
        frame.to_csv(p, index=False, encoding="utf-8-sig")
        paths[sheet] = str(p)
    try:
        xlsx = config.OUTPUT_DIR / f"{basename}.xlsx"
        with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
            for sheet, frame in frames.items():
                frame.to_excel(writer, sheet_name=sheet[:31], index=False)
        paths["excel"] = str(xlsx)
    except ImportError:
        log.info("openpyxl yok -> Excel atlandı (CSV yazıldı).")
    return paths
