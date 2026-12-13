"""Stage 1: load, clean and validate the NHTSA files -> data/interim/*.parquet.

Run from the project root:  python pipelines/run_ingestion.py
"""
import time

from recallradar.ingestion.validate import check_master
from recallradar.preprocessing.build_master import (
    build_complaints,
    build_investigations,
    build_recalls,
)
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("run_ingestion")


def main() -> None:
    cfg, start = load_config(), time.time()
    complaints, makes = build_complaints(cfg)
    recalls = build_recalls(cfg, makes)
    investigations = build_investigations(cfg, makes)
    log.info("All %d table rules passed", check_master(complaints, recalls, investigations, cfg))
    out = resolve(cfg["paths"]["interim"])
    for name, df in (("complaints", complaints), ("recalls", recalls),
                     ("investigations", investigations)):
        df.to_parquet(out / f"{name}.parquet", index=False)
        log.info("Saved %s.parquet: %s rows, %.0f MB", name, f"{len(df):,}",
                 (out / f"{name}.parquet").stat().st_size / 1e6)
    log.info("Ingestion finished in %.0f s", time.time() - start)


if __name__ == "__main__":
    main()
