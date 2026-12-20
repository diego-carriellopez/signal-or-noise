"""Build data/demog/us_population_by_age.parquet from UN WPP 2024.

Streams the 62 MB gzip, keeps only US single-age rows, writes a 116 KB parquet
and deletes the archive. Run once; signal_or_noise/demog.py reads the cache.
"""

from __future__ import annotations

import csv
import gzip
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from signal_or_noise import demog, net

URL = ("https://population.un.org/wpp/assets/Excel%20Files/"
       "1_Indicator%20(Standard)/CSV_FILES/"
       "WPP2024_PopulationBySingleAgeSex_Medium_1950-2023.csv.gz")


def main() -> int:
    demog.ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        gz = Path(td) / "wpp.csv.gz"
        print(f"downloading {URL.rsplit('/', 1)[1]} ...", flush=True)
        net.download(URL, gz, timeout=1500)
        print(f"  {gz.stat().st_size/1e6:.0f} MB; filtering to US single ages")
        rows = []
        with gzip.open(gz, "rt", encoding="utf-8-sig", newline="") as fh:
            for rec in csv.DictReader(fh):
                if rec.get("ISO3_code") == "USA" and rec.get("Variant") == "Medium":
                    rows.append((int(rec["Time"]), rec["AgeGrp"], float(rec["PopTotal"])))
    df = pd.DataFrame(rows, columns=["year", "age", "pop_thousands"])
    df["age_num"] = pd.to_numeric(df["age"].str.replace("+", "", regex=False), errors="coerce")
    df = df.dropna(subset=["age_num"])
    df["age_num"] = df["age_num"].astype(int)
    wide = df.pivot_table(index="year", columns="age_num", values="pop_thousands", aggfunc="sum")
    tmp = demog.CACHE.with_suffix(".parquet.tmp")
    wide.to_parquet(tmp)
    tmp.replace(demog.CACHE)
    print(f"wrote {demog.CACHE} -- {wide.shape[0]} years x {wide.shape[1]} ages, "
          f"{demog.CACHE.stat().st_size/1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
