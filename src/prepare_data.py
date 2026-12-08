"""Ingest both sheets of UCI Online Retail II (.xlsx) into a fast Parquet table."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_XLSX = PROJECT_ROOT / "data" / "raw" / "online_retail_II.xlsx"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PARQUET_PATH = PROCESSED_DIR / "transactions.parquet"


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    xl = pd.ExcelFile(RAW_XLSX, engine="openpyxl")
    print("Workbook sheets:", xl.sheet_names)

    frames = []
    for sheet in xl.sheet_names:
        part = xl.parse(sheet)
        part["Invoice"] = part["Invoice"].astype(str).str.strip()
        part["StockCode"] = part["StockCode"].astype(str).str.strip()
        part["Description"] = part["Description"].astype(str).str.strip()
        part["Country"] = part["Country"].astype(str).str.strip()
        part["InvoiceDate"] = pd.to_datetime(part["InvoiceDate"])
        print(
            f"  Sheet '{sheet}': {len(part):,} rows | "
            f"{part['InvoiceDate'].min()} -> {part['InvoiceDate'].max()}"
        )
        frames.append(part)

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"Customer ID": "CustomerID"})

    # Check exact row duplicates (known overlap between Dec 1-9, 2010 across sheets + POS repeats)
    before = len(df)
    exact_dups = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Combined: {before:,} rows | Exact duplicates dropped: {exact_dups:,} | Net rows: {len(df):,}")

    df["revenue"] = df["Quantity"] * df["Price"]
    df["is_cancellation"] = df["Invoice"].str.startswith("C")
    df.to_parquet(PARQUET_PATH, index=False)
    print(f"Saved -> {PARQUET_PATH.name} ({PARQUET_PATH.stat().st_size / (1024**2):.1f} MB)")


if __name__ == "__main__":
    main()
