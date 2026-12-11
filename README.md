# Truthing New York City Address Datasets

This project compares how three sources represent addresses for the same New York City buildings. It accompanied a poster presented at New York GeoCon 2025.

## What I compared

- **Property Address Directory (PAD)** from NYC Department of City Planning, including records stored as house-number ranges.
- **Citywide Street Centerline (CSCL) address points**, which represent individual addresses.
- **USPS address records** from a building-level composite file.

## How I checked agreement

I standardized building identification numbers (BINs), borough codes, ZIP codes, and house numbers, including hyphenated Queens numbers. I expanded PAD ranges into individual house numbers using the recorded parity where applicable. I then compared unique combinations of BIN, borough, ZIP code, and house number. For each BIN, I measured pairwise and three-source overlap using Jaccard similarity, the share of distinct keys that the sources had in common. These scores measure agreement among datasets. Establishing which address is correct would require independent verification.

## What I found

The saved comparison includes about **1.08 million BINs**. The output shows BINs with the same single key in all three sources and others where PAD and CSCL share a key while the USPS extract has a different one for the same BIN. Address ranges can also produce large differences in coverage. In one example, PAD yielded **859 comparison keys** for a BIN, and CSCL showed **one**, which PAD also contained. A shared key can therefore coexist with very low overall overlap.

## Notebooks

- [Data preparation](data_read_off.ipynb) selects fields and converts source extracts to Parquet.
- [Address comparison](read_parquet_off_copy.ipynb) normalizes keys, calculates overlap, and shows the saved outputs. To rerun it, supply the source extracts and update the local file paths.
