# Truthing New York City Address Datasets

This project compares how three sources represent addresses for the same New York City buildings. It accompanied a poster presented at New York GeoCon 2025.

**[View the GeoCon 2025 poster (PDF)](NYC_Address_Datasets_GeoCon_2025_Poster.pdf)**

## What I compared

- **Property Address Directory (PAD)** from NYC Department of City Planning, including records stored as house-number ranges.
- **City Street Centerline (CSCL) address points**, which represent individual addresses.
- **USPS address records** obtained through Melissa and linked to BINs in NYC Emergency Management’s Building Composite dataset.

## How I checked agreement

I standardized building identification numbers (BINs), borough codes, ZIP codes, and house numbers, including hyphenated Queens numbers. I expanded PAD ranges into individual house numbers using the recorded parity where applicable. I then compared unique combinations of BIN, borough, ZIP code, and house number. For each BIN, I measured pairwise and three-source overlap using Jaccard similarity, the share of distinct keys that the sources had in common. These scores measure agreement among datasets. Establishing which address is correct would require independent verification.

## What I found

The GeoCon poster reports results for **1,082,707 BINs**. USPS and CSCL had the strongest citywide agreement (mean Jaccard **0.940**), while PAD and USPS had the weakest pairwise agreement (**0.738**). Mean three-source agreement was **0.729**. PAD averaged **1.67** address keys per BIN, compared with **1.00** for CSCL and **0.97** for USPS, so the sources differed in both the keys they shared and how many they listed.

I also mapped mean three-source overlap by Neighborhood Tabulation Area. Low-overlap clusters included places with atypical building stock or addressing, such as JFK Airport, the Brooklyn Navy Yard, and Rikers Island. Among areas with a more typical mix of buildings, Park Slope averaged **0.917**, compared with **0.497** in the Financial District–Battery Park City. These patterns suggest questions about building form and addressing conventions for follow-up.

## Notebooks

- [Data preparation](data_read_off.ipynb) selects fields and converts source extracts to Parquet.
- [Address comparison](read_parquet_off_copy.ipynb) normalizes keys, calculates overlap, and shows the saved outputs. To rerun it, supply the source extracts and update the local file paths.
