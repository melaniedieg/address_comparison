#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PAD vs CSCL (with optional geometry distance)
---------------------------------------------
Reads:
  - ./_data/pad_addresses.parquet
  - ./_data/cscl_address_points.parquet
Optionally (for distances):
  - ./_data/building_footprints.parquet  (should contain BIN and either lon/lat centroid OR a geometry)

Outputs (in ./_out):
  - summary_counts.csv
  - borough_counts.csv
  - pad_only.csv
  - cscl_only.csv
  - overlap.csv
  - overlap_with_distance.csv (only if footprints available and usable)
  - distance_stats_by_borough.csv (only if distances computed)

Notes:
- We compute normalized address cores and exact-join PAD↔CSCL on core.
- For distances, we join PAD BIN → building footprint centroid, then compute
  Haversine distance to the CSCL entrance point lon/lat.
"""

import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

# Optional geometry dependencies (used only if present)
try:
    import shapely.wkb as _wkb
    import shapely.wkt as _wkt
    from shapely.geometry import shape as _shape
    _HAVE_SHAPELY = True
except Exception:
    _HAVE_SHAPELY = False

DATA_DIR = Path("./_data")
OUT_DIR  = Path("./_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------
# Helpers
# ---------------------------

BORO_MAP: Dict[str, str] = {
    "MAN": "MANHATTAN", "MN": "MANHATTAN", "NEW YORK": "MANHATTAN", "MANHATTAN": "MANHATTAN",
    "BX": "BRONX", "THE BRONX": "BRONX", "BRONX": "BRONX",
    "BK": "BROOKLYN", "KINGS": "BROOKLYN", "BROOKLYN": "BROOKLYN",
    "QN": "QUEENS", "QUEENS": "QUEENS",
    "SI": "STATEN ISLAND", "RICHMOND": "STATEN ISLAND", "STATEN ISLAND": "STATEN ISLAND",
}
ST_ABBREV = {
    "AV": "AVE", "AVE": "AVE", "AVENUE": "AVE",
    "ST": "ST", "STREET": "ST",
    "BLVD": "BLVD", "BOULEVARD": "BLVD",
    "PL": "PL", "PLACE": "PL",
    "RD": "RD", "ROAD": "RD",
    "DR": "DR", "DRIVE": "DR",
    "LN": "LN", "LANE": "LN",
    "PKWY": "PKWY", "PARKWAY": "PKWY",
    "CT": "CT", "COURT": "CT",
    "TER": "TER", "TERRACE": "TER",
    "HWY": "HWY", "HIGHWAY": "HWY",
}
HOUSE_HYPHEN_RE = re.compile(r"^\s*(\d+)\s*[-–—]\s*(\d+)\s*$")

def squash_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def strip_punct(s: str) -> str:
    return re.sub(r"[^\w\s\-]", " ", s)

def norm_boro(b: Optional[str]) -> str:
    if b is None or (isinstance(b, float) and np.isnan(b)):
        return ""
    u = str(b).strip().upper()
    return BORO_MAP.get(u, u)

def norm_house(h: Optional[str]):
    if h is None: return "", None
    s = str(h).strip().upper()
    m = HOUSE_HYPHEN_RE.match(s)
    if m:
        return f"{int(m.group(1))}", m.group(2).lstrip("0") or "0"
    return s, None

def norm_street(name: Optional[str]) -> str:
    if name is None: return ""
    s = squash_spaces(strip_punct(str(name).upper()))
    parts = s.split(" ")
    if len(parts) >= 2: parts[-1] = ST_ABBREV.get(parts[-1], parts[-1])
    return squash_spaces(" ".join(parts))

def build_norm_addr(df: pd.DataFrame, house_col: str, street_col: str, boro_col: str,
                    prefix: str = "norm_") -> pd.DataFrame:
    out = df.copy()
    out[prefix + "boro"] = out[boro_col].map(norm_boro)
    hs = out[house_col].map(norm_house)
    out[prefix + "house"] = hs.map(lambda t: t[0])
    out[prefix + "house_suffix"] = hs.map(lambda t: t[1] if t[1] is not None else "")
    out[prefix + "street"] = out[street_col].map(norm_street)
    def make_core(r):
        h = r[prefix + "house"]; hsuf = r[prefix + "house_suffix"]; st = r[prefix + "street"]; bor = r[prefix + "boro"]
        house_fmt = f"{h}-{hsuf}" if hsuf else h
        return squash_spaces(f"{house_fmt} {st}, {bor}")
    out[prefix + "addr_core"] = out.apply(make_core, axis=1)
    return out

def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance (meters) between two WGS84 points."""
    # convert to float, handle missing
    try:
        lat1 = float(lat1); lon1 = float(lon1); lat2 = float(lat2); lon2 = float(lon2)
    except Exception:
        return np.nan
    R = 6371000.0  # meters
    phi1 = np.radians(lat1); phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi/2.0)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlmb/2.0)**2
    c = 2*np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def footprints_centroids(fp: pd.DataFrame) -> pd.DataFrame:
    """
    Try to produce a DataFrame with columns: bin, pad_lon, pad_lat (centroid).
    Acceptable inputs:
      - columns 'bin', 'lon', 'lat'  (already centroids)
      - geometry column: 'geometry' (WKB as bytes) or 'the_geom'/'wkt' (WKT)
    """
    df = fp.copy()
    # Standardize BIN column name
    for cand in ["BIN", "bin", "Bin"]:
        if cand in df.columns:
            df.rename(columns={cand: "bin"}, inplace=True)
            break
    if "bin" not in df.columns:
        raise ValueError("Building footprints file must have a BIN column.")

    # Case 1: centroid lon/lat already present
    if {"lon", "lat"}.issubset(df.columns):
        out = df[["bin", "lon", "lat"]].copy()
        out.rename(columns={"lon": "pad_lon", "lat": "pad_lat"}, inplace=True)
        return out.dropna(subset=["pad_lon","pad_lat"]).drop_duplicates(subset=["bin"])

    # Case 2: geometry columns and shapely available
    if _HAVE_SHAPELY:
        geom_col = None
        for gc in ["geometry", "the_geom", "wkt", "WKT", "geom"]:
            if gc in df.columns:
                geom_col = gc; break
        if geom_col is not None:
            def to_centroid_xy(val):
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    return (np.nan, np.nan)
                g = None
                if isinstance(val, (bytes, bytearray)):
                    try:
                        g = _wkb.loads(val)
                    except Exception:
                        g = None
                else:
                    sval = str(val)
                    try:
                        g = _wkt.loads(sval)
                    except Exception:
                        g = None
                if g is None:
                    return (np.nan, np.nan)
                c = g.centroid
                return (c.x, c.y)
            xy = df[geom_col].map(to_centroid_xy)
            df["pad_lon"] = xy.map(lambda t: t[0])
            df["pad_lat"] = xy.map(lambda t: t[1])
            return df[["bin","pad_lon","pad_lat"]].dropna(subset=["pad_lon","pad_lat"]).drop_duplicates(subset=["bin"])

    # If we get here, we can't produce centroids
    raise ValueError("Could not derive centroids. Provide 'lon'/'lat' or a WKT/WKB geometry column with shapely installed.")

# ---------------------------
# Load data
# ---------------------------

pad = pd.read_parquet(DATA_DIR / "pad_addresses.parquet")
cscl = pd.read_parquet(DATA_DIR / "cscl_address_points.parquet")

pad = pad.rename(columns={"HouseNumber":"house_number","HouseNum":"house_number","StreetName":"street_name","Borough":"borough","BBL":"bbl","BIN":"bin"})
cscl = cscl.rename(columns={"HN":"house_number","ST_NAME":"street_name","BOROUGH":"borough","BIN":"bin","BBL":"bbl","XCoord":"x","YCoord":"y","Longitude":"lon","Latitude":"lat"})

pad_n  = build_norm_addr(pad,  "house_number", "street_name", "borough")
cscl_n = build_norm_addr(cscl, "house_number", "street_name", "borough")

pad_core  = pad_n[["bbl","bin","norm_addr_core"]].drop_duplicates()
cscl_core = cscl_n[["bbl","bin","norm_addr_core","lon","lat","x","y"]].drop_duplicates()

j = pad_core.merge(cscl_core, on="norm_addr_core", how="outer", suffixes=("_pad","_cscl"))
j["in_pad"]  = j["bbl_pad"].notna() | j["bin_pad"].notna()
j["in_cscl"] = j["bbl_cscl"].notna() | j["bin_cscl"].notna()

pad_only  = j[j["in_pad"] & ~j["in_cscl"]].copy()
cscl_only = j[j["in_cscl"] & ~j["in_pad"]].copy()
overlap   = j[j["in_pad"] & j["in_cscl"]].copy()

overlap["bbl_agree"] = (overlap["bbl_pad"] == overlap["bbl_cscl"])
overlap["bin_agree"] = (overlap["bin_pad"] == overlap["bin_cscl"])

# ---------------------------
# Summaries
# ---------------------------

summary = pd.DataFrame({
    "total_pad_addresses": [pad_core["norm_addr_core"].nunique()],
    "total_cscl_addresses": [cscl_core["norm_addr_core"].nunique()],
    "overlap_count": [overlap["norm_addr_core"].nunique()],
    "pad_only_count": [pad_only["norm_addr_core"].nunique()],
    "cscl_only_count": [cscl_only["norm_addr_core"].nunique()],
    "bbl_mismatch_count": [overlap[(overlap["bbl_pad"].notna()) & (overlap["bbl_cscl"].notna()) & (overlap["bbl_pad"] != overlap["bbl_cscl"]) ]["norm_addr_core"].nunique()],
    "bin_mismatch_count": [overlap[(overlap["bin_pad"].notna()) & (overlap["bin_cscl"].notna()) & (overlap["bin_pad"] != overlap["bin_cscl"]) ]["norm_addr_core"].nunique()],
})

def extract_boro(core: pd.Series) -> pd.Series:
    return core.str.extract(r",\s*(?P<boro>[^,]+)$")["boro"].fillna("")

def by_boro(df: pd.DataFrame, label: str) -> pd.DataFrame:
    if "norm_addr_core" not in df.columns or df.empty:
        return pd.DataFrame(columns=["borough", label])
    gb = (df[["norm_addr_core"]]
          .assign(borough=extract_boro(df["norm_addr_core"]))
          .drop_duplicates()
          .groupby("borough").size().reset_index(name=label))
    return gb

byb = (by_boro(overlap,"overlap")
       .merge(by_boro(pad_only,"pad_only"), on="borough", how="outer")
       .merge(by_boro(cscl_only,"cscl_only"), on="borough", how="outer")
       .fillna(0).sort_values("borough"))

# ---------------------------
# Optional: distance with footprints
# ---------------------------

dist_stats_written = False
bf_path = DATA_DIR / "building_footprints.parquet"
if bf_path.exists():
    try:
        bf = pd.read_parquet(bf_path)
        cent = footprints_centroids(bf)  # -> columns: bin, pad_lon, pad_lat
        # Join PAD BIN to footprint centroid
        over2 = overlap.merge(cent, left_on="bin_pad", right_on="bin", how="left")
        # Compute Haversine distances where both CSCL lon/lat and pad centroid available
        over2["distance_m"] = over2.apply(
            lambda r: haversine_m(r.get("lat"), r.get("lon"), r.get("pad_lat"), r.get("pad_lon")), axis=1
        )
        # Save detailed overlap with distance
        keep_cols = ["norm_addr_core","bbl_pad","bin_pad","bbl_cscl","bin_cscl","bbl_agree","bin_agree",
                     "lon","lat","pad_lon","pad_lat","distance_m"]
        over2[keep_cols].to_csv(OUT_DIR / "overlap_with_distance.csv", index=False)

        # Distance stats by borough (from norm_addr_core suffix)
        over2["_borough"] = extract_boro(over2["norm_addr_core"])
        stats = (over2.dropna(subset=["distance_m"])
                      .groupby("_borough")["distance_m"]
                      .agg(n="count", mean_m="mean", p50_m=lambda s: float(np.nanpercentile(s,50)),
                           p90_m=lambda s: float(np.nanpercentile(s,90)),
                           max_m="max")
                      .reset_index().rename(columns={"_borough":"borough"}))
        stats.to_csv(OUT_DIR / "distance_stats_by_borough.csv", index=False)
        dist_stats_written = True
        print("Computed distances using building_footprints.parquet")
    except Exception as e:
        print(f"[distance skipped] {e}")
else:
    print("No building_footprints.parquet found; skipping distance computation.")

# ---------------------------
# Write core outputs
# ---------------------------

OVERLAP_OUT = OUT_DIR / "overlap.csv"
PAD_ONLY_OUT = OUT_DIR / "pad_only.csv"
CSCL_ONLY_OUT = OUT_DIR / "cscl_only.csv"
SUMMARY_OUT = OUT_DIR / "summary_counts.csv"
BORO_OUT = OUT_DIR / "borough_counts.csv"

overlap.to_csv(OVERLAP_OUT, index=False)
pad_only.to_csv(PAD_ONLY_OUT, index=False)
cscl_only.to_csv(CSCL_ONLY_OUT, index=False)
summary.to_csv(SUMMARY_OUT, index=False)
byb.to_csv(BORO_OUT, index=False)

print("Wrote:", OVERLAP_OUT.resolve().as_posix())
print("Wrote:", PAD_ONLY_OUT.resolve().as_posix())
print("Wrote:", CSCL_ONLY_OUT.resolve().as_posix())
print("Wrote:", SUMMARY_OUT.resolve().as_posix())
print("Wrote:", BORO_OUT.resolve().as_posix())
if dist_stats_written:
    print("Wrote:", (OUT_DIR / "overlap_with_distance.csv").resolve().as_posix())
    print("Wrote:", (OUT_DIR / "distance_stats_by_borough.csv").resolve().as_posix())
