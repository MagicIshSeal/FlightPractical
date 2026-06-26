"""
igc_parser.py  –  Parse an IGC glider flight log into a pandas DataFrame.

Usage:
    import igc_parser
    df, meta = igc_parser.load("your_flight.igc")

Columns in df:
    datetime_utc        – UTC timestamp (datetime64)
    datetime_local      – Local timestamp (UTC + timezone from file header)
    t_sec_utc           – Seconds since midnight UTC (int)
    t_elapsed_s         – Seconds from first fix (float)
    t_elapsed_min       – Minutes from first fix (float)
    lat_deg             – Latitude  in decimal degrees (float, + = N)
    lon_deg             – Longitude in decimal degrees (float, + = E)
    validity            – 'A' = 3D fix, 'V' = no fix (str)
    alt_pressure_m      – Pressure altitude in metres (int); 0 if sensor absent
    alt_gps_m           – GPS altitude in metres (int)
    ground_speed_ms     – Ground speed m/s  (Haversine from consecutive fixes)
    ground_speed_kph    – Ground speed km/h
    vert_speed_ms       – Vertical speed m/s  (GPS alt diff / dt)
    vert_speed_smooth   – Vertical speed m/s  (5-point rolling mean)
    [any J-record ext]  – e.g. 'wdi', 'wsp' if present in extended B records
"""

import re
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, date


# ── Coordinate helpers ─────────────────────────────────────────────────────────

def _parse_lat(s: str) -> float:
    """IGC 'DDMMmmmN' → decimal degrees."""
    deg  = int(s[0:2])
    mins = int(s[2:4]) + int(s[4:7]) / 1000.0
    dec  = deg + mins / 60.0
    return dec if s[7] == "N" else -dec


def _parse_lon(s: str) -> float:
    """IGC 'DDDMMmmmE' → decimal degrees."""
    deg  = int(s[0:3])
    mins = int(s[3:5]) + int(s[5:8]) / 1000.0
    dec  = deg + mins / 60.0
    return dec if s[8] == "E" else -dec


def _haversine_m(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in metres between two (lat, lon) pairs."""
    R = 6_371_000.0
    p = np.pi / 180
    dlat = (lat2 - lat1) * p
    dlon = (lon2 - lon1) * p
    a = np.sin(dlat/2)**2 + np.cos(lat1*p)*np.cos(lat2*p)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


# ── Main loader ────────────────────────────────────────────────────────────────

def load(path: str):
    """
    Parse an IGC file.

    Returns
    -------
    df   : pd.DataFrame  – one row per B record (1 Hz)
    meta : dict          – header metadata (pilot, glider, date, …)
    """
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        raw_lines = [l.rstrip("\r\n") for l in fh]

    # ── 1. Header & J record ───────────────────────────────────────────────────
    meta   = {}
    j_exts = []   # list of (start_byte_0idx, end_byte_excl, code)

    for line in raw_lines:
        if line.startswith("HFDTE"):
            m = re.search(r"(\d{2})(\d{2})(\d{2})", line)
            if m:
                dd, mm, yy = int(m.group(1)), int(m.group(2)), int(m.group(3))
                meta["date"] = date(2000 + yy, mm, dd)

        elif line.startswith("HFPLT"):
            meta["pilot"] = line.split(":", 1)[-1].strip()
        elif line.startswith("HFGTY"):
            meta["glider_type"] = line.split(":", 1)[-1].strip()
        elif line.startswith("HFGID"):
            meta["glider_id"] = line.split(":", 1)[-1].strip()
        elif line.startswith("HFTZN"):
            meta["tz_offset"] = float(line.split(":", 1)[-1].strip())

        elif line.startswith("J"):
            body  = line[1:]
            n_ext = int(body[0:2])
            for i in range(n_ext):
                s    = 2 + i * 7
                # IGC byte positions are 1-indexed from 'B';
                # subtract 1 for Python 0-indexed slicing
                sb   = int(body[s   : s+2]) - 1
                eb   = int(body[s+2 : s+4])      # exclusive end
                code = body[s+4 : s+7].lower()
                j_exts.append((sb, eb, code))

    flight_date = meta.get("date", date.today())
    tz_off      = timedelta(hours=meta.get("tz_offset", 0.0))

    # ── 2. B records ──────────────────────────────────────────────────────────
    rows = []
    for line in raw_lines:
        if not line.startswith("B") or len(line) < 35:
            continue

        hh, mm_t, ss = int(line[1:3]), int(line[3:5]), int(line[5:7])
        t_utc   = datetime(flight_date.year, flight_date.month,
                           flight_date.day, hh, mm_t, ss)
        t_local = t_utc + tz_off

        row = {
            "datetime_utc"   : t_utc,
            "datetime_local" : t_local,
            "t_sec_utc"      : hh*3600 + mm_t*60 + ss,
            "lat_deg"        : _parse_lat(line[7:15]),
            "lon_deg"        : _parse_lon(line[15:24]),
            "validity"       : line[24],
            "alt_pressure_m" : int(line[25:30]),
            "alt_gps_m"      : int(line[30:35]),
        }

        # J-record extensions (only if B record is long enough)
        for (sb, eb, code) in j_exts:
            if len(line) >= eb:
                try:
                    row[code] = int(line[sb:eb])
                except ValueError:
                    row[code] = np.nan
            else:
                row[code] = np.nan

        rows.append(row)

    df = pd.DataFrame(rows)

    # ── 3. Derived columns ─────────────────────────────────────────────────────
    df["t_elapsed_s"]   = (df["datetime_utc"]
                           - df["datetime_utc"].iloc[0]).dt.total_seconds()
    df["t_elapsed_min"] = df["t_elapsed_s"] / 60.0

    # Ground speed (Haversine between consecutive 1-Hz fixes)
    lats = df["lat_deg"].values
    lons = df["lon_deg"].values
    dt_s = df["t_elapsed_s"].diff().values
    dist = np.zeros(len(df))
    for i in range(1, len(df)):
        dist[i] = _haversine_m(lats[i-1], lons[i-1], lats[i], lons[i])

    df["ground_speed_ms"]  = dist / dt_s
    df["ground_speed_kph"] = df["ground_speed_ms"] * 3.6

    # Vertical speed (m/s, and 5-pt smoothed)
    df["vert_speed_ms"]     = df["alt_gps_m"].diff() / df["t_elapsed_s"].diff()
    df["vert_speed_smooth"] = df["vert_speed_ms"].rolling(5, center=True).mean()

    # NaN first row for diff-based columns
    diff_cols = ["ground_speed_ms", "ground_speed_kph",
                 "vert_speed_ms", "vert_speed_smooth"]
    df.loc[df.index[0], diff_cols] = np.nan

    return df, meta


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "test.bin"
    df, meta = load(path)
    print("Meta:", meta)
    print(df.dtypes)
    print(df.head())
    print(f"\n{len(df)} fixes  |  {df['t_elapsed_min'].max():.1f} min  |"
          f"  alt {df['alt_gps_m'].min()}–{df['alt_gps_m'].max()} m GPS")