"""
Mapping of the batch names to Local Volume Database keys (Pace 2024) and
lookup of the LVDB structural parameters used by the batch driver.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11,
         "XII": 12, "XIII": 13, "XIV": 14, "XV": 15, "XVI": 16, "XVII": 17, "XVIII": 18, "XIX": 19, "XX": 20,
         "XXI": 21, "XXII": 22, "XXIII": 23, "XXIV": 24, "XXV": 25, "XXVI": 26, "XXVII": 27, "XXVIII": 28,
         "XXIX": 29, "XXX": 30, "XXXI": 31, "XXXII": 32, "XXXIII": 33, "XXXIV": 34}


def key_of(name: str) -> str:
    """Map a batch name to a Local Volume Database key."""
    n = name.replace("NAME ", "").replace(" dSph", "").replace(" Dwarf Galaxy", "").replace(" Galaxy", "").strip()
    special = {"Coma": "coma_berenices_1", "Hercules": "hercules_1", "Phoenix": "phoenix_1",
               "Cetus": "cetus_1", "LGS 3": "lgs_3", "Pegasus V": "pegasus_5", "IC 10": "ic_0010",
               "IC 1613": "ic_1613", "NGC 6822": "ngc_6822", "Leo A": "leo_a", "M 32": "m_032",
               "NGC 205": "ngc_0205", "NGC 147": "ngc_0147", "NGC 185": "ngc_0185",
               "Willman 1": "willman_1", "Segue 1": "segue_1", "Segue 2": "segue_2", "Pic I": "pictor_1",
               "Antlia 2": "antlia_2", "Andromeda XXX": "cassiopeia_2", "Andromeda XXXI": "lacerta_1",
               "Andromeda XXXII": "cassiopeia_3", "Andromeda XXXIII": "perseus_1",
               "Sculptor": "sculptor_1", "Fornax": "fornax_1", "Carina": "carina_1", "Sextans": "sextans_1",
               "Draco": "draco_1", "Ursa Minor": "ursa_minor_1", "Leo I": "leo_1", "Leo II": "leo_2",
               "Leo T": "leo_t"}
    if n in special:
        return special[n]
    m = re.match(r"^(.*?)\s+([IVX]+)$", n)
    if m:
        base = re.sub(r"\s+", "_", m.group(1).lower())
        number = ROMAN[m.group(2)]
        return f"andromeda_{number:02d}" if base == "andromeda" else f"{base}_{number}"
    return re.sub(r"\s+", "_", n.lower())




def load_lvdb(directory: str | Path) -> pd.DataFrame:
    """
    Concatenate the LVDB tables found in ``directory``: the MW, M31 and
    local-field dwarfs and, if present, the recently discovered MW systems
    (``gc_mw_new``) and the ambiguous ones (``gc_ambiguous``), which hold the
    faintest satellites (Ursa Major III, Sagittarius II, DELVE 2, ...).
    """
    frames = []
    for name in ("dwarf_mw", "dwarf_m31", "dwarf_local_field", "gc_mw_new", "gc_ambiguous"):
        path = Path(directory) / f"{name}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"no dwarf_*.csv in {directory}")
    table = pd.concat(frames, ignore_index=True)
    return table.drop_duplicates("key").set_index("key")


def lvdb_overrides(name: str, lvdb: pd.DataFrame, rh_annulus: float = 5.0) -> dict:
    """
    Pipeline overrides from the LVDB entry of ``name``: the object/field
    boundary at ``rh_annulus`` half-light radii (``rhalf`` in arcmin) and
    the distance. Empty when the system is not in the database.
    """
    key = key_of(name)
    if key not in lvdb.index:
        return {}
    row = lvdb.loc[key]
    out = {}
    if pd.notna(row.get("rhalf")):
        # Only the object/field boundary: the download cone keeps its default
        # (3 x the Simbad-based search radius) so that cached downloads are reused.
        out["annulus_inner"] = max(rh_annulus * float(row["rhalf"]) / 60.0, 0.15)
        out["half_light_radius"] = float(row["rhalf"]) / 60.0
        if pd.notna(row.get("ellipticity")):
            out["ellipticity"] = float(row["ellipticity"])
        if pd.notna(row.get("position_angle")):
            out["position_angle"] = float(row["position_angle"])
    if pd.notna(row.get("distance")):
        out["distance"] = float(row["distance"])
    if pd.notna(row.get("pmra")) and pd.notna(row.get("pmdec")):
        # Initial guess for the systems without a Simbad proper motion (the pipeline ignores it otherwise).
        out["pm_fallback"] = (float(row["pmra"]), float(row["pmdec"]))
    return out
