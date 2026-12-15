"""
JPL SBDB Close-Approach Data (cad.api) helper. Standard library only.

Used for the *mission simulation* side of the demo (HUD numbers, target selection).
It is deliberately NOT used to aim the physical laser: on a tabletop, aim depends only
on camera + processing + stepper latency.

  python neo_data.py        # prints the table, handy for checking your connection
"""
import json
import math
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

CAD_URL = "https://ssd-api.jpl.nasa.gov/cad.api"
C_KMS = 299_792.458
AU_KM = 149_597_870.7
CACHE = Path("cad_cache.json")

# Used only if there's no network AND no cache. Placeholder values, not real objects.
OFFLINE_SAMPLE = [
    dict(des="SAMPLE-1", name="SAMPLE-1 (offline placeholder)", cd="2027-Jan-01 00:00",
         dist=0.0010, v_rel=8.0, h=24.0, diameter=None),
    dict(des="SAMPLE-2", name="SAMPLE-2 (offline placeholder)", cd="2027-Jan-02 00:00",
         dist=0.0100, v_rel=14.0, h=21.0, diameter=None),
    dict(des="SAMPLE-3", name="SAMPLE-3 (offline placeholder)", cd="2027-Jan-03 00:00",
         dist=0.0300, v_rel=5.0, h=19.0, diameter=None),
]


def _enrich(e):
    h = float(e["h"]) if e.get("h") else None
    d_km = float(e["diameter"]) if e.get("diameter") else None
    if d_km is None and h is not None:                 # H magnitude -> diameter, albedo 0.14
        d_km = 1329 / math.sqrt(0.14) * 10 ** (-h / 5)
    dist_au = float(e["dist"])
    dist_km = dist_au * AU_KM
    return dict(
        des=e["des"], name=(e.get("fullname") or e.get("name") or e["des"]).strip(),
        cd=e["cd"], dist_au=dist_au, dist_km=dist_km, v_rel=float(e["v_rel"]),
        h=h, diameter_m=(d_km * 1000 if d_km else None),
        light_delay_s=dist_km / C_KMS)                 # one-way light travel time in space


def fetch_neos(n=5, dist_max="0.05", date_min="now", date_max="+60"):
    """Return (list_of_neo_dicts, source) where source is 'live', 'cache' or 'offline sample'."""
    params = {"dist-max": dist_max, "date-min": date_min, "date-max": date_max,
              "sort": "dist", "limit": n, "fullname": "true", "diameter": "true"}
    url = CAD_URL + "?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            payload = json.load(r)
        fields = payload["fields"]
        rows = [dict(zip(fields, row)) for row in payload["data"]]
        if not rows:
            raise RuntimeError("CAD returned no events")
        CACHE.write_text(json.dumps(rows))
        return [_enrich(e) for e in rows[:n]], "live"
    except Exception as ex:
        print(f"CAD fetch failed ({type(ex).__name__}: {ex})")
    if CACHE.exists():
        return [_enrich(e) for e in json.loads(CACHE.read_text())[:n]], "cache"
    return [_enrich(e) for e in OFFLINE_SAMPLE[:n]], "offline sample"


def sim_delta_v(neo, dwell_s, power_w=100e3, cm=5e-5, density=2000.0):
    """Very rough ablation estimate (m/s): dv = Cm * (P * t) / m.
    Cm = momentum coupling (N*s per J of laser energy), ASSUMED ~5e-5.
    Mass = sphere of the estimated diameter at `density` kg/m^3. Illustrative only."""
    d = neo["diameter_m"] or 10.0
    mass = density * math.pi / 6 * d ** 3
    return cm * power_w * dwell_s / mass


if __name__ == "__main__":
    neos, src = fetch_neos()
    print(f"source: {src}")
    for i, n in enumerate(neos, 1):
        d = f"{n['diameter_m']:.0f} m" if n["diameter_m"] else "?"
        print(f"{i}. {n['name']:<30} {n['cd']}  miss {n['dist_km']:,.0f} km  "
              f"v_rel {n['v_rel']:.1f} km/s  ~{d}  light delay {n['light_delay_s']:.1f} s")
