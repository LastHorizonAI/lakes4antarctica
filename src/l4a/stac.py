"""Account-free Sentinel-2 L2A access: Element84 Earth Search v1 (AWS open COGs) with a
Microsoft Planetary Computer fallback (anonymous SAS token; no account)."""
import json, time, urllib.error, urllib.request

ES = "https://earth-search.aws.element84.com/v1"
PC = "https://planetarycomputer.microsoft.com/api/stac/v1"
BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]
PC_KEYS = {"blue": "B02", "green": "B03", "red": "B04", "nir": "B08", "swir16": "B11", "swir22": "B12", "scl": "SCL"}


def get_json(url, body=None, tries=5):
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                         headers={"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(req, timeout=90))
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):   # definitive answers: do not retry
                raise
            err = e
        except Exception as e:  # network hiccups
            err = e
            time.sleep(3 * (k + 1))
    raise err


def es_item(item_id, coll="sentinel-2-l2a"):
    it = get_json(f"{ES}/collections/{coll}/items/{item_id}")
    it["_source"] = f"earth-search/{coll}"
    return it


def es_search(bbox, dt, coll="sentinel-2-l2a", limit=200, query=None):
    body = {"collections": [coll], "bbox": list(bbox), "datetime": dt, "limit": limit}
    if query:
        body["query"] = query
    out, url = [], f"{ES}/search"
    while True:
        r = get_json(url, body)
        out += r["features"]
        nxt = [l for l in r.get("links", []) if l.get("rel") == "next"]
        if not nxt or not r["features"]:
            break
        body = nxt[0].get("body", body)
        url = nxt[0]["href"]
    for it in out:
        it["_source"] = f"earth-search/{coll}"
    return out


_pc_token = None


def pc_item(tile, date):
    """First PC sentinel-2-l2a item for MGRS tile on a date (YYYY-MM-DD), hrefs signed anonymously."""
    global _pc_token
    r = get_json(f"{PC}/search", {"collections": ["sentinel-2-l2a"],
                                  "datetime": f"{date}T00:00:00Z/{date}T23:59:59Z",
                                  "query": {"s2:mgrs_tile": {"eq": tile}}, "limit": 5})
    if not r["features"]:
        return None
    it = r["features"][0]
    if _pc_token is None:
        _pc_token = get_json("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a")["token"]
    assets = {}
    for k, v in PC_KEYS.items():
        a = dict(it["assets"][v])
        a["href"] = a["href"] + "?" + _pc_token
        assets[k] = a
    it["assets"] = assets
    it["_source"] = "planetary-computer/sentinel-2-l2a"
    return it


def baseline(item):
    try:
        return float(item["properties"].get("s2:processing_baseline", "0"))
    except (TypeError, ValueError):
        return 0.0


def decide_offset(item, swir_dn_valid):
    """Reflectance = DN * 1e-4 + offset. The ESA BOA_ADD_OFFSET (-1000 DN) exists only for processing
    baseline >= 04.00. Earth Search's `earthsearch:boa_offset_applied` flag and raster:bands offset are
    known to be unreliable (github.com/Element84/earth-search issues 9, 66, 71), so we decide from the
    data: over Antarctic snow/ice SWIR-1 (B11) reflectance is low (~0.01-0.2), so a harmonised product
    has many DN < 1000 while a raw (offset-carrying) product has almost none.
    Returns (offset, reason)."""
    bl = baseline(item)
    flag = item["properties"].get("earthsearch:boa_offset_applied")
    if bl < 4.0:
        return 0.0, f"baseline {bl:.2f} < 4.00: no BOA offset"
    import numpy as np
    v = np.asarray(swir_dn_valid)
    v = v[v > 0]
    frac = float((v < 1000).mean()) if v.size else float("nan")
    if v.size and frac >= 0.02:
        return 0.0, f"baseline {bl:.2f}; {100*frac:.1f}% of B11 DN<1000 -> offset already removed (flag={flag})"
    if v.size and frac < 0.002:
        return -0.1, f"baseline {bl:.2f}; {100*frac:.2f}% of B11 DN<1000 -> raw DN, subtract 0.1 (flag={flag})"
    off = 0.0 if flag else -0.1
    return off, f"baseline {bl:.2f}; ambiguous B11 test ({frac}); fell back to flag={flag}"
