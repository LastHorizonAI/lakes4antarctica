"""Build a STAC-like item from a local Sen2Cor L2A .SAFE folder (used only where no account-free
L2A COG exists, e.g. the 2017 Enderby test scene)."""
import glob, os, re, xml.etree.ElementTree as ET


def safe_item(safe):
    def one(pat):
        f = glob.glob(os.path.join(safe, "GRANULE", "*", "IMG_DATA", "**", pat), recursive=True)
        if len(f) != 1:
            raise FileNotFoundError(f"{pat}: {f}")
        return f[0]
    assets = {k: {"href": one(p)} for k, p in dict(blue="*_B02_10m.jp2", green="*_B03_10m.jp2", red="*_B04_10m.jp2",
                                                   nir="*_B08_10m.jp2", swir16="*_B11_20m.jp2", swir22="*_B12_20m.jp2",
                                                   scl="*_SCL_20m.jp2").items()}
    mtd = glob.glob(os.path.join(safe, "MTD_MSIL2A.xml"))
    bl, quant, offs = "99.99", None, None
    if mtd:
        root = ET.parse(mtd[0]).getroot()
        for e in root.iter():
            if e.tag.endswith("PROCESSING_BASELINE"):
                bl = e.text
            if e.tag.endswith("BOA_QUANTIFICATION_VALUE"):
                quant = float(e.text)
            if e.tag.endswith("BOA_ADD_OFFSET"):
                offs = (offs or []) + [float(e.text)]
    if quant not in (None, 10000.0):
        raise ValueError(f"unexpected BOA quantification {quant}")
    name = os.path.basename(safe.rstrip("/"))
    props = {"s2:processing_baseline": bl, "s2:product_uri": name,
             "earthsearch:boa_offset_applied": None if offs else True, "boa_add_offset_list": offs}
    return {"id": name, "assets": assets, "properties": props, "_source": "local Sen2Cor"}
