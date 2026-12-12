"""Download one L1C .SAFE from the public (no-account) Google Cloud Sentinel-2 bucket, verifying md5."""
import base64, hashlib, json, os, sys, urllib.request, urllib.parse
prefix = sys.argv[1]  # e.g. tiles/39/D/VF/S2A_MSIL1C_..._.SAFE/
api = "https://storage.googleapis.com/storage/v1/b/gcp-public-data-sentinel-2/o?" + urllib.parse.urlencode(
    {"prefix": prefix, "fields": "items(name,size,md5Hash),nextPageToken"})
items = json.load(urllib.request.urlopen(api))["items"]
root = os.path.basename(prefix.rstrip("/"))
for i in items:
    rel = i["name"].split(".SAFE/")[1] if ".SAFE/" in i["name"] else ""
    if not rel or rel.endswith("_$folder$"):
        d = os.path.join(root, rel.replace("_$folder$", ""))
        os.makedirs(d, exist_ok=True); continue
    out = os.path.join(root, rel); os.makedirs(os.path.dirname(out), exist_ok=True)
    want = base64.b64decode(i["md5Hash"]).hex()
    if os.path.exists(out) and hashlib.md5(open(out, "rb").read()).hexdigest() == want:
        continue
    url = "https://storage.googleapis.com/gcp-public-data-sentinel-2/" + urllib.parse.quote(i["name"])
    urllib.request.urlretrieve(url, out)
    got = hashlib.md5(open(out, "rb").read()).hexdigest()
    print(rel, i["size"], "md5 ok" if got == want else f"MD5 MISMATCH {got} != {want}", flush=True)
for d in ["AUX_DATA", "HTML", "rep_info"]:
    os.makedirs(os.path.join(root, d), exist_ok=True)
print("DONE", root)
