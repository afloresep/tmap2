"""Decode a TMAP2 self-contained HTML map into arrays (coords, edges, columns)."""
import base64, gzip, json, re
import numpy as np

def load(path):
    s = open(path, encoding="utf-8").read()
    i = s.index("const metadata = ") + len("const metadata = ")
    meta, _ = json.JSONDecoder().raw_decode(s, i)
    m = re.search(r'const coordsRaw = Uint8Array\.from\(atob\("([^"]+)"\)', s)
    q = np.frombuffer(gzip.decompress(base64.b64decode(m.group(1))), dtype=np.uint16).astype(np.float64)
    q = q * (2.0 / 65535.0) - 1.0
    n = meta["nPoints"]
    # interleaved or split?  decide from template convention: x,y interleaved
    xy = q.reshape(n, 2)
    b0 = s.index("const _inlineBlobs = {"); b1 = s.index("};", b0)
    cols = {}
    for name, b64 in re.findall(r'"((?:[^"\\]|\\.)*)":\s*"([A-Za-z0-9+/=]*)"', s[b0:b1]):
        cm = meta["columns"].get(name, {})
        raw = gzip.decompress(base64.b64decode(b64))
        dt = cm.get("dtype")
        if dt == "string": cols[name] = json.loads(raw.decode("utf-8"))
        elif dt in ("uint32", "float32"): cols[name] = np.frombuffer(raw, dtype=dt)
    m = re.search(r'const edgeRaw = Uint8Array\.from\(atob\("([^"]+)"\)', s)
    e = np.frombuffer(gzip.decompress(base64.b64decode(m.group(1))), dtype=np.uint32)
    ne = meta["nEdges"]
    return dict(meta=meta, xy=xy, s=e[:ne].astype(int), t=e[ne:2*ne].astype(int), cols=cols)
