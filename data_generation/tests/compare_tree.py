"""Compare files written by the regression run with the files of the released dataset (same relative path)."""
import hashlib, json, os, sys
fake, real = sys.argv[1], sys.argv[2]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
same = diff = noref = 0
for root, _, files in os.walk(fake):
    for f in sorted(files):
        p = os.path.join(root, f); rel = os.path.relpath(p, fake); q = os.path.join(real, rel)
        if not os.path.exists(q):
            noref += 1; print("  no reference file:", rel); continue
        if sha(p) == sha(q):
            same += 1; continue
        diff += 1
        if f.endswith(".json"):
            a, b = json.load(open(p)), json.load(open(q))
            keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            print("  DIFFERENT json:", rel, "keys:", keys)
            for k in keys[:6]:
                print("     ", k, "new:", json.dumps(a.get(k))[:140], "| dataset:", json.dumps(b.get(k))[:140])
        else:
            print("  DIFFERENT bytes:", rel, os.path.getsize(p), os.path.getsize(q))
print(f"  files identical {same}, different {diff}, without reference {noref}")
