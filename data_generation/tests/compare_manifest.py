"""Compare a rebuilt manifest with a manifest of the released dataset, line by line (by id)."""
import json, sys
new, ref = sys.argv[1], sys.argv[2]; ignore = set(sys.argv[3:])
A = {json.loads(l)["id"]: json.loads(l) for l in open(new) if l.strip()}
B = {json.loads(l)["id"]: json.loads(l) for l in open(ref) if l.strip()}
raw = open(new, "rb").read() == open(ref, "rb").read()
eq = 0; keys = {}
for i in sorted(set(A) & set(B)):
    d = [k for k in set(A[i]) | set(B[i]) if k not in ignore and A[i].get(k) != B[i].get(k)]
    if d:
        for k in d: keys[k] = keys.get(k, 0) + 1
    else: eq += 1
print(f"  rebuilt {len(A)} lines, reference {len(B)}; ids only in rebuilt {len(set(A) - set(B))}, only in reference {len(set(B) - set(A))}; "
      f"equal lines {eq} (ignoring {sorted(ignore)}); files byte-identical: {raw}")
if keys: print("  keys that differ:", keys)
