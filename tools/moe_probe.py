"""Probe CompactExpertSide.from_raw_dict with the wire container's MoE entries."""
import json
import numpy as np
import torch
import fermion._neutrino2._gpu._codec as C

W = '/work/weights/Neutrino-2/neutrino-2-server.weights'


def wire_entries():
    import struct, zlib
    f = open(W, 'rb')
    magic = f.read(8)
    ln = struct.unpack('<I', f.read(4))[0]
    f.read(32)
    hdr = json.loads(zlib.decompress(f.read(ln)))
    f.close()
    ents = hdr['entries']
    off = 272736
    m = {}
    for e in ents:
        name = '.'.join(str(x) for x in e[0])
        nb = e[1]
        shape = None
        if nb == 0:
            # const: path [.., kind, dtype, value]; shape field lives in the path
            shape = None
        for part in e[0]:
            if isinstance(part, str) and part.startswith('[') and part.endswith(']') and not part.startswith("['"):
                try:
                    shape = json.loads(part.replace("'", '"'))
                except Exception:
                    shape = None
        m[name] = (off, nb, shape)
        off += nb
    return m, hdr, off


def read_raw(name, m):
    f = open(W, 'rb')
    ent = m[name]
    off, nb = ent[0], ent[1]
    f.seek(off)
    raw = f.read(nb)
    f.close()
    return raw


m, hdr, end = wire_entries()
print('wire entries parsed, end offset', end)

keys = {}
for name in m:
    if name.startswith('L00.gu::'):
        base = name.split('::')[1].split('.')[0]
        keys.setdefault(base, name)
print('gu keys:', sorted(keys))

raw = {'kind': 'v51_hyb_l16_tb', 'cb_kind': 'hyb_l16_tb'}
rates = np.frombuffer(read_raw(keys['rates'], m), dtype=np.int8).copy()
raw['rates'] = torch.from_numpy(rates)
for p in ['p_r4', 'p_r5', 'p_r6', 'p_r7', 'p_r8']:
    if p in keys:
        a = np.frombuffer(read_raw(keys[p], m), dtype=np.uint8).copy()
        sh = m[keys[p]][2]
        if sh and isinstance(sh, list) and len(sh) == 2 and a.size == sh[0] * sh[1]:
            a = a.reshape(sh)
        raw[p] = torch.from_numpy(a)
a = np.frombuffer(read_raw(keys['alpha'], m), dtype=np.float16).copy().astype(np.float32)
sha = m[keys['alpha']][2]
if sha and isinstance(sha, list) and len(sha) == 2 and a.size == sha[0] * sha[1]:
    a = a.reshape(sha)
raw['alpha'] = torch.from_numpy(a)
raw['shape'] = [128, 2304, 2304]
print('raw keys:', sorted(raw.keys()))

try:
    cs = C.CompactExpertSide.from_raw_dict(raw, 0, 'gu', torch.device('cpu'))
    print('from_raw_dict OK', type(cs))
    cb = C.expand_hyb_l16_table(np.load('/work/dequant_cache/exp_lut_i8.npy').astype(np.int8))
    print('cb_tbl', cb.shape)
    dense = cs.materialize_dense_unrotated(cb, dtype=torch.float32, chunk_e=16)
    print('dense', tuple(dense.shape), dense.dtype, float(dense.abs().mean()))
    np.save('/work/moe_probe_gu_0.npy', np.ascontiguousarray(dense.numpy()))
except Exception as e:
    import traceback
    traceback.print_exc()
json.dump({'done': True}, open('/work/moe_probe_done.json', 'w'))
