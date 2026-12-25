"""Probe the codec's dequantization: dump arr structure + attention layer 0.

Run inside the fv51 container:
  docker exec -e OMP_NUM_THREADS=4 fv51 python /work/tools/probe_dequant.py
"""
import sys, json, traceback
import numpy as np
import torch
import fermion._neutrino2._gpu._codec as C


def describe(x, depth=0, out=None, path=''):
    if out is None:
        out = {}
    if isinstance(x, dict):
        out[path or '/'] = 'dict[%d]' % len(x)
        for k, v in list(x.items())[:40]:
            describe(v, depth + 1, out, path + '/' + str(k))
    elif isinstance(x, (list, tuple)):
        out[path] = '%s[%d]' % (type(x).__name__, len(x))
        if x:
            describe(x[0], depth + 1, out, path + '[0]')
    elif torch.is_tensor(x):
        out[path] = 'torch%s%s %s' % (x.shape, tuple() if not x.dtype else ' ' + str(x.dtype), '')
    elif isinstance(x, np.ndarray):
        out[path] = 'np%s %s' % (x.shape, x.dtype)
    else:
        out[path] = '%s %r' % (type(x).__name__, x if isinstance(x, (int, float, str, bool)) else '')
    return out


arr = C.load_packed_weights('/work/weights/Neutrino-2/neutrino-2-server.weights', device='cpu')
info = describe(arr)
json.dump(info, open('/work/arr_structure.json', 'w'), indent=1, default=str)
print('structure entries:', len(info))
for k, v in sorted(info.items())[:60]:
    print('%-40s %s' % (k, v))

W = arr
for li in (0, 6):
    for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'o_gate', 'rpb_proj'):
        t = C._dequant_attn_linear(W, li, name, torch.device('cpu'), torch.float32)
        a = t.numpy()
        np.save('/work/probe_%d_%s.npy' % (li, name), np.ascontiguousarray(a))
        print('%d %-8s shape %s absmean %.8g' % (li, name, list(a.shape), np.abs(a).mean()))
print('probes written')
