import json, os, time
import numpy as np
import torch
import fermion._neutrino2._gpu._codec as C

CACHE = '/work/dequant_cache'
OUT = '/work/moe_auth'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
arr = C.load_packed_weights('/work/weights/Neutrino-2/neutrino-2-server.weights', device='cpu')
print('loaded %.1f s' % (time.time() - t0), flush=True)
cb = arr['exp_cb']
print('exp_cb', tuple(cb.shape), flush=True)
meta = {}
for li in range(24):
    for side in ('gu', 'dn'):
        t1 = time.time()
        dense = arr['experts_compact'][li][side].materialize_dense_unrotated(cb, dtype=torch.float32, chunk_e=16)
        a = np.ascontiguousarray(dense.numpy())
        np.save(f'{OUT}/{side}_{li}.npy', a)
        meta[f'{side}_{li}'] = {'shape': list(a.shape), 'absmean': float(np.abs(a).mean()), 'secs': round(time.time() - t1, 1)}
        print('%s %d %s absmean %.6g %.1f s' % (side, li, a.shape, np.abs(a).mean(), time.time() - t1), flush=True)
json.dump(meta, open(f'{OUT}/meta.json', 'w'), indent=1)
print('ALL DONE %.1f s' % (time.time() - t0))
