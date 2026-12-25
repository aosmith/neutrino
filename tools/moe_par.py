import json, os, time
import numpy as np
import torch
import fermion._neutrino2._gpu._codec as C

CACHE = '/work/dequant_cache'
OUT = '/work/moe_par'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
arr = C.load_packed_weights('/work/weights/Neutrino-2/neutrino-2-server.weights', device='cpu')
print('loaded %.1f s' % (time.time() - t0), flush=True)
cb = arr['exp_cb']
compact = arr['experts_compact']
for k in ['attn', 'embed_w', 'head_w', 'side', 'head_tier1', 'exp_lut_i8']:
    try: arr[k] = None
    except Exception: pass
import gc; gc.collect()
meta = {}
LAYERS = range(16, 24)
for li in LAYERS:
    for side in ('gu', 'dn'):
        dst = f'{OUT}/{side}_{li}.npy'
        if os.path.exists(dst):
            continue
        t1 = time.time()
        dense = compact[li][side].materialize_dense_unrotated(cb, dtype=torch.float16, chunk_e=16)
        a = np.ascontiguousarray(dense.numpy())
        del dense
        np.save(dst, a)
        del a
        meta[f'{side}_{li}'] = {'secs': round(time.time() - t1, 1)}
        print('%s %d %.1f s' % (side, li, time.time() - t1), flush=True)
json.dump(meta, open(f'{OUT}/meta.json', 'w'), indent=1)
print('ALL DONE %.1f s' % (time.time() - t0))
