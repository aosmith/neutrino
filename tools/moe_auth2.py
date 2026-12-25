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
compact = arr['experts_compact']
# free everything else before materializing
for k in ['attn', 'embed_w', 'head_w', 'side', 'head_tier1', 'exp_lut_i8']:
    try:
        arr[k] = None
    except Exception:
        pass
import gc; gc.collect()
print('freed, %.1f s' % (time.time() - t0), flush=True)
meta = {}
done = set()
for f in os.listdir(OUT):
    if f.endswith('.npy'):
        done.add(f[:-4])
print('already done:', sorted(done), flush=True)
for li in range(24):
    for side in ('gu', 'dn'):
        if f'{side}_{li}' in done:
            continue
        t1 = time.time()
        dense = compact[li][side].materialize_dense_unrotated(cb, dtype=torch.float16, chunk_e=16)
        a = np.ascontiguousarray(dense.float().numpy())
        del dense
        np.save(f'{OUT}/{side}_{li}.npy', a)
        del a
        meta[f'{side}_{li}'] = {'shape': 'ok', 'secs': round(time.time() - t1, 1)}
        print('%s %d %.1f s' % (side, li, time.time() - t1), flush=True)
json.dump(meta, open(f'{OUT}/meta.json', 'w'), indent=1)
print('ALL DONE %.1f s' % (time.time() - t0))
