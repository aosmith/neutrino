"""Materialize the compact MoE experts to Q8_0 blocks (dense, unrotated).

Run inside the fv51 container after probe2.py has cached the container:
  docker exec -e OMP_NUM_THREADS=4 fv51 python /work/tools/materialize_experts.py
"""
import json, os, time
import numpy as np
import torch
import fermion._neutrino2._gpu._codec as C


def C_quant(a):
    """Q8_0 blocks over the last-flattened axis; blocks of 32."""
    x = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
    assert x.size % 32 == 0
    nb = x.size // 32
    blocks = x.reshape(nb, 32)
    amax = np.abs(blocks).max(axis=1)
    d = amax / ((1 << 7) - 1)
    id_ = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    dh = np.asarray(d, dtype=np.float16)
    qs = np.rint(blocks * id_[:, None]).astype(np.int8)
    out = np.empty(nb, dtype=np.dtype([('d', np.float16), ('qs', np.int8, 32)]))
    out['d'] = dh
    out['qs'] = qs
    return out


CACHE = '/work/dequant_cache'
OUT = f'{CACHE}/experts'
os.makedirs(OUT, exist_ok=True)
cb = torch.from_numpy(np.load(f'{CACHE}/exp_cb.npy')).float()

t0 = time.time()
experts = torch.load(f'{CACHE}/experts_compact.pt', weights_only=False)
print('compact experts loaded %.1f s' % (time.time() - t0), flush=True)

meta = {}
for li in range(24):
    for side in ('gu', 'dn'):
        t1 = time.time()
        dense = experts[li][side].materialize_dense_unrotated(cb, dtype=torch.float32, chunk_e=16)
        a = dense.numpy()  # fp32 [?, ?, ?]
        shape = list(a.shape)
        q8 = C_quant(a)
        np.save(f'{OUT}/exp_{side}_{li}.npy', q8)
        meta[f'{side}_{li}'] = {'shape': shape, 'q8_bytes': int(q8.nbytes)}
        print('%s %d shape %s q8 %.2f GB %.1f s' % (side, li, shape, q8.nbytes / 1e9, time.time() - t1), flush=True)
json.dump(meta, open(f'{OUT}/experts_meta.json', 'w'), indent=1)
print('done %.1f s' % (time.time() - t0))


def C_quant(a):
    """Q8_0 blocks over the last-flattened axis; blocks of 32."""
    import numpy as np
    x = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
    assert x.size % 32 == 0
    nb = x.size // 32
    blocks = x.reshape(nb, 32)
    amax = np.abs(blocks).max(axis=1)
    d = amax / ((1 << 7) - 1)
    id_ = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    dh = np.asarray(d, dtype=np.float16)
    qs = np.rint(blocks * id_[:, None]).astype(np.int8)
    out = np.empty(nb, dtype=np.dtype([('d', np.float16), ('qs', np.int8, 32)]))
    out['d'] = dh
    out['qs'] = qs
    return out
