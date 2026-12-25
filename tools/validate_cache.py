"""Host-side validation: compare the codec's dequantized tensors with Inkling's originals."""
import json
import numpy as np

CACHE = '/home/alex/Development/neutrino/dequant_cache'
INK = '/tmp/inkling-base/model-00001-of-00001.safetensors'


def bf16_np(path, name):
    import json as j
    import struct
    f = open(path, 'rb')
    n = struct.unpack('<Q', f.read(8))[0]
    meta = j.loads(f.read(n))
    info = meta[name]
    b, e = info['data_offsets']
    f.seek(8 + n + b)
    u = np.frombuffer(f.read(e - b), dtype=np.uint16).astype(np.uint32) << 16
    return np.frombuffer(u.tobytes(), dtype=np.float32).reshape(info['shape'])


def corr(a, b):
    return float(np.corrcoef(a.ravel().astype(np.float64), b.ravel().astype(np.float64))[0, 1])


pairs = [
    ('attn_0_q_proj.npy', 'model.llm.layers.0.attn.wq_du.weight', (3072, 2304)),
    ('attn_0_k_proj.npy', 'model.llm.layers.0.attn.wk_dv.weight', (1024, 2304)),
    ('attn_6_q_proj.npy', 'model.llm.layers.6.attn.wq_du.weight', (3072, 2304)),
]
for cache, ink, shape in pairs:
    a = np.load(f'{CACHE}/{cache}')
    b = bf16_np(INK, ink)
    if a.shape != b.shape:
        print('%-20s shape mismatch cache %s vs ink %s' % (cache, a.shape, b.shape))
        a = a.reshape(b.shape) if a.size == b.size else a
    c = corr(a, b)
    rn_a = np.linalg.norm(a.astype(np.float64), axis=1)
    rn_b = np.linalg.norm(b.astype(np.float64), axis=1)
    print('%-20s corr %.6f  rownorm ratio %.6f  rownorm corr %.4f' % (cache, c, rn_a.mean() / rn_b.mean(), float(np.corrcoef(rn_a, rn_b)[0, 1])))
