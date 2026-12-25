"""Validate the unpacked MoE experts against the Inkling GGUF's Q4_K/Q5_0 experts."""
import json, struct
import numpy as np

GGUF = '/home/alex/Development/frank/models/inkling-2-mini-uncensored/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf'
MOE = '/home/alex/Development/neutrino/moe'
from gguf import GGUFReader
r = GGUFReader(GGUF)
INFO = {t.name: (int(t.data_offset), int(t.n_bytes), [int(x) for x in t.shape], int(t.tensor_type)) for t in r.tensors}
G = open(GGUF, 'rb')


def blob(name):
    off, nb, ne, ty = INFO[name]
    G.seek(off)
    return np.frombuffer(G.read(nb), dtype=np.uint8).copy(), ne, ty


def deq_q4_K(u8):
    nb = u8.size // 144
    bl = np.ascontiguousarray(u8).reshape(nb, 144)
    d = np.frombuffer(np.ascontiguousarray(bl[:, 0:2]).tobytes(), dtype=np.float16).astype(np.float32)
    dmin = np.frombuffer(np.ascontiguousarray(bl[:, 2:4]).tobytes(), dtype=np.float16).astype(np.float32)
    sc = np.ascontiguousarray(bl[:, 4:16]).copy()
    qs = np.ascontiguousarray(bl[:, 16:]).copy()
    out = np.empty((nb, 256), dtype=np.float32)
    for j in range(0, 256, 64):
        is0 = (j // 64) * 2
        # get_scale_min_k4(is+0) and (is+1)
        sc0 = (sc[:, is0] & 63) | ((sc[:, is0 + 4] & 0xF) << 6) if is0 < 4 else None
        m0 = (sc[:, is0 + 4] & 63) | ((sc[:, is0] & 0xF) << 6) if is0 < 4 else None
        if is0 < 4:
            sc0 = sc[:, is0] & 63
            m0 = sc[:, is0 + 4] & 63
            sc1 = sc[:, is0 + 1] & 63
            m1 = sc[:, is0 + 5] & 63
        else:
            sc0 = (sc[:, is0 + 4] & 0xF) | ((sc[:, is0 - 4] >> 6) << 4)
            m0 = (sc[:, is0 + 4] >> 4) | ((sc[:, is0] >> 6) << 4)
            sc1 = (sc[:, is0 + 5] & 0xF) | ((sc[:, is0 - 3] >> 6) << 4)
            m1 = (sc[:, is0 + 5] >> 4) | ((sc[:, is0 + 1] >> 6) << 4)
        q = qs[:, (j // 64) * 32:(j // 64) * 32 + 32]
        d1 = d * sc0
        m1f = dmin * m0
        d2 = d * sc1
        m2f = dmin * m1
        out[:, j:j + 32] = d1[:, None] * (q & 0xF) - m1f[:, None]
        out[:, j + 32:j + 64] = d2[:, None] * (q >> 4) - m2f[:, None]
    return out.reshape(nb, 256).ravel()


def deq_q5_0(u8):
    # block_q5_0: half d (2B) + uint32 qh (4B) + qs[16] (16B); 32 values
    nb = u8.size // 22
    bl = np.ascontiguousarray(u8).reshape(nb, 22)
    d = np.frombuffer(np.ascontiguousarray(bl[:, 0:2]).tobytes(), dtype=np.float16).astype(np.float32)
    qh = np.frombuffer(np.ascontiguousarray(bl[:, 2:6]).tobytes(), dtype=np.uint32)  # little-endian u32
    qs = np.ascontiguousarray(bl[:, 6:22]).copy()
    out = np.empty((nb, 32), dtype=np.float32)
    j = np.arange(16)
    xh0 = ((qh[:, None] >> (j[None, :] + 0)) << 4) & 0x10
    xh1 = ((qh[:, None] >> (j[None, :] + 12)) ) & 0x10
    x0 = ((qs[:, j] & 0x0F) | xh0) - 16
    x1 = ((qs[:, j] >> 4) | xh1) - 16
    out[:, 0::2] = d[:, None] * x0
    out[:, 1::2] = d[:, None] * x1
    return out.ravel()


for li in [0]:
    u8, ne, ty = blob(f'blk.{li}.ffn_gate_up_exps.weight')
    ink = deq_q4_K(u8)
    mine = np.load(f'{MOE}/gu_{li}.npy')
    n = min(ink.size, mine.size, 8_000_000)
    c = float(np.corrcoef(ink[:n].astype(np.float64), mine.ravel()[:n].astype(np.float64))[0, 1])
    print('gu_%d: ink %s mine %s corr %.6f' % (li, ink.shape, mine.shape, c))
    u8d, ned, tyd = blob(f'blk.{li}.ffn_down_exps.weight')
    inkd = deq_q5_0(u8d)
    mined = np.load(f'{MOE}/dn_{li}.npy')
    nd = min(inkd.size, mined.size, 8_000_000)
    cd = float(np.corrcoef(inkd[:nd].astype(np.float64), mined.ravel()[:nd].astype(np.float64))[0, 1])
    print('dn_%d: ink %s mine %s corr %.6f' % (li, inkd.shape, mined.shape, cd))
