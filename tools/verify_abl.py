"""Verify the abliterated GGUF against the base port GGUF (memory-lean).

Checks:
  1. unedited tensors are byte-identical between the two files
  2. edited tensors (attn_output, ffn_down_exps, token_embd) are orthogonal to
     their layer's refusal direction (dequantized from the served file)
  3. the ablation metadata is present

Usage: .venv/bin/python3 tools/verify_abl.py /path/abl.gguf /path/base.gguf /tmp/abl/lora.gguf
"""
import os, sys
import numpy as np
from gguf.gguf_reader import GGUFReader

ABL, BASE, LORA = sys.argv[1], sys.argv[2], sys.argv[3]
ra, rb, rl = GGUFReader(ABL, 'r'), GGUFReader(BASE, 'r'), GGUFReader(LORA, 'r')
Ta = {t.name: t for t in ra.tensors}
Tb = {t.name: t for t in rb.tensors}
Tl = {t.name: t for t in rl.tensors}
fa, fb, fl = os.open(ABL, os.O_RDONLY), os.open(BASE, os.O_RDONLY), os.open(LORA, os.O_RDONLY)


def read(fd, t):
    return np.frombuffer(os.pread(fd, t.n_bytes, t.data_offset), dtype=np.uint8)


def vdir(fd, T, li=None):

    if li is None:
        t = T['token_embd.weight.lora_b']
    else:
        t = T[f'blk.{li}.attn_output.weight.lora_b']
    return np.frombuffer(os.pread(fd, t.n_bytes, t.data_offset), dtype=np.float32).reshape(t.shape).ravel()


def deq_q8_0(b):
    b = np.frombuffer(b, dtype=np.uint8) if isinstance(b, bytes) else b
    nb = b.size // 34
    bl = b.reshape(nb, 34)
    d = np.ascontiguousarray(bl[:, 0:2]).view('<f2').astype(np.float32)[:, 0]
    qs = np.ascontiguousarray(bl[:, 2:34]).view(np.int8).astype(np.float32)
    return d[:, None] * qs


def deq_q5_0(b):
    """b: payload bytes for ONE expert (2304*1152/32 blocks)."""
    nb = b.size // 22
    bl = b.reshape(nb, 22)
    d = np.ascontiguousarray(bl[:, 0:2]).view('<f2').astype(np.float32)[:, 0]
    qh = np.ascontiguousarray(bl[:, 2:6]).view('<u4').astype(np.uint64).ravel()
    ql = np.ascontiguousarray(bl[:, 6:22])
    lo = (ql & 0xF).astype(np.uint64)
    hi = (ql >> 4).astype(np.uint64)
    bits = np.arange(16, dtype=np.uint64)
    x = np.empty((nb, 32), dtype=np.float32)
    h0 = ((qh[:, None] >> bits[None, :]) & np.uint64(1)) << np.uint64(4)
    h1 = ((qh[:, None] >> (bits[None, :] + np.uint64(16))) & np.uint64(1)) << np.uint64(4)
    x[:, 0:16] = d[:, None] * ((h0 + lo).astype(np.float32) - 16.0)
    x[:, 16:32] = d[:, None] * ((h1 + hi).astype(np.float32) - 16.0)
    return x


# 1. byte-identity of unedited tensors
same = 0
for name in ['blk.0.attn_q.weight', 'blk.0.attn_k.weight', 'output.weight',
             'blk.8.ffn_gate_up_exps.weight', 'blk.8.ffn_gate_inp.weight',
             'blk.17.loop_q_ctrl_down.weight', 'token_embd_norm.weight', 'output_norm.weight']:
    a, b = read(fa, Ta[name]), read(fb, Tb[name])
    eq = np.array_equal(a, b)
    same += eq
    if not eq:
        print(f"DIFF unedited {name}: {a.size} vs {b.size} bytes")
print(f"unedited tensors byte-identical: {same}/8")

# 2. orthogonality of edited tensors
print("\n-- attention output: |v^T W| after ablation vs base --")
for li in [0, 6, 8, 17, 23]:
    v = vdir(fl, Tl, li)
    wa = deq_q8_0(read(fa, Ta[f'blk.{li}.attn_output.weight'])).reshape(2304, 3072)
    wb = deq_q8_0(read(fb, Tb[f'blk.{li}.attn_output.weight'])).reshape(2304, 3072)
    aa, ab = np.linalg.norm(v @ wa), np.linalg.norm(v @ wb)
    print(f"L{li:2d} attn_output |v^T W'| = {aa:.5f}  base {ab:.5f}  ratio {aa / ab:.4f}")
    del wa, wb

print("\n-- ffn_down_exps expert 0: |v^T W'| after ablation vs base --")
for li in [0, 8, 17]:
    v = vdir(fl, Tl, li)
    t = Ta[f'blk.{li}.ffn_down_exps.weight']
    tb = Tb[f'blk.{li}.ffn_down_exps.weight']
    e0_n = 2304 * 1152 // 32  # blocks of expert 0
    wa = deq_q5_0(read(fa, t)[:e0_n * 22]).reshape(2304, 1152)
    wb = deq_q5_0(read(fb, tb)[:e0_n * 22]).reshape(2304, 1152)
    aa, ab = np.linalg.norm(v @ wa), np.linalg.norm(v @ wb)
    print(f"L{li:2d} ffn_down e0 |v^T W'| = {aa:.5f}  base {ab:.5f}  ratio {aa / ab:.4f}")
    del wa, wb

v_emb = vdir(fl, Tl)
E_ROWS = 200058
CH = 8192


def embed_proj(fd, T):
    t = T['token_embd.weight']
    raw = os.pread(fd, t.n_bytes, t.data_offset)
    nb_full = t.n_bytes // 34
    rows_per_blk = 32
    total_rows = nb_full * rows_per_blk // 2304  # rows = blocks/2304*32
    assert nb_full % 2304 == 0
    rblocks = nb_full // 2304  # 2304 blocks of 32 per row-row? rows are 2304 wide => 72 blocks per row
    assert (t.n_bytes // 34) % 72 == 0
    out = np.empty(E_ROWS, dtype=np.float64)
    r = 0
    while r < E_ROWS:
        n = min(CH, E_ROWS - r)
        b = raw[(r * 72) * 34:(r + n) * 72 * 34]
        out[r:r + n] = (deq_q8_0(b).reshape(n, 2304) @ v_emb)
        r += n
    return out


aa = embed_proj(fa, Ta)
ab = embed_proj(fb, Tb)
print(f"token_embd |v^T E'| = {np.linalg.norm(aa):.4f}  base {np.linalg.norm(ab):.4f}  ratio {np.linalg.norm(aa) / np.linalg.norm(ab):.4f}")

# 3. metadata
names = {k: None for k in ra.fields}
print("\nmetadata: general.name present:", 'general.name' in names, "| general.abliteration present:", 'general.abliteration' in names)
