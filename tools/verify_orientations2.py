"""Raw-byte orientation verification: for each GGUF tensor family, read the file bytes
directly, dequantize Q8_0, and compare with the Inkling safetensors original under
{as-is, transpose} candidate orders."""
import json, struct
import numpy as np

GGUF = '/home/alex/Development/frank/models/inkling-2-mini-uncensored/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf'
SAF = '/tmp/inkling-base/model-00001-of-00001.safetensors'

with open(SAF, 'rb') as f:
    hl = struct.unpack('<Q', f.read(8))[0]
    META = json.loads(f.read(hl).decode() if False else f.read(hl))


def read_saf(name):
    info = META[name]
    with open(SAF, 'rb') as f:
        f.seek(8 + hl + info['data_offsets'][0])
        raw = f.read(info['data_offsets'][1] - info['data_offsets'][0])
    if info['dtype'] == 'BF16':
        a = np.frombuffer(raw, dtype=np.dtype('V2'))
        u = a.view(np.uint16).astype(np.uint32) << 16
        return np.frombuffer(u.tobytes(), dtype=np.float32), tuple(info['shape'])
    if info['dtype'] == 'F32':
        return np.frombuffer(raw, dtype=np.float32), tuple(info['shape'])
    raise ValueError(info['dtype'])


# tensor info table from the GGUF (name, ne, type, offset, nbytes) via a light parse
from gguf import GGUFReader
r = GGUFReader(GGUF)
INFO = {t.name: (int(t.data_offset), int(t.n_bytes), [int(x) for x in t.shape], int(t.tensor_type)) for t in r.tensors}
G = open(GGUF, 'rb')


def blob(name):
    off, nb, ne, ty = INFO[name]
    G.seek(off)
    raw = G.read(nb)
    return np.frombuffer(raw, dtype=np.uint8), ne, ty


def deq_q8_0(u8, n_el):
    blocks = np.ascontiguousarray(u8).reshape(-1, 34)
    d = np.frombuffer(np.ascontiguousarray(blocks[:, :2]).tobytes(), dtype=np.float16).astype(np.float32)
    qs = np.ascontiguousarray(blocks[:, 2:]).copy().view(np.int8)
    return (qs.astype(np.float32) * d[:, None]).ravel(), n_el


def cand(blob_u8, ne, ty, n_el):
    if ty == 0:
        A = blob_u8.view(np.float32).ravel()
    elif ty == 8:
        A, _ = deq_q8_0(blob_u8, n_el)
    else:
        return {}
    out = {'as-is': A}
    if len(ne) == 2:
        out['T'] = np.ascontiguousarray(A.reshape(ne[1], ne[0]).T).ravel()
    return out


L = lambda i: f'model.llm.layers.{i}.'
res = {}
checks = [
    ('blk.0.attn_q.weight', L(0) + 'attn.wq_du.weight'),
    ('blk.6.attn_k.weight', L(6) + 'attn.wk_dv.weight'),
    ('blk.0.attn_v.weight', L(0) + 'attn.wv_dv.weight'),
    ('blk.0.attn_output.weight', L(0) + 'attn.wo_ud.weight'),
    ('blk.0.attn_gate.weight', L(0) + 'attn.gate_attn.weight'),
    ('blk.0.attn_rel.weight', L(0) + 'attn.wr_du.weight'),
    ('blk.0.attn_rel_bias.weight', L(0) + 'attn.rel_logits_proj.proj'),
    ('blk.0.attn_rel_clip.weight', L(0) + 'attn.rel_l2_clip.scale'),
    ('blk.0.attn_q_clip.weight', L(0) + 'attn.q_l2_clip.scale'),
    ('blk.0.attn_sink_proj.weight', L(0) + 'attn.attn_sink_proj.weight'),
    ('blk.0.attn_norm.weight', L(0) + 'attn_norm.weight'),
    ('blk.0.ffn_norm.weight', L(0) + 'mlp_norm.weight'),
    ('blk.0.attn_post_conv.weight', L(0) + 'attn_sconv.weight'),
    ('blk.0.ffn_post_conv.weight', L(0) + 'mlp_sconv.weight'),
    ('blk.0.attn_k_conv.weight', L(0) + 'attn.k_sconv.weight'),
    ('blk.5.attn_k_conv.weight', L(5) + 'attn.k_sconv.static_w'),
    ('blk.5.attn_k_conv_proj.weight', L(5) + 'attn.k_sconv.weight_proj'),
    ('blk.5.attn_q_inp_norm.weight', L(5) + 'q_input_norm.weight'),
    ('blk.0.ffn_gate_inp.weight', L(0) + 'mlp.gate.weight'),
    ('blk.0.exp_probs_b.bias', L(0) + 'mlp.gate.bias'),
    ('blk.1.attn_res_query.weight', 'model.llm.attn_res.attn_queries.1'),
    ('blk.5.attn_res_query.weight', 'model.llm.attn_res.attn_queries.5'),
    ('blk.0.ffn_res_query.weight', 'model.llm.attn_res.mlp_queries.0'),
    ('blk.6.loop_msg_query.weight', 'model.llm.middle_cycle_cross_pass_kv_queries'),
    ('blk.6.loop_q_ctrl_down.weight', L(6) + 'controllers.attn.down_weight'),
    ('blk.6.loop_q_ctrl_forget.weight', L(6) + 'controllers.attn.forget_weight'),
    ('blk.6.loop_q_ctrl_gain.weight', L(6) + 'controllers.attn.gain_weight'),
    ('blk.6.loop_ffn_ctrl_down.weight', L(6) + 'controllers.mlp.down_weight'),
    ('token_embd_norm.weight', 'model.llm.embed_norm.weight'),
    ('output_norm.weight', 'model.llm.norm.weight'),
    ('output_res_query.weight', 'model.llm.attn_res.output_query'),
]
for g, s in checks:
    if g not in INFO:
        print('%-34s MISSING in gguf' % g)
        continue
    u8, ne, ty = blob(g)
    A_cands = cand(u8, ne, ty, 0)
    O, oshape = read_saf(s)
    best = (None, 0.0)
    for k, A in A_cands.items():
        if O.size != A.size:
            continue
        n = min(A.size, 2_000_000)
        c = float(np.corrcoef(A[:n].astype(np.float64), O[:n].astype(np.float64))[0, 1])
        if abs(c) > abs(best[1]):
            best = (k, c)
    res[g] = {'ne': ne, 'type': ty, 'saf': list(oshape), 'best': best[0], 'corr': round(best[1], 6)}
    print('%-34s ne=%-14s saf=%-12s -> %-7s corr %.4f' % (g, ne, oshape, best[0], best[1]))

# attention orientation with truncation for the big ones
for g, s in [('blk.0.attn_q.weight', L(0) + 'attn.wq_du.weight'),
             ('blk.6.attn_k.weight', L(6) + 'attn.wk_dv.weight'),
             ('blk.0.attn_output.weight', L(0) + 'attn.wo_ud.weight')]:
    u8, ne, ty = blob(g)
    A, _ = deq_q8_0(u8, 0)
    O, oshape = read_saf(s)
    n = min(A.size, O.size, 2_000_000)
    c1 = float(np.corrcoef(A[:n].astype(np.float64), O[:n].astype(np.float64))[0, 1])
    a, b = ne[0], ne[1]
    rows = min(2000, ne[1])
    AT = np.ascontiguousarray(A[:rows * ne[0]].reshape(rows, ne[0]).T).ravel()
    O2 = O[:rows * oshape[1]].reshape(rows, oshape[1])
    OT = np.ascontiguousarray(O2.T).ravel()
    nn = min(AT.size, OT.size)
    c2 = float(np.corrcoef(AT[:nn].astype(np.float64), OT[:nn].astype(np.float64))[0, 1])
    print('%-34s ne=%-14s as-is %.4f  T %.4f' % (g, ne, c1, c2))
    res[g] = {'ne': ne, 'as_is': round(c1, 6), 'T': round(c2, 6)}
json.dump(res, open('/tmp/orientation2.json', 'w'), indent=1, default=str)
G.close()
