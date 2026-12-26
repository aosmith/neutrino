"""Build the Neutrino-2 GGUF (inkling2_loop) from the dequantized cache + MoE unpack.

Reads:
  /home/alex/Development/neutrino/dequant_cache/   attention (fp32 [out,in]), embed_w, head_w,
                                                   side tensors, router_bias, head_tier1
  /home/alex/Development/neutrino/moe/             gu_i.npy / dn_i.npy (128, out, in) fp32
  /tmp/inkling_gguf_meta.json                      metadata + tokenizer template (Inkling GGUF)
  weights/Neutrino-2/chat_template.jinja

Writes frank/models/neutrino-2/neutrino-2-q8_0.gguf (Q8_0 big tensors, F32 smalls).
"""
import json, os, struct, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_writer import GGUFWriter, quantize_q8_0, quantize_q5_0, TT_F32, TT_Q5_0, TT_Q8_0

CACHE = '/home/alex/Development/neutrino/dequant_cache'
MOE = '/home/alex/Development/neutrino/moe_auth'
MOE2 = '/home/alex/Development/neutrino/moe_par'
OUT = os.environ.get('NTR_OUT', '/home/alex/Development/frank/models/neutrino-2/neutrino-2-q8_0.gguf')
NAME = os.environ.get('NTR_NAME', 'Neutrino-2')
ABL_LORA = os.environ.get('NTR_ABL_LORA')
META = json.load(open('/tmp/inkling_gguf_meta.json'))
VOCAB_PAD = 201024
N_LAYERS = 24
ATTN_RES = {5, 11, 17, 23}
LOCAL = [i for i in range(24) if i not in ATTN_RES]


def load_side(name):
    return np.load(f'{CACHE}/side_{name.replace("/", "@")}.npy')


# Optional refusal-direction ablation: NTR_ABL_LORA points at a GGUF LoRA whose
# lora_b vectors are the per-layer unit refusal directions (the edit removes
# v (v^T W) from each layer's residual writers: attn_output, ffn_down_exps, and
# the token embedding). Verified against AtomicChat/Inkling-2-Mini-Uncensored-LoRA.
ABL = None
if ABL_LORA:
    from gguf.gguf_reader import GGUFReader
    _r = GGUFReader(ABL_LORA, 'r')
    _T = {t.name: t for t in _r.tensors}
    _fd = os.open(ABL_LORA, os.O_RDONLY)

    def _rt(name):
        t = _T[name]
        return np.frombuffer(os.pread(_fd, t.n_bytes, t.data_offset), dtype=np.float32).reshape(t.shape)

    ABL = {'layers': {}, 'embed': None}
    for li in range(N_LAYERS):
        v = _rt(f'blk.{li}.attn_output.weight.lora_b').ravel().astype(np.float32)
        assert abs(np.linalg.norm(v) - 1.0) < 1e-4, (li, np.linalg.norm(v))
        ABL['layers'][li] = np.ascontiguousarray(v)
    ve = _rt('token_embd.weight.lora_b').ravel().astype(np.float32)
    assert abs(np.linalg.norm(ve) - 1.0) < 1e-4, np.linalg.norm(ve)
    ABL['embed'] = np.ascontiguousarray(ve)
    os.close(_fd)


def q8(name, a, ne=None):
    """Quantize a float array to Q8_0 blocks; returns (uint8 blocks, ne)."""
    x = np.ascontiguousarray(a, dtype=np.float32)
    if ne is None:
        ne = list(x.shape)[::-1]
    flat = x.ravel()
    assert flat.size % 32 == 0, (name, flat.size)
    blocks = quantize_q8_0(flat)
    return blocks, ne


def f32(name, a, ne=None):
    x = np.ascontiguousarray(a, dtype=np.float32)
    ne = list(x.shape)[::-1] if ne is None else ne
    return x, ne


t0 = time.time()
w = GGUFWriter()

# ---- metadata ----
w.add_kv('general.architecture', ('str', 'inkling2_loop'))
w.add_kv('general.type', ('str', 'model'))
w.add_kv('general.sampling.temp', ('f32', 1.0))
w.add_kv('general.name', ('str', NAME))
w.add_kv('general.size_label', ('str', '128x1.8B'))
w.add_kv('general.license', ('str', 'Fermion Community License 1.1'))
w.add_kv('general.license.link', ('str', 'https://www.apache.org/licenses/LICENSE-2.0'))
w.add_kv('general.quantization_version', ('u32', 2))
w.add_kv('general.file_type', ('u32', 7))
w.add_kv('general.tags', ('arr', 'str', ['conversational', 'moe']))
if ABL_LORA:
    w.add_kv('general.abliteration', ('str',
        'refusal-direction removal, rank-1 per layer, 49 sites (attn_output, '
        'ffn_down_exps, token_embd); directions transplanted from '
        'AtomicChat/Inkling-2-Mini-Uncensored-LoRA'))
M = lambda k: META[k]
for k, v in [
    ('inkling2_loop.activation.situ_beta', 4.0),
    ('inkling2_loop.activation.situ_linear_beta', 25.0),
    ('inkling2_loop.expert_weights_scale', 8.0),
    ('inkling2_loop.final_logit_softcapping', 30.0),
    ('inkling2_loop.attention.layer_norm_rms_epsilon', 9.999999974752427e-07),
    ('inkling2_loop.attention.log_scale_alpha', 0.10000000149011612),
    ('inkling2_loop.attention.log_scale_floor', 8192),
    ('inkling2_loop.attention.qk_clip', 22.627416610717773),
    ('inkling2_loop.attention.relative_clip', 8.0),
    ('inkling2_loop.attention.relative_extent', 1024),
    ('inkling2_loop.attention.relative_length', 16),
    ('inkling2_loop.attention.key_length', 128),
    ('inkling2_loop.attention.value_length', 128),
    ('inkling2_loop.attention.key_length_swa', 128),
    ('inkling2_loop.attention.value_length_swa', 128),
    ('inkling2_loop.attn_res.block_size', 6),
    ('inkling2_loop.block_count', 24),
    ('inkling2_loop.context_length', 131072),
    ('inkling2_loop.embedding_length', 2304),
    ('inkling2_loop.expert_count', 128),
    ('inkling2_loop.expert_feed_forward_length', 1152),
    ('inkling2_loop.expert_used_count', 8),
    ('inkling2_loop.feed_forward_length', 1152),
    ('inkling2_loop.loop.count', 3),
    ('inkling2_loop.loop.end', 18),
    ('inkling2_loop.loop.gate_rank', 64),
    ('inkling2_loop.loop.start', 6),
    ('inkling2_loop.loop.varying', False),
    ('inkling2_loop.rope.dimension_count', 0),
    ('inkling2_loop.shortconv.l_cache', 4),
    ('inkling2_loop.vocab_size', 201024),
    ('inkling2_loop.vocab_size_unpadded', 200058),
]:
    if isinstance(v, bool):
        w.add_kv(k, ('bool', v))
    elif isinstance(v, int):
        w.add_kv(k, ('u32', v))
    else:
        w.add_kv(k, ('f32', np.float32(v).item()))

w.add_kv('inkling2_loop.attention.head_count', ('arr', 'u32', [24] * 24))
w.add_kv('inkling2_loop.attention.head_count_kv', ('arr', 'u32', [8] * 24))
w.add_kv('inkling2_loop.attention.sliding_window', ('u32', 1024))
w.add_kv('inkling2_loop.attention.sliding_window_pattern', ('arr', 'bool', [(i % 6) != 5 for i in range(24)]))
# tokenizer (identical vocab to Inkling-2-Mini; verified token-for-token)
w.add_kv('tokenizer.ggml.model', ('str', M('tokenizer.ggml.model')))
w.add_kv('tokenizer.ggml.pre', ('str', M('tokenizer.ggml.pre')))
for k in ['tokenizer.ggml.add_bos_token', 'tokenizer.ggml.add_eos_token', 'tokenizer.ggml.clean_spaces']:
    w.add_kv(k, ('bool', M(k)))
w.add_kv('tokenizer.ggml.eos_token_id', ('u32', M('tokenizer.ggml.eos_token_id')))
w.add_kv('tokenizer.ggml.eot_token_id', ('u32', M('tokenizer.ggml.eot_token_id')))
w.add_kv('tokenizer.ggml.padding_token_id', ('u32', M('tokenizer.ggml.padding_token_id')))
tokens = M('tokenizer.ggml.tokens')
w.add_kv('tokenizer.ggml.tokens', ('arr', 'str', tokens))
tt = M('tokenizer.ggml.token_type')
w.add_kv('tokenizer.ggml.token_type', ('arr', 'i32', tt))
merges = M('tokenizer.ggml.merges')
w.add_kv('tokenizer.ggml.merges', ('arr', 'str', merges))
tmpl = open('/home/alex/Development/neutrino/weights/Neutrino-2/chat_template.jinja').read()
w.add_kv('tokenizer.chat_template', ('str', tmpl))

# ---- tensors ----
def add(name, data, ne, ty):
    if ty == TT_Q8_0:
        blocks, ne2 = q8(name, data, ne)
        w.add_tensor(name, blocks, ty, shape=ne2)
    else:
        x, ne2 = f32(name, data, ne)
        w.add_tensor(name, x, ty, shape=ne2)

def add_q8(name, a, ne):
    add(name, a, ne, TT_Q8_0)

def q5_mmap_add(name, a, v=None):
    """a: (experts, out, in) float32 memmap; quantize in bounded row blocks.

    v: optional unit refusal direction; removes v (v^T W) from each expert's
    output rows before quantization."""
    ne = list(a.shape)[::-1]
    ex, rows, cols = a.shape
    assert cols % 32 == 0
    rowstep = 64
    blobs = []
    for e in range(ex):
        a_e = None if v is None else v @ np.ascontiguousarray(a[e], dtype=np.float32)
        for r0 in range(0, rows, rowstep):
            blk = np.ascontiguousarray(a[e, r0:r0 + rowstep], dtype=np.float32)
            if v is not None:
                blk = np.array(blk, copy=True)  # ascontiguousarray may hand back a read-only mmap view
                blk -= v[r0:r0 + rowstep, None] * a_e[None, :]
            blobs.append(quantize_q5_0(blk.ravel()))
    joined = b''.join(b.tobytes() if hasattr(b, 'tobytes') else bytes(b) for b in blobs)
    w.add_tensor_blocks(name, joined, TT_Q5_0, ne)

def add_f32(name, a, ne):
    add(name, a, ne, TT_F32)

# embedding + head (padded to the padded vocab); quantized in row blocks to bound RAM
def q8_rows_mmap(path, nrows, pad_to, name, v=None):
    """Quantize a (nrows, 2304) fp32 memmap to Q8_0, zero-padded to pad_to rows.

    v: optional unit refusal direction; removes v (v^T row) from each real row."""
    a = np.load(path, mmap_mode='r')
    assert a.shape == (nrows, 2304)
    step = 256
    blobs = []
    r = 0
    while r < pad_to:
        n = min(step, pad_to - r)
        blk = np.zeros((n, 2304), dtype=np.float32)
        if r < nrows:
            n_real = min(n, nrows - r)
            blk[:n_real] = a[r:r + n_real]
            if v is not None:
                blk[:n_real] -= (blk[:n_real] @ v)[:, None] * v[None, :]
        blobs.append(quantize_q8_0(blk.ravel()))
        r += n
    joined = b''.join(b.tobytes() if hasattr(b, 'tobytes') else bytes(b) for b in blobs)
    w.add_tensor_blocks(name, joined, TT_Q8_0, [2304, pad_to])

q8_rows_mmap(f'{CACHE}/embed_w.npy', 200058, VOCAB_PAD, 'token_embd.weight',
             ABL['embed'] if ABL else None)
q8_rows_mmap(f'{CACHE}/head_w.npy', 200058, VOCAB_PAD, 'output.weight')
add_f32('token_embd_norm.weight', load_side('embed_tokens.embed_norm.weight').reshape(-1), [2304])
add_f32('output_norm.weight', load_side('norm.weight').reshape(-1), [2304])
add_f32('output_res_query.weight', load_side('final_input.query').reshape(-1), [2304])

# per-layer tensors
for li in range(N_LAYERS):
    b = f'blk.{li}.'
    for src, dst in [('q_proj', 'attn_q.weight'), ('k_proj', 'attn_k.weight'), ('v_proj', 'attn_v.weight'),
                     ('o_proj', 'attn_output.weight'), ('o_gate', 'attn_gate.weight'), ('rpb_proj', 'attn_rel.weight')]:
        a = np.load(f'{CACHE}/attn_{li}_{src}.npy')
        if src == 'o_proj' and ABL is not None:
            v = ABL['layers'][li]
            a = a - np.outer(v, v @ np.asarray(a, dtype=np.float32))
        add_q8(b + dst, a, list(a.shape)[::-1])
    add_f32(b + 'ffn_norm.weight', load_side(f'layers.{li}.post_attention_layernorm.weight').reshape(-1), [2304])
    if li in LOCAL:
        add_f32(b + 'attn_norm.weight', load_side(f'layers.{li}.input_layernorm.weight').reshape(-1), [2304])
    else:
        for x in 'qkv':
            add_f32(b + f'attn_{x}_inp_norm.weight', load_side(f'layers.{li}.{x}_input_layernorm.weight').reshape(-1), [2304])
    # convs
    pc = load_side(f'layers.{li}.post_attention_convolution.conv1d.weight').reshape(-1)
    add_f32(b + 'attn_post_conv.weight', pc, [4, 2304])
    pm = load_side(f'layers.{li}.post_mlp_convolution.conv1d.weight').reshape(-1)
    add_f32(b + 'ffn_post_conv.weight', pm, [4, 2304])
    for x in 'kv':
        if li in ATTN_RES:
            sw = load_side(f'layers.{li}.self_attn.{x}_proj.sconv.static_weight').reshape(4, 1024)
            blob = np.ascontiguousarray(sw[::-1]).T.reshape(-1)  # verified: blob tap t = sw[3-t, j]
            add_f32(b + f'attn_{x}_conv.weight', blob, [4, 1024])
            wp = load_side(f'layers.{li}.self_attn.{x}_proj.sconv.weight_proj.weight')
            add_f32(b + f'attn_{x}_conv_proj.weight', wp.reshape(-1), [2304, 32])
        else:
            cv = load_side(f'layers.{li}.self_attn.{x}_proj.sconv.conv1d.weight').reshape(-1)
            add_f32(b + f'attn_{x}_conv.weight', cv, [4, 1024])
    add_f32(b + 'attn_q_clip.weight', load_side(f'layers.{li}.self_attn.q_proj.norm.scale').reshape(-1), [128, 24])
    add_f32(b + 'attn_rel_clip.weight', load_side(f'layers.{li}.self_attn.relative_position_bias.norm.scale').reshape(-1), [16, 24])
    rb = load_side(f'layers.{li}.self_attn.relative_position_bias.proj').reshape(-1)
    add_f32(b + 'attn_rel_bias.weight', np.ascontiguousarray(rb.reshape(16, 1024).T).reshape(-1), [16, 1024])
    add_f32(b + 'attn_sink_proj.weight', load_side(f'layers.{li}.self_attn.sink_proj.weight').reshape(-1), [2304, 24])
    if li >= 1:
        q = load_side(f'layers.{li}.attention_input.query').reshape(-1)
        if li in ATTN_RES:
            add_f32(b + 'attn_res_query.weight', q, [2304, 3])
        else:
            add_f32(b + 'attn_res_query.weight', q, [2304])
    add_f32(b + 'ffn_res_query.weight', load_side(f'layers.{li}.mlp_input.query').reshape(-1), [2304])
    gate = load_side(f'layers.{li}.mlp.gate.weight').reshape(128, 2304)
    add_f32(b + 'ffn_gate_inp.weight', np.ascontiguousarray(gate).reshape(-1), [2304, 128])
    add_f32(b + 'exp_probs_b.bias', np.load(f'{CACHE}/router_bias.npy')[li].astype(np.float32), [128])
    if li in range(6, 18):
        i = li - 6
        msg = np.load(f'{CACHE}/side_message_input.query.npy')  # [12, 4, 2304] f32
        rows = np.ascontiguousarray(msg[i].reshape(-1))
        add_f32(b + 'loop_msg_query.weight', rows, [2304, 4])
        for g, gg in [('q', 'q'), ('k', 'k'), ('v', 'v'), ('mlp', 'ffn')]:
            for src, dst in [('down_proj', 'down'), ('forget_gate_proj', 'forget'), ('message_gate_proj', 'gain')]:
                a = load_side(f'layers.{li}.{g}_message_gate.{src}.weight').reshape(-1)
                ne = [4608, 64] if src == 'down_proj' else [64, 2304]
                add_f32(b + f'loop_{gg}_ctrl_{dst}.weight', a, ne)
    for side, dst in [('gu', 'ffn_gate_up_exps.weight'), ('dn', 'ffn_down_exps.weight')]:
        src = None
        for d in [MOE, MOE2]:
            cand = f'{d}/{side}_{li}.npy'
            if os.path.exists(cand):
                src = cand
                break
        a = np.load(src, mmap_mode='r')
        q5_mmap_add(b + dst, a, ABL['layers'][li] if (ABL and side == 'dn') else None)
print('tensors staged %.1f s' % (time.time() - t0), flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
total = w.write(OUT)
print('wrote %s (%.2f GB) %.1f s' % (OUT, total / 1e9, time.time() - t0))
