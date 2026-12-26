# Neutrino-2 reverse-engineering notes

Working notes for `FermionResearch/Neutrino-2` (`fermion-research` 0.3.27, released
2026-12-24). Everything below was read directly from the artifacts in `weights/` and
`ref/`; the decompiled Apple runtime lives in `ref/decomp/functions/` (399 functions
from `libfermion_n2.dylib`, Ghidra 12.2).

## Artifacts on disk

```
weights/Neutrino-2/
  neutrino-2-mac.weights      4.842 GB  FV51MAC1  fermion_v51_mac_v1   (Metal runtime)
  neutrino-2-server.weights   4.795 GB  FERMV510  fermion_v51_wire_v1  (NVIDIA runtime)
weights/Neutrino-2-Draft/
  neutrino-2-draft-mac.weights       137.5 MB  FEAG3M01  fermion_v51_eagle3_v2_nf4_mac_v2
  neutrino-2-draft-mac-v4.weights    137.5 MB  FEAG3M01  (eagle3_v4 source)
  neutrino-2-draft-server.weights    136.5 MB  FERMSPC1  fermion_fspec_v1
ref/
  libfermion_n2.dylib    Apple Metal 4 runtime, exports the fv51_* ABI
  fermion_n2.metallib    Metal shader library (5.26 MB), ~900 kernel symbols
  *.so                   Linux wheel: 9 Cython modules + libneutrino2_gpu.so (CUDA fatbin)
```

All four weight containers share one shape: an 8-byte ASCII magic, then JSON metadata,
then raw tensor payloads. The mac/main containers store the JSON verbatim after an
8-byte little-endian length at offset 8. The Linux containers compress it: 8-byte
magic, uint32 zlib length at +8, 32 reserved bytes, zlib stream at +44.

## The main container: `FV51MAC1` (`fermion_v51_mac_v1`)

Layout, verified against the shipped file:

| offset | field |
|---|---|
| 0 | magic `FV51MAC1` |
| 8 | uint64 LE JSON length (123,596) |
| 16 | JSON header |
| 4,194,304 (4 MiB) | tensor payloads through EOF; entries carry small alignment padding (5,166 B total across 1,148 gaps, max 60 B) |

The JSON header has: `format`, `source_fv51` (`v51_qad_r2.fv51`), `config` (the full
Inkling-2-Mini `Inkling2LoopForConditionalGeneration` config), `attn_bits`,
`head_meta`, `embed_meta`, `n_side`, and 1,149 `entries`. Each entry is
`{name, offset, nbytes, dtype, shape}`; the loader (`fv51_create_ex`, decompiled at
`ref/decomp/functions/0x367c.c`) mmaps the file, parses the header with
NSJSONSerialization, builds a name→(offset,nbytes) map, and wraps the mmap in one
`MTLBuffer` when it fits `maxBufferLength` (env `FV51_COPY_BUFS` forces chunked copies
instead). dtype census: 505 tensors `f4`, 417 `f2`, 199 packed-byte `u1` (4.696 GB),
26 `u4`, 2 `i1`.

## Quantization scheme (main model)

Every big matrix is re-encoded; only small state tensors stay in fp32/bf16. The Linux
`FERMV510` wire container carries the same weights in a self-describing form
(`kind: v51_nf`, `quant_kind: nf`, `rot_mode: r51`, `bits`, `gsize` per tensor), which
confirms the bit math below.

### Attention projections (`L00.attn.*`, 24 layers)

| tensor | shape | bits | payload | scales |
|---|---|---|---|---|
| `attn.q` (`q_proj`) | 3072 x 2304 | 4 | 3,538,944 B | `sc` 55,296 bf16 = 1 per 128 elements |
| `attn.og` (`o_proj.gate_proj`) | 3072 x 2304 | 4 | 3,538,944 B | 1 per 128 elements |
| `attn.o` (`o_proj`) | 2304 x 3072 | 4 | 3,538,944 B | 1 per 128 elements |
| `attn.k` / `attn.v` | 1024 x 2304 | 4 (12 layers) / **5 (layers 6-17)** | 1,179,648 / 1,474,560 B | 1 per 128 (4-bit) or 1 per 64 (5-bit) |
| `attn.rel` (`relative_position_bias.linear`) | 384 x 2304 | 4 | 442,368 B | 1 per 128 elements |

`attn_bits` in the header records the per-layer width; the only 5-bit tensors are K and
V of the 12 loop-core layers (6-17). The wire container names these `v51_nf` /
quant_kind `nf` (normal-float codebook) with a `r51` rotation. The 16-level codebook
for the draft variant is recorded verbatim in the draft JSON (16 symmetric NF4-style
centroids, `nf4_centroids_f32`).

### MoE experts (`L00.moe.*`, 24 layers)

Per layer, `gu` (gate+up fused, shape `[128, 2304, 2304]`) and `dn` (down, `2304 x 1152`
per expert) are quantized at a per-expert rate: `moe.meta` is `[128, 4] uint32` =
(gu rate, dn rate, gu offset, dn offset). Rate codes 4-8 mean 1.0 / 1.25 / 1.5 / 1.75 /
2.0 bits per element. Payloads concatenate per expert into `moe.gu_pay` / `moe.dn_pay`
(2.72 GB + 1.37 GB for the 24 layers); scales are per-column bf16 vectors `gu_al` /
`dn_al` `[128, 2304]`. The wire container stores this as per-rate bit-plane arrays
(`p_r4`..`p_r8`, rows of 576 elements = 72/90/108/126/144 bytes) plus a `rates[128]`
array, kind `v51_hyb_l16_tb`. L00's dn splits 113 / 9 / 4 / 1 / 1 experts and gu splits
72 / 28 / 19 / 6 / 3 across the five planes; both sum exactly to 128 experts. Codebooks
(`exp_cb128k [16384,4] f2`, `exp_lut_i8 [1024,4] i8`; same pair for vocab) ride along.

### Embedding and LM head: tiered by token frequency

Both are 200,058 x 2304 matrices split into four tiers (`embed_meta` / `head_meta`):

| tier | rows | encoding |
|---|---|---|
| t0 | 58 | fp32 (embed) / bf16 (head), `t0_w [58, 2304]` |
| q4 | 16,384 (embed) / 32,768 (head) | 4-bit nf, 1 scale per 128 elements |
| q3 | 32,768 (embed) / 65,536 (head) | 3-bit nf |
| tail | 150,848 (embed) / 101,696 (head) | 1.75-bit (embed, `tail_r=7`) / 2.0-bit (head, `tail_r=8`) |

`embed.row_of_tok [200058] u4` maps token → row, `embed.tier_of_tok [200058] u1` gives
the tier; the head has `head.inv_perm`. Tail rows are stored as 576-element chunks at
1.75 bits (126 bytes per chunk, 4 chunks per row = 504 B/row), the same plane geometry
as the MoE scheme. Per-row/128-group bf16 scales ride along (`embed.tail_al`,
`embed.q4_sc [16384,18]`, `head.t3_al [101696]` = one scale per row for the 2-bit
tier).

### Small state tensors (`side.*`, `n_side: 475`)

These are the loop architecture's state tensors, kept near-native (fp32 or bf16):
input norms, q/k/v input norms, post-attention/mlp conv1d weights, sliding-conv
weights (`sconv.static_weight [4,1024]`, `weight_proj [32,2304]` at layers 5, 11, 17,
23), relative-position bias proj `[16,1024]`, sink projection `[24,2304]`, q norm
scales `[24,128]`, the MoE router `mlp.gate.weight [128,2304]` (bf16), loop-carried
message gates (`q/k/v/mlp_message_gate`: `down_proj [64,4608]`, `forget_gate_proj
[2304,64]`, `message_gate_proj [2304,64]` - GRU-style gates at rank 64, one set per
core layer 6-16), and the loop queries (`attention_input.query`, `mlp_input.query`,
`message_input.query [12,4,2304]`, `final_input.query`). The wire container marks the
gates `q8_g64`; the mac container keeps them bf16.

### Per-layer quantizer metadata (`Q.*` / `sg.*`)

Each layer also carries `Q.attn_in [9,9] f4`, `sg.attn_in [2304] f4`, and the same
pattern for `gu`/`dn`/`o_in` (`Q.o_in` is `[3,3]`). The group counts divide out: 2304/9
= 256-wide groups, 3072/3 = 1024-wide. These feed the Metal kernels (QkvPrep/Oproj
shader configs) and line up with the wire container's `rot_mode: r51` - quantization
rotation and per-group scale metadata for activations. Exact arithmetic of Q not
decoded.

## Architecture: the loop

`config.text_config` is Inkling-2-Mini's: hidden 2304, 24 layers, GQA 24:8 heads
(head_dim 128), MoE 128 experts with 8 active, intermediate 1152, `loop_config
{core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64}`, sliding window 1024,
attn_res blocks every 6 layers (sconv layers 5/11/17/23). The loader computes
`num_hidden_layers + (core_end - core_start) * (num_passes - 1)` = 24 + 12x2 = **48
effective passes**, matching the Python bridge's comment ("each chunk re-reads every
expert for all 48 passes") and the draft's tap points. The loop core layers carry
`eora` rank-32 corrections (`attn.q.eora_A [3072,32]` + `eora_B [32,2304]`, same for
`o`) so one quantized copy serves all three passes. Stored parameter count works out
to ~26.1B (MoE 24.5B + attention 0.64B + embed/head 0.92B + side state ~0.2B), matching
the manifest's "26.4B" claim; the weights file is 4.84 GB, i.e. ~1.5 bits per stored
parameter overall.

## The NVIDIA container: `FERMV510` (`fermion_v51_wire_v1`)

`magic + uint32 zlib_len + 32 reserved + zlib JSON at +44`. The JSON has
`total_bytes`, `header_bytes`, `mg_mode: q8_g64`, `rt_mode: q8_g64`, and 2,203 entries
of `[path, nbytes, sha256]` with hierarchical paths. It is the self-describing version
of everything above: `L0.self_attn.q_proj.linear` (q/sc/shape/kind/bits/gsize/rot_mode
consts), `L00/gu::*` (rates, p_r4..p_r8 planes, alpha, shape `[128,2304,2304]`), the
tiered `embed/vocab_v51` / `head/vocab_v51` blocks with explicit tier metadata
(`vb_start: 200000`), and `side/*` blocks recording native bf16/f32 or `q8_g64` per
tensor. Per-entry SHA-256 gives integrity the mac container lacks.

## Draft head (EAGLE-3)

`neutrino-2-draft-server.weights` (`FERMSPC1`, `fermion_fspec_v1`) is the canonical
`.fspec` draft; `neutrino-2-draft-mac.weights` (`FEAG3M01`) is a re-encode for Metal
whose JSON pins `source_fspec_sha256` to the server file and `target_fv51_sha256` to
`neutrino-2-server.weights`. The draft is EAGLE-3 v2, NF4 quantized
(`nf4_g128_v2`, group 128, 16 centroids recorded, `qat_polished`, `rot_mode: none`),
3 layers, hidden 2304, intermediate 9216, `layer_windows [1024, 8192, 1024]`, taps
from the main model at `target_layer_ids [17, 29, 41, 48]` with
`tap_capture_mode: core_exit_post_l17_plus_final_norm` and per-channel tap fusion
(`fuse_ch_weight [4,4,2304]`), a confidence head (`conf_hidden: 128`), and a pruned
draft vocabulary: `vocab_ids [32826]` + `tok_to_sub [200058] i4` mapping the full
vocab onto 32,826 draft rows.

## Runtime ABI (`libfermion_n2.dylib`, prefix `fv51_`)

`fv51_create_ex(model, metallib, max_seq, kv_mode, kv_blk_skip)` builds an
`FV51Context` (27 KB struct). The Python bridge (`engine.py`, ctypes) binds ~60
exports; the dylib exports ~80. Groups:

- inference: `step_token`, `prefill_tokens` (env `FV51_PREFILL_CHUNK`, default 512),
  `reset_cache`, `get_pos`, `snapshot_save/restore/clear` (+`_file_ex` variants,
  snapshot tag `fkvsnap1` in the Python layer)
- KV: modes accepted by `create_ex` are `fp16`, `k4v2` (default), `k4v3`, `k3v2`,
  `k2q1l`; `get/set_kv_blk_skip`, `kv_bytes`, `get_kv_mode`. Kernel names
  (`fv51_attn_splitk_k4v2`, `fv51_pf_gqa_whiten_k4v2`, `KvSealCfg`,
  `KvAttnWhitenCfg`) show per-channel whitening before KV quantization. Python-side
  estimates: fp16 32,768 B/tok (= 8 passes x 4,096 B), k4v2 7,040 B/tok, k3v2 5,840
  B/tok; the KV cache covers a subset of the 48 passes (the Python comment says 8;
  the exact pass list is not yet decoded).
- KV bridge: `load/unload/has_kvbridge` take a `.fkvb` file, magic `FKBV0011`, JSON
  header with `rank` and `gate_hidden` - this is the standalone Fermion-KV module the
  follow-up note is waiting on (no `.fkvb` ships in the wheel).
- speculative decoding: `load_spec` accepts `FEAG3M01`/`FEAG3M02`/`FSPCMAC1`;
  `spec_kind` (2 = neural draft), `eagle3_begin/expand/draft_tree/draft_tree16/
  draft_chain`, `verify_tree/verify_batch/commit_tree_path/commit_verify`,
  `spec_draft`, `last_draft_ms/last_verify_ms/last_verify_margins/
  last_verify_avg_unique_experts/is_tier1_token`
- LoRA: `load_adapter/unload_adapter/has_adapter/adapter_info` take a `FADAPT01`
  (version 1) file: JSON manifest with `rank`, `alpha`, `pre_scaled_b`, `dtype`
  (bfloat16), `scale`, entries; adapter modules map to slots
  (`map_adapter_module`), PSOs and scratch are preallocated
  (`ensure_lora_psos_and_scratch`)
- turbo / profiling: `set_turbo_mode`, `turbo_stats`, `profile_stages`,
  `profile_prefill_layer`, `profile_verify_layer/full`, `profile_eagle3`,
  `profile_draft`, `test_gpu_embed_norm`, `test_e3_nf4_bench`, `test_kvbridge_step`
- recovery/limits: `try_recover` (GpuStallError path), `device_budget`,
  `gpu_mem`, `phys_footprint`, `resident_bytes`, `proc_compressed_bytes`,
  `load_time_s`, `is_poisoned`, `last_error`

## Linux wheel (`fermion-research` 0.3.27)

Nine stripped Cython modules under `fermion/_neutrino2/_gpu/` (`backend`, `_batch`,
`_codec`, `_consts`, `_draft`, `_lora`, `_model`, `_serve`, `_unpack`) plus
`native/libneutrino2_gpu.so` (36.8 MB). The `.nv_fatbin` in 0.3.27 contains only
`sm_100` and `sm_120` cubins - 0.3.18 shipped `sm_80/86/89/90` plus compressed sm_90
PTX, so the new wheel drops every pre-Blackwell GPU (RTX 3090 and the V100 included).
The Linux wheel has no Mac native files; the Mac runtime ships in the
`py3-none-any` wheel. Python planning constants (`platform_check.py`) still mention
Turing and a 4-bit KV estimate of 8 x 8 x 132 B/token, so the Python layer has not
caught up with the fatbin.

## The NVIDIA container, verified

`fermion`'s own loader (`fermion._neutrino2._gpu._codec`, Cython, run under qemu x86_64
emulation on the Spark) confirms the container layout independently: its module
constant `HEADER_W` = 272,736 is the data start, entries are cumulative with no
padding, and all 1,147 non-empty entries' recorded SHA-256 match the bytes at those
offsets (0 mismatches, end offset 4,795,427,584 = file size exactly).

The codec exposes the quantization scheme by name: `NF_CENTROIDS_NP` holds the exact
normal-float codebooks for 3/4/5-bit (`_codec.py`):

- 3-bit, 8 levels: ±0.2451, ±0.756, ±1.3439, ±2.1519 (stored values
  ±0.2450928, ±0.7559943, ±1.343913, ±2.151936; the codec stores them as float32)
- 4-bit, 16 levels: ±0.1284 ... ±2.7326 - identical to the draft's recorded
  `nf4_centroids_f32` (±0.12839501, ±0.38804829, ±0.65675908, ±0.94234049,
  ±1.25623119, ±1.6180464, ±2.0690172, ±2.7325895)
- 5-bit, 32 levels: ±0.0659805 ... ±3.2617583 (±0.0659805, ±0.1983227, ±0.331824,
  ±0.4673115, ±0.6057003, ±0.7480425, ±0.8955948, ±1.0499164, ±1.2130193,
  ±1.3876137, ±1.5775354, ±1.7885486, ±2.0300245, ±2.3189867, ±2.692283,
  ±3.2617583)

Other codec constants: `TILE_W` = 576 (the bit-plane row width), `MAGIC_W` =
'FERMV510', `_SEEDP` = 'v51' (the rotation seed prefix). The rotation is generated,
not stored: `rot_ortho_q(li, seedname, K)` reproduces the container's per-layer `Q.*`
matrices exactly (verified for layer 0 `attn_in`, 9x9 orthogonal), `r3_signs` gives
per-block signs, and `sylvester(B)` builds normalized Hadamard matrices (verified
orthogonal at B=256). The container's per-column `sg.*` vectors are ±1 signs. The
variable-rate expert coding is "trellis": `unpack_trellis_tb_np(packed, r, T=144,
L=16)` unpacks rate-r planes of 144 four-element groups per 576-element tile, and
`expand_hyb_l16_table` expands the `cb128k` codebooks. The loader itself
(`load_packed_weights(path, device, memory_mode, verify_chunks, dtype)`) dequantizes
attention, embedding, head and side tensors and returns them in one dict; the MoE
experts stay compact (`CompactExpertSide.materialize_dense_unrotated(cb_tbl)`).

## GGUF port (control-plane candidate for [frank](https://github.com/thingg-co/frank))

[frank](https://github.com/thingg-co/frank) serves chat models from `config/models/<key>.env` through llama-server; its
llama.cpp build (`frank/llama.cpp`, 1.1.1-dev build 12993, aarch64) already
implements the looped architecture as `inkling2_loop` - [frank](https://github.com/thingg-co/frank)'s Inkling-2-Mini
GGUF (AtomicChat, 16.5 GB) carries `general.architecture = inkling2_loop` with
`loop.count 3 / start 6 / end 18 / gate_rank 64`, and 113 inkling symbol matches in
`libllama.so`. Neutrino-2 has the same architecture and the same 200,058-token
vocabulary (tokenizer.json verified token-for-token against the Inkling GGUF), so
the port is a weight conversion: dequantize the FV51 container, re-quantize to
standard GGUF types, and emit the `inkling2_loop` tensor set.

Dequantization runs Fermion's own codec (`fermion._neutrino2._gpu._codec`, Cython,
x86_64) under qemu x86_64 emulation with torch 2.2.2/2.5.1 CPU (2.16.0 crashes
qemu 8.2.2; numpy must be 1.x for torch 2.2.2). `load_packed_weights(path,
device='cpu')` returns dequantized attention/embedding/head/side tensors plus
compact MoE experts (`CompactExpertSide.materialize_dense_unrotated(cb_tbl)`).
Validation against the Inkling-2-Mini originals (bf16 safetensors):

| tensor | corr |
|---|---|
| L00.attn.q (wq_du) | 0.992883 |
| L00.attn.k (wk_dv) | 0.992893 |
| L06.attn.q | 0.994060 |
| embedding | 0.965880 |
| LM head vs unembed | 0.954229 |
| side tensors vs the mac container | array-equal |

The dequantized attention weights are already unrotated (the engine's `rot_mode:
r51` rotations are applied to activations at runtime, not baked into these
tensors). The MoE experts unpack with `unpack_hyb_l16_tb_to_bf16(packed_all,
exp_byte_off, exp_rates, alpha, cb_tbl, active_ids, n_tiles_row)` where
`n_tiles_row` = in-dim/576 (4 for gu, 2 for dn); the MAC container's
`moe.meta` provides clean per-expert (rate, offset) pairs (rates 4-8 = 1.0-2.0
bits) and the codebook is `expand_hyb_l16_table(exp_lut_i8)`, byte-identical to
the loader's own `exp_cb`.

### GGUF tensor conventions (verified against the Inkling GGUF's bytes)

gguf-py stores `ne = np_array.shape` reversed (ne[0] = the fastest axis) and the
blob = the numpy C-order bytes. Against the Inkling safetensors originals, every
GGUF tensor matches one of:

- most tensors: blob = the original's C-order flat, `ne` = the original shape
  (attention projections, norms, clips, sinks, router, convs, queries, gates,
  embed, head, MoE with (expert, out, in) rows);
- `attn_rel_bias`: blob = the original transposed (`ne` = the original shape);
- `attn_{k,v}_conv` on the four attn_res layers (5, 11, 17, 23): blob tap t at
  position j = `static_weight[3-t, j]` (the static kernel's tap axis runs
  opposite to the conv1d's; the local layers' `conv1d.weight [1024,1,4]` maps
  as-is);
- `blk.N.attn_res_query` = `attn_queries.{N-1}` (an off-by-one; the four attn_res
  layers carry three rows each - the per-pass queries - and layer 0 has none);
- `blk.{6..17}.loop_msg_query` = four 2,304-element blocks in the order
  `middle_cycle_cross_pass_queries[2i], kv_queries[2i], kv_queries[2i+1],
  cross_pass_queries[2i+1]` for loop layer i - identical byte-for-byte to the mac
  container's `message_input.query[i]` rows.

The Inkling GGUF's quantization mix (AtomicChat): attention/embed/head Q8_0
(8.5 bpw), `ffn_gate_up_exps` Q4_K (4.5 bpw), `ffn_down_exps` Q5_0 (5.5 bpw), all
small tensors F32. The port writes Q8_0 for attention/embed/head, Q5_0 MoE experts and F32
for the rest (18.6 GB total) - the FV51 data is already 1.5 bits per parameter,
so Q8_0 is near-lossless relative to the container; smaller re-quants can be cut
later.

### The native runtime gap

The Spark cannot run Fermion's shipped engines: the Linux wheel is x86_64-only
(PyPI has no aarch64 wheel in any release) and its `.nv_fatbin` carries only
sm_100/sm_120 cubins (0.3.18 shipped sm_80/86/89/90 + sm_90 PTX); the Metal
engine is macOS-only. The GB10 (compute capability 12.1) matches the fatbin's
sm_120 target, so the CUDA engine would be the right shape if an aarch64 build
existed - the GGUF path avoids the gap entirely.

## Port artifacts

- `tools/probe2.py` - loads the wire container through fermion's own codec and caches
  the dequantized tensors (625 .npy files under `dequant_cache/`: 144 attention
  tensors, embed_w, head_w, 475 side tensors, router_bias, exp_cb, exp_lut_i8,
  head_tier1, plus experts_compact.pt).
- `tools/materialize_experts.py`, `tools/moe_auth2.py` - materialize the compact MoE
  experts to dense unrotated weights (the loader's own
  `CompactExpertSide.materialize_dense_unrotated`).
- `tools/gguf_writer.py` - GGUF v3 writer (streamed through a spill file) with
  llama.cpp reference quantizers `quantize_q8_0` and `quantize_q5_0` (roundtrip on
  the real expert data: max relative error 0.0405, corr 0.99908).
- `tools/verify_orientations.py`, `tools/validate_cache.py`, `tools/validate_moe.py`
  - the validation harnesses behind the figures above.
- `tools/build_gguf.py` - assembles `frank/models/neutrino-2/neutrino-2-q8_0.gguf`
  (inkling2_loop metadata from the Inkling GGUF template, Neutrino-2 chat template,
  Q8_0 attention/embed/head, Q5_0 MoE experts, F32 small state tensors).
- `frank/config/models/neutrino-2.env` - the [frank](https://github.com/thingg-co/frank) option (MODEL_DIR=neutrino-2,
  CTX=fit from 131072, KV f16, mmap load).
- `tools/smoke_test.sh` - serves the GGUF on [frank](https://github.com/thingg-co/frank)'s llama-server build and runs two
  chat completions + a timing pass.

## Open questions

- Exact value code of the MoE/embedding fractional-rate planes (1.25/1.75 bits per
  576-element row): the Metal kernels `fv51_moe_gu_c8_h4_cb32` and the `exp_cb128k`
  codebook tables hold the answer; not yet decoded.
- `Q.*` matrices' exact role (rotation over per-group scales?) - kernel-side, not
  decoded.
- Which of the 48 passes carry the KV cache slots (Python estimate says 8 passes'
  worth; PassCache per-pass fields at offsets 0x18/0x20/0x24 in `fv51_create_ex`
  decide it).
- `FERMV510` `mg_mode`/`rt_mode` (q8_g64) and `header_bytes` (272,736) accounting.
- `vocab_cb128k` / `exp_cb128k` codebook consumers (KV k4/v2? MoE planes?).
