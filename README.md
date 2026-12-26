# Neutrino-2 GGUF port

Neutrino-2 is Fermion Research's compressed derivative of Inkling-2-Mini: the
same looped architecture (26.4B stored parameters, ~5.4B effective per token -
the middle 12 layers run three times, 8 of 128 experts active per token,
local+global hybrid attention, 131k context) shipped in Fermion's own FV51
containers at ~1.5 bits per stored parameter: NF4/NF5 attention, variable-rate
trellis MoE experts, frequency-tiered vocabulary and LM head. Fermion ships only
a macOS Metal engine and an x86_64 CUDA engine whose fatbin carries sm_100/sm_120
cubins, so the Spark (aarch64 GB10) cannot run either. This repo dequantizes the
shipped containers with Fermion's own codec and re-encodes the model as a GGUF
in the `inkling2_loop` layout that [frank](https://github.com/thingg-co/frank)'s llama.cpp build serves on the Spark:
`frank/models/neutrino-2/neutrino-2-q8_0.gguf`, 18.6 GB, 131k context.

The reverse-engineering detail - container layouts, quantization schemes, the
`fv51_*` runtime ABI, GGUF tensor conventions - is in [NOTES.md](NOTES.md).

## Pipeline

1. `tools/probe2.py` - runs inside the fv51 container (qemu x86_64 emulation on
   the Spark) and loads the wire container through fermion's own codec
   (`fermion._neutrino2._gpu._codec`, Cython x86_64), caching 625 dequantized
   tensors to `dequant_cache/`. The dequantized attention weights are already
   unrotated: the engine's `r51` rotations act on activations at runtime.
2. `tools/materialize_experts.py` + `tools/moe_auth2.py` - materialize the
   compact MoE experts to dense unrotated weights via the loader's own
   `CompactExpertSide.materialize_dense_unrotated`, using the mac container's
   `moe.meta` per-expert (rate, offset) pairs and the `exp_cb128k` codebook.
3. `tools/gguf_writer.py` - GGUF v3 writer carrying llama.cpp's reference
   `quantize_q8_0`/`quantize_q5_0` implementations.
4. `tools/build_gguf.py` - assembles the GGUF: `inkling2_loop` metadata from the
   Inkling-2-Mini GGUF template, Neutrino-2's chat template, Q8_0 for
   attention/embedding/head, Q5_0 MoE experts, F32 small state tensors.
5. `tools/verify_orientations.py` - pins the GGUF tensor orientation conventions
   against the Inkling originals (the conv1d tap flip on attn_res layers, the
   `attn_res_query` off-by-one, the loop message query block order).
6. `tools/validate_cache.py` / `tools/validate_moe.py` - host-side validation of
   the dequantized tensors against the Inkling safetensors originals.
7. `tools/smoke_test.sh` - serves the GGUF on [frank](https://github.com/thingg-co/frank)'s llama-server build and
   runs chat completions plus a timing pass.

The remaining scripts in `tools/` are the intermediate probes that produced the
findings in NOTES.md.

## Repo layout

| path | what |
|---|---|
| NOTES.md | reverse-engineering notes: containers, quantization, runtime ABI, GGUF conventions |
| tools/ | the pipeline above |
| weights/Neutrino-2/ | shipped FV51 containers (4.84 GB mac + 4.80 GB wire, gitignored) |
| weights/Neutrino-2-Draft/ | EAGLE-3 draft head containers (not ported) |
| dequant_cache/ | 625 .npy files of dequantized tensors (gitignored) |
| moe/, moe_auth/, moe_par/ | materialized MoE expert tensors (gitignored) |
| ref/ | decompiled Metal runtime (399 fns), Metal shader library, Linux wheel .so files (gitignored) |
| arr_keys.json, arr_structure.json, moe_probe_done.json | probe outputs (tracked) |
| inkling-base | symlink to the Inkling-2-Mini safetensors used for validation (/tmp, volatile) |

## Validation

Dequantization validated against the Inkling-2-Mini originals (bf16
safetensors):

- L00 attention q corr 0.9929, k corr 0.9929; L06 attention q corr 0.9941
- embedding corr 0.9659, LM head corr 0.9542
- F32 side/state tensors byte-identical to the mac container (510/510 checked)
- Q8_0/Q5_0 roundtrip on real expert data: max relative error 0.0405,
  corr 0.99908 (6/6 spot-checked tensors byte-identical in the written GGUF)
- MoE router gate permutation signature collapsed (|B-C|/|C| 1.41 to 0.02, row
  corr ~0 to 1.000), unlike the AtomicChat checkpoint's
- smoke test on :8790: coherent completions, sequence prompt handled

## Serving

`frank/config/models/neutrino-2.env` selects the port on [frank](https://github.com/thingg-co/frank). Run the smoke
test with `tools/smoke_test.sh frank/models/neutrino-2/neutrino-2-q8_0.gguf
[port]`. The speculative draft head and the Fermion-KV bridge are not ported.

## Licenses

See [LICENSE.md](LICENSE.md): the tooling here is PolyForm Noncommercial 1.0.0;
the Neutrino-2 Materials and the ported GGUF are governed by the Fermion
Community License 1.1 as shipped.
