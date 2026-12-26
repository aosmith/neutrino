# Licenses

This repository carries two licenses, one for each layer of IP in it.

## The repository code: PolyForm Noncommercial License 1.0.0

The conversion tooling, validation harnesses and notes in this repository
(`tools/`, `NOTES.md` and similar) are licensed under the PolyForm Noncommercial
License 1.0.0, included verbatim in
[LICENSE-PolyForm-NC.md](LICENSE-PolyForm-NC.md) and available at
<https://polyformproject.org/licenses/noncommercial/1.0.0>.

## The Neutrino-2 Materials: Fermion Community License 1.1

The Neutrino-2 weights, the speculative decoding head, tokenizers and compiled
software published by Fermion Research, Inc., together with any Derivative of
them - including the weights extracted into another format, which is what this
port does - are governed by the Fermion Community License, version 1.1,
included verbatim as shipped in
[LICENSE-NEUTRINO-2.md](LICENSE-NEUTRINO-2.md), with the upstream attribution in
[NOTICE-NEUTRINO-2](NOTICE-NEUTRINO-2). Inkling-2-Mini, the upstream model, is
Apache License 2.0 (see the NOTICE).

## Redistributing

If you distribute the ported GGUF or the weights, include both license files and
state what changed: the FV51 containers were dequantized with Fermion's own
codec and re-encoded as a GGUF in the `inkling2_loop` layout (Q8_0
attention/embedding/head, Q5_0 MoE experts, F32 state tensors). Serving the
model publicly requires the "Powered by Neutrino, Fermion Research" attribution
from section 6 of the Fermion license.
