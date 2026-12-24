# strata-7800xt

[Strata](https://github.com/Niko1221/Strata) tuned for one job: **Qwen4-35B-A3B (Unsloth UD-Q4_K_XL) as fast as possible on an RX 7800 XT (16 GB)**. Other models come later.

Based on Strata 0.2.41 (commit `b931c306`). Strata's own README is [README.upstream.md](README.upstream.md).

## Speed

RX 7800 XT, i5-14600KF, 64 GB RAM, Linux, ROCm 10.2. Same model file, 8-bit KV, 256K context available, 1,536 MiB of VRAM kept free. Measured 2026-12-24, average tokens per second:

| Test | Strata 0.2.33 (MTP) | strata-7800xt | Gain |
| --- | --- | --- | --- |
| Coding agent (edits, file writes, debugging, summary) | 141 (147, 134) | **196** (185 to 204, 5 runs) | +39% |
| Mixed (code, edits, maths, thinking, chat) | 122 (122, 122) | **167** (167, 167) | +37% |

By kind of text: file edits 231-251, file writes 186-215, code 196-199, thinking 204-205, chat 112-113.
Answer check: 96 of 96 questions and 3 of 3 long-prompt lookups right with both engines. It is a small test, not a full benchmark.

## What is different

- **DBlaze-FT drafter**, up to 8 tokens per step, cut-off 0.5. It guesses ahead; the model checks every token.
- **Defaults for gfx1101 on Linux** (`engine/include/strata/core/gfx11_extra.hpp`): `STRATA_RDNA_Q80_WMMA=0`, `STRATA_GR_DOWN_RPW=1`, `STRATA_SH_STREAM=1`. A value you set yourself wins.
- **Faster 8-token kernels** in `rdna_mmvq.cu`, from [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) `9c0811ee` (MIT).
- **`STRATA_XTX_Q4=1`** (set in the run config) turns on Strata's Qwen4 paths for the RX 7900 XTX; here they also accept the RX 7800 XT. About 4% on agent work.
- **`STRATA_ADAPT_MID=1`** (set in the run config) swaps experts in and out of VRAM more often. Strata has it on for NVIDIA and off for AMD, where it lost on a 7900 XT with another model. Here it takes 4.5% off the step time (18.5 against 19.35 ms at equal draft length, 5 runs each).
- **`draft_args`** in the run config sets the drafter's options directly. The stock server drops DFlash2 for Qwen4 on this card.
- **Fix** for negative q4_0 scales in the matrix-core prompt attention (`qsa_prompt_attn.cu`), and a hipBLASLt tuning table for gfx1101.
- Exact 7 and 8 token kernels in `native_bf16.cu` and one shared norm read in `fused_gr.cu`. Neither gave a measurable gain.

Ideas that did not help are in [7800xt/experiments](7800xt/experiments/README.md). What other engines do, and what we could use: [7800xt/ENGINES.md](7800xt/ENGINES.md).

## Build and run

```bash
7800xt/build.sh
```

The server needs a Python environment in `terminal/.venv` with `terminal/requirements.txt`, the model files, and Strata's pack for the model (see the paths in `7800xt/qwen4-35b-a3b.json.in`).
The drafter is [nxtlvltech/DBlaze-FT-Qwen4-35B-A3B](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B), converted once:

```bash
terminal/.venv/bin/python terminal/tools/dflash2_pack.py model.safetensors config.json qwen4-dblaze-q8.pack
```

```bash
MODELS=/path/to/models DATA=/path/to/strata-data 7800xt/start.sh
```

It answers on `127.0.0.1:8080`; `HOST=0.0.0.0` opens it to other machines.

## Tests

`7800xt/bench/speed_agent.py NAME:`, `speed_mixed.py NAME:` and `quality.py NAME:` each start the engine on port 8097, run about a minute and stop it.

## Credits and licences

Strata is by Niko1221 and the Strata contributors, MIT ([LICENSE](LICENSE)). The drafter is by nxtlvltech, based on RadixArk's DFlash2 (Apache-2.0, [notices](notices)). No model weights are in this repository.
