# strata-7800xt

[Strata](https://github.com/Niko1221/Strata) tuned for one job: **Qwen4-35B-A3B (Unsloth UD-Q4_K_XL) as fast as possible on an RX 7800 XT (16 GB)**. Other models come later.

Based on Strata 0.2.41 (commit `b931c306`). Strata's own README is [README.upstream.md](README.upstream.md).

## Speed

RX 7800 XT, i5-14600KF, 64 GB RAM, Linux, ROCm 10.2. Same model file, 8-bit KV, 256K context available.

| Test | Strata 0.2.33 (MTP) | strata-7800xt |
| --- | --- | --- |
| Coding agent work, average tokens per second | 141 (2 runs, 2026-12-24) | **304** (304.3 ± 2.2, 8 runs, 2026-12-25) |

The two numbers are from different days and slightly different test mixes, so read the gain as "about twice", not as an exact factor.
Answer check of that set: 286 of 288 questions and 9 of 9 long-prompt lookups right. It is a small test, not a full benchmark.

Waiting times (2026-12-26, one or two runs each):

| Wait | Before | Now |
| --- | --- | --- |
| First word in a new chat with the same 12.5K tokens of instructions and tools | 2.9 s | **0.1 s** |
| First word in a 124K-token chat after the engine was restarted | 29 s | **1.1 s** |
| Compaction of an 87K-token chat in Pi | 23 s | **5.4 s** |

Not tested: many hours of use without a restart.

## What is different

- **DBlaze-FT drafter**, up to 8 tokens per step, cut-off 0.5. It guesses ahead; the model checks every token.
- **Defaults for gfx1101 on Linux** (`engine/include/strata/core/gfx11_extra.hpp`): `STRATA_RDNA_Q80_WMMA=0`, `STRATA_GR_DOWN_RPW=1`, `STRATA_SH_STREAM=1`. A value you set yourself wins.
- **Faster 8-token kernels** in `rdna_mmvq.cu`, from [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) `9c0811ee` (MIT).
- **`STRATA_XTX_Q4=1`** (set in the run config) turns on Strata's Qwen4 paths for the RX 7900 XTX; here they also accept the RX 7800 XT. About 4% on agent work.
- **`STRATA_ADAPT_MID=1`** (set in the run config) swaps experts in and out of VRAM more often. Strata has it on for NVIDIA and off for AMD, where it lost on a 7900 XT with another model. Here it takes 4.5% off the step time (18.5 against 19.35 ms at equal draft length, 5 runs each).
- **Chats survive a restart** (`--conversation-spill-persist --conversation-spill-idle-s 0`): they are written to the SSD when the engine stops, at most a quarter of the free disk space and never over 32 GiB, oldest out first. After a crash the last changes are missing and that chat is read again. The files hold your chats unencrypted, in `conversation-spill` in the data folder.
- **New chats reuse the instructions**: the checkpoint now sits behind all opening system turns, not behind the first one (`generate.cpp`).
- **Fast compaction for [Pi](https://github.com/earendil-works/pi)**: [7800xt/pi/fast-compaction.ts](7800xt/pi/fast-compaction.ts), see below.
- **Our own launcher for GPU jobs** (`7800xt/pm4`), and 16-token windows when text is copied. All switches of the current set are in `7800xt/qwen4-35b-a3b.json.in`; what each one brought is in the [experiments](7800xt/experiments/README.md).
- **`draft_args`** in the run config sets the drafter's options directly. The stock server drops DFlash2 for Qwen4 on this card.
- **Fix** for negative q4_0 scales in the matrix-core prompt attention (`qsa_prompt_attn.cu`), and a hipBLASLt tuning table for gfx1101.
- Exact 7 and 8 token kernels in `native_bf16.cu` and one shared norm read in `fused_gr.cu`. Neither gave a measurable gain.

Ideas that did not help are in [7800xt/experiments](7800xt/experiments/README.md). What other engines do, and what we could use: [7800xt/ENGINES.md](7800xt/ENGINES.md).

## Build and run

```bash
7800xt/build.sh
```

```bash
7800xt/pm4/build.sh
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

### Fast compaction in Pi

Pi sends the old chat again as new text when it compacts. This extension asks for the summary inside the chat the engine already holds. Right after it, the engine reads the shortened chat ahead while you type. It only acts on a model served from this machine, and leaves the job to Pi whenever something does not fit.

```bash
mkdir -p ~/.pi/agent/extensions && cp 7800xt/pi/fast-compaction.ts ~/.pi/agent/extensions/
```

## Tests

`7800xt/bench/speed_agent.py NAME:`, `speed_mixed.py NAME:` and `quality.py NAME:` each start the engine on port 8097, run about a minute and stop it. `mix.py` is the test behind the 304, `restart_wait.py` and `compact_wait.py` are behind the waiting times.

## Credits and licences

Strata is by Niko1221 and the Strata contributors, MIT ([LICENSE](LICENSE)). The drafter is by nxtlvltech, based on RadixArk's DFlash2 (Apache-2.0, [notices](notices)). No model weights are in this repository.
