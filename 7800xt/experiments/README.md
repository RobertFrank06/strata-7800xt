# Experiments that did not help

`no-gain.patch` applies to the first commit of this fork, on Strata 0.2.33 (`396ec1608`). RX 7800 XT, mixed test, average tokens per second.

| Idea | Switch | Result |
| --- | --- | --- |
| Look up the n-gram table during layer 0's experts, and batch the state rollback | `STRATA_PLE_AHEAD=1`, `STRATA_GDN_COMMIT_LAYERS=1` | 161.9 against 162.2 |
| Drafter and model share their random draws | `STRATA_DF2_COUPLED=1` with `STRATA_SPEC_GUMBEL=1` | 157 against 161 |
| Split-load Q4 kernel (on in the patch) | `STRATA_Q4_SPLIT=0` turns it off | no gain |
| Asynchronous expert cache updates (already in Strata) | `--adapt-async 1` | 162.5 against 165.8 |
| Strata 0.2.41 switches: `ATTN_PF`, `PLE_BONUS_EARLY`, `SH_Q8_REUSE`, `DF2_SHORTLIST`, `DEVICE_PCIE_FILL`, `PCIE_FETCH_OVERLAP`, `MMVQ_WAVE_R`, `Q45_PACKED`, `ZERO_COPY_COMBINE` (each `STRATA_...=1`) | one run each, agent test | no change in step time |
| The RX 7900 XT / GRE path | `STRATA_RDNA23=1` with `STRATA_RDNA23_EXACT=1` | 170 and 173 against about 192: slower |
| Draft cut-off 0.35 or 0.6 instead of 0.5 (agent test) | `--draft-conf` | same within the noise |
| Other cache settings, agent test | `STRATA_ADAPT_FETCH=2`, `STRATA_ADAPT_LAG=2`, `STRATA_ADAPT_OVERLAP=1`, `--adapt-decay 0.97` | step time equal or worse (19.4 to 20.2 ms against 19.4) |
| Copying repeated text | `--suffix-draft 1`, and `3` with `--lookup-max-t 12` | no change (19.4 and 19.2 ms) |
| CPU and memory settings, agent test | `aux-cpus auto`; `pool-tasks 36`; `vram-reserve 1184` | 187 to 198, 199 and 192 against about 196: no gain |
| Long chats: the long-context token selection from 4,096 tokens | `STRATA_SELECT_LONG=1`, `STRATA_SELECT_LONG_AT=4096` | 0.83 against 0.79 ms a round: no gain |
| Long chats: another top-k kernel in decode windows | `STRATA_TOPK_DEC=2` or `3` | 0.81 and 0.75 against 0.84 ms at 29K tokens: about 0.4% of a round |
| Less VRAM held back | `--vram-reserve-mib 1024`, `640` | 1024: round 1.2 to 1.7% shorter (18.20 against 18.41 ms, 4 runs each), tok/s level (197.0 against 197.3). 640: no better than 1024 |
| Other expert pool sizes (the 14600KF, 6 fast and 8 slow cores) | `--pool-workers 5` to `13` | CPU time equal (4.4 to 4.8 ms): RAM speed is the limit, so faster CPU maths would not help. `--pool-affinity p-cores` 17.79 against 18.24 ms a round (2 runs each) |
| ROCm launch settings | `DEBUG_CLR_DIRECT_DOORBELL=1`, `DEBUG_CLR_DOORBELL_SKIP=128`, `DEBUG_HIP_GRAPH_BATCH_SIZE=2048` | within 0.15 ms of the control. `DEBUG_HIP_GRAPH_CLASSIC_PATH=1`: 1.9 ms slower |
| Kernel merging switches, agent test at temperature 0, 2 runs each | `STRATA_FUSE_CONVAB`, `RESIDENT_PLAN_FAST`, `QFUSE_HC`, `FUSE_WAIT`, `FUSE_HITS`, `HEAD_GR`, `QFUSE`, `LFUSE`, `FUSED_SWIGLU`, and several together | 17.08 to 17.38 ms a round against 17.17: no gain. With them on, a trace shows 1,427 kernels a round against 1,505 |
| A lower bar for swapping experts, with the learned ranking, 3 runs each | `--adapt-min-gain 2` instead of 3 | agent 17.54 against 17.49 ms, mixed 17.91 against 17.90: no gain |
| One row per block in the dense Q8_0 products | `STRATA_NO_MMVQ_ROWS2=1` | level at every size (4.94 against 5.12 ms a round in a trace, one run each). The slow-looking 512-row products run beside the experts, so their time does not count |
| The CPU doorbell on a stream of its own, so the resident experts do not wait for it (code removed) | - | slower: 17.85 against 17.47 ms a round, 3 runs each. Its graph branch costs more than the 9 us a layer it frees |
| The doorbell's ring stored instead of incremented over PCIe (code removed) | - | 17.38 against 17.42 ms, 3 runs each: no gain |
| The DMTP drafter instead of DBlaze | see below | level on the agent test, 7% slower on the mixed test |

Repeat runs differ by about 5%, so none of these is a clear loss either.

## The DMTP drafter

DMTP (code from PolyStrata, `engine/src/dmtp`) with two kernels of our own for RDNA 3: the ring attention (2.1 to 0.44 ms a round) and the Q8 matrix product (2.7 to 1.7 ms, both timed with a wait after every step). Drafting went from 5.9 to 3.2 ms a round; DBlaze takes 2.2 ms. Runs alternated, tokens per second:

| Test | DBlaze | DMTP, cut-off 0.15 | DMTP, cut-off 0.25 |
| --- | --- | --- | --- |
| Agent, 3 runs each | 192.7, 182.0, 200.7 (mean 191.8) | 196.8, 187.0, 183.8 (mean 189.2) | 182.3, 190.8, 197.8 (mean 190.3) |
| Mixed, 2 runs each | 165.1, 167.7 (mean 166.4) | not repeated (149.5 once) | 154.5, 154.4 (mean 154.5) |

DMTP keeps more tokens a round on the agent test, but it drafts 1 ms slower, checks longer windows, and its memory leaves about 400 fewer expert slots. Both kernels were checked against a CPU reference. The quality test and parked conversations were not tried with DMTP. Settings: `7800xt/bench/dmtp_args.sh`.

## Kept: Penalty history read in place (`STRATA_HIST_MAPPED`, on by default for HIP on one GPU). The blocking 1-window copy of the repeat-penalty history waited 0.8 to 2 ms a window. Normal settings, 1024 MiB reserve, old against new: agent 197.5 against 206.1 tok/s (5 runs each), mixed 166.3 against 172.3 (2 each), 29K-token chat 174.6 against 185.6 (2 each). Penalised outputs identical in 6 of 6 prompts.

## Kept: A learned expert ranking

`expert-profile-40x256.bin` was a placeholder (experts in number order), so every start filled the card with arbitrary experts. A ranking counted from routing dumps (`STRATA_ROUTE_DUMP`), each test run with the ranking learned from the other test: mixed 17.77 against 18.31 ms a round (2 runs each), agent 17.86 against 18.05 (3 each); first request 92% against 80% of experts found on the card (mixed), 87% against 81% (agent). The ranking shipped with Strata (`terminal/data/qwen4_strp_ranks.bin`): 18.15 and 18.04 ms.

## Kept: Two kernels that were slow at eight tokens (gfx1101)

- `gr_down_q8_fast_kernel`, T = 8: its shared memory was 33,024 bytes, so three blocks fitted in a WGP (128 KiB) instead of four. The small sums array now goes through the large one after the rows are done (32,768 bytes), and each step's sums finish before the next, which removes a register spill (256 to 169 VGPRs). 23.3 to 23.9 before, 20.2 us after, 40% of the launches. Removing the spill alone gave nothing (23.5 us).
- `rdna_q6k_kernel`, the output head: unroll 2 instead of 1 for eight columns (1,029 to about 870 us) and 3 instead of 5 for two (953 to 708 us).
- Together, agent test at temperature 0, 3 runs each, alternating: 17.21 against 17.36 ms a round (0.9%), ahead in every pair; with 29K tokens of history 19.23 against 19.63 ms (2 runs each, overlapping). Tokens per second were not measurably different (211 against 214, from the number of drafts kept). Quality test 96/96 and 3/3 on both builds, 2 runs each.

## Test copy: Native PM4 launches (`7800xt/pm4`, off unless `HSA_TOOLS_LIB` names the library)

`pm4/pm4.cpp` takes over HIP's queues through ROCr's interception and turns runs of 4 or more plain kernel dispatches into one PM4 indirect buffer. Fences keep the scope HIP asked for; a job with a completion signal ends its run and the buffer's packet carries the signal; jobs with scratch memory stay AQL. gfx1101 only, `pm4/build.sh` builds it. Chain of 1000 dependent jobs: 2.77 us a job from a HIP graph, 1.09 native, no wrong values.

In the engine about 94% of the jobs go native, about 8 to a buffer; a buffer costs about 3.4 us itself. Off against on, alternating: agent test at normal settings 212.0 against 229.4 tok/s (2 runs each), at temperature 0 211.9 against 229.5 (2 each), step 17.43 against 16.13 ms over all eight. Single pairs: 29K-token chat 199.5 against 219.3, mixed 176.6 against 191.7. Quality 96/96 and 3/3 in both runs. No amdgpu message in the kernel log.
No gain: converting runs of 1 to 3 (step 16.03 against 16.24, noise), `DEBUG_HIP_GRAPH_BATCH_SIZE`, `DEBUG_CLR_MAX_BATCH_SIZE`. First version ended every buffer with a full L2 write-back and left out jobs with signals: step 16.39. Not tested: hours of use, chats near 256K, suspend and resume, a game on the card at the same time.

## Test copy: Register-resident small matrix jobs (gfx11, on by default there)

The traced 8-token layer spends about 265 us in a strict line of small jobs near 20 us each that read 0.1 to 2 MB. Time stamps inside the hyper-connection jobs: 2 to 3.5 us of row math, the rest loading and preparing the same inputs in every block, shared-memory fetches, and for the up job a second pass (only 60 of its 64 blocks fit). Bench: 80 cold sites, 2588 MHz.
- `STRATA_GR_RV` (`fused_gr_rv.hpp`, 0 = off): a lane keeps its 8 columns of every token in registers and the weights stream past. T = 8, about 2.8 us of launch included: down 23.3 -> 15.1 us, up 22.7 -> 17.8; faster at every T tried (1, 3, 5, 6, 8). Same FP32 products in another summation order, differences near 1e-7. Agent test, 4 runs each: 230.4 -> 240.9 tok/s, step 16.07 -> 15.34 ms.
- `STRATA_BF16_RV` (`rv_bf16.hpp`, 0 = off): the expert router and the recurrence's alpha / beta rows, 5.4 and 4.6 us at T = 8 in the bench (11 and 21 in the engine trace before). At most 5e-7 from a double-precision CPU reference. Step at temperature 0: 14.82 against 15.52 ms (2 each); at normal settings 15.30 (3 runs) against 15.54 (1). Tokens/s did not separate from draft luck (223 to 251 against 242 to 244).
- Both off against both on, one pair each: 29K-token chat 219.7 -> 234.2, mixed 193.3 -> 197.2.
Quality 96/96 and 3/3, twice for the first and twice for both. No amdgpu message in the kernel log.
No gain over the float version: 15-bit and 8-bit integer inputs (`sudot4`), fewer and bigger blocks, a 128-register cap for the up job (spills), `HIP_FORCE_DEV_KERNARG=1`.

## Test copy: Q5_K down through shared memory, 512 MiB reserve (settings only)

- `STRATA_EXPERT_V2K=0` (gfx11 default is 1): the Q4_K gate/up + Q5_K down layers leave the one-entry-at-a-time down kernel, whose use here was measured on gfx1201. Traced at 64 entries: down 77 -> 51 us; gate/up with its activation in one job. Alone only 14.69 (2 runs) against 14.80 ms (1): in many layers the card then waits for the CPU's experts instead.
- `--vram-reserve-mib=512`: 1456 MiB stayed free with a 1024 reserve. Temperature 0, one run each: 5072 / 5329 / 5522 slots for 1024 / 512 / 128, step 14.65 (2 runs) / 14.01 / 13.93 ms. 512 leaves 928 MiB free.
- Both together, normal settings, 3 runs each: agent 235.5 -> 244.6 tok/s (new runs 237 to 259, draft luck), step 15.14 -> 14.64 ms. One pair each: 29K-token chat 235.5 against 230.2 tok/s but step 16.41 -> 16.17, mixed 204.8 -> 206.3, step 15.45 -> 15.23. Quality 96/96 and 3/3 twice. The kernel log had one amdgpu line in this stretch, VM accounting for the browser's process, none for the engine.
- No gain: `STRATA_GU_NT512=1`.
Not tested: 512 MiB with a game or another GPU program open.

## Test copy: Q4_K / Q5_K / Q6_K expert rows on AVX-VNNI (14600KF)

- The RAM limit was wrong: 6 threads read 79 GB/s of cold 2 MB blobs, the expert pool pulled about 45. The maths was the limit (1.0 -> 1.77 tokens an expert: 5.9 -> 8.7 ms in the replay). Pool sizes and read-ahead could not show that.
- `kq_vnni.cpp`: weights decoded once for a group's tokens, one vpdpbusd and one vpdpwssd per 32 weights. Same bits as the AVX2 dots (13,824 rows, plus native_arithmetic_parity). `STRATA_KQ_VNNI=0` turns it off. Cached, 2 tokens: 1.6 to 2.1 times as fast.
- Replay without the card (`kq_window_bench`, now 2048 x 512): 8.71 -> 6.28 ms. More threads or software prefetch: no gain after that.
- Engine, 3 runs each, normal settings: step 14.56 -> 14.24 ms, 244.5 -> 257.9 tok/s, but kept tokens differed too (4.29 against 4.53), so about 2 % is the kernels. Temperature 0, 2 runs each: step 13.97 -> 13.77. One pair each: 29K-token chat step 15.76 -> 15.69, mixed 15.10 -> 14.96. Quality 96/96 and 3/3 twice.
- No gain: `STRATA_L3_PF=1` (next layer's likely experts read into the caches early): step 14.42 against 14.18, 2 runs each.

## Test copy: lane swaps in registers (`__shfl_xor_sync`, not settled)

Taken out again on 2026-12-24; the notes below are from the run with it in.

- HIP's `__shfl_xor` compiles to `ds_bpermute`; the expert kernels hold 100 to 190 each. `hip_compat/intrinsics.hpp` now uses DPP row_xmask and v_permlanex16 on gfx10+ (`-DSTRATA_NO_SHFL_DPP` for the old way). The `.cu` files do not track headers: touch them all to rebuild (245 s).
- Against the previous binary: temperature 0, 2 runs each, step 13.80 against 13.82 ms; normal settings, 3 each, 14.35 against 14.43 (250.1 against 246.2 tok/s): no gain outside the noise. One pair each: 29K-token chat 15.78 -> 15.09, mixed 15.19 -> 15.01. The long chat needs more pairs.
- Quality 96/96 and 95/96 (one "what does this Python print" answer: 4260 for 4269), 3/3 twice. The earlier runs that day were 96/96. Not explained: run quality several times on both binaries before keeping this. `build-hip/strata-before-dpp` is the binary without it.
- Not worth doing: a register version of the dense Q8_0 products. The 8192- and 4096-row ones run at 38 and 21 us against 29 and 14 at full memory speed, and the 512-row ones run beside the experts.
