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

## Lab copy: routing, doorbell and hits plan in one launch (`STRATA_ROUTE_PUB`, 0 = off)

`route_publish_plan_256x8` (`native_router.cu`) replaces three launches a layer. The doorbell rings before the plan is written. On against off, alternating, agent test: normal settings, 3 runs each, step 14.21 against 14.42 ms, 260.9 against 251.1 tok/s; temperature 0, 2 runs each, 13.79 against 14.19 ms, 262.2 against 252.6 tok/s. Kept tokens differed too, so about 2 % is the kernel. Quality 96/96 and 3/3 twice.

The lane swaps' 95/96 is not theirs: four quality runs each gave 96, 95, 96, 96 with them and 95, 96, 96, 95 without.

## Lab copy: register-resident Q8_0 projections (`STRATA_Q8_RV=1`, off by default: no clear gain)

`rv_q8.hpp`, the design of `rv_bf16.hpp` for the dense Q8_0 matrices with 2048 or more rows. Bench with cold weights, T = 8: 2048 -> 8192 44.5 -> 36.6 us, 2048 -> 4096 23.8 -> 21.1, 4096 -> 2048 22.6 -> 21.3, 512 -> 2048 8.6 -> 6.0; at T = 2 only 4 to 17 %. 2048 -> 512 is slower (5.8 -> 6.7) and keeps the old kernel. Largest error 1.3e-7 of the largest output, as before.
In the engine, on against off: temperature 0, 2 runs each, step 13.94 against 13.90 ms; normal settings, 3 runs each, 14.10 against 14.29 ms. Quality 95, 96, 96 of 96 and 3/3 (the same rate of single misses as the control).
Reading a trace: the 512-row jobs last 27 us there but 5.8 us alone, because they run beside the expert jobs. Share out overlaps before picking a target.

## Lab copy, 2026-12-25: what helped

Agent test. "Step" leaves out drafting and the commit. TEMP 0 unless noted; single runs differ by about 0.1 ms and 3 % in tok/s.

- **Two-stage output head** (`STRATA_HEAD_SCREEN=1`, `rv_head.hpp`): a 2-bit copy of the Q6_K head scores all 248,320 rows, then the rows within 18 logits of the best (12 for the drafter's head) are computed again from Q6_K with the same arithmetic. 217 MiB of VRAM. Normal settings, 4 pairs: step 14.15 -> 13.69 ms, 255.2 -> 264.0 tok/s; mixed, 2 pairs: 14.76 -> 14.32 ms, 212.3 -> 223.1 tok/s. `STRATA_HEAD_SCREEN_CHECK=1` over 1,403 rows: best token never wrong, 3.4e-7 of the top-64 probability on rows left as estimates (2.0e-5 at a width of 12). Not bit-exact for rows outside the band. Repeat or frequency penalties, logit bias, token masks and logprobs use the full head. Quality 96, 95, 96 with it, 96, 96 without.
- **Batched recurrence commit** (on for HIP, `STRATA_GDN_COMMIT_LAYERS=0` = off): the gfx11 default `STRATA_GDN_SPLIT=1` had switched it off by accident, leaving 60 jobs in a line. `gdn_parity`: bit for bit. Drafting + commit 1.7 -> 1.5 ms. The first-day test of the same idea was hidden by noise.
- **Shared expert beside the router** (`STRATA_SH_FORK_LATE=0`, an old switch): step 13.32 against 13.49 ms (3 runs each).
- **Overlap marks** (`STRATA_OVERLAP=3`, needs `pm4/`): gate rows beside the input projection, output gate beside the recurrence. 13.27 against 13.40 ms (2 runs each), within the noise.

## Lab copy, 2026-12-25: what did not

- **Windows past 8 tokens** (`STRATA_DEEP_SPEC=1` with a second drafted block, copies, or both). The jump after 8 tokens came from jobs split in two; one-pass kernels for 9 to 16 tokens (`STRATA_WIDE_RV`) cut 1.2 ms of it. Forced to 16 rows, a round keeps 4.76 tokens against 4.47 at 8 and costs 10 ms more. Chosen by confidence: 13.45 against 13.55 ms, tok/s level.
- **Draft cut-off** 0.5 / 0.35 / 0.25: 265.0 / 267.6 / 262.6 tok/s (3 runs each). Flat.
- **Tree drafting** (estimate, not built): a row costs about 0.95 ms and a token about 3.7 ms, so a row must be kept more than 26 % of the time. A second choice at one position is below that.
- **Merge switches again, with native launches** (`FUSE_CONVAB`, `FUSE_WAIT`, `FUSE_HITS`, `QFUSE`, `LFUSE`, `FUSED_SWIGLU`, `HEAD_GR`): 13.3 to 13.7 against 13.45 ms.
- **Reading weights into the 64 MB cache early** (`STRATA_OVERLAP=4`): alone, `rv_q8` drops from 36 to 27 us on cached weights, the default kernel not at all (41). In the engine: 13.36 and 13.52 against 13.23 and 13.15 ms: slower.
- **Expert slots**: 5252 / 4856 / 4455 slots: about 13.2 / 13.5 / 14.2 ms, 0.1 ms per 100.

The card runs at its 236 W limit during generation (core about 2,550 MHz, memory fixed at 1,218 MHz).

**All of the above together** (`STRATA_HEAD_SCREEN=1`, `STRATA_SH_FORK_LATE=0`, `STRATA_OVERLAP=3`, merged routing, batched commit) against `STRATA_ROUTE_PUB=0`, `STRATA_GDN_COMMIT_LAYERS=0`, normal settings, alternating: agent 252.0 -> 276.8 tok/s (5 pairs), 29K-token chat 231.1 -> 247.6 (2), mixed 208.9 -> 221.0 (2). Quality, 10 alternating runs each: one run of ten missed a question with them (95/96), three without (95, 95, 94). Over the whole day 4 of 17 runs with the new head missed something and 3 of 14 without it: no difference seen. No amdgpu line in the kernel log.

**Attention layers' independent jobs side by side** (`STRATA_OVERLAP` bit 8, so 11 with the others): Q, K, V and the indexer's two projections start together, then norms, rotations and appends in steps. Step 13.11 against 13.38 ms, 277.9 against 268.3 tok/s, TEMP 0, ahead in 4 of 4 pairs; about 0.15 ms of it where the drafts were equally long. A first test (13.29 against 13.36) is void: a guard kept the new path off, seen only because the mark count did not rise (`STRATA_PM4_STATS=1`: now 69,160 against 25,110). The old `STRATA_SIDE_MIXER=1` / `=2` (the same idea on extra queues): 14.13 / 13.99 ms, slower.

**Smaller VRAM reserve** (`--vram-reserve-mib=160` instead of 512): 5252 -> 5428 slots, 520 MiB free after loading instead of 872. Step 13.24 against 13.33 ms, ahead in 3 of 3 pairs. 29K-token chat, one run each, 14.51 against 14.57 ms (the attention path was still off). Not tested near 256K or with a game open, where the missing 352 MiB could matter.

Everything on, attention path active (`STRATA_HEAD_SCREEN=1`, `STRATA_SH_FORK_LATE=0`, `STRATA_OVERLAP=11`, `--vram-reserve-mib=160`), normal settings: 267.8, 267.1, 274.2 tok/s; 29K-token chat 257.8 (one run). Quality 96, 95, 95, 96, 96 of 96. Both misses are the same Python print (4260 for 4269), which the 10 control runs also got wrong twice.

## Lab copy, 2026-12-25: how much the card waits for the CPU

`STRATA_STALL_LOG=1` prints, per layer, the CPU's time and the time to the next doorbell; `bench/stall.py` adds them up. In an 8-token round the card waits about 1 ms (6 %) for CPU experts, nearly all in the 12 or so layers where the CPU needs more than 170 us; shorter work is hidden behind the card's own. So even no waiting at all would give about 6 %.

- **N-gram rows read by a helper thread during the launch** (`STRATA_PLE_AHEAD=12`, first logical processor it may use): layer 0's interval 698 -> 616 us. Too small to show in the step (13.16 against 13.02 ms, 3 runs each, noise).
- **Launch from a helper thread** (`STRATA_VERIFY_ASYNC_LAUNCH=1`): 16.8 against 13.1 ms, much slower.
- **Missing experts over PCIe** (`--pcie-frac=0.2`, `STRATA_PCIE_BALANCE=1`, `STRATA_PCIE_SIDE=1`): 13.4 to 13.7 against 13.1 ms: they need the plan made on the CPU, about 0.7 ms a round. `STRATA_DEVICE_PCIE_FILL=1`, `STRATA_POOL_STATIC=1`, `--pool-tasks` 12 / 36: waits unchanged. One run each.
- **Placement**, replayed from `STRATA_ROUTE_DUMP` (`bench/sim.py`, its CPU cost per expert is assumed): 8.0 % of lookups missed; the best fixed choice for that very text misses 6.9 %. Swapping across layers or with a longer memory: no better. `--adapt-min-gain=1` looked 0.1 ms better in the replay; in the engine 13.27 against 12.99 ms (3 runs each), the copies eat it.

**Everything that helped** (`STRATA_HEAD_SCREEN=1`, `STRATA_SH_FORK_LATE=0`, `STRATA_OVERLAP=11`, `STRATA_PLE_AHEAD=12`) against `STRATA_ROUTE_PUB=0`, `STRATA_GDN_COMMIT_LAYERS=0`, normal settings, 4 alternating pairs: 257.6 -> 274.7 tok/s, step 14.20 -> 13.30 ms, ahead in all four. Quality 96, 95, 96.

**The commit beside the drafter.** The recurrence commit reads and writes 63 MB of state: 194 us, the card's full memory speed, and the drafter waits for it (0.25 ms of the 1.53 between two rounds; `STRATA_COMMIT_SYNC=1` shows it apart). The two streams share one hardware queue. `STRATA_DF2_PRIO=1` alone changes nothing, the ROCm runtime ignores stream priorities; with `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0` they do run together (trace), but the drafter's first large product goes from 74 to 227 us: drafting 1.53 -> 1.47 ms, verify about 14.3 -> 15.2 ms at 270 to 277 tok/s. Slower or level, 2 runs. `GPU_MAX_HW_QUEUES=8`: still one queue. `STRATA_HIP_QUEUE_PRIME=nn`: drafting 1.50 ms, step unchanged. Folding the commit into the next round's step was not built: that step is limited by its token loop, not by reading.

**6-bit dense matrices** (the 110 large Q8_0 ones - attn_qkv, attn_gate, ssm_out, attn_q, attn_output - made Q6_K with `bench/mkdense.py`, `--native-dense-gguf`; 1275 -> 984 MiB, 150 more expert slots). Changes the model. Step 13.33 -> 12.77 ms (4 pairs, normal settings, faster in all), but the drafter is accepted less: 4.50 -> 4.26 tokens a round, so 272.9 against 274.6 tok/s: level. The same at TEMP 0 (2 pairs, 281.6 against 282.1). Q5_K: slower (264).
Next-token probabilities at 600 points of local text (`bench/klprobe.py`, `klcmp.py`): the 8-bit model against itself KL 0.013, best token the same 96.0 %; against 6-bit 0.031 and 93.7 %; against 5-bit 0.034 and 92.5 %. Questions with 6-bit: 96, 96, 95, 96 of 96. Not worth it: no speed for a small loss.

**Drafting with the whole output head** (`STRATA_DF2_HEAD=native`: all 248,320 tokens instead of 106,299, no pruned head, 86 more expert slots). 3 alternating pairs, normal settings: 4.49 against 4.51 tokens kept a round, drafting 1.77 against 1.53 ms, step 13.25 against 13.38, 274.2 against 276.6 tok/s: level. The pruned vocabulary costs no accepted tokens.

**The drafter reads the target's own head** (`STRATA_DF2_HEAD_INPLACE=1`, off by default, needs `STRATA_HEAD_SCREEN=1`): no second copy of its 106,299 rows; the exact stage finds them through the vocabulary table. 170 MiB freed, 5252 -> 5338 expert slots. Not with batch slots or `--prefill-head-alias`. Normal settings, 4 pairs: step 13.27 -> 13.22 ms, 275.9 against 271.9 tok/s (kept 4.51 against 4.41, runs differ by more than that). TEMP 0, 3 pairs: step 12.99 -> 12.85, faster in all; kept 4.49 both; 280.9 against 279.1 tok/s. Questions 96, 95, 96 of 96, lookups 3/3. So: level in speed, worth it for the memory.

`tuning/`: steps and a script for a memory overclock and undervolt, not run on the card.

**Long copy windows** (`STRATA_DEEP_SPEC=1` with `--suffix-draft=16 --lookup-max-t=16 --spec=16`): where the last 16 tokens repeat earlier text, up to 15 following tokens are copied as guesses. New test `bench/speed_rewrite.py`: the model writes a whole file back with one small change (complete files, 0.7 to 6.5 KB). Average tok/s:

| Test | off | 8-token copies (`--suffix-draft=8`) | 16-token window, match 8 | 16-token window, match 16 |
| --- | --- | --- | --- | --- |
| Whole-file rewrite (3, 3, 3, 2 runs) | 340.6 | 367.4 | 444.6 | 441.0 |
| Agent, rounds 1-4 | 285.2 | | 273.7 | |
| Agent, rounds 5-10 | 274.1 | | 270.5 | 280.3 |
| Mixed (2 runs) | 224.2 | | 230.9 | 228.0 (run later) |
| 29K chat (2 runs) | 254.8 | | 262.7 | 267.8 (run later) |

Match 16 is the one to use: level or slightly better on ordinary work, +29 % on rewrites. Its files differ from the source only in the lines asked for; questions 96, 96, 95, 96 of 96, lookups 3/3. The agent test hardly copies anything, which is why earlier tests of this showed no gain.

**Rejection sampling for the drafter** (offline, 4,796 logged rows of two agent runs, temperature 0.6; `STRATA_DF2_CAND_LOG` and `bench/cand_sim.py` in the worker copy `reject`): mean chance that the target samples the drafter's best token 0.854 / 0.851; best possible with drawn drafts and acceptance min(1, p/q) 0.857 / 0.854. Kept a round 4.601 -> 4.606 and 4.391 -> 4.392. Not built.

**Corrections (2026-12-25)**
- `CTX=29` in the bench scripts means 29 KB of code, about 9,056 tokens. Results called "29K-token chat" above were made at about 9K tokens; `CTX=98` should give about 29K.
- Long copy windows: `--spec=16` also gave the drafter 16-token windows. In fresh-engine replays 4 of 9 runs with 8-token matches had one wrong spot (a dropped bracket, once an extra blank line), 0 of 9 without copying, 0 of 8 with 16-token matches. It is one fixed random draw at one spot, not independent samples. The chance of the wrong token there changes between runs even without copying; with `--adapt-swaps=0` it was identical in 6 of 6 runs. Suspected cause: CPU and card round an expert differently, and swap timing decides which one computes it. Not proven for the largest swing (17 %).
- `step` corrected window length with 2.0 ms a token; 1.34 fits 143 saved runs. Differences under about 0.3 ms in `step` need a recheck with `bench/cmpruns.py`.

**Why a token's odds change between runs** (same text forced, 4,981 tokens; `bench/fol.sh`, `bench/spread.py`)

| Runs | Mean change | Largest change | Odds of the odd token |
|---|---|---|---|
| normal, 3 runs | 0.00013 | 0.147 | 0.984-0.999 |
| CPU activations rounded in the card's 32-value blocks (`STRATA_ACT32=1`), 3 runs | 0.00023 | 0.911 | 0.918-0.998 |
| no swaps, cache of 5300 / 5000 / 4500 / 4000 experts, 1 run each | 0.00020 | 0.326 | 0.998-0.9998 |

Without swaps another cache size alone moves them as much as normal runs differ. So where an expert is computed is enough to explain the changes, and a copying race is not needed. Matching the CPU's block rounding did not help and was not merged. Not explained: the single run at 0.17. The live settings behave the same way.

**Round time of the remaining ideas** (2026-12-25, 2-3 runs each; negative is faster)

| Change | Round | Result |
|---|---|---|
| cheaper gate/up reads and 24-bit multiplies (no switch) | -0.05 ms, within noise | same output over 4,982 tokens; merged |
| `STRATA_EARLY_SAMPLE=1,STRATA_COMMIT_LATE=1` | -0.14 ms (-0.24..-0.05) | merged, off by default |
| `STRATA_DF_PLE=1` | -0.06 ms, within noise | not used |
| `--vram-reserve-mib=160` | -0.08 ms, within noise; 5,770 slots | not used |
| `STRATA_GU_SUMS=1,STRATA_DOWN_PRELOAD=1` | +0.05 ms, within noise | dropped |
| `STRATA_GDN_WAVE=1` | +0.04 ms, within noise | dropped |
| `STRATA_GROUP_SPLIT` | +0.20 ms (+0.10..+0.30) | slower, dropped |
| `STRATA_ATTN_FUSE_GQ=1,STRATA_ATTN_V3_AHEAD=1` | -0.02 ms, within noise | dropped |

**Repeatability, checked bit for bit** (no swaps, 5,300 experts, `STRATA_SPEC_FIXED=1`, same text forced)

- `STRATA_EARLY_SAMPLE=1,STRATA_COMMIT_LATE=1` gives the same numbers as without them.
- The first chat after a start can come out in two slightly different versions (largest change 0.02); all later chats are identical. Cause: the prompt's work is split between CPU and card by measured time. With `STRATA_PREFILL_CPU_SHARE=0`, 5 of 5 starts are identical; without it, 2 and 3 of 5.

`STRATA_SCORES_PLAIN=1` (index scores without scratch memory, so the kernel can be launched natively): -0.12 ms a round (-0.20..-0.04, 4 pairs), merged. `STRATA_POOL_UMWAIT` and `STRATA_HOST_UMWAIT`: -0.03 ms, within noise, not merged.

**Final set against the live engine's settings** (same lab binary, ordinary work, `speed_agent.py`)

| Settings | Runs | tok/s | Quality |
|---|---|---|---|
| live settings | 3 | 259 (255-265) | not repeated here |
| final set | 6 | 293 (286-300) | 96/96, lookups 3/3 |

Round -2.05 ms (-2.13..-1.97). Final set: `STRATA_HEAD_SCREEN=1,STRATA_SH_FORK_LATE=0,STRATA_OVERLAP=11,STRATA_PLE_AHEAD=12,STRATA_DF2_HEAD_INPLACE=1,STRATA_SH_MAIN=1,STRATA_NATIVE_DENSE_ARENA=1,STRATA_EARLY_SAMPLE=1,STRATA_COMMIT_LATE=1,STRATA_SCORES_PLAIN=1,STRATA_DF_PLE=1`

`--vram-reserve-mib=160` is not in it: the engine then reports 510 MiB free, under the 512 MiB where the driver may move memory to system RAM, and tok/s was not better (286 against 294, 6 pairs, windows shorter) although the round was. Judge a change by tok/s as well as by the round.

**Speeds at a fixed mix of work** (`bench/mix.py`; the plain average rises when a run happens to write a longer edit, so use this one)

| Settings | Runs | tok/s |
|---|---|---|
| live settings | 3 | 251.5 |
| final set | 23 | 291.9 |
| final set, 16-token copy windows (`STRATA_DEEP_SPEC=1,--lookup-max-t=16,--suffix-draft=16,--spec=16`) | 20 | about 294 |

- 16-token copy windows: +9.1 +- 3.1 tok/s with the old seeds, -1.4 +- 2.9 with new ones (`SEED=`), so level on ordinary work. Edits are faster (364 -> 391), a wrong long guess costs short answers. Quality 96/96 twice. One batch averaged 300.8 by the plain average; that did not repeat.
- `STRATA_KV_ELASTIC_IDX=1` (the block index grows with the chat, 136 more experts): bit-identical, works at 113K tokens, but -0.3 +- 2.8 tok/s in 8 pairs. More experts on the card no longer help. Off by default.
- 113K-token chat with the final set: 216 tok/s, no errors.

**The lost bracket, settled** (the "(" in `colorsys.py`'s "# g = y - (0.30", 2026-12-25)

- With experts fixed in place, the live settings and the final set are bit-identical over 4,981 forced tokens, together and each switch alone.
- With swapping at fixed moments (`STRATA_ADAPT_ZERO_STALL=0`), ten of the eleven switches are still bit-identical. Only `STRATA_HEAD_SCREEN=1` differs (largest change 0.097): the window sizes and swaps differ too, so other experts sit on the card.
- 10 starts each, normal settings: the bracket's odds are lower with the final set (0.87-0.999 against 0.97-0.9996). Over all tokens the two are level: mean log probability -0.000578 +- 0.000020 against -0.000560 +- 0.000015, tokens under 95 % 12.7 against 14.0 a run; some spots worse, others better.
- Whole copies with varying seeds: 0 brackets lost in 110 (live settings) and 160 (final set, 50 of them with 16-token copy windows). `speed_rewrite.py` lost it in 2 of 12 against 0 of 10; it always uses seed 7, so every run draws the same number at that spot.

**Retest at a fixed mix of work, new seeds** (8 runs each, on top of the final set with 16-token copy windows, 291.7 tok/s): `STRATA_POOL_UMWAIT` + `STRATA_HOST_UMWAIT` -4.3 +- 1.5 tok/s (slower), `--adapt-swaps=48` -0.5 +- 2.8, `--suffix-draft=32` -1.0 +- 1.6. None used.

**`STRATA_Q8_RV=1` retested on the final set** (paired, new seeds, 2 batches of 8): round -0.119 ms (95 % range -0.145 to -0.093), the same in both batches; drafting 1.24 -> 1.22 ms. Fixed mix 290.9 -> 300.3 tok/s in the first batch, 293.1 -> 292.8 in the second: the first batch's jump was luck in the kept tokens, the round time is worth about 2 tok/s. Forced text (4,981 tokens, fixed placement): mean difference 0.00007, best token never different. It was dropped earlier on 3 runs a side: too few to see 1 %.

**`STRATA_ROUTE_SPLIT=1`** (routing and plan first, the copy to the CPU beside the experts; copy `lab-workers/split`): bit-identical, round -0.02 ms (-0.08..+0.05, 8 pairs). Dropped: `STRATA_SH_MAIN` already fills that time.

**`STRATA_Q8_RV=2`** (4 rows a group; a block's lanes summed as integers first at 4 and 8 tokens) against `=1`, 8 pairs: round -0.136 ms (-0.193..-0.080), tok/s level (fewer guesses kept by chance, 4.35 against 4.20). Forced text: mean difference 0.00012, best token never different. Merged.

**Register caps, `STRATA_VGPR_CAP=1`** (copy `lab-workers/split`): the "up" job at 5-8 tokens in 120 registers instead of 124-150, so all 64 blocks run at once, and Q5_K gate/up in 93 instead of 101. No spills, bit-identical, round +0.04 ms (-0.02..+0.09, 8 pairs). Not merged. More waves at once does not help here.

**Drafter's 4-bit matrices, `STRATA_DF2_RV4=7`** (`rv_q4.hpp`, the design of `rv_q8.hpp`): bench at 8 tokens, us: context 63.7 -> 33.4, gate+up 46.6 -> 34.4, down 31.7 -> 21.7, q/k/v 14.7 -> 11.3. In the engine, 8 pairs: drafting 1.24 -> 1.09 ms, round -0.149 ms (-0.206..-0.093). Not bit-identical (sum order). Fixed text, drafter only: 87.93 % of the guesses kept against 87.90 %. Merged.

**With the launcher's `STRATA_PM4_REGS_FIRST=1` and `STRATA_DF2_LOOKUP_SKIP=16` on top**: round -0.272 ms (-0.329..-0.216, own scatter -0.372..-0.173, 8 pairs). The launcher alone against the base, 6 pairs: -0.104 ms (-0.169..-0.038). Fixed text is bit-identical with the launcher change. Average tok/s did not move in these batches (291.5 / 291.9 / 289.8): fewer guesses were kept in the free-running texts (4.50 / 4.42 / 4.24), while fixed text shows equal guess quality.

**`STRATA_OVERLAP=27`**: active this time (marker in the log), round +0.27 ms with a very wide scatter (-0.67..+1.22, 6 pairs), no gain. **`STRATA_HOST_ZERO=0`**: -0.03 ms (-0.10..+0.03), no gain shown.

**Quick swap scan, `STRATA_ADAPT_QUICK=1`** (`generate.cpp`, in the lab source and build, off by default): stopped early after 4-5 runs a side. Round -0.056 ms (-0.132..+0.020), not shown; the wait for the swap thread did not move (0.074 -> 0.072 ms), so the scan is not what it waits for. Likely drop. In the same batch the lab set averaged 300.0 +- 5.4 (5 runs, switch off) and 297.9 +- 3.1 (4 runs, on); earlier batches of the same set gave 290.

**`STRATA_GU_SUMS`** alone: on the older copy -0.073 ms (own scatter -0.234..+0.088, 6 pairs); on the current lab set, 8 pairs, `=1` +0.057 ms (own scatter -0.12..+0.23), `=2` +0.039 ms (-0.17..+0.25). Dropped. The lab set without it averaged 296.4 +- 3.5 tok/s in that batch (8 runs).

**Answer check of the lab set** (`STRATA_Q8_RV=2`, `STRATA_DF2_RV4=7`, `STRATA_DF2_LOOKUP_SKIP=16`, new launcher file), 3 runs each: 94, 96, 96 of 96 against 96, 96, 95 without; long-context lookups 9/9 both.

**Drafter jobs side by side, `STRATA_DF2_BESIDE=1`** (`core/dflash2.cpp`: all layers' key/value products, then all ring writes, and the candidate projection beside the top-k): bit-identical, same guesses kept. Drafting 1.02 -> 0.99 ms; round -0.017 ms (-0.082..+0.049, 6 pairs), too small to show. Kept in the lab, as it changes no output. That batch: 296.0 +- 1.7 tok/s without, 299.8 +- 4.8 with (6 runs each); most of that difference is more guesses kept by chance.

**`STRATA_COPY_UNSURE=40`** (a copy that disagrees with the drafter's first guess is offered when that guess is below 40 % and the copy matched 4 tokens): fixed text identical round counts (it never fired there), free text 6 pairs: 295.0 against 298.3 tok/s, round +0.38 ms with a scatter of -0.9..+1.65. No gain shown; stays off.

**`--lookup-chain=7`** (copied tokens after the drafter's own): first batch, 6 pairs, 301.5 +- 2.2 against 298.3 +- 4.3 tok/s, but it fires in few rounds, so most of that is chance. Repeat with 10 pairs: `lab-workers/q43.sh`.

**`--lookup-chain=7`, repeat, 10 pairs**: 298.3 +- 2.6 against 296.2 +- 2.1 tok/s; round -0.017 ms (-0.068..+0.033). It fired in 44 of 4,224 rounds and 145 of its 184 tokens were kept (0.8 % more tokens). Both batches together: 299.5 against 297.0 (16 runs each). In the lab set.

## 300 tok/s reached, 2026-12-25 evening

Final lab set: **304.3 +- 2.2 tok/s** (8 fresh runs, 296 to 313; edit 405, write 320, debug 250, summary 215). Without the larger cache the same set averaged 301.5, 298.3 and 301.4 (24 runs, about 300). Answer check 94, 96, 96 of 96, long-context lookups 9/9. Not tested: hours of use, very long chats at speed.

`--vram-reserve-mib=288`: 5590 -> 5702 slots, round -0.143 ms (-0.200..-0.086, 8 pairs), about 680 MiB free after loading. `STRATA_OVERLAP=15` with `STRATA_OVERLAP_MB=6`: +0.03 ms, 295.7 against 301.4 tok/s. Dropped.

Settings (bench form; `lab-workers/q45.sh`):

```
STRATA_HEAD_SCREEN=1,STRATA_SH_FORK_LATE=0,STRATA_OVERLAP=11,STRATA_PLE_AHEAD=12,STRATA_DF2_HEAD_INPLACE=1,STRATA_SH_MAIN=1,STRATA_NATIVE_DENSE_ARENA=1,STRATA_EARLY_SAMPLE=1,STRATA_COMMIT_LATE=1,STRATA_SCORES_PLAIN=1,STRATA_DF_PLE=1,STRATA_DEEP_SPEC=1,--lookup-max-t=16,--spec=16,--suffix-draft=16,STRATA_Q8_RV=2,STRATA_DF2_RV4=7,HSA_TOOLS_LIB=<engine folder>/7800xt/pm4/libstrata_pm4.new.so,STRATA_PM4_REGS_FIRST=1,STRATA_DF2_LOOKUP_SKIP=16,STRATA_DF2_BESIDE=1,--lookup-chain=7,--vram-reserve-mib=288
```

Live since 2026-12-25 with these settings. `libstrata_pm4.new.so` is `pm4.cpp` of this commit built with `pm4/build.sh`; the live engine has it as `libstrata_pm4.so`.

## Parts other models can use, 2026-12-25 night

- `STRATA_PM4_TIMES` + `7800xt/bench/idle.py`: where the card's time goes, job by job, for any model (`7800xt/bench/IDLE.md`).
- `__shfl_xor_sync` with a fixed distance is now a DPP / permlane move in every kernel (`hip_compat/intrinsics.hpp`; `STRATA_LANE_LDS` at build time: as before). Scores on the fixed text have the same bits.
- `STRATA_ROUTE_FAST=15`: routing job for 256 experts, 8 used: 13.6 -> 9.6 us alone, 16.3 -> 14.7 us in a round; same bits in 1,500 random cases. Bit 4 copies only the rows the CPU needs, so `STRATA_L3_PF` / `STRATA_LOOKAHEAD` would guess from old rows: leave bit 4 out with those.
- Both together: round -0.067 ms (6 pairs, usual scatter -0.132..-0.001; these runs scattered more than usual).
- No gain possible: evicting a job's code from the instruction cache costs nothing noticeable. The CPU's experts run at about 70 GB/s, near what the RAM gives; reading them early was tried before (`STRATA_L3_PF`).

## Waiting for the first word and for compaction, 2026-12-26

From a week of real agent logs: every new chat read 11,500 to 13,000 tokens of instructions and tools (about 4 s); a chat continued after an engine stop was read again from the start (seven times, 99K to 202K tokens, 40 to 72 s with the answer); a compaction read 76K to 84K tokens again.

- `--conversation-spill-persist --conversation-spill-idle-s 0`: chats are written to the SSD when the engine stops and found after the next start. 123.6K tokens: 28.95 -> 1.11 s to the first word. Idle writes are off because each one writes the whole chat (1.8 GB at 124K tokens).
- Root checkpoint behind all opening system turns (`generate.cpp`): Qwen4's template starts with a turn of its own (effort, tools), and the checkpoint sat behind that one. New chat with the same 12.5K instructions: 2.9 -> 0.10 s, also after a restart.
- `7800xt/pi/fast-compaction.ts`: Pi extension, the summary is asked for inside the chat the engine already holds, thinking capped at 512 tokens. 86K-token chat: 23.3 -> 5.4 s, 4 of 4 planted facts kept (one run each).
- Changing the thinking level in a chat still reads everything again: the level is the first line of Qwen4's prompt.
- Tests: `7800xt/bench/restart_wait.py`, `7800xt/bench/compact_wait.py`.
- Live since 2026-12-26, together with `STRATA_ROUTE_FAST=15`. Checked there with the real Pi: second new chat 0.12 s, new chat after a restart 0.26 s, automatic compaction of a 26K-token chat 5.0 s with the planted word kept. The answer after a compaction still starts after about 3 to 5 s, because the kept messages are read again. Not tested: the web window (pi-web-ui).
- Reading ahead after a compaction (`fast-compaction.ts`): Pi's own code builds the shortened chat, the extension sends it with one token to write. 86K-token chat, 8 s of typing after it: next answer 5.7 -> 0.2 s; typed at once: 5.7 s as before (one run each). Automatic compaction followed by a pause 0.13 s; a new chat stops the reading (0.38 s to its first word); in the middle of a task it does not run, the next request comes by itself. Live since 2026-12-26.
