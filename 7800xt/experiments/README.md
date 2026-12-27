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
- Live since 2026-12-26, together with `STRATA_ROUTE_FAST=15`. Checked there with the real Pi: second new chat 0.12 s, new chat after a restart 0.26 s, automatic compaction of a 26K-token chat 5.0 s with the planted word kept. The answer after a compaction still starts after about 3 to 5 s, because the kept messages are read again. The web window (pi-web-ui) works too: 28K-token chat compacted in 4.9 s, read ahead in 0.6 s.
- Reading ahead after a compaction (`fast-compaction.ts`): Pi's own code builds the shortened chat, the extension sends it with one token to write. 86K-token chat, 8 s of typing after it: next answer 5.7 -> 0.2 s; typed at once: 5.7 s as before (one run each). Automatic compaction followed by a pause 0.13 s; a new chat stops the reading (0.38 s to its first word); in the middle of a task it does not run, the next request comes by itself. Live since 2026-12-26.

## Pictures, engine start, compaction: where the time goes, 2026-12-26

- Pictures: the CPU reader with `max_tokens` 300 (our config) shrinks a 1080p screenshot to about 300 tokens. The model then invented both code lines it was asked to copy. 1,200 tokens: both right, 12.7 s; 2,040: right, 31.2 s (one run each; 300: 2.3 s). 6, 10 and 14 threads: 2.3, 2.0, 2.0 s. Not tried: `strata-vision-hip`, the reader on the card (reported 0.40 s for 972 tokens on an R9700, about 1.4 GiB of VRAM, never run on RDNA3).
- Engine start, 6.6 s: Python 0.7, picture reader 0.3, engine setup 1.1, experts into RAM 2.2, experts to the card 1.1, rest about 1.2. Reading and copying to the card at the same time could save about 1 s (estimate).
- Compaction: nearly all of it is writing the summary. `FAST_COMPACTION_THINK=0` means no limit: 14.1 s.
- Compaction with 16 instead of 512 thinking tokens: 5.3 s, no faster, and only 1 of 4 planted facts kept in the answer (one run; 4 of 4 with 512). Keep 512.

## Pictures read on the card, 2026-12-26

`strata-vision-hip` runs on gfx1101 (first report we know of). Build:

```bash
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx1101 -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ && ninja -C build-vision strata-vision
```

- The reader alone, 1,150-token picture: CPU 12,525 ms; card 1,094; with `STRATA_VIT_FA=1` and `STRATA_VIT_HPA16=1` 320. Both are on by default on gfx1101 now. Likeness of the output to the CPU reader 0.999995.
- `STRATA_VIT_STREAM` (new, on by default on gfx1101): the layers' matrices stay in RAM and go to the card one layer at a time. 1,294 -> 463 MiB, 315 -> 343 ms, same output.
- Whole request, code screenshots at 1080p and 1440p, "copy lines 12 and 28": CPU with 300 tokens 2.2 s, 0 of 8 lines right; CPU with 1,200 about 12 s, all right; card with 1,200 1.0 s, with 2,040 1.75 s, with 4,000 1.8 to 3.0 s, all right. The first picture takes 1 to 3 s longer because the reader starts.
- Settings: `"vision": {"exe": "build-vision/bin/strata-vision-hip", "cpu_exe": <the CPU reader>, "gpu": true, "elastic": true, "elastic_mib": 470, "max_tokens": 2040}` and `--vram-reserve-mib 576`. With 288 only about 250 MiB are free and the CPU reader takes over. The larger reserve costs 144 of 5,702 expert places; by the earlier measurement of the cache size about 1 % of the chat speed (not measured again).
- Tests: `7800xt/bench/vision_bench.py` (reader alone), `7800xt/bench/vision_chat.py` (through the engine).

## Reading tool results faster, 2026-12-26

Where an agent's time goes (`7800xt/bench/speed_turns.py`, 16 turns up to a 32.8K-token chat): 13.9 s, of which 9.9 s (71 %) is reading new text and 3.7 s writing. Long chats themselves are not much slower: 303 tok/s at 9.5K tokens, 322 at 29.6K, 285 at 85.6K, 252 at 174.8K.

`STRATA_PF_AHEAD=N` (new, off by default): during a layer's attention half the link to RAM is idle. The engine now uses it to copy the experts that took most tokens in recent reads, up to N, before it knows the routing. About 95 % of the copied ones are then used. With it the CPU share is steered by rows (`STRATA_PF_BALANCE`), because the old rule does not see experts that are already on the card.

Time to read a tool result, ms (`speed_read.py`, 4 rounds):

| tokens | `SHARE_NT=32` only | + `PF_AHEAD=64` |
|---|---|---|
| 172 | 181 | 182 |
| 506 | 286 | 264 |
| 984 | 406 | 368 |
| 1,293 | 494 | 441 |

- `STRATA_PREFILL_CPU_SHARE_NT=32`: the CPU may take experts with up to 32 tokens instead of 8.
- `STRATA_PREFILL_STREAM_MIN=2304`: where the big-read path takes over. With copy-ahead the small path wins up to about 2,200 tokens (1,602 tokens: 528 against 578 ms; 2,176: even; 2,942: 852 against 842).
- Whole agent run, old / new / old settings: reading 9.87 / 9.41 / 9.86 s (-4.6 %).
- `STRATA_PP_VERIFY_RESTORE=1`: 6,800 slots given back after reads with copy-ahead, 0 wrong bytes.

`STRATA_MERGE_FIRST=1` (new, off by default): the last 4 prompt tokens and the first answer step were two runs of the model; now one. 12 ms less on every answer. `STRATA_REFILL_LATE=600` (new, off by default, needs the merge): the cache slots a read borrowed are given back while that first step runs. 26 to 32 ms less reading, but 13 to 18 ms more for the first words.

Everything together, the same chat for every arm (`speed_turns.py`): reading 9.87 -> 9.05 s (-8 %); a whole turn about 4 to 5 % shorter (one run each; the answers differ a little in length).

Do they change the answers? `first_logits.py` compares the raw scores of the first token, 10 prompts, mean KL:

| CPU share off (nearly repeatable) | KL |
|---|---|
| the same settings again | 0.002 |
| copy-ahead | 0.003 |
| merged first step | 0.007 |
| for comparison, today's settings run twice (CPU share on) | 0.014 |

A trap: `speed_turns.py` first fed each arm's own answers back into its chat. One other word led to another chat, and the sums could not be compared (one arm looked 27 % faster, only because it answered "I have read part 3" to everything). Every arm now gets the first arm's answers.
- No gain: `STAGE_GRP=96`, `STAGER_THREADS=4`, `STRATA_PREFILL_CPU_SHARE_AUTO=1`, `STAGED_SPARSE_EV`, `I8_DEFER`, `PF_FEWROWS`, fixed CPU shares of 0.3 to 1.

## Automatic checking for Pi, 2026-12-26

`7800xt/pi/auto-check.ts`: after the agent edits files, their syntax is checked (Python, JSON, shell, JavaScript) before it stops, and only new problems go back to it, at most twice. `AUTO_CHECK=0` turns it off. Tried with the real Pi and model (`bench/check_edits.py`): silent on a good edit; a broken edit went back and was repaired; one the user asked for in exactly that form is left alone. Not tried: a long real session, stopping in the middle of a check.

## Compaction prepared ahead, 2026-12-26

`7800xt/pi/fast-compaction.ts`: when the chat rests within 24,000 tokens of Pi's limit (`FAST_COMPACTION_EARLY=N`, 0: off), the summary is written, the place to cut is chosen (about the newest 20,000 tokens stay) and the engine reads the shortened chat. The compaction then uses all of it. What was said in between is behind the cut and stays. A message from the user stops the work; an interrupted read is taken up again at the next rest. The prepared summary is not used with custom instructions, or if the chat grew by 60,000 tokens or more since.

Real Pi, `compact_wait.py NAME:ONLY=early` against `ONLY=fast`:

| chat | way | compaction | next answer starts after | runs |
|---|---|---|---|---|
| 87K | as before | 5.3-7.2 s | 5.4-5.8 s | 3 |
| 87K | prepared | 0.0 s | 0.5-0.6 s | 4 |
| 222K | prepared, reading not finished | 0.0 s | 7.6 s | 1 |
| 222K | prepared | 0.0 s | 0.5 s | 1 |

Planted facts: before 4/4 three times; prepared 3/4 once (not explained: the lost fact was not looked up in that run) and 4/4 five times; the fact told after the summary was right every time. A message sent while the summary is being written: answer after 0.4 s at 87K, 1.5 s at 222K. In 14 more runs (7 each way, 50K chats) both kept 4/4.

Pi's own automatic compaction, `compact_auto.py` with a context window of 100,000 tokens in place of the real one:

| | as before | prepared |
|---|---|---|
| a long message crosses the limit: compaction, next answer | 7.3 s, 10.2 s | 0.0 s, 4.7 s |
| an agent run crosses it: the pause in it | 15.0 s | 3.5-3.6 s |
| the same without a rest before it, but a slow tool in it | 14.4 s | 2.9-3.7 s |

Slow tools: after 4 s of a running tool the preparation starts as well; the next request stops it if it is not finished; 3 tries that came to nothing at most; an older finished summary stays until the new one is done. A run with neither a rest nor a slow tool near the limit still waits. In the first version the model repeated the slow command after the compaction, because the summary listed it as open; a sentence at the end of the summary (the newer messages are right) stopped that in all later runs. Facts with a slow tool: 3/5 once (not explained), otherwise 5/5; in the last series 4 prepared and 5 normal runs, all 5/5.

Compacting while the shortened chat is still being read: that read goes on, next answer after 3.1 s instead of 5.6 s (one run).

## The reading switches one by one, 2026-12-26

`speed_turns.py`, 16 turns with fixed answers, 33K-token chat, two engine starts each in the order a b c d e e d c b a. Seconds:

| settings | whole chat | read | write |
|---|---|---|---|
| live settings | 13.68, 14.12 | 9.88, 10.12 | 3.51, 3.72 |
| live settings, `--vram-reserve-mib=576` (for pictures on the card) | 14.33, 14.03 | 10.16, 10.09 | 3.88, 3.66 |
| + copy-ahead set | 13.57, 13.89 | 9.61, 9.61 | 3.68, 4.00 |
| + `STRATA_MERGE_FIRST=1` | 13.34, 13.31 | 9.38, 9.41 | 3.68, 3.61 |
| + `STRATA_REFILL_LATE=600` | 13.36, 13.12 | 9.04, 9.04 | 4.04, 3.80 |

The late refill mostly moves time from "read" to "write": not in the proposed set. Without it: -4% for the whole chat. The larger reserve may cost about 2%, but that is inside the spread between runs. Answers with everything on: 95 of 96, lookups 3 of 3 (live settings earlier: 96 of 96).

## Engine start, 2026-12-26

`STRATA_FILL_QUEUED=1` (new, off by default): at the start every expert went through a staging buffer to the card, one blocking copy at a time. Pinned ones now go out as queued copies straight from RAM: 9.5 -> 25.5 GB/s, 1.25 -> 0.47 s. Whole start 6.61 -> 5.81 s (old / new / new / old: 6.62, 5.81, 5.81, 6.61). First-token scores identical on 4 prompts.

`start_times.py` shows when each log line appears. The GEMM warm-up (1.4 s) costs nothing, it runs beside the read. Largest rest: 2.3 s for the experts into RAM, of which 1.2 s is copying at 17 GiB/s.

## Short reads leave the card idle, 2026-12-26

`STRATA_PF_KSPLIT=120` (new, off by default). The down projection of the hyper-connection read ran as 3 blocks for up to 128 tokens (60 compute units), each walking 8,192 columns alone: 12 ms per read at 118 tokens and 13 ms at 676. Now up to 32 parts of the columns run side by side and are added in a fixed order.

| | 118 tokens | 234 | 676 |
|---|---|---|---|
| this step | 12 -> 4 ms | 13 -> 5.5 ms | 13 -> 11 ms |
| the whole read | 147-148 -> 134-138 ms | 183-184 -> 176-178 ms | 286-288 -> 286 ms |

First-token scores against the same settings without it, 10 prompts: mean KL 0.07, one prompt 0.51 (the live settings differ from the same reference by 0.04, that prompt 0.15; same settings again: 0). Cause: rounding, and the new one is closer. Against an exact FP64 sum on random data (`ksplit_exact.hip`) the relative error is 2.6e-5 before and 0.06e-5 after at 118 tokens, 2.6e-5 and 0.6e-5 at 676. Answers 96 of 96, lookups 3 of 3.

All proposed settings (without the late refill) against the live ones, `speed_turns.py`, order old new new old: 13.61, 13.15, 13.20, 13.78 s, -4%; reading -5%.

Tried and dropped: the router and the shared expert's gate in one split step, about 1 ms, not measurable. Turning off `STRATA_HC_Q8` for its unpacking (4 ms): nothing gained. What is left of a 118-token read is mostly experts from RAM (about 50 of 115 ms).

## Copies of saved chat state, 2026-12-26

Every read ends with a checkpoint: 62 MB of running state to RAM, through one 2 MB buffer, DMA and memcpy one after the other. `STRATA_CKPT_ASYNC` is compiled out for HIP and would need the same 62 MB on the card.

- `STRATA_CKPT_PINNED=1` (new, off by default): DMA into one pinned buffer, the memcpy into the checkpoint in the background; every reader waits through the existing `conversation_checkpoint_join`. Save 7.8 -> 5.6 ms, a short read 132 -> 128 ms, 180 -> 175 ms at 234 tokens (order old new new old). Scores identical on 10 prompts.
- `STRATA_COPY_PIPE=1` (new, off by default): the two halves of a 4 MB buffer in turn. Parking 222K tokens 452-472 -> 386-407 ms, bringing them back 312 -> 242 ms; 80K back 109 -> 86 ms (`switch_chats.py`, two starts each). `copy_roundtrip.cpp`: 40 sizes and offsets, 0 wrong. `conversation_copy_streams_test` fails with and without it: it allows 16 MiB for a first copy stream, this driver takes about 145.

The whole proposed set against the live settings, `speed_turns.py`, order old new new old: 13.77, 13.04, 12.91, 13.78 s: -6%, reading -7%. Answers 96 of 96, lookups 3 of 3.

    STRATA_PREFILL_CPU_SHARE_NT=32 STRATA_PF_AHEAD=64 STRATA_PREFILL_STREAM_MIN=2304 STRATA_MERGE_FIRST=1 STRATA_PF_KSPLIT=120 STRATA_CKPT_PINNED=1 STRATA_COPY_PIPE=1 STRATA_FILL_QUEUED=1 STRATA_ARENA_POPULATE=4

## Engine start, second part, 2026-12-26

From the server's start until it answers, model files in the file cache: 6.6 s with the live settings, 4.4 s now.

| step | saves | how |
|---|---|---|
| copy the experts to the card | 0.8 s | `STRATA_FILL_QUEUED=1`, see above |
| pin 20 GB of RAM | 0.5-0.6 s | `STRATA_ARENA_POPULATE=4` (new, off by default): amdgpu faults and clears an untouched region on one thread, 1,170 ms; 4 threads first, then pinning: 515 ms. 1, 6, 8, 12 threads: 1,112, 559, 591, 522 ms |
| picture reader | 0.35 s | on the card it starts with the first picture, nothing is loaded at the start |
| the server's own code | 0.1-0.2 s | `python -m serve.server`: a file run as a script is compiled at every start, a module comes from Python's cache |

Tried: more threads for reading the experts (`STRATA_ARENA_THREADS`, 6 stays): 3, 6, 10, 14, 20 threads read 13.6, 17.0, 17.5, 15.3, 15.3 GiB/s.

With `PYTHONDONTWRITEBYTECODE` set (some tools set it for their shells) every start is about 0.25 s slower.

Everything on, `--vram-reserve-mib=576`: answers 96 of 96, lookups 3 of 3; agent chat 13.27, 12.69, 12.73, 13.29 s (old new new old, without the larger reserve); a screenshot of code 1.5 s, the first one 2.8 s, both asked lines right.

## Instructions that change by themselves, 2026-12-26

Recorded Pi sessions with this model (2, 504 answers): 30 reads of more than 4,000 tokens hold 87% of all tokens read. Seven of them read a chat of 98,000 to 202,000 tokens again, 42 to 72 s each; in six of those Pi's instructions had changed just before.

One cause, reproduced with a dummy server: Pi lists its MCP servers in the system message, first as "connecting: its tools are not listed yet", later with their description, and a server that failed moves to another section. All of it is at the front of the prompt.

`pi/chat-front.ts` remembers how the list looked in the end and shows that from the first message on. After one start to learn it, every message of two Pi starts and two continued chats had the same instructions, byte for byte.

First word, engine with `--conversation-spill-persist --conversation-spill-idle-s 0`:

| | as Pi does it | steady |
|---|---|---|
| `bench/front_change.py`: 2nd message of a new chat | 2.89 s | 0.05 s |
| chat of 124K tokens opened again, 1st message | 26.57 s | 1.02 s |
| the same, 2nd message | 1.51 s | 0.11 s |
| real Pi with 7 servers: 2nd message of a new chat | 1.58 s | 0.05 s |
| real Pi, chat of 84K tokens opened again, 1st message | 18.33 s | 1.23 s |
| the same, 2nd message | 1.02 s | 0.08 s |

One run each. A server that is new, fails for the first time or changes its description still costs one full read.

## Changes in the middle of a chat, 2026-12-26

A tool switched on, a plugin updated between two sessions, another folder, another thinking level. Pi records them where they happened but moves them to the front of the prompt, and the engine reads the whole chat again. Qwen4's template takes system messages anywhere, so `pi/chat-front.ts` leaves the front alone and puts the change where it happened, in the template's own words. The server's half: `front_effort` (`serve/qwen4_dialect.py`) and `declared_in_chat` (`serve/frontend.py`).

Real Pi, chat of 82K tokens, first word after a change of the level (`bench/level_change.py`): high to low 18.88 s before, 0.13 s now; every change between high, medium, low and off 0.10-0.13 s, also after Pi was started again. A tool switched on (`bench/tool_added.py`): 19.7 s before, 1.5 s now, with two calls and the answer in it.

Does the model follow it?

| | in the chat | at the front |
|---|---|---|
| new tool, right first call (`bench/note_forms.py`) | 12 of 12 | 12 of 12 |
| new tool in real Pi, chats of 46K-115K tokens | 4 of 4 | not repeated |
| changed instructions (`bench/note_rules.py`) | 24 of 24 | 24 of 24 |

In one of the four Pi chats the model saved the first note a second time.

Thinking, median characters over 8 questions (`bench/level_forms.py`, chat of 60 KB; the same setting varies by about a third between runs): Pi's high at the front 594-653, medium 294-491, low 96-156, off 0. Changed in the chat: to high 425-480, to medium 406-463, to low 72-74, to off 0. So high is a little weaker when it comes later.

What did not work: the same text as a user message. The model then did not trust it ("I don't have a save_note tool") or gave up in 1 of 3 chats; right first calls 8-11 of 12, in the tool's result 3 of 12. The server turned late system messages into user messages without saying so, which hid this at first.

Found on the way: for "off" Pi sends no level for this model, and the server then thinks as by default. The extension sends "none".

The recorded session with 468 requests, replayed: the front changed 8 times before, 2 times now, both for changes over the limit of 40,000 characters.

## Writing speed on a recorded chat, 2026-12-26

`bench/replay_session.py` continues a recorded Pi session at 16 places (14K to 110K tokens, about 6,000 tokens in all) with the sampling Pi uses (temperature 1, top_p 0.95, top_k 20). **180 to 184 tok/s, not the 304 of the agent test**: that test copies much of its text, real thinking is harder to draft. The same sessions show 92 to 103 tok/s with the engine of that time.

A step takes 12 to 13.5 ms whether the chat has 14K or 192K tokens, 2.1 tokens come out of it, 62% of the drafts are kept, and 91 to 98% of the expert lookups hit the card. So the drafter is the limit there, not the length of the chat or the experts.

| arm | tok/s | drafts kept |
|---|---|---|
| live settings | 180, 180 | 62, 63% |
| all switches of 2026-12-26 | 179 to 183 | 61 to 63% |
| temperature 0.6 / 0.8 | 184 / 178 | 64 / 62% |
| drafter and model share their random draws (`STRATA_DF2_COUPLED`, from `no-gain.patch`) | 184, 180 | 56, 57% |
| the same with the wrong seed (shows that the switch works) | 167 | 49% |

Places up to 130K tokens, one run each: temperature 1 171 and 175, temperature 0 184, `--draft-conf` 0.3 / 0.7 174 / 164, `--draft-cap=5` 175. Nothing here is outside the noise except 0.7 and the wrong seed. The shared draws are out of the code again.

## A better draft model? 2026-12-26

On the recorded chat (replay_session.py, 130 places): 55-60% of the drafts kept gives 172 tok/s, 60-65% 181, 65-70% 193. So 5 points more are worth about 10 tok/s.

Training DBlaze further here: a network of its size (257M trained parameters in the test, random data) fits, 5.7 to 8.0 GiB, 180 to 290 draft positions a second; the engine can write the features (`STRATA_TAP_FILE`, about 40 KB a token). Not done: DBlaze-FT was already trained on 109,000 answers with 12 cards, one night here is about 1% of that.

Newer models of the same shape (81 tensors, `terminal/tools/dflash2_pack.py --q4_0`), not tested yet:
- omkardamame/Qwen4-35B-A3B-DFlash2-v3: 25M tokens of coding agents, tool calls and 12K-32K documents, 24K draft vocabulary. Their own numbers: 2.2% faster than their v2.
- incoai/Qwen4-35B-A3B-DFlash2: RadixArk's model trained on long contexts.
- audreyt/...-r12 (tool calls; 4 to 7% slower on the rest) and linjian257/DFLASH3-NB (tool calls and JSON): less fitting.

## Engine start, third part, 2026-12-26

From the server's start until it answers. "Cold": the model's files were pushed out of the file cache first (`bench/cold_files.py`), like after a reboot.

| settings | warm | cold |
|---|---|---|
| live | 6.6 s | 13.1 s |
| second part (above) | 4.4 s | 10.9 s |
| with the three below | 3.5 s | 8.4 s |

- `STRATA_EARLY_READ=1` (server, `serve/early_read.py`): asks Linux for the model's files while Python and the engine set up. The drive was at 1 GB/s for the first 3 s, at 3.4 after. Cold 10.9 -> 9.4 s, warm unchanged. Linux cuts one request down to the read-ahead size (256 KB) without saying so: with 8 MB steps nothing happened.
- `STRATA_ARENA_LATE=1` (engine): the experts are read in the background and each finished layer goes to the card at once, instead of read all, then copy all. `blob()`, `blob_at()` and `device_alias()` wait for a layer that is not there yet. Warm 4.43 -> 3.95 s, cold 9.0 -> 8.4 s.
- `STRATA_ARENA_SCATTER=1` (engine): `preadv` puts each expert's piece at its place, without a buffer in between: 15 -> 24-28 GiB/s, warm 3.98 -> 3.60 s (3 starts each).
- Check: `STRATA_FILL_VERIFY=1` reads every expert on the card back and compares it, and prints a checksum of all experts in RAM. Same checksum with the old and the new way, warm and cold. `quality.py`: new 96/96 twice, before 96/96 and 95/96 (one long sum, seen on both sides), lookups 3/3.
- One pair of starts took 39.6 and 17.4 s, right after a training test; it did not come back in later cold starts. Cause not found.

No gain, taken out: reserving the experts' memory in the background during the setup (3.56 against 3.57 s; the other steps got slower by the same amount). More reading threads: 10 and 14 are 0.25 s slower than 6.

## What a step costs in a real chat, 2026-12-26

A recorded Pi chat checks about 3 words a step, the benchmark up to 8. `bench/trace_steps.py` splits a rocprofv3 trace by the number of words (profiler on, our own PM4 launches off, so the times are too long).

- The fixed cost is reading weights. The Q8_0 matrices (1.3 GB a step) run at about 500 to 540 GB/s and the experts' jobs at about 500; the card's memory peaks at 624. They take 26 us for 2 words and 28 for 8. Only `gr_down` / `gr_up` (81 each a step) are slower, 330 and 220 GB/s; estimated gain of another rewrite: 1 to 2%. Not tried.
- Experts missing from the card cost about 0.3 ms of a 12.9 ms step (regression over 126 answers).

Drawn drafts (`drawn-drafts.patch`, `STRATA_DF2_PROB=1`; not in the code): the drafter draws its words from its own odds, and the model keeps each with min(1, p/q) and otherwise draws from the rest. The method keeps the model's own distribution; the patch was not tested for that.

| | before | drawn |
| --- | --- | --- |
| first guess kept, every guess offered (3412 / 3149 rounds) | 63.6% | 67.0% |
| second guess kept | 58.7% | 61.3% |
| guesses kept a round | 1.59 | 1.68 (1.71 with `STRATA_DF2_PROB_DT=0.6`) |
| recorded chat, normal settings, 40 places, 2 runs each | 175, 172 tok/s | 176, 176 (`DT=0.7`) |

About 1%, no more than the runs differ among themselves. `--draft-conf` 0.3 and 0.15 gave 182 to 183 and 177 to 178 with either method.

## Choosing what to look at in a long chat, 2026-12-26

While reading, 10 of the 40 layers choose for every new token the 512 four-token blocks of the chat to look at. That step grows with the chat: 18% of a 7,000-token read at 40K tokens of chat, 26% at 165K. It has two jobs, scoring every block (73%) and picking the best (27%).

- `STRATA_SELECT_WMMA_F16=1` (new, off by default, gfx11): two fp16 halves of each number and three products, instead of three bf16 parts and six. Alone (`bench/select_scores.hip`, 192 queries): 1.03 -> 0.55 ms at 37,500 blocks, 0.28 -> 0.14 at 10,000, 1.82 -> 0.95 at 65,000. Largest error against FP64 5.8e-7 of the top score, before 3.9e-7. On a real read 7,983,348 of 7,983,353 chosen blocks were the same as before.
- `STRATA_TOPK_PF=1` (new, off by default): from 7,168 blocks on the picking takes the existing wide v2 kernel. 305,220 queries, 0 with other blocks. The sampling kernel (CUDA only) also gave the same blocks but was slower.

`speed_read.py`, about 100K tokens of chat first, medians, order old new new old and old v2 v2 old:

| tokens read | before | F16 | F16 + v2 |
|---|---|---|---|
| 481 | 285 ms | 275 | 270 |
| 1,716 | 614 ms | 582 | 569 |
| 7,388 | 2,068 ms | 1,918 | 1,883 |
| a turn | 891 ms | 835 | 819 |

A chat of 32K tokens gains almost nothing (`speed_turns.py`, reading 9.08 -> 9.01 s; live settings 9.88). Answers 96 of 96 in 3 of 4 runs, 95 in one (the Python question that sometimes slips); the old settings 96, 96, 95 in the same hour. Lookups 3 of 3 every time.

First-token scores move, because a rounding change is enough for that. Mean KL to the plain FP32 kernel (`STRATA_SELECT_WMMA=0`), 10 prompts: another FP32 kernel 0.026, before 0.077, F16 0.084. The picking alone changes nothing.

## The attention of a long read, 2026-12-26

A 14,238-token read behind about 100K tokens of chat: the prompt attention is the second largest job (735 + 232 ms of 3,500).

- It does not wait for memory much: with every read going to the same 32 rows (wrong answers, timing only) 232 -> 222 ms.
- `STRATA_PA_TRIM=3` on gfx11 (new, off by default): V codes turned with DPP while staged and loaded 16 at a time, two codes converted an instruction. 232 -> 221 ms, 735 -> 699. First-token scores identical on 10 prompts. The whole read 3,498 -> 3,477 ms (0.6%).
- Trims 4 and 5 there: 301 and 232 ms.
- Two queries a matrix tile (`pair-attention.patch`, `STRATA_PA_Q2=1`, not kept): a pair's cells are 1.3 times one query's, so a third less matrix work, but 234 ms with the lists merged in the kernel, 252 with the merge in its own job, 217 with the next chunk also read ahead. 238 registers and 21 KB of shared memory a group leave room for 6 groups where the one-query kernel has 8. The scores move about as much as with other rounding changes.

Repeated text in 60 recorded chats: 13% of the tool output's text is lines the chat already had, nearly all from files read again after an edit. Not worth filtering.

## What still limits writing in real chats, 2026-12-26

Three recorded Pi chats continued at 30 places each (`replay_session.py`, `STRATA_SPEC_TRACE`): 12,703 rounds, 183 tok/s, 13.3 ms a round. The drafter's rounds are 98% of them; 42% keep no guess.

- Copies at hand from 2 matching tokens on instead of 16 (`--suffix-draft` is the shortest match): in 31% of the rounds, half of them the drafter's own guess. Where they differ the copy is mostly right from about 8 matching tokens on while the drafter is below 80%. Best possible choice between the two: 0.6% more words. Not built.
- Copied stretches longer than the window (16 and more): about 12% of all written words, already the cheapest ones. A window of 32 would save under 1%.
- Text of earlier chats as a source: helps at 1 to 4% of the places. Not built.
- Temperature 1, 0.8, 0.6 on two chats, 24 places: 175 and 178, 176 and 181, 175 and 180 tok/s. No difference.

Only a drafter that guesses this text better is left.

## Pi's window and the web window, 2026-12-26

- Pi in a terminal is drawn after 0.2 s and complete after 0.5 s; its MCP servers have all answered or failed after 1.6 s. Nothing to gain.
- pi-web-ui 0.122.0 (Pi 1.10.0 inside) loads the same extensions. Tested with a second copy (own data folder, port and dummy model): instructions and tools stay the same from message to message.
- It starts a new chat with 22 tools and a `load_tools` tool. After its service was started again, the same chat has 29 tools, at the front of the prompt: a full read of the chat. With `chat-front.ts` the front stays as it was and the change is added at the end, once: 11,089 characters, about 3,000 tokens (16,247 before the note named only the lines that are new or gone, not the whole lists). A chat shorter than that change is still read again.
- MCP servers (three test ones: fast, 5 s to start, one that fails): they do not show in the instructions or the tool list of the web window, so they do not change the front, also not after a restart.
- A chat is on screen 0.1-0.3 s after the page is loaded. The first page after the start of the service waits for the slowest MCP server (5 s in the test; a server gets 8 s at most; eight real ones: 2 s).
- With the real engine (all proposed settings, a second copy of the web window): two files read and answered in 5 s; then engine and web service started again and the chat continued: 16,207 of 19,074 tokens came back from the drive in 0.22 s, 2,867 were read (the note about the seven new tools and the question), 1.1 s. The model knew the code from before and named the new tools.

## Everything at once for half an hour, 2026-12-26

`bench/soak_mixed.py`, all proposed settings, picture reader on the card, 30 minutes: three chats in turn (up to 180K tokens), tool results of 200 to 50,000 characters, three thinking levels, 55 pictures, 158 answers cut off halfway. 887 turns, no error, the chat's code word right 217 of 217 times. Free video memory 180 to 324 MiB without a trend, the engine's RAM 32 GB after a minute, 37 to 39.5 GB from minute 6 to the end; reading 2,500 to 4,200 tok/s in every minute.

## Another drafter: omkardamame/Qwen4-35B-A3B-DFlash2-v3, 2026-12-26

Same shape as DBlaze-FT, converted the same way (`dflash2_pack.py ... --q4_0`, 405 MB). Both with the same settings, order alternating:

| test | DBlaze-FT | DFlash2-v3 |
|---|---|---|
| agent test, 3 pairs | 296.5, 300.1, 288.3 (295.0) | 311.3, 299.3, 310.1 (306.9, +4%) |
| three recorded Pi chats, 7 pairs of 25 or 40 places | 168 172 196 201 192 189 171 (184) | 164 170 205 199 194 196 173 (186, +1%: a tie) |

It offers more guesses and a smaller share of them is kept (54-61% against 61-66% in the recorded chats), so more tokens a round in a slightly longer round. Cut-off `--draft-conf` 0.4, 0.6 and 0.7: no better than 0.5 for either; 8-bit weights: no better than 4-bit. Four minutes of `soak_mixed.py`: 114 turns, no error.

## Room for the picture reader, `STRATA_VRAM_GIVE=1`, 2026-12-26

A chat with a picture opened again after a restart: 379 MiB of video memory were free, the reader asks for 470, so the picture was read on the CPU, 29.6 s. A fixed larger reserve (576 MiB) was not enough and costs every chat expert slots. With the switch the `VRAM` command works without `--vram-elastic`: the expert cache gives slots up the way it does for a growing K/V, only when a picture comes and only as many as are missing (0 to 243 MiB of 11,359). They are not mapped again (that faults on Linux ROCm), so they stay free for the next picture. The same chat: 3.7 s, reserve back at 288 MiB. Three runs of `soak_mixed.py` with it: 227 turns, 16 pictures, all on the card, no error.

## The start after a long session, 2026-12-26

Three minutes of heavy use push 8 to 16 of the 24 GB of the model's file out of the page cache (the engine's own copy, the chats kept in RAM and the ones on the drive need the room), and once the engine has stopped 32 GB of RAM are empty. `python terminal/serve/early_read.py CONFIG` asks for the missing part again, 3 s in the background after the engine's stop. Next start, sessions of 3.5 minutes before each: 3.8, 3.7, 3.8 s with it; 4.3, 8.4, 6.4 s without (12.3 s once before). It belongs into the start script, behind the engine's stop, only when 36 GB of RAM are available.

## A better cut-off for the drafts of DFlash2-v3: at most 1%, not built, 2026-12-26

Three recorded Pi chats at 20 places each with every guess offered (`STRATA_SPEC_TRACE_NOPICK=1`, `--draft-conf 0`). The drafter is far too sure: where the product of its probabilities is 0.5 to 0.6, 25% of the guesses are kept; 0.8 to 0.9: 53%; above 0.97: 90%.

Computed on the trace with the measured cost of a round, 8.8 ms + 1.43 ms a word checked (tok/s):

| chat | cut-off 0.5 (now) | best single cut-off | logistic rule (probabilities, depth, history), learned on the other two chats | every round cut perfectly |
|---|---|---|---|---|
| 1 | 174.3 | 174.4 | 175.9 | 208.5 |
| 2 | 195.8 | 197.1 | 197.9 | 234.1 |
| 3 | 180.7 | 180.7 | 181.7 | 215.3 |

Why a word more costs that much: its 8 experts in each of 40 layers are up to 668 MB to read, 1.1 ms at the card's 624 GB/s and 1.3 at the 500 the kernels reach (less where two words share experts). So with this model and card more speed in real chats needs guesses that are right more often, not a better choice among them.

## The web window read half a chat again after every long file, 2026-12-26

pi-web-ui (`request-context.js`) replaces old results of read, grep and find of more than 24,000 characters by an excerpt once a chat is over a budget (70% of the limit, minus the answer and the front). It cuts one more with every new result, so the engine has to read everything behind the first change again. `chat-front.ts` now puts the whole results back; a full chat is compacted, as in a terminal.

Test window with a limit of 70,000 tokens, real engine, files of 9,200 tokens, one run each:

| | before | now |
|---|---|---|
| read again after the third file | 20,094 tokens, 4.8 s | 9,249 (only the new file), 2.1 s |
| after the fourth | 21,609, 4.8 s | 9,254, 2.8 s |

With the normal limit it starts later and there is more to read again (not measured). The chat uses more of the limit than before, so it is compacted sooner. Compaction itself in the web window: the summary was ready, 2 ms; the code word and all five numbers were still known after it.

## The request for a summary ended up in the summary, 2026-12-26

"Stop working on the task for now and do not call any tools" came back in the summary as a wish of the user, up to "do not call any tools until instructed otherwise" and "paused at the user's request". The new wording says that the request comes from the program and is to be left out. `bench/compact_leak.py`:

| | before | now |
|---|---|---|
| three short made-up chats | 10 of 24 summaries | 0 of 36 |
| recorded Pi chats, cut off after a tool's result (15 places) | 0, all usable | 0, all usable |

Two other wordings: 2 of 24 repeated it; 4 of 36 were not usable. The old lines did not stop the model: after the summary of an unfinished task it went on working 30 of 30 times, 7 of them with such a line in it.

## Many tools switched on in a long chat, 2026-12-26

In the recorded Pi chats since December 10, 1.07 of 1.42 million tokens read were read before; nearly all of it in nine rereads of 98,000 to 202,000 tokens or after a compaction. `bench/front_replay.mjs` runs recorded chats through `chat-front.ts` offline: three changes of tools or instructions in all recorded chats would still have caused one, because the messages about them were longer than 40,000 characters.

Now only text that no longer holds counts, not new tools (they take the same room at the front), and in a long chat a sixth of its size is allowed. One of the three is left: 100,000 characters of tools switched on and off again within 8 minutes.

Real Pi and engine, a chat of 120,000 tokens, 61 tools (21,700 tokens) switched on, one run each (`LATE_MORE=60 bench/tool_added.py`):

| | as Pi does it | chat-front.ts |
|---|---|---|
| switch them on and use one | 33.6 s | 6.2 s |
| right tool with the right values | 2 of 3 (one not found) | 3 of 3 |

## Thinking level, answers that end in their thinking, commands that never end, 2026-12-27

71% of what the model wrote in the recorded Pi chats since December 10 is thinking (274,543 of 384,875 tokens). `bench/level_agent.py`: real Pi, six small coding tasks with hidden tests, stopped after two rounds and a bit:

| level in Pi | right | written a task | median time |
|---|---|---|---|
| low | 10 of 13 | 12,400 | 46 s |
| medium | 9 of 12 | 14,000 | 65 s |
| high | 11 of 13 | 16,500 | 47 s |

No gain from a lower level: less thinking, more attempts. The numbers are too few to rank the levels.

**An answer that ended in its thinking.** One run wrote 20,365 tokens of thinking, stopped in the middle of a line of code and did nothing. Asked again at (nearly) that place, the model went on 60 of 60 times; the cause is not known. The server's option `"think_eos_ban": true` (off by default) steps over such an end. Provoked with a bias of 14 on the end token (`bench/think_end.py`): 7 of 10 answers empty without it, 0 of 10 with it. It goes into the config file by hand; `start.sh` does not set it.

**Does the sampler ever write a word it must not?** `bench/impossible_words.py` records about 38,000 words and scores them in a second start. One was outside top_p 0.95 (the model gave another word 98%). Three replays gave that place 97.5 to 98.1%, and between two replays of the same text the log probability moves by 0.05 on average, 0.7 at p99 and 2.5 at most (4.3 against a run without drafts). So the one word is explained by rounding; no sign of a fault.

**Commands that never end.** 3 of 38 runs above waited for a command with an endless loop, without a time limit, until the test's own limit. `pi/command-limit.ts` gives a command without a limit one of 300 seconds (`COMMAND_LIMIT`). In 1,482 recorded commands 596 had none; the longest took 124 s. `bench/hung_command.py` with a limit of 10 seconds: Pi goes on and finds the endless loop; without it, it was still waiting after 60 s.

## How far a better draft model could go, and the temperature, 2026-12-27

Three recorded Pi chats, 14 places each, one run per value: temperature 1.0 (what Pi sends here) 182 tok/s (173, 194, 178), 0.8 187 (176, 202, 182), 0.6 189 (172, 201, 193). The answers' quality at the lower values was not tested; the setting stays.

The ceiling for any draft model: in 28,754 words of thinking (written at 1.0, scored by `bench/impossible_words.py`) the model took its own favourite word 82.6% of the time. A draft model that always guesses that word would reach about 238 tok/s with 7 guesses a round and 247 with 15, at 8.8 ms + 1.43 ms a word; the engine wrote these answers at 178. Two separately trained draft models (DBlaze, DFlash2-v3) are within 1% of each other in real chats, so training one further here was not started.

Temperature in the coding test (`LEVELS=high@1.0+high@0.6 bench/level_agent.py`, stopped early): at 1.0 7 of 8 right, median 83 s, 15,000 tokens a task; at 0.6 6 of 9, median 31 s, 7,900 tokens. The tasks were not run equally often. On the hardest one (cron) 1.0 was right twice in 154 s on average, 0.6 wrong twice in 38 s. Too few to call; the setting stays at 1.0.

## Four bugs in the Pi extensions, found by a review, 2026-12-27

All four were reproduced with the old files and are gone with the new ones (`bench/front_cases.py` in real Pi for the first two, the others with a stand-in for Pi).

- A "!" command before the first message: Pi puts it before the system message, `chat-front.ts` then left the chat alone but still sent its own level. With level low the model thought at high.
- The chat read ahead around a compaction was built from the old request's front. After a level change (or changed tools or instructions) the next request began differently, and everything was read again. It now goes through the same steps as the next request, and tools and level are compared as well.
- Going back in the chat's tree keeps the level but writes no entry, so the note about the level moved with every request.
- The remembered list of MCP servers was shared by all folders. It is kept for each folder now, and two windows no longer overwrite each other's entries.

With the engine (`compact_auto.py`, both extensions, 90K tokens): summary written ahead, 32,811 tokens of the shortened chat remembered, 5 of 5 facts kept.
