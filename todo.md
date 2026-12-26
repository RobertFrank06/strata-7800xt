# TODO: what can still be made faster

Lab engine, RX 7800 XT, Qwen4-35B-A3B. Goal: 300 tok/s on ordinary agent work.
Now: about 275-280 there, about 441 when writing whole files back with long copy windows.
One round is about 14.6 ms checking + 1.5 ms drafting, and keeps about 4.5 tokens.

Gains are estimates until the item says "measured". Everything already tried is in `7800xt/experiments/README.md`.

## Next (2026-12-26): waiting first, then speed

Done and live: saved chats, instruction reuse in new chats, fast compaction (`7800xt/experiments/README.md`, end).

- [x] The first answer after a compaction: read ahead while the user types (5.7 -> 0.2 s, live 2026-12-26). In the middle of a task the wait stays.
- [ ] Changing the thinking level reads the whole chat again: the level is the first line of the prompt.
- [ ] Engine start: 6.5 s, 14 s the first time after a boot.
- [ ] Speed in long chats, and a test over several hours.
- [ ] `gr_down_rv` / `gr_up_rf`: 2.1 ms a round at a quarter of the memory speed.

## Honest estimate (08:50)

A second look at every estimate below: together about **0.6 ms (0.4-0.9)**, not 1.6-3.3. That means **about 285-292 tok/s**; 300 needs about 1.2 ms. Calculated, not measured. Freed video memory is about 276 MiB, not 580. Order: `shared`, `sums`, `arena`, then `pm4`.

Stopped to free the card (copies kept in `lab-workers`): `publish` (clashes with `shared`), `swaprank` (0-0.05 ms), `pool`, `cpucheck` (`steady` covers the unstable token), `traintest`, and the studies of expert formats, threads, down kernels, round model, harder quality test.

**Paused 2026-12-25, usage limit:** `recur`, `gap`, `attn`, `pm4`, `copy`, `groups`, `sums`, `prompt`, `steady`, `index`, `serversafe`, `fixes`. Their edits so far are in `lab-workers/NAME`, unfinished and untested unless noted (`index`, `serversafe`, `fixes` had not started: clean source copies are ready, without a build folder). `shared` and `arena` were stopped too, before their measurements were done. Owner decided: leave the network setting as it is. Next: `fixes` and `steady`, then `sums`.

**Measured 08:55 (2 runs each):** `STRATA_SH_MAIN=1` (worker `shared`) saves **0.6 ms a round** (range 0.49-0.68); `STRATA_SH_STREAM=0` alone 0.2 ms. `STRATA_NATIVE_DENSE_ARENA=1` gives 5,625 slots instead of 5,338 (the 580 MB estimate was right); speed not settled yet. `STRATA_OVERLAP` bit 16: no gain. Merged into the lab source: `STRATA_SH_MAIN`, and the fix for the unsafe `STRATA_GDN_SPLIT` case. Quality of the new switches still being tested.

**Written into the lab 08:57, not tested yet:** 16-token rounds at the end of the context (`generate.cpp`), helper thread after an error (`verify.cpp`), frozen cost estimate of long rounds (`bw_deep_spec.hpp`). Also: the head rebuild with `--prefill-head-alias` (`native_head.cpp`) and the drafter's 65 MiB in the memory plan (`generate.cpp`, costs about 31 expert slots). Every bug from the reviews listed below is now written, none tested.

**Measured 08:58 (4 runs each):** `STRATA_SH_MAIN=1` -0.58 ms a round (0.52-0.64); `STRATA_NATIVE_DENSE_ARENA=1` on top another -0.18 ms (0.09-0.26). Average 265 -> 281 -> 285 tok/s. Quality test and lab build follow by themselves.

**Queue running by itself:** `lab-workers/queue.sh` measures `sums`, `gap`, `recur`, `groups`, `attn` (4 rounds each); results in `lab-workers/queue.txt`. Nothing is merged automatically.

**09:12:** quality with `STRATA_SH_MAIN=1` and the dense arena: 95 and 96 of 96, lookups 3/3 twice. The unstable token comes from where experts are computed (CPU or card), not from swapping or the lab changes; the live settings have it too (README, "Why a token's odds change"). The CPU rounding change (`steady`) did not help: dropped.

**09:41:** merged and built: cheaper gate/up reads (no switch) and `STRATA_EARLY_SAMPLE=1,STRATA_COMMIT_LATE=1` (-0.17 ms a round, 4 pairs). Average 296 tok/s (292-306), 287 without it. Quality 96/96 twice, lookups 3/3 twice, no driver errors. Dropped: `sums`, `recur`, `attn` (no clear change), `groups` (slower). Being measured: `pool`, `pm4` (`STRATA_SCORES_PLAIN`), `STRATA_DF_PLE` with a smaller VRAM reserve.

**10:20:** final set (README, "Final set") averages 293 tok/s against 259 with the live settings; best single runs 300-309. Added `STRATA_SCORES_PLAIN=1`; dropped `pool` (no clear gain) and the smaller VRAM reserve (too little memory left). The one difference between fixed runs is explained: the first prompt after a start is split between CPU and card by measured time. Nothing committed, nothing live.

**10:50:** measured at a fixed mix of work (`bench/mix.py`), the final set is at 292 tok/s, the live settings at 252. 300 is not reached. More experts on the card no longer help (growing index: level), 16-token copy windows help rewrites and edits only. Next levers: slow prose (208 tok/s, a third of the time) and the card's clocks (owner).

**10:57, open again:** whole-file rewrites sometimes lose a bracket in a copied comment (`colorsys.py`, "# g = y - (0.30"). Free runs: live settings 0 of 10, final set 2 of 12 (0 of 8 in the 8 against 8 test). Too few to call; settle it before going live. Rewrites with 16-token copy windows: 456 tok/s against 360 (2 pairs).

**11:50, bracket settled:** the new settings do not change the maths; `STRATA_HEAD_SCREEN` changes the window sizes and so which experts are swapped in, which moves the odds at sensitive spots both ways (README, "The lost bracket, settled"). No quality reason left against going live; the owner decides.

**12:35:** `STRATA_Q8_RV=1` gives -0.12 ms a round after all (README, end). Quality repeats: `lab-workers/q28.txt`, `q29.txt`. The routing published beside the experts (`STRATA_ROUTE_SPLIT=1`) now works with `STRATA_SH_MAIN`: copy `lab-workers/split`, test `q30.sh`.

**Goal met 2026-12-25: 304 tok/s average (8 runs), settings at the end of `7800xt/experiments/README.md`. Live since that evening.**

## Idle-time finder, 2026-12-25 night (`lab-workers/idle`, commit 862bb9f, `STRATA_PM4_TIMES`, `7800xt/bench/idle.py`, not merged)

Average round 15.53 ms = 14.40 work + 0.54 waiting for the CPU + 0.58 idle (tool cost 0.55 ms, included). 1,312 jobs a round. So gaps are small; the time is lost inside the jobs.

- [ ] **NEXT: hyper-connection "down" and "up"** (`gr_down_rv_kernel`, `gr_up_rf_kernel`): 2.15 ms a round for 356 MB = 166 GB/s, where a plain read of 2.23 MB takes about 6.4 us (they take 11.0 and 15.5). At most 1.1 ms a round. Fitting more blocks at once did not help (`STRATA_VGPR_CAP`), so look at the arithmetic and the wait for data.
- [x] `route_publish_plan_256x8`: `STRATA_ROUTE_FAST=15`, about 0.06 ms a round.
- [-] Waiting for the CPU's experts: 0.54 ms (estimated); held up by RAM speed (about 70 GB/s), reading ahead gave nothing.

Correction: "VRAM hits" in the timing line counts token-expert pairs, not different experts, so a limit worked out from 7.5 experts a token (410 tok/s) was too low.

## Research round, 13:30 (7 read-only agents; estimates unless marked measured)

**Register steps decide how many jobs run at once.** Registers are handed out in steps of 24 a wave32: at most 96 = 16 waves a SIMD, 120 = 12, 144 = 10. Check `.vgpr_count` before and after every kernel edit.

- [x] Register caps (`STRATA_VGPR_CAP`): bit-identical, no gain (+0.04 ms). Dropped.
- [x] `STRATA_Q8_RV=2`: -0.136 ms a round. In the lab.
- [x] Launcher `STRATA_PM4_REGS_FIRST=1`: -0.10 ms a round. In the lab as `pm4/libstrata_pm4.new.so`.
- [x] `STRATA_OVERLAP=27` and `STRATA_HOST_ZERO=0`: no gain. `STRATA_DF2_LOOKUP_SKIP=16`: drafting -0.07 ms, kept. Still open: `STRATA_OVERLAP=15` with `STRATA_OVERLAP_MB=6`.
- [x] Drafter's 4-bit matrices, `STRATA_DF2_RV4=7`: -0.15 ms a round. In the lab.
- [x] Q4_K gate/up with fewer instructions (`STRATA_GU_SUMS`): no gain on the current set. Dropped.
- [ ] **Swap thread**: `STRATA_ADAPT_QUICK=1` (shorter scan) did not shorten the wait (0.074 -> 0.072 ms); the time is elsewhere, probably the copies. Low priority.
- [x] Drafter jobs side by side (`STRATA_DF2_BESIDE=1`): bit-identical, -0.02 to -0.03 ms. In the lab.
- [x] Copy where the drafter is unsure (`STRATA_COPY_UNSURE`): no gain shown. Off.
- [x] `--lookup-chain=7`: +0.8 % tokens kept, about +2 tok/s. In the lab set.

Checked and not worth it: a second candidate, leftover guesses after a rejection, a calibrated cut-off (the 0.5 product is on the flat top), drafting before the check ends, weaker cache flushes, lossless weight compression. A drafter trained on accepted length is the only larger idea in the literature (needs a download and hours of training).

## Fix first: correctness

- [ ] **One token's probability swings between identical runs.** Request 3 of `bench/speed_rewrite.py`, position 2878, the " (" in a comment: normally about 100 %, once 17 %. Replies sometimes lose that bracket. Most likely cause: the timing of expert swaps decides whether an expert runs on the CPU or the card, and the two round differently. With swaps off, 5 of 5 runs were identical there; with swaps on, 6 runs gave 6 values, also with settings like the live engine's. Not proven for the 17 % run. Workers `steady` and `cpucheck` are testing it. Nothing goes live before that.

- [ ] **The saved config listens on the whole network without a key** (`"host": "0.0.0.0"`, also in the live copy). Owner must decide: only this PC (127.0.0.1), or a key.
- [ ] **Small earlier gains need a second look**: `step` corrects for window length with 2.0 ms a token, the runs say 1.34. Merged routing (`STRATA_ROUTE_PUB`) shows no clear gain with the right figure (3 pairs, -0.03 ms, range -0.35..+0.29). Use `bench/cmpruns.py`; repeat with 6 pairs.

- [ ] **Bugs from the reviews** (worker `fixes`; none shows up in the settings tested so far):
  - `STRATA_OVERLAP` bit 2 is unsafe when `STRATA_GDN_SPLIT` is 0 or above the token count (`verify.cpp:3528`).
  - `STRATA_HEAD_SCREEN=1` with `--prefill-head-alias` can read freed video memory (`generate.cpp:27717`).
  - The drafter's 2-bit copy (65 MiB) is missing from the memory plan (`dflash2.cpp:1035`).
  - 16-token rounds can end a reply up to 6 tokens early when the context is full (`generate.cpp:34735`).
  - The helper thread for `STRATA_PLE_AHEAD` is not waited for after an error (`verify.cpp:7027`).
- [ ] **`--spec=16` also gives the drafter 16-token windows, not 8** (`generate.cpp:6152`): the long-copy speeds were measured with that. Output is correct; repeat with `--spec=8` (worker `copy`).

## In progress

- [ ] **CPU rows copied beside the card's experts, card writes straight into the final buffer** (`STRATA_OVERLAP` bit 16): 0.3-0.4 ms. Built, not measured.
- [ ] **Host stops zeroing rows nobody reads** (`STRATA_HOST_ZERO=0`, `expert_source.cpp`): 0.1-0.2 ms. Built, not measured.

## Being built now (one Opus worker each, own copy in `Engine/lab-workers/`)

- [ ] **Publish the routing beside the card's experts** (worker `publish`): 0.2-0.3 ms.
- [ ] **Shared expert on the main queue with overlap marks** (worker `shared`): 0.1-0.2 ms, least certain.
- [ ] **Recurrence kernel without cross-wave barriers** (worker `recur`, `verify_kernels.cu:1470`): 0.06-0.09 ms.
- [ ] **State commit folded into the next step with stored deltas** (worker `recur`, `verify_kernels.cu:775`): 0.08-0.13 ms.
- [ ] **Shorter gap between rounds** (worker `gap`): commit after the draft 0.05-0.09 ms; sampler without its first wait 0.03-0.05; faster 4-bit kernels for the drafter 0.05-0.1; drafter context inside the checking pass 0.05-0.1.
- [ ] **Attention** (worker `attn`): several loads in flight in the value loop 0.1-0.2 ms; fused merge, gate and quantize 0.04-0.06; long chats 0.1-0.3 ms at 29K tokens.
- [ ] **CPU workers wait without spinning** (worker `pool`, `pool.cpp:73`): 0.15-0.3 ms.
- [ ] **Fewer command-buffer splits, no scratch memory** (worker `pm4`): up to 0.3 ms + 0.1 ms.
- [ ] **More copied guesses in ordinary work** (worker `copy`): gain unknown; rewrites already went from 341 to 441 tok/s.
- [ ] **Smarter expert swapping** (worker `swaprank`): 0-0.15 ms.
- [ ] **Are the CPU's results always right?** (worker `cpucheck`): looks for the cause of the unstable token.
- [ ] **Pack the dense matrices into one allocation** (worker `arena`, `STRATA_NATIVE_DENSE_ARENA=1`): frees about 580 MiB by calculation, about 290 more experts, about 0.3 ms.
- [ ] **Even expert groups, fewer empty blocks** (worker `groups`): 0.1-0.2 ms + up to 0.08 ms.
- [ ] **Activation sums once, weights loaded first** (worker `sums`): 0.15-0.3 ms + 0.1-0.2 ms.
- [ ] **Shorter wait for the first token** (worker `prompt`): maybe -200 ms at 2,300 new tokens.
- [ ] **Train the drafter further on our exact model** (stopped: small gain, long card time): the reader's guess is 0 to +4 % more kept tokens, not the 9 % needed. Cheap test first, without a download; stop if the hit rate on unseen text gains under 0.5 points. A full run would need the original drafter (about 0.79 GB, owner decides) and several hours of the card.
- [ ] **Index memory that grows with the chat** (worker `index`, `layer.cpp:1336`): 320 MiB are reserved at the start, a 16K chat needs 20. About 150 more experts, 0.15 ms in short chats.
- [ ] **Overlap marks must not lose memory fences; version check after ROCm updates** (worker `pm4`, `pm4.cpp:106` and `:194`): a possible source of stale data.
- [ ] **Safer server** (worker `serversafe`): cap and restrict local image files, origin check on `/tokenize`, limits on request size and queue.
- [ ] **Find more copies**: `STRATA_SUFFIX_V2=1` finds 98 % of long matches instead of 70-89 % (replay). A few % on rewrites, nothing on ordinary work (worker `copy`).
- [ ] **Cheaper gate/up loop** (worker `sums`): 24-bit multiplies, row pointers in scalar registers, one 16-byte load for the scales. About a third less arithmetic, but memory is the main limit: 0.1-0.3 ms.
- [ ] **Existing switch `STRATA_DF_PLE=1`**: 7 jobs instead of 64 after the n-gram lookup, about 0.08 ms. Needs only a test.
- [ ] **Upstream bug, drafter's top 16 can repeat a token** (Strata PR 11328, seen on RDNA 2; we have the same code, `dflash2.cu:67`). Test with their extended parity check.
- [ ] **Hyper-connection weights in 8 bit** (upstream issue 8345: worse reasoning on a 7900 XTX): compare quality with `STRATA_HC_Q8=0`.
- [ ] **Drafter checked against its reference code: no bug found** (read only). Open: store `fc.weight` and the selector projection as 8 bit instead of 4 (11 MiB, gain unknown, needs the original drafter file, 0.79 GB, owner decides); count context rows missing after a rewind with `STRATA_DF2_RING_STATS=1`.

## Being read now (one Opus reader each)

- Review of all lab changes for bugs; other engines and new papers; the small jobs nobody has looked at.
- Bug reviews by part: checking pass, kernels, launch library, drafter and serving. Drafter against its reference code.
- Machine code of the expert kernels; a model of one round; guessing experts ahead; very long chats; upstream changes.
- Tools: a noise-aware speed comparison, a one-command check before going live, a merge plan.

## Worth trying

- [ ] **Better 4-bit scales for the drafter's file** (`dflash2_pack.py:95`): 0 to +8 tok/s, no extra memory. Needs the original drafter file (download, owner decides).

- [ ] **Half-precision index keys for very long chats** (`qsa_select.cu:2664`): 0.28 ms at 256K tokens, can change which text is looked at. Trace a 200K chat first.

- [ ] **Checkpoints at message boundaries** (`STRATA_CACHE_MESSAGE_BOUNDARY=1`): about 0.2 s per 1,000 tokens when an earlier message is edited, about 120 MB RAM each.
- [ ] **Smaller first block for the chat memory** (`STRATA_KV_GROW_INIT`): up to 150 MiB, helps short chats only.

- [ ] **Experts do not come back after a very long chat** (`generate.cpp:15699`): after a 256K chat about 1,226 slots stay lost until a restart, roughly 1.2 ms a round. Restarting the engine (6-7 s) fixes it.
- [ ] **Engine exits instead of refusing** when the cache opened very small (below about 3,350 slots) and a chat grows towards 256K (`generate.cpp:27784`, `:28998`, `:34929`).

## Owner must decide

- [ ] **Memory overclock and undervolt**: steps in `7800xt/tuning/README.md`, not run.
- [ ] **Close other programs that use the card** (gnome-shell 388 MiB, Claude desktop 132 MiB): up to about 0.28 ms.
- [ ] **CPU power cap**: 50 W, set on purpose because the CPU was unstable. More would give maybe 2 %, but may bring crashes or wrong results. Not recommended before `cpucheck` has reported.
- [ ] **Card power limit 236 -> 244 W**: perhaps 0.5-1 %.
- [x] **Put the lab changes into the live engine**: done 2026-12-25 (304 tok/s set) and 2026-12-26 (waiting times).

## Not worth it (checked)

- Trees or second candidates in drafting: a second candidate is right too rarely to pay for its row.
- Faster CPU maths or more threads: the CPU experts are near the memory's limit.
- Cache flushes between jobs: only 1,202 of about 681,600 jobs ask for the expensive kind.
- The exact stage of the output head: under 0.05 ms left.
- A different draft cut-off: flat from 0.25 to 0.6.
- 6-bit and 5-bit dense matrices: the drafter is accepted less, speed level.
- The whole vocabulary for the drafter: level.
- Recurrence: stored deltas in a separate commit, swapping in the window's final state, 16-bit state (rounding builds up), the convolution (under 0.3 MB a layer).
- Huge pages, thread pinning, PCIe and RAM settings: already right.
- Whole-program compiler tricks for the host code: about 0.05 ms at most.
- Starting the next check before the drafts are known: saves 0.08 ms, costs about 0.95 ms per extra row.
- Attention: projections, top-k in short chats, key/value append.
- Bigger prompt chunks, `--short-read`, `--prompt-cache-root`, start-up time (6-7 s, once), Python's work per token.
- Trimming expert blobs (no padding in them), 8-token expert blocks, matrix instructions for experts (built for 16 tokens, the average is 1.85).
- A memory reserve below 160 MiB: too little is really free then.
- **Rejection sampling for the drafter** (measured by worker `reject`, 4,796 rows): +0.1 % kept tokens, needed 3 %. The drafter is over 95 % sure in three quarters of rows, where both rules keep the same.
- **Guessing experts ahead and copying them to the card** (replay of one trace): at best 0.24 ms before costs; 77 % of the copies would be wasted and they slow the CPU experts. The drafted tokens as a hint were not tested (no token ids in the trace).
- From papers (2026): drafting while checking (slows the check), block verification, drafting again from rejected tokens (only about one a round here), cached-expert drafting.
- **Faster CPU kernels** (read, not measured): close to the RAM limit already; only fewer CPU experts would help.
