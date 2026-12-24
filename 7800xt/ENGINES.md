# Other engines, and what we can use

Surveyed 2026-12-24 from each project's own documents. Speeds are their claims on their hardware, not ours, and do not compare directly.

| Engine | Runs on | What makes it fast | For us |
| --- | --- | --- | --- |
| [Strata](https://github.com/Niko1221/Strata) | NVIDIA, AMD, Intel, Mac | Hot experts in VRAM, the rest on the CPU at the same time; decode as one captured GPU graph; drafting | Our base |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) (MIT) | NVIDIA, AMD, Mac | Strata relative with its own Qwen4 engine; DMTP drafter, draft screening, tree drafts | **Port DMTP**: its HIP code is the closest to ours |
| [Basalt](https://github.com/jesdga95/basalt) | NVIDIA Blackwell only | 4-bit NVFP4 maths in hardware, kernels for one GPU family, DFlash2 with a small draft vocabulary | The card feature does not exist on RDNA3; we already use a draft vocabulary |
| [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) | Vulkan, AMD first | Expert cache re-ranked per chat, CPU and GPU together, DFlash2 "Turbo" | Same ideas as ours. Its 195 tok/s for the RX 7800 XT equals its RTX 3050 result scaled by memory bandwidth |
| [Colibri](https://github.com/JustVugg/colibri) | CUDA, Vulkan, CPU | Experts tiered over VRAM, RAM and NVMe, for models larger than RAM | Its tiers matter for later, larger models. 61-65 tok/s with Vulkan on this model file |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Nearly everything | Broad support, GGUF, many drafters | The format; general kernels are slower on this model |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | CPU, CUDA | Repacked CPU weights, better quants | CPU repacking, to compare with our CPU experts |
| [Infernix](https://github.com/Wallawalla47/Infernix) | NVIDIA | Draft length chosen each round from calibrated odds and measured cost; DSpine2 | The rule (Strata's `STRATA_SPEC_COST` is similar), and honest DSpine2 numbers |
| [NInfer](https://github.com/Neroued/ninfer) | NVIDIA | One model per engine, CUDA graphs, adaptive DFlash2 | Nothing new for one user on AMD |
| [KVMem](https://github.com/kvmem/kvmem) | On top of other engines | Old context in RAM, only useful parts in VRAM, which frees VRAM for experts | Later, for very long chats |
| [nefon](https://github.com/catonooka/nefon) (MIT) | RTX 3090+, RX 7900 XTX | EXL3 4-bit, tree drafts; 266 tok/s on a 7900 XTX with the whole model in VRAM | Needs 24 GB; its HIP kernels are worth reading |
| [hipfire](https://github.com/warpfront/hipfire) | AMD only | RDNA-only kernels, matrix cores for checking drafts | Its gfx1100 checking kernels; look at the licence before using code |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | NVIDIA, AMD | EXL3 quants: better quality per bit | A smaller file at Q4 quality would put more experts in VRAM |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | CPU + GPU | AMX / AVX-512 CPU experts | Our i5-14600KF has neither |
| [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) | CPU + GPU | Hot neurons on the GPU | Our expert cache does this per expert |
| [Splash](https://github.com/incoai/splash) | Apple | DFlash2 with Metal kernels, SSD prefix cache | Prefix cache on SSD, later |
| [B-Line](https://github.com/nxtlvlyt/b-line) | Intel Arc | DBlaze drafters | We use its drafter |
| [Kyojin](https://github.com/Yamz-Labs/kyojin) | Strix Halo, NVIDIA, Mac | AMD kernels, a gate on draft depth | Other models only |
| [SGLang](https://github.com/sgl-project/sglang) | Servers | Many users at once; first home of new drafters | Reference code for DMTP and DSpine2 |

## Drafters for Qwen4-35B-A3B

Tokens kept per step, from [Tencent's table](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) (their own test, so read it with care):

| Drafter | Overall | Tool calls | Code editing | Our engine |
| --- | ---: | ---: | ---: | --- |
| Built-in MTP | 2.50 | 2.69 | 2.66 | yes |
| DFlash2 (RadixArk) | 3.07 | 3.18 | 3.41 | yes |
| DBlaze-FT (DFlash2 retrained) | not in the table | | | yes, in use |
| DMTP | 3.55 | 4.31 | 4.30 | needs a port from PolyStrata |
| DSpine2 | 4.02 | 4.73 | 4.82 | needs a new port |

Infernix measured DSpine2's drafting at 1.22 ms against 0.45 ms. With experts in RAM, as here, it was 6-14% slower on short prompts and 7-14% faster on long ones.

## Ideas from the NVIDIA engines

Read from their documents, not run. The percentages are theirs unless marked as ours.

| Idea | From | On the RX 7800 XT |
| --- | --- | --- |
| Swap experts more often | Strata's NVIDIA defaults | In use: 4.5% less step time (ours) |
| Pick the expert to drop by use count divided by age, with counts halved over time (LFRU) | Infernix | Doable. About 10% fewer misses than LRU in their replay; our tier uses another rule already |
| DMTP drafter | PolyStrata, Basalt | Doable, next candidate |
| Check several draft branches at once | Infernix, nefon | Doable; Infernix saw no gain with this kind of drafter |
| Load the next layer's experts early | Infernix | Skip: 15 to 30% slower for them in the better of two versions |
| 4-bit NVFP4 maths | Basalt | No, needs NVIDIA hardware |
| 3-bit STQ file with every expert in VRAM | Basalt | Fits 16 GB, but quality loss is higher (KLD 0.112 against 0.072 for their 4-bit pack) |
