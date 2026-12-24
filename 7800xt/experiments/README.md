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

Repeat runs differ by about 5%, so none of these is a clear loss either.
