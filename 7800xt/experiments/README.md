# Experiments that did not help

`no-gain.patch` applies to this tree (`git apply`). RX 7800 XT, mixed test, average tokens per second.

| Idea | Switch | Result |
| --- | --- | --- |
| Look up the n-gram table during layer 0's experts, and batch the state rollback | `STRATA_PLE_AHEAD=1`, `STRATA_GDN_COMMIT_LAYERS=1` | 161.9 against 162.2 |
| Drafter and model share their random draws | `STRATA_DF2_COUPLED=1` with `STRATA_SPEC_GUMBEL=1` | 157 against 161 |
| Split-load Q4 kernel (on in the patch) | `STRATA_Q4_SPLIT=0` turns it off | no gain |
| Asynchronous expert cache updates (already in Strata) | `--adapt-async 1` | 162.5 against 165.8 |

Repeat runs differ by about 5%, so none of these is a clear loss either.
