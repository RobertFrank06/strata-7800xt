# Idle-time finder

The launcher (`../pm4/pm4.cpp`) stamps the card's clock before and after every job; `idle.py` reports where the card does nothing or little.

```sh
g++ -O2 -std=c++17 -fPIC -shared -Wall -pthread -DAMD_INTERNAL_BUILD -I/opt/rocm/include -I/opt/rocm/include/hsa ../pm4/pm4.cpp -o ../pm4/libstrata_pm4.times.so
python3 speed_agent.py "t:<settings>,HSA_TOOLS_LIB=<...>/7800xt/pm4/libstrata_pm4.times.so,STRATA_PM4_TIMES=<...>/7800xt/bench/out/on.times"
python3 idle.py out/on.times.<pid> --log out/t.engine.log --csv out/idle-rounds.csv > out/idle-report.txt
```

- `STRATA_PM4_TIMES` unset: nothing is added. Set: 8 MB or so per 100,000 jobs on disk (`<file>.<pid>` and `.kern`), 64 MB of pinned host memory, `STRATA_PM4_TIMES_MAX` records (4,194,304).
- `idle.py --timeline N` prints round N job by job. `--anchor REGEX` picks the kernel that starts a round, `--wait REGEX` the kernels that wait for the CPU (default `wait`), `--pause MS` what counts as a pause between requests.

What the numbers mean:

- A job's time runs from the card reading its launch to the last wave finishing. Launch ramp and tail are inside it; the gaps are only the time with no job in flight.
- A job started beside another one is stamped as finished only once all jobs before it are. Where that hides its own end, the median of that kernel stands in.
- Jobs that stay AQL packets get a small stamping packet before and after them; their times include some packet processing.
- "Waves" are those launched. A long job with many waves can still run with few at its end; that is not seen.
- Not seen at all: copies on the SDMA engines, and whether job B needs job A's result (the merge and overlap figures are upper bounds).
