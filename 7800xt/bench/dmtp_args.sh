#!/bin/bash
# Prints the speed_agent.py / speed_mixed.py / quality.py settings that swap DBlaze for DMTP:  python3 speed_agent.py "dmtp:$(./dmtp_args.sh)"
M="${MODELS:-$(cd "$(dirname "$0")/../../../.." && pwd)/models}"
echo "--draft=auto,--draft-fallback=mtp,--draft-rule=df2,--mtp=$M/qwen4-35b-a3b/mtp-rt-blk40,--draft-model=$M/qwen4-dmtp"
