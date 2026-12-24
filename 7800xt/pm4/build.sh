#!/bin/sh
# Builds the opt-in launch library.  Use: HSA_TOOLS_LIB=<this folder>/libstrata_pm4.so in the engine's environment.
cd "$(dirname "$0")" && g++ -O2 -std=c++17 -fPIC -shared -Wall -DAMD_INTERNAL_BUILD -I/opt/rocm/include -I/opt/rocm/include/hsa pm4.cpp -o libstrata_pm4.so
