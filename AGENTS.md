# Kokkos TPU Backend Rules
- Runtime: Google Colab TPU VM. Build in `/content/kokkos/build` using Ninja and `ccache` (`-DCMAKE_CXX_COMPILER_LAUNCHER=ccache`). Never compile inside `/content/drive`.
- Standard: C++20 (`-DCMAKE_CXX_STANDARD=20`). Keep TPU backend code isolated in `core/src/TPU/` behind `-DKokkos_ENABLE_TPU=ON`.
- Memory: Read `.agents/memory/ARCHITECTURE_LOG.md` at session start and update it before ending.
- Plans: When a plan and the source code differ, treat the source code as the ground truth for what the system currently does, and reconcile the discrepancy before moving forward. Update the plan and report why the plan needs to be modified.
- Git: After committing changes, push them to the remote.
