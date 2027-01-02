# Proofline Agent Skill (Agent-First 2-Command Kernel Workflow)

Drop this skill into any coding agent (`Claude Code`, `Codex`, `Gemini CLI`, `Cursor`, `pi`) so it uses Proofline as a **0-GPU synthesis + verification copilot** with compact JSON (`<= 250 tokens` per call).

## Rules

1. **Always try 0-LLM drop-in synthesis first** before writing Triton from scratch:
   ```bash
   python -m proofline.synthesis.cli ref.py --out candidate.py --gpu rtx5090
   ```
   - `verdict == "SYNTHESIZED_READY"`: `candidate.py` is a **zero-dependency drop-in** (auto CPU fallback + `PROOFLINE_CHECK=1` shadow parity) already verified on pure CPU (`TRITON_INTERPRET=1`) and `ptxas -v`. Stop here if GPU latency is already near the HBM/TC floor; otherwise refine starting from `candidate.py`.
   - `verdict == "OUT_OF_SCOPE_USE_AGENT"`: the JSON includes `physics_card` (`env` + mined `contracts`). Write a Triton kernel and go to Step 2.

2. **Never submit or benchmark an unverified Triton kernel on GPU**. After every edit to `candidate.py`, run the pure-CPU judge (zero `--inputs` required — shapes & edge cases are auto-inferred from `ref.py`):
   ```bash
   python -m proofline.hardware.triton_judge candidate.py --ref ref.py --gpu rtx5090
   ```
   - Exit `0` (`verdict == "READY_FOR_GPU"`): safe to benchmark on GPU. Check `ptx[*].spills == 0` and `occ_pct` before burning GPU cycles.
   - Exit `1` (`verdict == "BLOCK_FIX_FIRST"`): fix every item in `blockers` (`Z3-UNMASKED-TILE-MEMOP`, `TRITON-SSA-PTR-DIVERGENCE`, `CUDA-GRAPH-RAW-PTR-TRAP`, `PROPERTY_VIOLATION`, `TRITON_COMPILE_ERROR`) and re-run `triton_judge`.
   - Add `--prescreen` to run 0-GPU `ptxas -v` Lean Pareto pruning over `(num_warps, num_stages)`.

3. **Regime-Aware Backend Escalation (Triton -> `@gluon.jit` -> CUDA C++ / CuTe)**:
   - Default `--regime dev` stays on Triton (zero C++ build debt).
   - Pass `--regime local-serve` (sub-50 us decode/micro-kernels) or `--regime pretrain --measured-ms X --floor-ms Y --step-share-pct P` to `triton_judge`:
     - If `escalate.rec == false` (e.g., memory-bound op already near HBM floor or `<5%` step share), **stay in Triton**.
     - If `escalate.rec == true`, replace **ONLY `escalate.kernel`** (keeping sibling Triton stages as per-stage oracle), audit with 0-GPU `cuda_judge` before touching GPU:
       ```bash
       python -m proofline.hardware.cuda_judge hot_kernel.cu --gpu rtx5090
       ```
     - Keep the descended kernel **ONLY** if isolated hidden boundary checks pass AND P0-locked paired 95% CI low `>= escalate.min_keep` (`1.05x` pretrain / `1.10x` local-serve / `1.15x` dev); otherwise roll back to Triton.

4. **Need a physics brief without writing code yet?**
   ```bash
   python -m proofline.hardware.triton_judge --brief --ref ref.py --gpu rtx5090
   ```

5. **Human terminal output (optional add-on)**: append `--human` to any command for a 6-line terminal summary card, or `--full` for verbose JSON.

## Compact Agent Protocol Schema

- `synthesis.cli`: `{ok, verdict, family, fn, gpu, out, sched, pruned, ptx, cpu_verified, props_verified, dropin, next_action, ms}`
- `triton_judge`: `{ok, verdict, gpu, fn, inputs, blockers, warnings, ptx, props_verified, next_action, ms}`

## Drop-In Runtime Guarantees

- Copy `candidate.py` anywhere — it has **zero `proofline` import dependency**.
- On CPU (when `TRITON_INTERPRET` is unset), it falls back cleanly to the embedded exact PyTorch reference.
- Set `PROOFLINE_CHECK=1` in CI/staging to shadow-verify Triton outputs against the embedded reference (zero overhead when unset).
