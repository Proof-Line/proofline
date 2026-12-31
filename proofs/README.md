# Proofline Formal Verification Artifacts

This directory separates **executable, CI-enforced trusted kernels** from offline analytical proofs:

| Path | Role | CI & Runtime Enforcement |
| --- | --- | --- |
| `proofs/tcb/` (`DagTcb.lean`, `DagTcbCli.lean`, `CheckAxioms.lean`) | **Executable Minimal TCB** (`proofline-tcb`) | Built on Linux/macOS/Windows in CI, `#print axioms` audited (standard Lean core axioms only, zero `sorry`), invoked live over framed IPC by Python & C++23 |
| `proofs/ProofCarryingChecker.lean` | Live performance-certificate cross-verifier | Invoked by `proofline.graph.certificates.verify_certificate_lean` and `tests/test_proof_carrying_certs.py` |
| `proofs/OperationalBounds.lean` | Top-level operational roofline model reference | Linked from `README.md` / `README.zh-CN.md` |
| `../docs/formal_archive/` | Offline analytical Lean 4 references (22 files) | Preserved as mathematical documentation; not executed on the runtime path |
