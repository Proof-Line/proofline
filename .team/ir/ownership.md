# Physical IR team (2026-12-27)
- Owner /root/ir: native domain model + schemas, physical revision, resolver completeness, C++ tests and service/bridge registrations.
- Contributor /root/ir/wire: pybind C++ adapter for normalized IR documents, wire diagnostics and wire tests in tests/hardware/test_constraint_wire.py. Own cpp/python/resources/constraint_wire.hpp only for production code.

## AutoOpt physical target boundary · 2026-12-27

/root/ir owns [CLI](../../proofline/commands/verbs/autoopt.py) and
[MCP](../../proofline/commands/mcp/autoopt.py) bindings for fresh plan,
initialization and mutation. /root and /root/schedule own the compiler's
mutation and session policies. Keep omitted floor_us as None across both
adapters: only the SDK can bind a partial config to an admissible row and
know whether to use its geometry or the non-row configuration default.

[Cross-frontend reproduction](../../tests/commands/test_autoopt_constraints.py)
on CPython 3.13.15, D18 integration, from a fresh worker directory:
4×16,384 BF16 RMSNorm with a [1 TB/s H100 projection](../../examples/physical_rows/low-bandwidth.toml)
selected ten shards and 160 bytes of FP32 statistics. Synthetic
nondeterminism evidence and then a low wave-efficiency hint changed
ownership 10→1→10; the two diagnostic launch floors were 2.0 and 6.554 µs
respectively (model estimates, independent of GPU measurements). Reopening
through the other frontend after deleting the client image and switching
worker defaults to V100 and one split retained the original revision on
status, proposals and worker trials and generated new split candidates.
