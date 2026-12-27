# Physical launch selection, 2026-12-27

* /root/launch: emitter-facing resource fit and common native launch contract. Owns static graph, diagnostic, and generated code updates.
* /root/launch/live: C++ Engine, native binding, live specialization and tests; consumes common launch contract, coordinates /root/schedule directly.
* /root/launch/journey: static compiler acceptance test author and independent validation of generated artifacts.
