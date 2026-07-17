"""Statistical analysis over exported long-format tables (project map 13).

Pure-stdlib (math/random/statistics) so it stays in the core dependency set
(AGENTS.md: no heavy deps in core; numpy/scipy remain optional). Operates on the
rows produced by qeval.exports.long_format — keyed by condition_id/pairing_id —
to produce paired deltas, bootstrap confidence intervals, McNemar tests for
binary success, effect sizes, and multiple-comparison correction.
"""
