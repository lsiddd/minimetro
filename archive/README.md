# Archived experimental runtime

The complete pre-refactor implementation, tests and protocols are preserved at
`archive/pre-refactor-20261101` (commit `c56a181ed18d3224d562e5df8558a8ffea7ddee6`).
Use a separate checkout of that tag to reproduce legacy, hybrid, PQN, joint-actor
and one-option experiments. Their checkpoints are not accepted by the current
schema-2 PPO runtime. Existing run artifacts are never migrated in place.
