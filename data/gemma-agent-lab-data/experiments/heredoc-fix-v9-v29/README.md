# Heredoc prompt v9: official v29 smoke traces

This directory contains the five raw inference traces behind the smoke-test
results reported for `heredoc-fix-v9` in
[`gemma-agent-lab` PR #20](https://github.com/jwj1342/gemma-agent-lab/pull/20).

The runs used the `official-v29-2026-10-08` wheelhouse environment and Kaggle
dataset version 29. The candidate configuration was introduced in PR #20; the
competition submission archive recorded there has SHA-256 prefix `6b0a37e8`.

| Trace | Kaggle kernel | Task | Status | Runtime | Outcome | SHA-256 |
| --- | --- | --- | --- | ---: | --- | --- |
| `traces/rich_3278-a.json` | `losttrace/gemma4-heredoc-v9-3278` | `rich_3278` | COMPLETE | 204.1 s | Resolved; 23 tests passed | `95bcdd6e282cec0c4afb342fc0a3474b46c3b9adf0ba2f611553c2fb5b77fb6b` |
| `traces/rich_3278-b.json` | `losttrace/gemma4-heredoc-v9b-3278` | `rich_3278` | ERROR | 241.0 s | Timed out; not resolved | `8b0d95680d8923d9fca34b67e950f34f62180f32a13226bf89ee041746481ae6` |
| `traces/rich_3278-c.json` | `losttrace/gemma4-heredoc-v9c-3278` | `rich_3278` | ERROR | 241.4 s | Timed out; not resolved | `767b46134900e6da91a0e907edde79f5509ddaedb5574b86871b743634033838` |
| `traces/rich_3894.json` | `losttrace/gemma4-heredoc-v9-r3894` | `rich_3894` | COMPLETE | 139.2 s | Resolved | `61ddf8e77571f223497f85d96d38f504cee9fc5459fe3c656663733e124bf93a` |
| `traces/rich_2943.json` | `losttrace/gemma4-heredoc-v9-r2943` | `rich_2943` | COMPLETE | 138.5 s | Resolved; 27 tests passed | `8dbd9618bc92300364256e61220530bc59654f28e3caf597816847a65f1cbd4e` |

These files are published for team verification of the reported transport
counts and run outcomes. They are team-only Competition Data derivatives; do
not redistribute them outside the private repository.
