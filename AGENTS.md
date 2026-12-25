# NanoGPT speedrun research archive

- The independent public repository is x4ahmed/nanogpt-speedrun. The original fork and its PR branches stay separate.
- On 2026-12-26 main recorded the histories of 66 original branches (2,798 commits). Its training files match experiment/vocab-prune at 1484c89. Each experiment keeps its own code and original commit IDs.
- The upstream README is preserved as README.upstream.md. Keep the upstream license and attribution.
- Rebuild the README figures from a full clone with python docs/figures/figures.py. The 45 recorded runs come from PR #403 at 8cc2da9 and PR #418 at 6048240. Compare each change with its own interleaved record 92 runs.
- Keep experiment branches independent. Do not rewrite original history, force-push, or move baseline branches. No cluster access. Keep the separate speed-run checkout for ongoing research.
- Recovered rtx-local-v1 at 02de073 from the original local reflog on 2026-12-26. Its 14 commits from August 29-30 are archived on main with the original code kept on its own branch.
