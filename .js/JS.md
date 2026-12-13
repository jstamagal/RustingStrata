# This checkout is upstream plus a local carry

`upstream` is github.com/RustingStudio/RustingStrata; `origin` is the owner's fork, github.com/jstamagal/RustingStrata.
`main` here is `upstream/main` plus a short stack of local commits, the carry. `git log --oneline upstream/main..main`
lists it. `main` pulls from `upstream` and pushes to `origin`. The owner pulls upstream often, so the carry must rebase
cleanly every time.

## Pulling upstream

Run `rustingstrata-sync` (`~/.local/bin`, a link to `.git/sync-upstream`, which `scripts/sync-upstream` copies itself
to). It fetches, rebases `main` onto `upstream/main`, regenerates any conflicted `src/vulkan/spv/*.spv` from the merged
shaders, replays known conflict resolutions (git rerere), builds release, checks the SPIR-V is fresh, and
force-pushes (with lease) `main` to the fork, since the rebase rewrote it. Never `git pull` with a merge: the carry must stay a stack on top of upstream.

If it stops on a real conflict: resolve the files it names, `git add` them, rerun `rustingstrata-sync`. rerere
remembers the resolution, so the next sync replays it. When upstream has taken a carry commit's change, drop the
carry commit (`git rebase --skip` at that step) instead of resolving it.

## Writing carry commits

- Prefer new files to edits of upstream files: a new shader (`attn_prefill_tile8.comp` beside
  `attn_prefill_tile.comp`), a new submodule (`src/cpu_worker/calm.rs`), and a one-line hook in the upstream file.
  Every upstream line touched is a future conflict.
- Never edit a committed `.spv` by hand; run `tools/gen_spirv.sh src/vulkan/spv`.
- No reformatting or drive-by fixes of upstream code in a carry commit.
- One carry commit per change, with the measurement that justifies it in the message, so a later sync can drop it
  when upstream catches up.
- Commit as John Stamagal <jstamagal@gmail.com>.

## The carry now

- HIP: split model parts run on their owning devices (`--device 0,1 --split ...` on the two V620s), and its test.
- Vulkan: `attn_prefill_tile8`, the RDNA2 fork's (kiran-plasma-ai) prefill attention, 1.7-1.9x at 16K-32K on gfx1030.
- cpu_worker: on Vulkan the expert worker waits alone and naps instead of spinning the pool (`STRATA_WORKER_SPIN=1`
  restores the spin).
- This file and `scripts/sync-upstream`.

Left out of the RDNA2 fork on purpose: its prompt-cache writer (drops states when busy, loses them at exit), the
non-coop gemmi single buffer (no gain measured), the bigger attention slice budget (risks the amdgpu 10 s reset),
the control-vector steering, the semgrep/spock CI, and its older copy of upstream PR #353.

GPUs on yoda are shared with the owner's live model server and other agents: check `gpufree` and do not use a card
another process holds.
