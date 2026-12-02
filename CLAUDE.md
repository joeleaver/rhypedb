# rhypedb: working notes for agents

## CI and batched merges

Every pull request used to run the full test matrix (Linux suite, plus the
Windows and macOS embedder legs). Several small PRs in flight then meant one
full run each, plus another round each time a sibling merged and master moved.
Most of the time went to waiting on CI rather than doing the work. Now the slow
jobs run once per **batch**.

### The model

| | Component PR (any head branch) | Batch PR (head branch `batch/…`) |
|---|---|---|
| `clippy (linux)` (workspace + `onnx-dynamic`) | run | run |
| `typescript client` | run | run |
| `no-crash-fuzz-in-prod` (ship-guard) | run | run |
| `test (linux)` (workspace, crash-fuzz, `onnx-dynamic`) | skipped | run |
| `test (windows-latest / macos-latest, embedder crates)` | skipped | run |

A push to `master` and a manual dispatch (`gh workflow run ci --ref <branch>`)
run everything. The slow jobs are skipped by a job-level `if` on
`github.head_ref`, never by a trigger filter. A skipped job reports as skipped;
a filtered-out check never reports at all, which looks the same as "not
started yet".

### Authoring a component PR

1. Before pushing, run the tests of every crate you changed and of the crates
   that depend on it (`cargo test -p <crate>`), plus clippy with
   `cargo +1.98.1`. CI no longer runs your tests: this local run is the
   per-PR test gate. Run cargo under the memory cap:
   `systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 cargo … -j 8`.
   Never use `--all-features`, because the embedding models are huge.
2. Open the PR to `master` and get the independent review. Fix the blockers.
3. When the fast checks are green and no blockers are open, the PR is
   **ready to batch**. Green checks on a component PR do not mean its tests
   ran: `test (…)` shows as *skipped*. Never merge a component PR directly
   (master has no branch protection to stop you); it reaches master only
   through a batch. Its author does not merge it and does not wait for a
   full run. Report the PR as ready to the session that coordinates the work.
   Don't push to it after that, unless asked (see "A red batch").

### The batch procedure (the coordinating session)

1. Make the batch branch from the current `master`, named `batch/YYYY-MM-DD-N`:

   ```bash
   git fetch origin
   git switch -c batch/2026-12-02-1 origin/master
   ```

   The `batch/` prefix is what turns the full suite on. (The `+` in the fetch
   below overwrites a `pr-N` left from an earlier batch, so a force-pushed PR
   is never merged at its old head.)
2. Merge each ready PR's head into it, one merge commit per PR:

   ```bash
   set -e
   for pr in 76 77 78; do
     git fetch origin "+pull/$pr/head:pr-$pr"
     git merge --no-ff "pr-$pr" -m "Merge #$pr into batch"
   done
   ```

   Resolve conflicts once, here, in the merge that meets them. Then run
   `cargo +1.98.1 clippy --workspace --all-targets` and the tests of the crates
   where PRs overlap, before pushing.
3. Push and open one PR titled `batch: …`. List the PRs it carries with one
   `Refs #N` line each, not `Fixes`: each component PR closes its own issues.
4. Watch it with `gh event listen`. When it is green, confirm in the
   `test (linux)` log that the suite really ran. Then merge it with a **merge
   commit** (`gh pr merge <batch> --merge --delete-branch --match-head-commit <sha>`),
   never squash or rebase. The component PRs' head commits are then in
   `master`, so GitHub marks each one merged. Check that each issue the batch
   fixes is closed. Close any that isn't, with a comment naming the batch PR.
   Delete the local `pr-N` branches.

A component PR pushed to after it was batched is no longer the commit in the
batch: drop it from the batch or rebuild the batch.

### A red batch

A red batch blocks everything behind it, so it is the top priority. Find the
PR that broke it, from the failing test's area or by bisecting the batch's
merge commits. Then do one of two things:
- fix it on that PR's branch and rebuild the batch, or
- drop that PR, rebuild the batch without it, and send it back to its author.

Never merge a batch with a red or missing check.

### Trigger traps

- **A PR that conflicts with its base gets no run of any workflow**: GitHub has
  no merge commit to run on. Check
  `gh pr view N --json mergeable,mergeStateStatus`.
- **Re-running a run does not move it to a newer `master`.** Push to the branch
  to test against the current base.
- **"No checks" is never a pass.** Confirm a run exists for the PR's head commit.
- **Retargeting a stacked PR to `master`** fires only `edited`, which `ci.yml`
  does not list, so its fast checks keep the old base's results. That is
  acceptable here: a component PR's checks are advisory, and the batch PR,
  which is always opened against `master`, runs everything again. Never open a
  batch PR against another branch and then retarget it.
