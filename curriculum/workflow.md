# Learning workflow

## Ownership

The learner owns the repository, including notes, scratch work, code, tests, configuration and main. The tutor maintains only curriculum/ and proposes changes through pull requests. The tutor must not modify learner files or working bookmarks, directly update main, or merge its own PRs. The learner approves curriculum changes by merging them. No exercise solutions belong in tutor material. Discuss substantial scope changes before applying them.

## Cycle

1. Tutor prepares the next section guide, exercises and references, updates progress where appropriate, and opens a curriculum-only PR based on current main.
2. Learner reviews and merges the PR. Learner starts a section bookmark.
3. Learner studies independently, writes Typst notes and implementations, and publishes intermediate changes as useful.
4. Tutor reviews the explicit remote branch or commit in chat, provides hints and feedback, and assesses completion against the guide.
5. Learner consolidates the completed work into main; tutor proposes the progress update and next section in a new PR.

## Jujutsu commands

Examples assume a colocated Git repository with remote origin, tracked main, and no concurrent edits to the example bookmarks. Inspect jj log and jj bookmark list before moving references. If starting from an existing Git checkout, initialize once with:

```sh
jj git init --colocate
jj git fetch
```

After merging the curriculum PR on GitHub, fetch and start from the updated main (check that local main agrees with main@origin; if it does not, inspect divergence before proceeding).

```sh
jj git fetch
jj new main
jj describe -m "Section 3: Automatic differentiation and tensors"
jj bookmark create section-03 -r @
```

Save your files and publish. jj snapshots the working copy and rewrites the current change when it changes.

```sh
jj git push -b section-03 --allow-new
# Subsequent pushes:
jj git push -b section-03
```

A bookmark pointing at a rewritten change follows it locally; pushing replaces the remote tip with a lease check. This is appropriate for a single-author working branch, not for shared history. To retain multiple commits instead:

```sh
jj new
jj describe -m "Additional exercise"
# Do work, then:
jj bookmark set section-03 -r @
jj git push -b section-03
```

This is a fast-forward if the previous published tip has not been rewritten. Specify the bookmark explicitly; do not depend on automatic bookmark selection. When requesting review, give the branch and relevant paths, or a commit SHA for an exact snapshot. The tutor should fetch file contents by ref, rather than assume search indexing is current.

## Integrating curriculum changes during a section

Prefer merging curriculum updates between sections. If main advances mid-section, first fetch and inspect the graph; rebase the section stack onto main if desired. For a simple linear section stack whose first change is immediately after the old main, use its change ID (not its moving commit SHA):

```sh
jj git fetch
jj rebase -s FIRST_SECTION_CHANGE_ID -d main
jj log
jj git push -b section-03
```

Replace FIRST_SECTION_CHANGE_ID with the actual ID; inspect conflicts and remote changes rather than blindly forcing a push. Published section changes may need explicit mutability configuration if the local immutable-head policy includes them. Never override immutability for main just to revise learner work.

## Completing a section

If there is one section change, verify it directly descends from current main. If there are multiple linear section changes, optionally combine them using jj squash (inspect the stack first; squash only section changes, never main). For example, when the working change is the final section change and its parent is another section change, jj squash moves its contents into that parent. Repeat only until the desired boundary, inspecting jj log each time. Reposition the section bookmark to the resulting completed change if needed.

```sh
jj git fetch
jj log
# Assuming the completed change is section-03 and main is its parent:
jj bookmark set main -r section-03
jj git push -b main
jj new main
# Optional cleanup after main is verified:
jj bookmark delete section-03
jj git push -b section-03
```

Alternatively open and merge a learner PR using GitHub squash merge; fetch afterward and start from updated main. Do not also advance main locally to the old unsquashed branch. If main moved since the section began, rebase or use the PR workflow rather than overwrite main. Never force-push main.

## Tutor PR branches

Use a fresh branch such as curriculum/section-04 from latest main for each update, touching curriculum/ only. This avoids maintaining a stale persistent branch after squash merges. The PR describes pedagogical changes and any assumptions. The tutor verifies changed paths before completion; the learner merges and may delete the branch.

## Local tooling and recovery

Keep the existing repository layout and Typst notes; use tinymist preview on the relevant top-level notes file. Run Python scripts with uv run path/to/script.py and tests with uv run pytest where applicable. Native experiments may use their own build tools. No requirement to polish throwaway research scripts beyond correctness and reproducibility.

If chat context is lost, a new tutor reads plan.md, teaching.md, workflow.md, progress.md, the current guide and relevant learner files at the named revision. The learner need not reconstruct prior conversations. Progress belongs to the tutor; learner notes are not rewritten or duplicated into curriculum.
