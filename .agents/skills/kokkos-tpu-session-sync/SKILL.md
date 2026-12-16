---
name: kokkos-tpu-session-sync
description: >-
  Manages Kokkos TPU development session continuity on Google Colab: reads and
  updates .agents/memory/ARCHITECTURE_LOG.md, mirrors memory backups to Google
  Drive (.agents/memory-drive), verifies git cleanliness on branch tpu-dev
  without leaking secrets or build artifacts, and prepares safe commits/pushes.
  Use at session start, after completing a milestone, before ending a Colab
  session, or when committing/pushing changes to origin/tpu-dev.
---

# Session Checkpointing, Memory Backup & Git Sync (`tpu-dev`)

Google Colab TPU VMs are ephemeral: `/content/kokkos` and `/content/kokkos/build` reset on VM disconnect, while `/content/drive/MyDrive/kokkos-dev` (`ccache/`, `memory/`, `colab_bootstrap.sh`) persists. Use this workflow at session start and before ending or committing work.

## Workflow

### 1. Session Start Check
Run at the beginning of a session:

```bash
cd /content/kokkos
git status -sb
git branch -vv
cat .agents/memory/ARCHITECTURE_LOG.md
ls -la .agents/memory-drive/
```

If `/content/kokkos/.agents/memory-drive/ARCHITECTURE_LOG.md` is newer than `.agents/memory/ARCHITECTURE_LOG.md` (e.g., after a VM reset before the last changes were pushed), inspect the diff before overwriting:

```bash
diff -u .agents/memory/ARCHITECTURE_LOG.md .agents/memory-drive/ARCHITECTURE_LOG.md || true
```

### 2. Plan Reconciliation, Logs & Checkpoint Memory
1. **Plan-vs-Code Ground Truth (from `AGENTS.md`)**: When a plan/skill and the source code differ, treat the source code as ground truth for what the system currently does, reconcile the discrepancy before moving forward, update the affected plan/skill, and report why it was modified.
2. **Verification Logs**: Save concise, reviewable build/test verification logs under `.agents/logs/` (covered by `REUSE.toml`) so they can be committed and pushed alongside each task. Keep large raw dumps or scratch files in `/tmp` (never commit `/tmp` artifacts).
3. **Checkpoint Memory & Mirror to Google Drive**: Before committing or ending a session:
   - Update `/content/kokkos/.agents/memory/ARCHITECTURE_LOG.md` with:
     - **Decisions**: architectural choices, pinned PJRT/OpenXLA versions, CMake flags, and plan-vs-code reconciliations.
     - **Completed**: concise bullet list of verified milestones and log file references.
     - **Known Issues / Gotchas**: active blockers or workarounds.
     - **Next Steps**: concrete actionable checkboxes for the next session.
   - Back up memory files to Google Drive via the symlink (do **not** commit `.agents/memory-drive` itself):
     ```bash
     cp -v /content/kokkos/.agents/memory/*.md /content/kokkos/.agents/memory-drive/
     ```

### 3. Pre-Commit Hygiene & Safety Checks
**CRITICAL**: `/content/kokkos/.agents/memory-drive` is an untracked machine-local symlink to `/content/drive/MyDrive/kokkos-dev/memory`. **Never** run `git add -A`, `git add .`, or `git add .agents/` blindly—it will stage `.agents/memory-drive`!

Always inspect untracked files and stage explicit paths:

```bash
cd /content/kokkos
git status --untracked-files=all -s
git diff --check
```

Verify none of the following are staged:
- `.agents/memory-drive` (Drive symlink)
- `/content/kokkos/build` or any `build*` directory
- Any credential/token files (`github_pat.txt`, `.git-credentials`)
- Temporary scratch files or `/tmp` dumps

Optionally ignore `.agents/memory-drive` locally in `.git/info/exclude` (never tracked by git):
```bash
grep -qxF '.agents/memory-drive' /content/kokkos/.git/info/exclude || \
  echo '.agents/memory-drive' >> /content/kokkos/.git/info/exclude
```

### 4. Stage, Commit (Small Reviewable Units), and Push to `tpu-dev`
Keep each task and commit minimal and reviewable. Per `AGENTS.md`, always push to `origin/tpu-dev` after committing changes:

```bash
cd /content/kokkos
git add <explicit-file-or-dir-paths>
git diff --cached --stat
git commit -m "<concise imperative summary>"
git push origin tpu-dev
```

## Verification Commands
Confirm repository state, Drive backup, and remote sync:

```bash
cd /content/kokkos
git status --untracked-files=all -s
git log -n 3 --oneline --decorate
diff -u .agents/memory/ARCHITECTURE_LOG.md .agents/memory-drive/ARCHITECTURE_LOG.md
```

Expected: `diff` outputs nothing (Drive backup matches repo memory), working tree has no unintended staged files, and `HEAD` is on `tpu-dev`.

## Failure Recovery
- **Colab VM reset wiped `/content/kokkos`**: Re-run `/content/drive/MyDrive/kokkos-dev/colab_bootstrap.sh`, which re-clones `origin/tpu-dev`, restores git credentials from Drive, re-links `.agents/memory-drive`, and re-attaches `ccache` on Drive. Check `.agents/memory-drive/ARCHITECTURE_LOG.md` for any unpushed session notes.
- **Accidentally staged `.agents/memory-drive` or build files**:
  ```bash
  git -C /content/kokkos restore --staged .agents/memory-drive
  ```
- **`git push origin tpu-dev` fails with authentication error**: Verify `~/.git-credentials` exists (`ls -la ~/.git-credentials`, mode `600`, never print its contents). If missing after a VM reset, re-run `/content/drive/MyDrive/kokkos-dev/colab_bootstrap.sh` or refresh `/content/drive/MyDrive/kokkos-dev/github_pat.txt`.
- **`git push` rejected (non-fast-forward)**: Fetch and inspect divergence before rebasing:
  ```bash
  git -C /content/kokkos fetch origin
  git -C /content/kokkos log --oneline --graph --decorate HEAD origin/tpu-dev
  ```
  Ask the user before force-pushing or rewriting published history on `tpu-dev`.
