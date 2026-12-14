# One-time Candle cutover

**For the owner or approved operator only. Nothing here runs during a normal build.** Use one Bash session from the reviewed clone with Git, GitHub CLI, Python 3.12+, curl and admin access to both repositories. Run each block separately. Stop on any failed check or changed ref. Keep the local backup directory and shell variables through verification. A source switch can take time to propagate. The project URL remains https://thedanielyuan.github.io/candle/.

## 1. Preflight and freeze

Read the [public audit](public-audit.md), including the personal address and data terms, before copying anything. Confirm the new SHA is the approved tip. Check Rulesets for permission to replace destination `main` once and allow only trusted maintainers and the workflow to update `state`. Leave force pushes to `state` disabled. Check Actions is enabled, the pinned actions are permitted, and the `github-pages` environment allows `main` without a manual approval on each refresh. Keep standard runners, default included cache limits and zero paid overage. Do not buy capacity.

```bash
set -euo pipefail
umask 077
src=thedanielyuan/candle-engine
dst=thedanielyuan/candle
url=https://thedanielyuan.github.io/candle/
from=https://github.com/$src.git
to=https://github.com/$dst.git
backup=backup/dashboard-$(date -u +%Y%m%dT%H%M%SZ)
scratch=$(mktemp -d)
new=$(git rev-parse refs/heads/astra/bitcoin-outlook)
test -z "$(git status --porcelain)"
declare -p scratch backup new src dst url from to > "$scratch/context"
echo "Record this recovery file before continuing: $scratch/context"
echo "$backup $new"
gh auth status
gh repo view "$dst" --json visibility,defaultBranchRef,isArchived
test "$(gh api repos/$dst --jq '[.visibility,.default_branch,.archived] | @csv')" = '"public","main",false'
gh api repos/$dst/pages > "$scratch/original-pages.json"
python3 - "$scratch/original-pages.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
assert p["build_type"]=="legacy" and p["source"]["branch"]=="main" and p["source"]["path"]=="/"
PY
gh workflow disable refresh.yml -R "$src"
gh run list -R "$src" -w refresh.yml --limit 20 --json status,databaseId --jq '.[] | select(.status!="completed")'
```

If Bash exits, start another Bash session in the same clone, run `set -euo pipefail` and source the exact recovery file printed above with `source /path/to/context`. The file is owner-only and holds ref names, identifiers and public URLs. Check remote state before resuming. Skip blocks labelled rollback or recovery during the forward cutover.

Wait until the last command prints no runs. Keep other writers paused. **Rollback** before the transfer is `gh workflow enable refresh.yml -R "$src"` if it was enabled initially. The old guard skips public repositories, so this restores the old settings only.

## 2. Back up the unrelated site and stage both engine refs

Fetch explicitly by URL. The review clone's `origin` may point to the local project. Stop if the engine has advanced or the audit refs differ. Re-audit and integrate any new work before continuing.

```bash
git fetch --no-tags "$from" main:refs/cutover/engine state:refs/cutover/state
git fetch --no-tags "$to" main:refs/cutover/site
old=$(git rev-parse refs/cutover/site)
state=$(git rev-parse refs/cutover/state)
declare -p old state >> "$scratch/context"
existing=$(git ls-remote "$to" refs/heads/state refs/heads/cutover-review "refs/heads/$backup")
test -z "$existing"
test "$(git rev-parse refs/cutover/engine)" = a4f06e003bcc596f016062ffbf84751d093618c1
test "$old" = 309a713c664e0b1feea3f4d4a4d8694852f13b09
test "$state" = eacc4a6f75790e46466c371b7e90b8ea019a7a2b
git merge-base --is-ancestor refs/cutover/engine "$new"
git bundle create "$scratch/before.bundle" refs/cutover/site refs/cutover/engine refs/cutover/state refs/heads/astra/bitcoin-outlook
git bundle verify "$scratch/before.bundle"
git push --force-with-lease="refs/heads/$backup:" "$to" "$old:refs/heads/$backup"
test "$(git ls-remote "$to" "refs/heads/$backup" | cut -f1)" = "$old"
git push --atomic --force-with-lease=refs/heads/state: --force-with-lease=refs/heads/cutover-review: "$to" "$state:refs/heads/state" "$new:refs/heads/cutover-review"
test "$(git ls-remote "$to" refs/heads/state | cut -f1)" = "$state"
test "$(git ls-remote "$to" refs/heads/cutover-review | cut -f1)" = "$new"
```

**Rollback** by stopping here and leaving the verified backups intact. Staged refs do not serve Pages. If reverting the staging step is required before enabling the workflow, remove only the unchanged, newly created refs with `git push --atomic --force-with-lease="refs/heads/state:$state" --force-with-lease="refs/heads/cutover-review:$new" "$to" :refs/heads/state :refs/heads/cutover-review`. Never remove an advanced state branch.

## 3. Change the Pages source and promote the reviewed commit

Switch to [Actions publishing](https://docs.github.com/en/rest/pages/pages#update-information-about-a-github-pages-site) **before** replacing the root that served the static HTML. This avoids a branch build of the source tree. Use the backup for immediate recovery if GitHub stops serving the last deployment. Do not merge unrelated histories.

```bash
gh api -X PUT repos/$dst/pages -f build_type=workflow
test "$(gh api repos/$dst/pages --jq .build_type)" = workflow
git push --force-with-lease="refs/heads/main:$old" "$to" "$new:refs/heads/main"
test "$(git ls-remote "$to" refs/heads/main | cut -f1)" = "$new"
gh workflow view refresh.yml -R "$dst"
```

**Rollback for this or any later stage.** If the new workflow exists, disable it with `gh workflow disable refresh.yml -R "$dst"`. Wait for any outstanding runs, including deployments, to finish. Repoint Pages to the immutable HTML backup immediately. If main was replaced, restore it only if the lease still matches. Preserve any new observations on state.

```bash
gh api -X PUT repos/$dst/pages -f build_type=legacy -f "source[branch]=$backup" -f 'source[path]=/'
if test "$(git ls-remote "$to" refs/heads/main | cut -f1)" = "$new"; then
  git push --force-with-lease="refs/heads/main:$new" "$to" "$old:refs/heads/main"
fi
test "$(git ls-remote "$to" refs/heads/main | cut -f1)" = "$old"
gh api -X PUT repos/$dst/pages -f build_type=legacy -f 'source[branch]=main' -f 'source[path]=/'
curl -fsSL "$url" -o "$scratch/restored.html"
git show "$old:index.html" | cmp - "$scratch/restored.html"
```

Allow for CDN propagation and repeat the last two checks. This returns a static snapshot, including its original timestamp. Keep both repositories accessible until the problem is fixed.

## 4. Retire the old writer

Run only after a successful promotion. Verify the exact deploy-key title and ID against the owner's records. Do not remove unrelated keys. GitHub cannot return the old secret value.

```bash
gh repo deploy-key list -R "$dst" --json id,title,readOnly,createdAt
gh secret list -R "$src"
read -r -p 'Confirmed old Candle write deploy key ID: ' key
[[ "$key" =~ ^[0-9]+$ ]]
test "$(gh api repos/$dst/keys/$key --jq .read_only)" = false
gh repo deploy-key delete "$key" -R "$dst"
gh secret delete CANDLE_PAGES_KEY -R "$src"
gh repo deploy-key list -R "$dst" --json id,title,readOnly
gh secret list -R "$src"
```

**Rollback** uses the static backup in step 3 with no credentials. Deletion is irreversible. If an authorized return to the old writer is essential, generate a fresh pair and store only its public half on the destination. The old public-repository guard would still need a separate reviewed fix before automatic refreshes could resume.

```bash
# Recovery only, on an authorized return to the old writer
ssh-keygen -q -t ed25519 -N '' -C candle-recovery -f "$scratch/recovery"
gh repo deploy-key add "$scratch/recovery.pub" -R "$dst" --allow-write --title candle-recovery
gh secret set CANDLE_PAGES_KEY -R "$src" < "$scratch/recovery"
rm "$scratch/recovery"
```

## 5. Force a refresh and verify the artifact, public URL and logs

The first run starts cold. Use the ID returned by [workflow dispatch](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event). Check the job conclusions explicitly since a skipped job can leave a green run.

```bash
run=$(gh api -X POST -H 'X-GitHub-Api-Version: 2026-03-10' repos/$dst/actions/workflows/refresh.yml/dispatches -f ref=main -F 'inputs[force]=true' --jq .workflow_run_id)
[[ "$run" =~ ^[0-9]+$ ]]
declare -p run >> "$scratch/context"
gh run watch "$run" --exit-status -R "$dst"
test "$(gh run view "$run" -R "$dst" --json headSha --jq .headSha)" = "$new"
test "$(gh run view "$run" -R "$dst" --json jobs --jq '[.jobs[] | select(.conclusion=="success") | .name] | sort | join(",")')" = check,deploy,refresh
gh run download "$run" -R "$dst" -n github-pages -D "$scratch/artifact"
mkdir "$scratch/expected" "$scratch/live"
tar -xf "$scratch/artifact/artifact.tar" -C "$scratch/expected"
for attempt in {1..30}; do
  if curl -fsSL --max-time 15 "$url?verify=$run-$attempt" -o "$scratch/live/index.html" &&
     cmp -s "$scratch/expected/index.html" "$scratch/live/index.html"; then break; fi
  sleep 10
done
cmp "$scratch/expected/index.html" "$scratch/live/index.html"
python3 scripts/validate_pages.py "$scratch/live/index.html"
curl -fsSL "$url" | cmp - "$scratch/live/index.html"
git fetch --no-tags "$to" state:refs/cutover/after
git merge-base --is-ancestor "$state" refs/cutover/after
test "$(git rev-parse refs/cutover/after)" != "$state"
git diff --exit-code "$state" refs/cutover/after -- data/raw
python3 - <<'PY'
import subprocess
for log in ("ledger", "shadow", "intelligence"):
    def get(ref):
        return subprocess.check_output(["git","show",f"refs/cutover/{ref}:artifacts/{log}.jsonl"])
    a,b=get("state"),get("after")
    assert b.startswith(a)
    if log=="intelligence": assert len(b)>len(a)
    print(log, len(a.splitlines()), "->", len(b.splitlines()))
PY
gh run list -R "$dst" -w refresh.yml -e schedule --limit 5
```

If an hour changes during verification, repeat with a fresh run and fresh scratch subdirectories. Check forecast time, quote source, warnings and navigation in a browser. Observe a later scheduled refresh advance the UTC hour and confirm cache restore in its logs. The backup schedule may skip a current hour. On the first issue within five minutes of a close with taker volume available, check that `artifacts/shadow.jsonl` on `state` gains one `hourly_direction_v3` row at that origin. A late issue should leave that log alone. **Rollback** on failure follows step 3. Keep new state rows and inspect `gh run view "$run" -R "$dst" --log-failed` before retrying.

## 6. Archive last

After all checks and owner sign-off, remove only the temporary staging ref. Retain the HTML backup, bundle and both engine histories.

```bash
test "$(git ls-remote "$from" refs/heads/main | cut -f1)" = "$(git rev-parse refs/cutover/engine)"
test "$(git ls-remote "$from" refs/heads/state | cut -f1)" = "$state"
test "$(git ls-remote "$to" refs/heads/main | cut -f1)" = "$new"
test "$(git ls-remote "$to" "refs/heads/$backup" | cut -f1)" = "$old"
git fetch --no-tags "$to" state:refs/cutover/verified
git merge-base --is-ancestor refs/cutover/after refs/cutover/verified
git push --force-with-lease="refs/heads/cutover-review:$new" "$to" :refs/heads/cutover-review
gh repo archive "$src" --yes
test "$(gh api repos/$src --jq .archived)" = true
```

**Rollback** with `gh repo unarchive "$src" --yes`. The retired workflow should stay disabled unless deliberately restoring an old writer. The reviewed commit remains in the local branch and bundle.

**Update, 13 December 2026.** The owner deleted `thedanielyuan/candle-engine` after the cutover. Before deletion, its `main` (`a4f06e0`) was confirmed as an ancestor of this repository's `main` and its `state` (`eacc4a6`) as an ancestor of this repository's `state`. It had no tags, releases, issues, wiki or secrets. The unarchive rollback above no longer applies. This repository is the only copy of both engine histories.
