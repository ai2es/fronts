#!/usr/bin/env bash
# Pull _best_loss.keras from the newest finished fronts run on OSCER.
#
# Usage: scripts/pull_best_loss.sh [run_name] [dest_dir]
#   run_name  Pull this run. If you leave it out, the script picks the newest finished run.
#   dest_dir  Where to save the file (default: the current folder). Saved as <run_name>_best_loss.keras.
#
# "Finished" means: the run has metrics_epoch.csv, no job in squeue names it in its job name or comment, and its
# metrics file has not changed for 3 hours. Training sbatch scripts should put the run name in the job comment
# (scontrol update JobId=$SLURM_JOB_ID Comment=$RUN_NAME), because array job names do not hold it. This does not catch a run that crashed. The script shows the last metrics rows and asks
# before it copies, so check them.
set -euo pipefail

HOST=${OSCER_HOST:-tman@sooner.oscer.ou.edu}
ROOT=/ourdisk/hpc/ai2es/tman/models
RUN=${1:-}
DEST=${2:-.}
SOCK=$(mktemp -u /tmp/oscer-XXXXXX)

# Log in once (password and MFA). Every call below reuses this connection.
ssh -fNM -S "$SOCK" -o ControlPersist=10m "$HOST"
trap 'ssh -S "$SOCK" -O exit "$HOST" 2>/dev/null || true' EXIT
remote() { ssh -S "$SOCK" "$HOST" "$@"; }

if [[ -z "$RUN" ]]; then
	RUN=$(remote bash -s "$ROOT" <<'EOF'
root=$1
active=$(squeue -u "$USER" -h -o '%j %k' 2>/dev/null || true)
now=$(date +%s)
ls -t "$root"/*/_best_loss.keras 2>/dev/null | while read -r ckpt; do
	dir=$(dirname "$ckpt")
	run=$(basename "$dir")
	[[ $run == stats ]] && continue
	if [[ -n $active ]] && grep -qF -e "$run" <<<"$active"; then
		echo "skip $run: a job in squeue still names it" >&2
		continue
	fi
	csv=$dir/metrics_epoch.csv
	if [[ ! -f $csv ]]; then
		echo "skip $run: no metrics_epoch.csv" >&2
		continue
	fi
	if (( now - $(stat -c %Y "$csv") < 10800 )); then
		echo "skip $run: metrics changed in the last 3 hours" >&2
		continue
	fi
	echo "$run"
	break
done
EOF
)
fi

if [[ -z "$RUN" ]]; then
	echo "No finished run found under $ROOT." >&2
	exit 1
fi

echo "Run: $RUN"
remote "ls -lh --time-style=+%Y-%m-%dT%H:%M '$ROOT/$RUN/_best_loss.keras'; \
	echo 'Last metrics rows:'; tail -n 2 '$ROOT/$RUN/metrics_epoch.csv' 2>/dev/null || echo '(no metrics_epoch.csv)'"
read -rp "Pull this file? [y/N] " ok
[[ $ok == [yY] ]] || exit 0

mkdir -p "$DEST"
scp -o ControlPath="$SOCK" "$HOST:$ROOT/$RUN/_best_loss.keras" "$DEST/${RUN}_best_loss.keras"
echo "Saved $DEST/${RUN}_best_loss.keras"
