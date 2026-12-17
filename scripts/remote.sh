#!/usr/bin/env bash
# Shared by the SSH bridges and deployment scripts. These values enter remote shell commands.
configure_remote() {
  SSH_HOST="${1:?Set the SSH host in the client environment}"
  REMOTE_ROOT="${2:?Set a dedicated absolute runtime directory in the client environment}"
  if [[ ! "$SSH_HOST" =~ ^([a-zA-Z0-9_][a-zA-Z0-9._-]*@)?[a-zA-Z0-9_][a-zA-Z0-9._-]*$ ]]; then
    echo "Use an SSH host alias or [user@]hostname." >&2
    return 2
  fi
  if [[ ! "$REMOTE_ROOT" =~ ^(/[a-zA-Z0-9._-]+)+/?$ || "$REMOTE_ROOT/" == */../* || "$REMOTE_ROOT/" == */./* ]]; then
    echo "Use a dedicated absolute path without spaces or dot segments." >&2
    return 2
  fi
  REMOTE_ROOT="${REMOTE_ROOT%/}"
}

remote() {
  ssh -T -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 "$SSH_HOST" "$@"
}

bridge() {
  local binary="$1" root_var="$2" arg cmd
  shift 2
  if [ "$#" -eq 0 ]; then
    set -- mcp
  fi
  cmd="set -eu; cd '$REMOTE_ROOT'; export $root_var='$REMOTE_ROOT'; exec ./bin/$binary --root '$REMOTE_ROOT'"
  for arg in "$@"; do
    cmd+=" $(printf '%q' "$arg")"
  done
  remote "bash -c $(printf '%q' "$cmd")"
}
