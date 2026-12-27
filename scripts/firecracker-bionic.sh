#!/bin/dash
# Usage: sudo dash scripts/firecracker-bionic.sh [start|console|status|stop|download]
# Artifacts are pinned to Firecracker CI v1.14 / Linux 6.1.155 and Ubuntu Bionic.
set -eu
umask 077

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
FIRECRACKER_BIN=${FIRECRACKER_BIN:-/root/firecracker-main/build/cargo_target/x86_64-unknown-linux-musl/debug/firecracker}
DATA_DIR=${DATA_DIR:-$SCRIPT_DIR/../.firecracker-bionic}
API_SOCKET=/tmp/firecracker.socket
API_SOCKET_GROUP=${API_SOCKET_GROUP:-www-data}
VCPU_COUNT=${VCPU_COUNT:-2}
MEM_SIZE_MIB=${MEM_SIZE_MIB:-512}
ACTION=${1:-start}
case "$ACTION" in start|console|status|stop|download) ;; *) die "Usage: $0 [start|console|status|stop|download]" ;; esac
[ "$#" -le 1 ] || die 'Too many arguments'
if [ "$ACTION" = console ]; then
    [ -t 0 ] && [ -t 1 ] || die 'console requires an interactive terminal; run this command directly in your WSL terminal'
fi
for dependency in curl python3 flock realpath; do
    command -v "$dependency" >/dev/null 2>&1 || die "Missing command: $dependency"
done
[ "$(uname -m)" = x86_64 ] || die 'These artifacts require x86_64 Linux'
mkdir -p -- "$DATA_DIR"
DATA_DIR=$(realpath -- "$DATA_DIR")
FIRECRACKER_BIN=$(realpath -- "$FIRECRACKER_BIN")
case "$API_SOCKET" in /*) ;; *) die 'API_SOCKET must be an absolute Linux path' ;; esac
KERNEL=$DATA_DIR/vmlinux-6.1.155
UPSTREAM_ROOTFS=$DATA_DIR/bionic.rootfs.ext4.upstream
ROOTFS=$DATA_DIR/bionic.rootfs.ext4
PID_FILE=$DATA_DIR/firecracker.pid
CONSOLE_LOG=$DATA_DIR/console.log
S3=https://s3.amazonaws.com/spec.ccfc.min

api_get() {
    curl --noproxy '*' --silent --show-error --fail --max-time 5 \
        --unix-socket "$API_SOCKET" http://localhost/
}

# Only signal a saved PID when both its executable and API socket match.
owned_pid() {
    [ -f "$PID_FILE" ] || return 1
    python3 - "$PID_FILE" "$FIRECRACKER_BIN" "$API_SOCKET" <<'PY'
import os
import sys
try:
    pid = int(open(sys.argv[1]).read().strip())
    assert pid > 1
    assert os.path.realpath(f"/proc/{pid}/exe") == sys.argv[2]
    args = open(f"/proc/{pid}/cmdline", "rb").read().decode().split("\0")
    assert args[args.index("--api-sock") + 1] == sys.argv[3]
    os.kill(pid, 0)
    print(pid)
except (OSError, ValueError, AssertionError, IndexError):
    sys.exit(1)
PY
}

if [ "$ACTION" = status ]; then
    api_get
    printf '\nConsole: %s\n' "$CONSOLE_LOG"
    exit 0
fi

exec 9>"$DATA_DIR/operation.lock"
flock -n 9 || die 'Another invocation is using this DATA_DIR'

if [ "$ACTION" = stop ]; then
    PID=$(owned_pid) || die 'No live Firecracker process owned by this script'
    kill -TERM "$PID"
    n=0
    while owned_pid >/dev/null 2>&1; do
        n=$((n + 1))
        [ "$n" -lt 100 ] || die 'Process did not stop; kept its PID and socket files'
        sleep 0.1
    done
    rm -f -- "$PID_FILE" "$API_SOCKET"
    printf 'Stopped Firecracker (PID %s).\n' "$PID"
    exit 0
fi
if owned_pid >/dev/null 2>&1; then
    die 'This VM is already running; use status or stop first'
fi

download() {
    url=$1
    target=$2
    expected_size=$3
    if [ -f "$target" ] && [ "$(wc -c < "$target")" -eq "$expected_size" ]; then
        printf 'Using cached artifact: %s\n' "$target"
        return
    fi
    printf 'Downloading: %s\n' "$url"
    curl --fail --location --show-error --retry 3 --connect-timeout 20 \
        --max-time 1800 --output "$target.part" "$url"
    [ "$(wc -c < "$target.part")" -eq "$expected_size" ] || die "Incorrect artifact size: $target.part"
    mv -f -- "$target.part" "$target"
}

if [ "$ACTION" = start ] || [ "$ACTION" = console ]; then
    [ -x "$FIRECRACKER_BIN" ] || die "Binary is not executable: $FIRECRACKER_BIN"
    [ -r /dev/kvm ] && [ -w /dev/kvm ] || die 'Need read/write access to /dev/kvm; run with sudo'
    [ ! -e "$API_SOCKET" ] && [ ! -L "$API_SOCKET" ] || die "Socket path already exists: $API_SOCKET"
    for dependency in nohup setsid getent chgrp chmod; do
        command -v "$dependency" >/dev/null 2>&1 || die "Missing command: $dependency"
    done
    getent group "$API_SOCKET_GROUP" >/dev/null || die "Socket group does not exist: $API_SOCKET_GROUP"
fi
download "$S3/firecracker-ci/v1.14/x86_64/vmlinux-6.1.155" "$KERNEL" 44278288
download "$S3/img/quickstart_guide/x86_64/rootfs/bionic.rootfs.ext4" "$UPSTREAM_ROOTFS" 314572800
python3 - "$KERNEL" "$UPSTREAM_ROOTFS" <<'PY'
import sys
kernel = open(sys.argv[1], "rb").read()
assert kernel[:4] == b"\x7fELF", "Kernel is not an ELF vmlinux"
assert b"Linux version 6.1.155 " in kernel, "Unexpected kernel version"
with open(sys.argv[2], "rb") as disk:
    disk.seek(1080)
    assert disk.read(2) == b"\x53\xef", "Rootfs has no ext filesystem superblock"
PY
[ "$ACTION" != download ] || exit 0

# Keep a pristine download and reuse a separate writable disk for the guest.
if [ ! -e "$ROOTFS" ]; then
    cp --sparse=always -- "$UPSTREAM_ROOTFS" "$ROOTFS.part"
    mv -- "$ROOTFS.part" "$ROOTFS"
fi
python3 - "$DATA_DIR" "$KERNEL" "$ROOTFS" "$VCPU_COUNT" "$MEM_SIZE_MIB" <<'PY'
import json
import pathlib
import sys
directory, kernel, rootfs, cpu, memory = sys.argv[1:]
cpu, memory = int(cpu), int(memory)
assert 1 <= cpu <= 32 and memory >= 128, "Invalid vCPU count or memory size"
configs = {
    "machine-config": {"vcpu_count": cpu, "mem_size_mib": memory},
    "boot-source": {
        "kernel_image_path": kernel,
        # --enable-pci requires PCI to stay enabled; do not add pci=off.
        "boot_args": "console=ttyS0 reboot=k panic=1 root=/dev/vda rw",
    },
    "rootfs": {"drive_id": "rootfs", "path_on_host": rootfs,
               "is_root_device": True, "is_read_only": False},
    "start": {"action_type": "InstanceStart"},
}
for name, config in configs.items():
    pathlib.Path(directory, name + ".json").write_text(json.dumps(config) + "\n")
PY

STARTED_PID=
SUCCESS=0
cleanup() {
    if [ -n "$STARTED_PID" ] && { [ "$SUCCESS" -eq 0 ] || [ "$ACTION" = console ]; }; then
        # A console releases the operation lock while waiting for the guest.
        # Reacquire it so cleanup cannot race a stop followed by a new start.
        exec 9>"$DATA_DIR/operation.lock"
        flock 9
        if [ "$(owned_pid 2>/dev/null || true)" = "$STARTED_PID" ]; then
            kill -TERM "$STARTED_PID" 2>/dev/null || true
        fi
        wait "$STARTED_PID" 2>/dev/null || true
        if [ -f "$PID_FILE" ] && [ "$(cat "$PID_FILE")" = "$STARTED_PID" ]; then
            rm -f -- "$PID_FILE" "$API_SOCKET"
        fi
        if [ "$ACTION" != console ]; then
            tail -n 60 "$CONSOLE_LOG" >&2 || true
        fi
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Firecracker installs its own SIGHUP handler, overriding nohup's disposition.
# A separate session keeps a closing WSL/SSH terminal from hanging up the VM.
if [ "$ACTION" = console ]; then
    # An asynchronous dash command otherwise gets /dev/null as stdin.
    # Keep this child in the foreground terminal's process group and attach ttyS0.
    "$FIRECRACKER_BIN" --api-sock "$API_SOCKET" --enable-pci \
        </dev/tty >/dev/tty 2>&1 9>&- &
else
    nohup setsid "$FIRECRACKER_BIN" --api-sock "$API_SOCKET" --enable-pci \
        </dev/null >"$CONSOLE_LOG" 2>&1 9>&- &
fi
STARTED_PID=$!
printf '%s\n' "$STARTED_PID" >"$PID_FILE"
n=0
until [ -S "$API_SOCKET" ] && api_get >/dev/null 2>&1; do
    kill -0 "$STARTED_PID" 2>/dev/null || die 'Firecracker exited before its API was ready'
    n=$((n + 1))
    [ "$n" -lt 100 ] || die 'Timed out waiting for the API socket'
    sleep 0.1
done

api_put() {
    code=$(curl --noproxy '*' --silent --show-error --max-time 15 \
        --unix-socket "$API_SOCKET" -X PUT \
        -H 'Content-Type: application/json' --data-binary "@$2" \
        --output "$DATA_DIR/api-response.json" --write-out '%{http_code}' \
        "http://localhost$1") || die "API connection failed: $1"
    if [ "$code" != 204 ]; then
        cat "$DATA_DIR/api-response.json" >&2
        die "API $1 returned HTTP $code"
    fi
}
api_put /machine-config "$DATA_DIR/machine-config.json"
api_put /boot-source "$DATA_DIR/boot-source.json"
api_put /drives/rootfs "$DATA_DIR/rootfs.json"
api_put /actions "$DATA_DIR/start.json"
api_get >"$DATA_DIR/instance.json"
python3 - "$DATA_DIR/instance.json" <<'PY'
import json
import sys
state = json.load(open(sys.argv[1]))
assert state["state"] == "Running", state
print(json.dumps(state))
PY
# Allow nginx's worker group to use the API, keeping other local users excluded.
# Set permissions on each newly created socket; keep image/log permissions private.
chgrp -- "$API_SOCKET_GROUP" "$API_SOCKET"
chmod 660 -- "$API_SOCKET"
SUCCESS=1
printf '\nFirecracker started with PCI, Linux 6.1.155 and Ubuntu Bionic rootfs.\n'
printf 'PID: %s\nAPI socket: %s\nRootfs: %s\n' \
    "$STARTED_PID" "$API_SOCKET" "$ROOTFS"
if [ "$ACTION" = console ]; then
    printf 'Console: this terminal. Run reboot inside the guest to shut down.\n'
    exec 9>&-
    wait "$STARTED_PID"
    exit 0
fi
printf 'Console: %s\n' "$CONSOLE_LOG"
printf 'View boot output: tail -f "%s"\n' "$CONSOLE_LOG"
printf 'Stop: sudo dash "%s/firecracker-bionic.sh" stop\n' "$SCRIPT_DIR"
