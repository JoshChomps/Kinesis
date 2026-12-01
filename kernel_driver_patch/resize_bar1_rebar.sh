#!/bin/bash
# Safe headless utility to expand PCIe BAR1 to the largest supported Resizable BAR (ReBAR)
# aperture on server/workstation boards whose UEFI only allocates a 256 MiB bridge window
# at boot. Note that nvidia_rs.ko (nvdriver) enables Resizable BAR1 automatically on probe
# when enable_resizable_bar=1, whereas stock nvidia.ko requires NVreg_EnableResizableBar=1
# and a fresh bridge window when firmware caps BAR1 at 256 MiB.
#
# Safety guards:
#   - Requires root privileges.
#   - Refuses to remove/rescan any upstream PCIe root-port subtree containing non-NVIDIA
#     devices (NVMe, NIC, USB, SATA, etc.) unless RESIZE_BAR1_FORCE=1 is explicitly set.
#   - Disables PCI_COMMAND memory decoding (bit 1) before updating PCIe Extended Capability
#     0x0015 (Resizable BAR), verifies readback, and restores decode.
#   - Checks sysfs resource assignment after bus rescan before reloading the driver.
set -u

DRIVER_MOD="${NVDRIVER_MODULE:-nvidia_rs}"
RESIZE_BAR1_FORCE="${RESIZE_BAR1_FORCE:-0}"

if [ "$(id -u)" -ne 0 ]; then
    echo "FATAL: must run as root to modify PCIe config space and rescan bridge windows."
    exit 1
fi

echo "== Stopping GPU consumers and unloading driver modules =="
systemctl stop nvidia-persistenced 2>/dev/null || true
fuser -k /dev/nvidia* 2>/dev/null || true
sleep 2
for m in nvidia_drm nvidia_modeset nvidia_rs_modeset_bridge nvidia_uvm nvidia_rs_uvm_bridge nvidia_rs nvidia; do
    if lsmod | grep -q "^${m} "; then
        rmmod "${m}" || { echo "FATAL: failed to unload ${m}"; exit 1; }
    fi
done

if lsmod | grep -q "^${DRIVER_MOD} "; then
    echo "FATAL: ${DRIVER_MOD} module is still loaded."
    exit 1
fi

echo "== Checking upstream root-port subtrees for non-NVIDIA devices =="
export RESIZE_BAR1_FORCE
python3 - <<'PY'
import glob
import os
import re
import struct
import sys

force = os.environ.get("RESIZE_BAR1_FORCE", "0") == "1"
bdf_re = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$")

def read_txt(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read().strip()

def rd32(f, off):
    f.seek(off)
    return struct.unpack("<I", f.read(4))[0]

def wr32(f, off, val):
    f.seek(off)
    f.write(struct.pack("<I", val))

gpus = []
for dev in sorted(glob.glob("/sys/bus/pci/devices/*")):
    try:
        vendor = read_txt(os.path.join(dev, "vendor"))
        cls = read_txt(os.path.join(dev, "class"))
    except OSError:
        continue
    if vendor == "0x10de" and (cls.startswith("0x0300") or cls.startswith("0x0302")):
        gpus.append(dev)

if not gpus:
    print("No NVIDIA GPU PCI devices found.")
    sys.exit(1)

for dev in gpus:
    real_dev = os.path.realpath(dev)
    bridge_dir = os.path.dirname(real_dev)
    siblings = []
    for entry in os.listdir(bridge_dir):
        if bdf_re.match(entry) and os.path.isdir(os.path.join(bridge_dir, entry)):
            v_path = os.path.join(bridge_dir, entry, "vendor")
            if os.path.exists(v_path):
                v = read_txt(v_path)
                c = read_txt(os.path.join(bridge_dir, entry, "class"))
                if v != "0x10de":
                    siblings.append((entry, v, c))
    if siblings and not force:
        print(f"ABORT: non-NVIDIA siblings under {bridge_dir}: {siblings}. Set RESIZE_BAR1_FORCE=1 to override.")
        sys.exit(1)

ok = True
for dev in gpus:
    name = os.path.basename(dev)
    cfg_path = os.path.join(dev, "config")
    with open(cfg_path, "r+b") as f:
        off, rebar, seen = 0x100, None, set()
        while off and off not in seen:
            seen.add(off)
            hdr = rd32(f, off)
            if hdr in (0, 0xFFFFFFFF):
                break
            if (hdr & 0xFFFF) == 0x0015:
                rebar = off
                break
            off = (hdr >> 20) & 0xFFC
        if rebar is None:
            print(f"{name}: NO REBAR EXTENDED CAPABILITY (0x0015)")
            ok = False
            continue
        cmd = rd32(f, 4) & 0xFFFF
        f.seek(4)
        f.write(struct.pack("<H", cmd & ~0x2))  # Clear PCI_COMMAND_MEMORY
        try:
            nbars = (rd32(f, rebar + 8) >> 5) & 0x7
            done = False
            for i in range(nbars):
                cap_off = rebar + 4 + 8 * i
                ctl_off = rebar + 8 + 8 * i
                ctrl = rd32(f, ctl_off)
                if (ctrl & 0x7) != 1:  # Only target BAR1 entry
                    continue
                sizes = rd32(f, cap_off) >> 4  # Bit n = 2^n MiB supported
                if sizes == 0:
                    continue
                want = sizes.bit_length() - 1
                wr32(f, ctl_off, (ctrl & ~0x3F00) | (want << 8))
                back = rd32(f, ctl_off)
                done = ((back >> 8) & 0x3F) == want
                print(f"{name}: BAR1 -> {1 << want} MiB ({'OK' if done else 'WRITE MISMATCH'})")
            if not done:
                ok = False
        finally:
            f.seek(4)
            f.write(struct.pack("<H", cmd))  # Restore PCI_COMMAND

sys.exit(0 if ok else 1)
PY
if [ $? -ne 0 ]; then
    echo "ABORT: ReBAR configuration failed."
    exit 1
fi

echo "== Triggering PCI bus rescan and verifying sysfs BAR1 resource assignment =="
echo 1 > /sys/bus/pci/rescan
sleep 1

for dev in /sys/bus/pci/devices/*; do
    [ -f "${dev}/vendor" ] || continue
    if [ "$(cat "${dev}/vendor")" = "0x10de" ]; then
        res_line=$(sed -n '2p' "${dev}/resource" 2>/dev/null || true)
        echo "  $(basename "${dev}") BAR1 resource: ${res_line}"
        res_start=$(echo "${res_line}" | awk '{print $1}')
        res_end=$(echo "${res_line}" | awk '{print $2}')
        if [ -z "${res_start}" ] || [ "${res_start}" = "0x0000000000000000" ] || [ "${res_end}" = "0x0000000000000000" ]; then
            echo "FATAL: BAR1 resource was not assigned for $(basename "${dev}"); bridge window too small."
            exit 1
        fi
    fi
done

echo "== Reloading ${DRIVER_MOD} =="
modprobe "${DRIVER_MOD}" || { echo "WARNING: modprobe ${DRIVER_MOD} failed (load manually if out-of-tree)"; }
