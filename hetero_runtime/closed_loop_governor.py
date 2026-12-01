#!/usr/bin/env python3
"""
File: hetero_runtime/closed_loop_governor.py
Workstream 7B: Closed-Loop Hardware Telemetry Governor (Chorus Queue-Pressure Scheduler +
NVRM Post-Arbitration Clock-Floor & Tiled-CBC Sparsity Controller).
Implements:
  1. Queue-Pressure-Guided AMX Offload (Chorus Policy):
     Inspects Delta_Q = gpu_ready_seq - cpu_done_seq in the 1GB Pinned HugePage ring and
     VRAM page pressure, routing secondary MoE experts or long-context decode to Host Intel AMX
     workers strictly when Delta_Q <= 1 (eliminating the 196.3%-215.9% p99 GPU stall).
  2. Active Clock-Floor & Power-Brake Governor:
     Polls effective post-arbitration SM clock frequency against the locked clock floor
     (1,920 MHz on GA102; 2,520 MHz on AD102) every 16 layers. When CTRL_PERF_LIMITS_SET_STATUS_V2
     power-cap arbitration drops effective SM clocks by > 2%, increments tau_sieve by +5% to
     shed marginal subspace tiles and restore locked peak frequency.
"""

from dataclasses import dataclass
import math
import os
import subprocess
import tempfile
from typing import Dict, List, Optional


@dataclass
class HardwareTelemetrySample:
    layer_idx: int
    gpu_ready_seq: int
    cpu_done_seq: int
    vram_used_gb: float
    vram_capacity_gb: float
    effective_sm_clock_mhz: float
    locked_clock_floor_mhz: float
    board_power_watts: float
    power_cap_watts: float
    power_telemetry_is_live: bool = True
    gpu_temp_c: float = float("nan")
    numerical_or_ce_fault: bool = False
    pci_bdf: str = ""

    @property
    def delta_q(self) -> int:
        return max(0, self.gpu_ready_seq - self.cpu_done_seq)

    @property
    def vram_pressure(self) -> float:
        if not (math.isfinite(self.vram_used_gb) and math.isfinite(self.vram_capacity_gb)):
            return float("nan")
        return self.vram_used_gb / max(1e-6, self.vram_capacity_gb)

    @property
    def clock_sag_fraction(self) -> float:
        if not (math.isfinite(self.locked_clock_floor_mhz) and math.isfinite(self.effective_sm_clock_mhz)):
            return float("nan")
        if self.locked_clock_floor_mhz <= 0.0:
            return 0.0
        return max(0.0, (self.locked_clock_floor_mhz - self.effective_sm_clock_mhz) / self.locked_clock_floor_mhz)


def _infer_arch_and_floor(gpu_name: str, max_sm_mhz: float) -> tuple[str, float]:
    name_up = gpu_name.upper()
    if "AD102" in name_up or "4090" in name_up or "L40" in name_up:
        return "AD102", 2520.0
    if "AD107" in name_up or "4060" in name_up or "4070" in name_up or "4050" in name_up:
        return "AD107", 1800.0
    if "GB202" in name_up or "5090" in name_up:
        return "GB202", 2400.0
    if "GA102" in name_up or "3090" in name_up or "3080" in name_up or "A6000" in name_up:
        return "GA102", 1920.0
    if "A100" in name_up:
        return "GA100", 1410.0
    if "H100" in name_up or "H200" in name_up:
        return "GH100", 1830.0
    if math.isfinite(max_sm_mhz) and max_sm_mhz > 0.0:
        return "GENERIC", round(0.75 * max_sm_mhz, 1)
    return "GENERIC", 1920.0


def detect_live_gpu_profile(gpu_index: int = 0) -> Optional[Dict[str, object]]:
    """
    Auto-detects active NVIDIA GPU name, architecture tier, conservative locked clock floor,
    rated power limit, and VRAM capacity via nvidia-smi. Returns None if unavailable.
    """
    def _pf(tok: str) -> float:
        s = tok.strip()
        if not s or s.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]"):
            return float("nan")
        try:
            return float(s)
        except ValueError:
            return float("nan")

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.max.sm,power.limit,power.default_limit,memory.total",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu_index),
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    lines = proc.stdout.strip().splitlines()
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 5:
        return None

    gpu_name = parts[0]
    max_sm_mhz = _pf(parts[1])
    power_lim_w = _pf(parts[2])
    power_def_w = _pf(parts[3])
    vram_total_mib = _pf(parts[4])

    arch_tag, floor_mhz = _infer_arch_and_floor(gpu_name, max_sm_mhz)
    cap_w = power_lim_w if (math.isfinite(power_lim_w) and power_lim_w > 0.0) else (
        power_def_w if (math.isfinite(power_def_w) and power_def_w > 0.0) else None
    )
    return {
        "gpu_name": gpu_name,
        "arch": arch_tag,
        "locked_clock_floor_mhz": floor_mhz,
        "max_sm_clock_mhz": max_sm_mhz,
        "power_cap_watts": cap_w,
        "vram_capacity_gb": (vram_total_mib / 1024.0) if math.isfinite(vram_total_mib) else float("nan"),
    }


class ClosedLoopHardwareGovernor:
    def __init__(
        self,
        arch: str = "AD102",
        initial_tau_sieve: float = 0.040,
        tau_min: float = 0.015,
        tau_max: float = 0.150,
        max_delta_q_for_offload: int = 1,
        vram_watermark: float = 0.80,
        clock_poll_interval_layers: int = 16,
        clock_sag_threshold: float = 0.02,
        gpu_index: int = 0,
        stock_safe_floor_mhz: Optional[float] = None,
        thermal_crit_c: float = 88.0,
        clock_backoff_step_mhz: float = 45.0,
        pci_bdf: str = "",
    ) -> None:
        arch_upper = arch.upper()
        self.detected_gpu_name: Optional[str] = None
        self.detected_power_cap_watts: Optional[float] = None
        if arch_upper == "AUTO":
            prof = detect_live_gpu_profile(gpu_index=gpu_index)
            if prof is not None:
                self.arch = str(prof["arch"])
                self.locked_clock_floor_mhz = float(prof["locked_clock_floor_mhz"])
                self.detected_gpu_name = str(prof["gpu_name"])
                self.detected_power_cap_watts = prof["power_cap_watts"]  # type: ignore[assignment]
            else:
                self.arch = "GENERIC"
                self.locked_clock_floor_mhz = 1920.0
        elif arch_upper == "AD102":
            self.arch = arch
            self.locked_clock_floor_mhz = 2520.0
        elif arch_upper in ("AD107", "RTX_4060_LAPTOP"):
            self.arch = arch
            self.locked_clock_floor_mhz = 1800.0
        else:
            self.arch = arch
            self.locked_clock_floor_mhz = 1920.0
        self.tau_sieve = initial_tau_sieve
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.max_delta_q_for_offload = max_delta_q_for_offload
        self.vram_watermark = vram_watermark
        self.clock_poll_interval_layers = clock_poll_interval_layers
        self.clock_sag_threshold = clock_sag_threshold
        self.stock_safe_floor_mhz = (
            float(stock_safe_floor_mhz)
            if stock_safe_floor_mhz is not None
            else min(self.locked_clock_floor_mhz, 900.0)
        )
        self.thermal_crit_c = float(thermal_crit_c)
        self.clock_backoff_step_mhz = float(clock_backoff_step_mhz)
        self.pci_bdf = pci_bdf
        self.backoff_events = 0

    def route_moe_and_regulate_sieve(
        self,
        sample: HardwareTelemetrySample,
        is_prefill_or_short_decode: bool = False,
    ) -> Dict[str, object]:
        """
        Executes closed-loop routing and Tiled-CBC threshold regulation for a single transformer layer.
        """
        # 1. Chorus Queue-Pressure-Guided AMX Offload Decision
        if is_prefill_or_short_decode:
            execution_target = "GPU_STREAM_0_TENSOR_CORE"
        elif sample.delta_q <= self.max_delta_q_for_offload and sample.vram_pressure >= self.vram_watermark:
            execution_target = "HOST_AMX_1GB_HUGEPAGE_RING"
        elif sample.delta_q <= self.max_delta_q_for_offload:
            execution_target = "COOPERATIVE_GPU_PLUS_HOST_AMX"
        else:
            # Host AMX ring has backlog (Delta_Q > 1): retain on GPU Stream 0 to prevent 215.9% p99 stall
            execution_target = "GPU_STREAM_0_BACKPRESSURE_FALLBACK"

        # 2. Active Clock-Floor & Power-Brake Governor (polls every 16 layers, or immediately on fault)
        # docs/12 4.31: Python's max(0.0, float("nan")) returns 0.0 (because nan > 0.0 is False), which used to turn
        # a NaN clock reading into sag_frac = 0.0 <= 0.01 and trigger RELAX_SIEVE_-2%_RESTORE_DENSITY. Guard finite
        # telemetry explicitly so non-finite readings hold tau_sieve, matching C nvrm_poll_and_adjust_sieve.
        governor_action = "HOLD"
        if not math.isfinite(sample.locked_clock_floor_mhz):
            floor_mhz = float("nan")
        elif sample.locked_clock_floor_mhz > 0.0:
            floor_mhz = sample.locked_clock_floor_mhz
        else:
            floor_mhz = self.locked_clock_floor_mhz
        telemetry_finite = (
            math.isfinite(floor_mhz)
            and math.isfinite(sample.effective_sm_clock_mhz)
            and math.isfinite(sample.board_power_watts)
            and math.isfinite(sample.power_cap_watts)
        )
        if not math.isfinite(floor_mhz) or not math.isfinite(sample.effective_sm_clock_mhz):
            sag_frac = float("nan")
        elif floor_mhz > 0.0:
            sag_frac = max(0.0, (floor_mhz - sample.effective_sm_clock_mhz) / floor_mhz)
        else:
            sag_frac = 0.0

        thermal_trip = math.isfinite(sample.gpu_temp_c) and sample.gpu_temp_c >= self.thermal_crit_c
        if sample.numerical_or_ce_fault or thermal_trip:
            self.locked_clock_floor_mhz = max(
                self.stock_safe_floor_mhz,
                self.locked_clock_floor_mhz - self.clock_backoff_step_mhz,
            )
            self.tau_sieve = min(self.tau_max, self.tau_sieve * 1.08)
            self.backoff_events += 1
            governor_action = "BACKOFF_CLOCK_AND_RAISE_SIEVE"
            return {
                "layer_idx": sample.layer_idx,
                "delta_q": sample.delta_q,
                "clock_sag_pct": sag_frac * 100.0,
                "execution_target": execution_target,
                "governor_action": governor_action,
                "tau_sieve": self.tau_sieve,
                "locked_clock_floor_mhz": self.locked_clock_floor_mhz,
            }

        if not sample.power_telemetry_is_live:
            # Guard against synthetic PMGR wattage when sensor probe fails (Issue #136)
            if (
                self.clock_poll_interval_layers > 0
                and sample.layer_idx % self.clock_poll_interval_layers == 0
                and math.isfinite(sag_frac)
                and sag_frac > 0.05
            ):
                self.tau_sieve = min(self.tau_max, self.tau_sieve * 1.05)
                governor_action = "RAISE_SIEVE_+5%_SHED_POWER"
            else:
                governor_action = "HOLD_SYNTHETIC_POWER"
        elif (
            self.clock_poll_interval_layers > 0
            and sample.layer_idx % self.clock_poll_interval_layers == 0
            and telemetry_finite
            and floor_mhz > 0.0
            and sample.power_cap_watts > 0.0
        ):
            if (
                sag_frac > self.clock_sag_threshold
                and sample.board_power_watts >= 0.90 * sample.power_cap_watts
            ):
                # Power-cap arbitration drooped SM clock by > 2% near TDP: raise tau_sieve by +5%
                self.tau_sieve = min(self.tau_max, self.tau_sieve * 1.05)
                governor_action = "RAISE_SIEVE_+5%_SHED_POWER"
            elif (
                sag_frac <= 0.01
                and sample.board_power_watts < 0.88 * sample.power_cap_watts
            ):
                # Ample thermal/power headroom and clock within 1% GPUBoost bin: relax tau_sieve by -2%
                self.tau_sieve = max(self.tau_min, self.tau_sieve * 0.98)
                governor_action = "RELAX_SIEVE_-2%_RESTORE_DENSITY"

        return {
            "layer_idx": sample.layer_idx,
            "delta_q": sample.delta_q,
            "clock_sag_pct": sag_frac * 100.0,
            "execution_target": execution_target,
            "governor_action": governor_action,
            "tau_sieve": self.tau_sieve,
            "locked_clock_floor_mhz": self.locked_clock_floor_mhz,
        }


class PerBdfGovernorRegistry:
    """
    Maintains independent ClosedLoopHardwareGovernor instances keyed by PCI BDF string
    (e.g. '0000:81:00.0', '0000:82:00.0') for heterogeneous multi-GPU nodes (#130).
    """

    def __init__(self) -> None:
        self.governors: Dict[str, ClosedLoopHardwareGovernor] = {}

    def register(self, pci_bdf: str, governor: ClosedLoopHardwareGovernor) -> None:
        governor.pci_bdf = pci_bdf
        self.governors[pci_bdf] = governor

    def regulate(
        self,
        pci_bdf: str,
        sample: HardwareTelemetrySample,
        is_prefill_or_short_decode: bool = False,
    ) -> Dict[str, object]:
        if pci_bdf not in self.governors:
            self.governors[pci_bdf] = ClosedLoopHardwareGovernor(arch="GENERIC", pci_bdf=pci_bdf)
        return self.governors[pci_bdf].route_moe_and_regulate_sieve(
            sample, is_prefill_or_short_decode=is_prefill_or_short_decode
        )


def poll_linux_hwmon_telemetry(
    hwmon_dir: str,
    layer_idx: int = 0,
    gpu_ready_seq: int = 0,
    cpu_done_seq: int = 0,
    vram_used_gb: float = 0.0,
    vram_capacity_gb: float = 24.0,
    locked_clock_floor_mhz: float = 0.0,
    pci_bdf: str = "",
) -> Optional[HardwareTelemetrySample]:
    """
    Reads native Linux /sys/class/hwmon/hwmonX/ channels exposed by nvidia_rs.ko:
      - temp1_input (millidegrees C), temp1_crit
      - power1_average (microwatts), power1_cap (microwatts)
      - gpc_clock_mhz
    When power1_average is absent or returns <= 0 (-ENODATA in hwmon_adapter.c when
    PMGR sensor probe fails), sets power_telemetry_is_live=False (Issue #136).
    """
    if not os.path.isdir(hwmon_dir):
        return None

    def _read_int(fname: str) -> Optional[int]:
        p = os.path.join(hwmon_dir, fname)
        if not os.path.isfile(p):
            return None
        try:
            with open(p, "r", encoding="utf-8") as fh:
                return int(fh.read().strip())
        except (OSError, ValueError):
            return None

    temp_mc = _read_int("temp1_input")
    power_uw = _read_int("power1_average")
    power_cap_uw = _read_int("power1_cap")
    gpc_mhz = _read_int("gpc_clock_mhz")

    gpu_temp_c = (float(temp_mc) / 1000.0) if temp_mc is not None else float("nan")
    sm_clock = float(gpc_mhz) if gpc_mhz is not None else float("nan")
    cap_watts = (float(power_cap_uw) / 1_000_000.0) if (power_cap_uw is not None and power_cap_uw > 0) else 300.0
    if power_uw is not None and power_uw > 0:
        board_watts = float(power_uw) / 1_000_000.0
        power_live = True
    else:
        board_watts = float("nan")
        power_live = False

    return HardwareTelemetrySample(
        layer_idx=layer_idx,
        gpu_ready_seq=gpu_ready_seq,
        cpu_done_seq=cpu_done_seq,
        vram_used_gb=vram_used_gb,
        vram_capacity_gb=vram_capacity_gb,
        effective_sm_clock_mhz=sm_clock,
        locked_clock_floor_mhz=locked_clock_floor_mhz,
        board_power_watts=board_watts,
        power_cap_watts=cap_watts,
        power_telemetry_is_live=power_live,
        gpu_temp_c=gpu_temp_c,
        numerical_or_ce_fault=False,
        pci_bdf=pci_bdf,
    )


def poll_live_gpu_telemetry(
    layer_idx: int = 0,
    gpu_ready_seq: int = 0,
    cpu_done_seq: int = 0,
    gpu_index: int = 0,
    locked_clock_floor_mhz: float = 0.0,
    fallback_power_cap_watts: Optional[float] = None,
) -> Optional[HardwareTelemetrySample]:
    """
    Polls live GPU memory, SM clock, and board power telemetry via nvidia-smi on Windows or Linux.
    Returns None when nvidia-smi is unavailable or fails.
    """
    def _parse_float(tok: str, default: float) -> float:
        s = tok.strip()
        if not s or s.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]"):
            return default
        try:
            return float(s)
        except ValueError:
            return default

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,clocks.sm,power.draw,power.limit,power.default_limit",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu_index),
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    line = proc.stdout.strip().splitlines()
    if not line:
        return None
    parts = line[0].split(",")
    if len(parts) < 5:
        return None

    vram_used_gb = _parse_float(parts[0], 0.0) / 1024.0
    vram_total_gb = _parse_float(parts[1], 0.0) / 1024.0
    sm_clock_mhz = _parse_float(parts[2], float("nan"))
    power_draw_w = _parse_float(parts[3], float("nan"))
    power_cap_w = _parse_float(parts[4], float("nan"))
    default_cap_w = _parse_float(parts[5], float("nan")) if len(parts) > 5 else float("nan")
    if not (math.isfinite(power_cap_w) and power_cap_w > 0.0):
        if fallback_power_cap_watts is not None and fallback_power_cap_watts > 0.0:
            power_cap_w = float(fallback_power_cap_watts)
        elif math.isfinite(default_cap_w) and default_cap_w > 0.0:
            power_cap_w = default_cap_w
        else:
            power_cap_w = 45.0

    return HardwareTelemetrySample(
        layer_idx=layer_idx,
        gpu_ready_seq=gpu_ready_seq,
        cpu_done_seq=cpu_done_seq,
        vram_used_gb=vram_used_gb,
        vram_capacity_gb=vram_total_gb,
        effective_sm_clock_mhz=sm_clock_mhz,
        locked_clock_floor_mhz=locked_clock_floor_mhz,
        board_power_watts=power_draw_w,
        power_cap_watts=power_cap_w,
    )


def main() -> None:
    print("================================================================================")
    print("  WORKSTREAM 7B: CLOSED-LOOP TELEMETRY GOVERNOR (CHORUS + NVRM CLOCK ARBITRATION)")
    print("================================================================================\n")

    gov = ClosedLoopHardwareGovernor(arch="AD102", initial_tau_sieve=0.040)
    trace: List[HardwareTelemetrySample] = [
        HardwareTelemetrySample(0,  10, 10, 20.5, 24.0, 2520.0, 2520.0, 410.0, 450.0),
        HardwareTelemetrySample(16, 14, 13, 21.0, 24.0, 2445.0, 2520.0, 448.0, 450.0), # 3.0% clock sag -> +5% tau
        HardwareTelemetrySample(32, 19, 16, 21.2, 24.0, 2430.0, 2520.0, 449.0, 450.0), # Delta_Q=3 stall avoidance + +5% tau
        HardwareTelemetrySample(48, 22, 22, 18.0, 24.0, 2520.0, 2520.0, 380.0, 450.0), # Clock recovered -> relax -2%
    ]

    print(f"{'Layer':>5} | {'Delta_Q':>7} | {'Clock (MHz)':>11} | {'Sag %':>6} | {'Target Route':<34} | {'Governor Action':<28} | {'tau_sieve':>9}")
    print("-" * 116)
    results = []
    for s in trace:
        r = gov.route_moe_and_regulate_sieve(s)
        results.append(r)
        print(
            f"{s.layer_idx:>5} | {r['delta_q']:>7} | {s.effective_sm_clock_mhz:>11.1f} | "
            f"{r['clock_sag_pct']:>5.2f}% | {str(r['execution_target']):<34} | "
            f"{str(r['governor_action']):<28} | {r['tau_sieve']:>9.5f}"
        )
    print("-" * 116)

    assert results[0]["execution_target"] == "HOST_AMX_1GB_HUGEPAGE_RING"
    assert results[1]["governor_action"] == "RAISE_SIEVE_+5%_SHED_POWER"
    assert abs(float(results[1]["tau_sieve"]) - 0.0420) < 1e-6
    assert results[2]["execution_target"] == "GPU_STREAM_0_BACKPRESSURE_FALLBACK"
    assert abs(float(results[2]["tau_sieve"]) - 0.0441) < 1e-6
    # docs/12 4.31 regression: NaN clock or power telemetry must HOLD tau_sieve (max(0.0, nan) == 0.0 used to relax it)
    tau_before = gov.tau_sieve
    r_nan = gov.route_moe_and_regulate_sieve(
        HardwareTelemetrySample(64, 24, 24, 18.0, 24.0, float("nan"), 2520.0, 350.0, 450.0)
    )
    assert r_nan["governor_action"] == "HOLD" and gov.tau_sieve == tau_before, r_nan
    r_nan_floor = gov.route_moe_and_regulate_sieve(
        HardwareTelemetrySample(64, 24, 24, 18.0, 24.0, 2520.0, float("nan"), 350.0, 450.0)
    )
    assert r_nan_floor["governor_action"] == "HOLD" and gov.tau_sieve == tau_before, r_nan_floor
    gov_auto = ClosedLoopHardwareGovernor(arch="AUTO")
    assert math.isfinite(gov_auto.locked_clock_floor_mhz) and gov_auto.locked_clock_floor_mhz > 0.0
    assert _infer_arch_and_floor("NVIDIA GeForce RTX 4060 Laptop GPU", 3105.0) == ("AD107", 1800.0)
    assert _infer_arch_and_floor("NVIDIA RTX 4090", 2520.0) == ("AD102", 2520.0)

    # Per-BDF governor registry, synthetic-power guard (#136), and fault backoff (#76/#130)
    reg = PerBdfGovernorRegistry()
    reg.register("0000:81:00.0", ClosedLoopHardwareGovernor(arch="GENERIC", stock_safe_floor_mhz=900.0))
    reg.register("0000:82:00.0", ClosedLoopHardwareGovernor(arch="GENERIC", stock_safe_floor_mhz=900.0))
    reg.governors["0000:81:00.0"].locked_clock_floor_mhz = 1107.0
    reg.governors["0000:82:00.0"].locked_clock_floor_mhz = 1107.0

    res_syn = reg.regulate(
        "0000:81:00.0",
        HardwareTelemetrySample(16, 1, 1, 12.0, 32.0, 1107.0, 0.0, 45.0, 300.0, power_telemetry_is_live=False),
    )
    assert res_syn["governor_action"] == "HOLD_SYNTHETIC_POWER"

    res_fault = reg.regulate(
        "0000:81:00.0",
        HardwareTelemetrySample(17, 1, 1, 12.0, 32.0, 1107.0, 0.0, 250.0, 300.0, numerical_or_ce_fault=True),
    )
    assert res_fault["governor_action"] == "BACKOFF_CLOCK_AND_RAISE_SIEVE"
    assert reg.governors["0000:81:00.0"].locked_clock_floor_mhz == 1062.0
    assert reg.governors["0000:82:00.0"].locked_clock_floor_mhz == 1107.0

    # Linux /sys/class/hwmon polling test (both live power and missing power -ENODATA)
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "temp1_input"), "w", encoding="utf-8") as f:
            f.write("64000\n")
        with open(os.path.join(tmpdir, "power1_average"), "w", encoding="utf-8") as f:
            f.write("215000000\n")
        with open(os.path.join(tmpdir, "power1_cap"), "w", encoding="utf-8") as f:
            f.write("300000000\n")
        with open(os.path.join(tmpdir, "gpc_clock_mhz"), "w", encoding="utf-8") as f:
            f.write("1290\n")
        hw_live = poll_linux_hwmon_telemetry(tmpdir, layer_idx=16, pci_bdf="0000:81:00.0")
        assert hw_live is not None and hw_live.power_telemetry_is_live is True
        assert abs(hw_live.gpu_temp_c - 64.0) < 1e-6 and abs(hw_live.board_power_watts - 215.0) < 1e-6

        os.remove(os.path.join(tmpdir, "power1_average"))
        hw_nolive = poll_linux_hwmon_telemetry(tmpdir, layer_idx=32, pci_bdf="0000:81:00.0")
        assert hw_nolive is not None and hw_nolive.power_telemetry_is_live is False

    print(f"[+] AUTO governor profile: arch={gov_auto.arch}, floor={gov_auto.locked_clock_floor_mhz:.0f} MHz, gpu={gov_auto.detected_gpu_name}")
    print("[+] PASS: Closed-loop Chorus AMX offload routing, per-BDF backoff, hwmon reader, and NVRM clock-sag governor verified.")


if __name__ == "__main__":
    main()
