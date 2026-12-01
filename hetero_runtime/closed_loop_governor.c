// File: hetero_runtime/closed_loop_governor.c
// C Runtime Implementation of the Closed-Loop Hardware Telemetry Governor
// (Chorus Queue-Pressure Scheduler + NVRM / NVML Clock-Floor Arbitration)
// Build: gcc -O3 -std=c11 -o test_governor_c closed_loop_governor.c

#include <stdio.h>
#include <stdint.h>
#include <stdatomic.h>
#include <math.h>
#include <assert.h>

typedef enum {
    ROUTE_GPU_STREAM_0_TENSOR_CORE = 0,
    ROUTE_HOST_AMX_1GB_HUGEPAGE_RING = 1,
    ROUTE_COOPERATIVE_GPU_PLUS_HOST_AMX = 2,
    ROUTE_GPU_STREAM_0_BACKPRESSURE_FALLBACK = 3
} MoERouteTarget;

typedef struct {
    uint32_t locked_clock_floor_mhz; // 1920 MHz (GA102) or 2520 MHz (AD102)
    float    tau_sieve;
    float    tau_min;
    float    tau_max;
    uint64_t max_delta_q_for_offload;
    float    vram_watermark;
} ClosedLoopGovernorState;

typedef struct {
    char     pci_bdf[20];
    uint32_t stock_safe_floor_mhz;
    float    thermal_limit_c;
    float    thermal_crit_c;
    uint32_t consecutive_faults;
    uint32_t backoff_events;
    ClosedLoopGovernorState gov;
} PerGpuBdfGovernor;

typedef enum {
    GOV_V2_HOLD = 0,
    GOV_V2_RAISE_SIEVE_SHED_POWER = 1,
    GOV_V2_RELAX_SIEVE = 2,
    GOV_V2_HOLD_SYNTHETIC_POWER = 3,
    GOV_V2_BACKOFF_CLOCK_AND_RAISE_SIEVE = 4
} GovernorV2Action;

static inline MoERouteTarget chorus_select_moe_route(
    const ClosedLoopGovernorState* gov,
    uint64_t gpu_ready_seq,
    uint64_t cpu_done_seq,
    float vram_pressure,
    int is_prefill_or_short_decode
) {
    if (is_prefill_or_short_decode) {
        return ROUTE_GPU_STREAM_0_TENSOR_CORE;
    }
    uint64_t delta_q = (gpu_ready_seq >= cpu_done_seq) ? (gpu_ready_seq - cpu_done_seq) : 0ULL;
    if (delta_q <= gov->max_delta_q_for_offload) {
        if (vram_pressure >= gov->vram_watermark) {
            return ROUTE_HOST_AMX_1GB_HUGEPAGE_RING;
        }
        return ROUTE_COOPERATIVE_GPU_PLUS_HOST_AMX;
    }
    return ROUTE_GPU_STREAM_0_BACKPRESSURE_FALLBACK;
}

static inline void nvrm_poll_and_adjust_sieve(
    ClosedLoopGovernorState* gov,
    uint32_t layer_idx,
    uint32_t effective_sm_clock_mhz,
    float board_power_watts,
    float power_cap_watts
) {
    if ((layer_idx & 15U) != 0U) {
        return; // Poll every 16 layers
    }
    float floor_f = (float)gov->locked_clock_floor_mhz;
    if (floor_f <= 0.0f || power_cap_watts <= 0.0f) {
        return; // unconfigured governor: avoid division by zero / NaN sag
    }
    float sag = (floor_f - (float)effective_sm_clock_mhz) / floor_f;
    // Only treat clock sag > 2.0% as a power-brake event when board power is near TDP (>= 90% cap)
    // so low-utilization P8/P5 idle downclocking is never misclassified as power throttling.
    if (sag > 0.02f && board_power_watts >= 0.90f * power_cap_watts) {
        float next_tau = gov->tau_sieve * 1.05f;
        gov->tau_sieve = (next_tau < gov->tau_max) ? next_tau : gov->tau_max;
    } else if (sag <= 0.01f && board_power_watts < 0.88f * power_cap_watts) {
        // Allow 1% hysteresis deadband (~15 MHz GPUBoost step bin) so tau_sieve never ratchets permanently
        float next_tau = gov->tau_sieve * 0.98f;
        gov->tau_sieve = (next_tau > gov->tau_min) ? next_tau : gov->tau_min;
    }
}

// Per-BDF adaptive fault backoff & synthetic-power guard (defends against nvdriver #76, #130, #136)
static inline GovernorV2Action nvrm_poll_and_adjust_sieve_v2(
    PerGpuBdfGovernor* per_gpu,
    uint32_t layer_idx,
    uint32_t effective_sm_clock_mhz,
    float board_power_watts,
    float power_cap_watts,
    int power_telemetry_is_live,
    float gpu_temp_c,
    int numerical_or_ce_fault
) {
    if (!per_gpu) {
        return GOV_V2_HOLD;
    }
    ClosedLoopGovernorState* gov = &per_gpu->gov;

    // 1. Immediate per-BDF adaptive clock backoff on numerical/CE fault or critical temperature
    int thermal_trip = (isfinite(gpu_temp_c) && per_gpu->thermal_crit_c > 0.0f && gpu_temp_c >= per_gpu->thermal_crit_c);
    if (numerical_or_ce_fault != 0 || thermal_trip) {
        per_gpu->consecutive_faults++;
        per_gpu->backoff_events++;
        if (gov->locked_clock_floor_mhz > per_gpu->stock_safe_floor_mhz) {
            uint32_t stepped = (gov->locked_clock_floor_mhz >= 45U) ? (gov->locked_clock_floor_mhz - 45U) : 0U;
            gov->locked_clock_floor_mhz = (stepped > per_gpu->stock_safe_floor_mhz)
                ? stepped
                : per_gpu->stock_safe_floor_mhz;
        }
        float next_tau = gov->tau_sieve * 1.08f;
        gov->tau_sieve = (next_tau < gov->tau_max) ? next_tau : gov->tau_max;
        return GOV_V2_BACKOFF_CLOCK_AND_RAISE_SIEVE;
    }
    per_gpu->consecutive_faults = 0U;

    if ((layer_idx & 15U) != 0U) {
        return GOV_V2_HOLD;
    }

    float floor_f = (float)gov->locked_clock_floor_mhz;
    if (floor_f <= 0.0f) {
        return GOV_V2_HOLD;
    }
    float sag = (floor_f - (float)effective_sm_clock_mhz) / floor_f;

    // 2. Guard against synthetic/unavailable PMGR power readings (Issue #136)
    if (power_telemetry_is_live == 0) {
        int temp_elevated = (isfinite(gpu_temp_c) && per_gpu->thermal_crit_c > 5.0f && gpu_temp_c >= (per_gpu->thermal_crit_c - 5.0f));
        if (sag > 0.02f && (temp_elevated || sag > 0.05f)) {
            float next_tau = gov->tau_sieve * 1.05f;
            gov->tau_sieve = (next_tau < gov->tau_max) ? next_tau : gov->tau_max;
            return GOV_V2_RAISE_SIEVE_SHED_POWER;
        }
        return GOV_V2_HOLD_SYNTHETIC_POWER;
    }

    // 3. Live power telemetry available: guard non-finite power before standard TDP regulation
    if (!isfinite(board_power_watts) || !isfinite(power_cap_watts) || power_cap_watts <= 0.0f) {
        return GOV_V2_HOLD;
    }
    float prev_tau = gov->tau_sieve;
    nvrm_poll_and_adjust_sieve(gov, layer_idx, effective_sm_clock_mhz, board_power_watts, power_cap_watts);
    if (gov->tau_sieve > prev_tau) {
        return GOV_V2_RAISE_SIEVE_SHED_POWER;
    }
    if (gov->tau_sieve < prev_tau) {
        return GOV_V2_RELAX_SIEVE;
    }
    return GOV_V2_HOLD;
}

int main(void) {
    ClosedLoopGovernorState gov = {2520U, 0.040f, 0.015f, 0.150f, 1ULL, 0.80f};
    MoERouteTarget r0 = chorus_select_moe_route(&gov, 10, 10, 0.85f, 0);
    assert(r0 == ROUTE_HOST_AMX_1GB_HUGEPAGE_RING);

    nvrm_poll_and_adjust_sieve(&gov, 16U, 2445U, 448.0f, 450.0f);
    assert(gov.tau_sieve > 0.0419f && gov.tau_sieve < 0.0421f);

    MoERouteTarget r1 = chorus_select_moe_route(&gov, 19, 16, 0.88f, 0);
    assert(r1 == ROUTE_GPU_STREAM_0_BACKPRESSURE_FALLBACK);

    // Per-BDF heterogeneous governors (#76, #130, #136)
    PerGpuBdfGovernor gpus[2] = {
        {"0000:81:00.0", 877U, 83.0f, 88.0f, 0U, 0U, {1107U, 0.040f, 0.015f, 0.150f, 1ULL, 0.80f}},
        {"0000:82:00.0", 877U, 83.0f, 88.0f, 0U, 0U, {1107U, 0.040f, 0.015f, 0.150f, 1ULL, 0.80f}}
    };

    // Synthetic power guard: do not relax tau_sieve based on synthetic low wattage
    GovernorV2Action a_syn = nvrm_poll_and_adjust_sieve_v2(&gpus[0], 16U, 1107U, 50.0f, 300.0f, 0, 62.0f, 0);
    assert(a_syn == GOV_V2_HOLD_SYNTHETIC_POWER);
    assert(gpus[0].gov.tau_sieve > 0.0399f && gpus[0].gov.tau_sieve < 0.0401f);

    // Thermal critical & numerical fault backoff only affects the faulted BDF (gpus[0])
    GovernorV2Action a_crit = nvrm_poll_and_adjust_sieve_v2(&gpus[0], 17U, 1107U, 250.0f, 300.0f, 1, 89.0f, 1);
    assert(a_crit == GOV_V2_BACKOFF_CLOCK_AND_RAISE_SIEVE);
    assert(gpus[0].gov.locked_clock_floor_mhz == 1062U);
    assert(gpus[0].backoff_events == 1U);
    assert(gpus[1].gov.locked_clock_floor_mhz == 1107U); // Sibling BDF untouched

    // NaN temperature and NaN power must NEVER trigger false thermal backoff or false sieve relaxation
    float tau_before_nan = gpus[1].gov.tau_sieve;
    GovernorV2Action a_nan = nvrm_poll_and_adjust_sieve_v2(&gpus[1], 32U, 1107U, nanf(""), 300.0f, 1, nanf(""), 0);
    assert(a_nan == GOV_V2_HOLD);
    assert(gpus[1].backoff_events == 0U);
    assert(gpus[1].gov.tau_sieve == tau_before_nan);

    printf("[+] PASS: C Closed-Loop Governor verified (tau_sieve = %.5f; per-BDF, NaN & synthetic-power guards OK).\n",
           gov.tau_sieve);
    return 0;
}
