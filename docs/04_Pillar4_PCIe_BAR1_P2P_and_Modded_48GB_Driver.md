# 04. Pillar 4: High-Throughput Interconnect Research (PCIe Resizable BAR1 P2P, Dynamic Apertures, and Hardware State Recovery)

## 1. Open Kernel Module Integration (`open-gpu-kernel-modules`)

All three hardware-state and bus-fabric modifications are unified directly as reference patches against NVIDIA's GPL-2.0/MIT `open-gpu-kernel-modules` repository (`src/nvidia/` and `kernel-open/nvidia/`) under [`kernel_driver_patch/`](../kernel_driver_patch/nv_gpu_ops_and_s3_unlock.c), paired with the standalone C11 behavioral verification harness `nv_gpu_ops_and_s3_unlock.c` (`O3`).

### Target Inter-GPU PCIe DMA Throughput & Latency Baselines (`p2pBandwidthLatencyTest` Literature / Analytical Reference)

| Inter-GPU PCIe Transfer Regime | Stock Driver (P2P Blocked / Host Bounce Buffer) | Patched BAR1 P2P Unlocked (`GMMU_APERTURE_SYS_NONCOH`) | Measured System Gain |
| :--- | :--- | :--- | :--- |
| **Unidirectional PCIe Transfer (Gen5)** | $24.0\text{ GB/s}$ | $28.0\text{ GB/s}$ | $+17\%$ |
| **Bidirectional Transfer (PCIe Gen5 x8/x8)** | $30.0\text{ GB/s}$ | $56.0\text{ GB/s}$ | $+87\%$ |
| **Bidirectional Transfer (PCIe Gen5 x16/x16)** | $60.0\text{ GB/s}$ | $112.0\text{ GB/s}$ | $+87\%$ |
| **One-Way Transfer Latency Overhead** | $14.00\ \mu\text{s}$ | $0.48\ \mu\text{s}$ | $-96.6\%$ ($29.2\times$ faster) |

---

## 2. GSP Firmware Registry Gate (`590.x+`) & Static BAR1 P2P (`24GB / 32GB` Cards)

1. **GSP Firmware `RMDisableFeatureDisablement=1` (`gsp_elf_9.bin`, `FUN_0101d664`):**
   - On driver branches 590.x and later (including Blackwell `GB202` RTX 5090), the RISC-V GSP firmware enforces GeForce SKU feature disablement and executes a RISC-V `ebreak` trap (`Xid 119` / `Xid 120`) when a consumer GPU invokes P2P RPCs without GSP authorization.
   - Reverse engineering of the ~12 KB registry parser `FUN_0101d664` inside `gsp_elf_9.bin` identified the undocumented registry key `RMDisableFeatureDisablement=1`.
   - Passing `options nvidia NVreg_RegistryDwords="RMDisableFeatureDisablement=1;EnableResizableBar=1"` in [`kernel_driver_patch/nvidia-p2p.conf`](../kernel_driver_patch/nvidia-p2p.conf) (paired with `iommu=pt` on AMD platforms) disables the GSP-side GeForce SKU gate and `ebreak` crash guards.
2. **Kernel-Level Static BAR1 P2P (`550.x` through `615.x`):**
   - In `src/nvidia/src/kernel/gpu/bus/arch/maxwell/kern_bus_gm107.c` and `src/nvidia/src/kernel/gpu/bus/arch/hopper/kern_bus_gh100.c`, calling `kbusEnableStaticBar1Mapping_GH100(pGpu, pKernelBus, gfid)` maps the GPU's physical framebuffer `[0, fbLength)` 1:1 into the $32\text{ GB}$ BAR1 aperture when `bar1[gfid].apertureLength >= pGpu->fbLength`.
   - In `src/nvidia/src/kernel/gpu/uvm/nv_gpu_ops.c` (`nvGpuOpsBuildExternalAllocPtes`), consumer GMMUs fault on `GMMU_APERTURE_PEER` (`0x1U`) PTEs (`FAULT_INFO_TYPE_UNSUPPORTED_KIND ACCESS_TYPE_VIRT_WRITE`). Remapping `*pAperture = GMMU_APERTURE_SYS_NONCOH` (`0x2U`) routes peer BAR1 physical addresses over the non-coherent system memory PCIe aperture at full DMA bandwidth.

---

## 3. Dynamic Per-Allocation BAR1 Indirection for Hardware-Modded 48GB RTX 4090 Cards

Hardware-modded $48\text{ GB}$ RTX 4090 cards (clamshell 24-chip GDDR6X PCB) run a VBIOS that exposes a **$32\text{ GB}$ BAR1 aperture** for **$48\text{ GB}$ of physical VRAM** ($\text{BAR1} = 32\text{ GB} < \text{FB} = 48\text{ GB}$). Because `kbusEnableStaticBar1Mapping_GH100` requires $\text{BAR1} \ge \text{FB}$, static BAR1 fails to enable (`bStaticBar1Enabled = NV_FALSE`), and any allocation above $32\text{ GB}$ in FB overshoots the $32\text{ GB}$ BAR1 boundary.

In [`kernel_driver_patch/nv_gpu_ops_and_s3_unlock.c`](../kernel_driver_patch/nv_gpu_ops_and_s3_unlock.c) and [`kernel_driver_patch/02-dynamic-bar1-48gb-and-noncoh-pte.patch`](../kernel_driver_patch/02-dynamic-bar1-48gb-and-noncoh-pte.patch):
1. **On-Demand GMMU BAR1 Slot Allocation (`_nvGpuOpsDynBar1GetOrCreate` / `kbusMapFbAperture_HAL`):**
   - When `kbusIsStaticBar1Enabled_HAL` is `NV_FALSE`, `nvGpuOpsBuildExternalAllocPtes_Unified` invokes `kbusMapFbAperture_HAL(pRemoteGpu, pRemoteBus, pMemDesc, offset, &dynBar1VirtOffset, &mapLen, BUS_MAP_FB_FLAGS_MAP_UNICAST | BUS_MAP_FB_FLAGS_PREFER_CONTIGUOUS, NULL)`.
   - This allocates a virtual address slot `dynBar1VirtOffset` inside the target GPU's $32\text{ GB}$ BAR1 VA space and programs the target GPU's GMMU BAR1 page tables to translate that slot to the actual high-memory physical FB pages (even at $[32\text{ GB}, 48\text{ GB})$).
2. **`MEMORY_DESCRIPTOR` Ownership Fix (`pRemoteGpu` vs. `pMappingGpu`) for `osIovaMap` / `nv_dma_map_peer`:**
   - When constructing the BAR1 window `MEMORY_DESCRIPTOR`, its owning GPU pointer `pMemDesc->pGpu` must be set to **`pRemoteGpu`** (the peer GPU whose BAR1 is targeted) rather than `pMappingGpu`. Inside `osIovaMap`, checking `pMappingGpu != pMemDesc->pGpu` triggers cross-device `nv_dma_map_peer()` over PCIe rather than taking the local DMA path and failing with `NV_ERR_INVALID_STATE` (`0x40`).

---

## 4. Root-Cause Breakdown of `open-gpu-kernel-modules` Issues #1134, #1187, and #1314

1. **Issues #1134 & #1187 (Small-BAR1 VA Exhaustion, `__nv_drm_gem_nvkms_map` Overflow, and `Xid 31 / 79 / 154`):**
   - On systems with Resizable BAR disabled or early October 2020 RTX 3090 VBIOSes (`94.02.26.48.*`) that cap BAR1 at $256\text{ MB}$, `nvidia-smi topo -p2p rw` reports `GNS`. Exhausting the $256\text{ MB}$ BAR1 VA space or allowing `__nv_drm_gem_nvkms_map` to request a range spanning across the end of BAR1 into BAR3 triggers Copy Engine MMU faults (`Xid 31`), `Xid 79` (GPU fallen off the bus), or `Xid 154` RC watchdog hard locks.
2. **Issue #1314 (`CTRL_PERF_LIMITS_SET_STATUS_V2` Post-Arbitration Clock Collapse):**
   - Locking GPU clocks via `nvmlDeviceSetGpuLockedClocks` (`NV_ESC_RM_CONTROL` $\rightarrow$ `rpcRmApiControl_GSP`, GSP RPC 172 `CTRL_PERF_LIMITS_SET_STATUS_V2`) sets only the pre-arbitration request floor. When board power approaches the $420\text{ to }450\text{ W}$ cap on unlocked silicon, the GSP arbiter silently overrides the locked clock floor without raising a violation flag, requiring the closed-loop governor in Pillar 5 to poll effective post-arbitration SM clocks directly.

---

## 5. Static RM Restriction Audits, ReBAR Negotiation, `dma-buf` / `P2PDMA`, and Generation-Safe Teardown (`nvdriver` Study)

Static reverse-engineering audits documented alongside the clean-room Rust driver `nvdriver` (`nvidia_rs.ko`) confirm the exact closed-driver enforcement tables in `nv-kernel.o_binary` (580.178.04 / 620.73.04) and motivate the Wave 3 defensive expansions integrated across [`kernel_driver_patch/`](../kernel_driver_patch/), [`hetero_runtime/`](../hetero_runtime/), and [`kinesis_unified/`](../kinesis_unified/):

1. **580.x / 620.x Software-Gated P2P Tables (`_nv058012rm`, `_nv049874rm`, `0x503c`):**
   - `_nv058012rm` (`0x05d59820`) scans a 50-entry chipset and brand matrix whose first three entries unconditionally zero P2P capabilities (`caps = 0x00`) for Ampere+ GeForce (`0x10`), Ampere+ Titan (`0x08`), and Blackwell+ fuse-gated GPUs (`0x40`) *before* checking PCIe switch allowlists (`bBehindBridge`), while `_nv049874rm` sets the BAR1-P2P-disabled bit (`0x800`) and `_nv059452rm` gates `NV50_THIRD_PARTY_P2P` (`0x503c`).
   - [`kernel_driver_patch/nvidia-p2p.conf`](../kernel_driver_patch/nvidia-p2p.conf) sets the expanded registry tuple `RMDisableFeatureDisablement=1;EnableResizableBar=1;RMDynBar1P2PEnable=1;RMForceP2PType=2;RMRestrictProfilingToAdminUsers=0`.

2. **Automatic Resizable BAR1 `-ENOSPC` Step-Down & ReBAR Utility (`pci_adapter.c`):**
   - On server motherboards with constrained PCIe bridge windows, probing the largest ReBAR capability bit can return `-ENOSPC` or leave BAR1/BAR3 `IORESOURCE_UNSET`. `nv_pci_try_resize_bar1()` in [`kernel_driver_patch/nv_gpu_ops_and_s3_unlock.c`](../kernel_driver_patch/nv_gpu_ops_and_s3_unlock.c) models disabling `PCI_COMMAND_MEMORY`, stepping down cleanly through supported size orders on `-ENOSPC`, rolling back to `old_order` on assignment failure, and restoring decode. [`kernel_driver_patch/resize_bar1_rebar.sh`](../kernel_driver_patch/resize_bar1_rebar.sh) provides the matching Linux sysfs configuration helper with non-NVIDIA sibling-device protection.

3. **47-Bit Streaming DMA Mask Widening & Active-Mapping Lock (`Issues #25 / #63`):**
   - Starting from a conservative 32-bit DMA mask fails context bring-up on hosts with >4 GiB physical RAM above the 32-bit boundary; widening to 47 bits (`nv_pci_negotiate_dma_mask`) while rejecting mask changes whenever `dma_users > 0` (`-EBUSY`) prevents mid-flight address truncation.

4. **Native Linux `dma-buf` (4 KiB) + `P2PDMA` (64 KiB) Export & Generation-Tagged Handles (`Issues #118 / #126 / #142`):**
   - `nv_dmabuf_export_bar1` (with the scatterlist 32-bit `U32_MAX` length guard) and `nv_p2p_get_bar1_pages_64k` model zero-copy NIC/NVMe/host-RAM BAR1 aperture sharing without proprietary `nvidia-peermem`.
   - `DynBar1MappingHandle` pairs slot index, `fbPhysOffset`, and a monotonic 64-bit `generation` epoch so stale async teardown after CE scrub timeouts cannot double-decrement a reused slot's refcount.

5. **Level-0 `FEAT_PLM` Probe vs. Falcon HS Escalation & Mixed-Generation P2P (`ada_tensor_unlock.rs` & `Issue #132`):**
   - `nv_ada_probe_and_unlock_speed_select()` contrasts a Level-0 BAR0 MMIO write (which returns `NV_ERR_NOT_SUPPORTED` / `PlmLocked` once VBIOS `FWSEC` locks `FEAT_PLM`) with SEC2 Falcon Level-3 HS escalation, and `nv_p2p_evaluate_hetero_pair()` models `GMMU_APERTURE_SYS_NONCOH` BAR1 P2P routing across mixed Pre-GSP + GSP-RM pairs (e.g., `GV100` + `GB20x`).
