# Track A — M6.3 Embedded Execution Feasibility Report

- **Hardware Timing Status:** `HARDWARE_MCU_TIMING = NOT VERIFIED` (host Python timing + `tracemalloc` + analytical cycle-model projections from published datasheets; NO chipset locked).
- **Partitioned Convolution Speedup (FP32):** `1124.3` MMACS/s (direct) -> **`319.7` MMACS/s** (uniform partitioned `P=10 x 64`), SRAM = **`1020.9` KB** (`728.4` KB persistent + `292.5` KB reused scratch).
- **End-to-End Electronic I/O Latency Budget (`K_io=1 @ 4 kHz`):** `0.550 ms` (`0.10 ms` ADC + `0.25 ms` TDM/DMA + `0.08 ms` FG ISR + `0.12 ms` DAC; BG 32 ms cadence adds zero FG path delay).

## 1. Precision & Fixed-Point Closed-Loop Accuracy (`R03 traffic`)

| Mode | dL (dB) | Delta vs FP64 | Cov3 (%) | Cov6 (%) | Worst P05 (dB) | Full SI OK | Host FG P99 (us) | Host BG P99 (us) |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| `float64_ref` | `5.974` | `+0.0000` | `95.3` | `53.0` | `0.000` | `PASS` | `454.9` | `11133.8` |
| `float32_compact` | `5.977` | `+0.0028` | `95.3` | `53.0` | `0.000` | `PASS` | `458.2` | `11444.4` |
| `fixed_q15_q31_emulated` | `5.966` | `-0.0085` | `95.3` | `53.0` | `0.000` | `PASS` | `456.8` | `10758.7` |

## 2. Simulated Deadline Failure & Recovery (`heapq` Async Scheduler)

| Scenario | BG Deadline (ms) | Launched | Commits | Misses | Stale Steps | dL (dB) | Worst P05 (dB) | Full SI OK |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `nominal_32ms_deadline` | `32.0` | 625 | 310 | 0 | 0 | `4.721` | `0.000` | `PASS` |
| `loaded_8ms_deadline` | `8.0` | 625 | 0 | 625 | 39893 | `0.000` | `0.000` | `PASS` |
| `severe_overload_0p2ms_deadline` | `0.2` | 625 | 0 | 625 | 39863 | `0.000` | `0.000` | `PASS` |

## 3. Candidate MCU/DSP Architecture Comparison (No Chipset Lock)

| Candidate Family | Clock (MHz) | On-Chip SRAM (KB) | Projected CPU (%) | Projected SRAM (%) | Headroom | Datasheet Ref |
|---|---:|---:|---:|---:|---|---|
| STMicroelectronics STM32H743 / H753 (Cortex-M7) | 480 | 1024 | `177.6%` | `99.7%` | `INSUFFICIENT` | ST DS12110 Rev 10 (480 MHz, 1 MB SRAM, 1027 DMIPS) |
| NXP i.MX RT1170 (Cortex-M7 + Cortex-M4 dual-core) | 1000 | 2048 | `76.1%` | `49.8%` | `TIGHT_SRAM_OR_CPU` | NXP IMXRT1170CEC Rev 3 (1 GHz M7 + 400 MHz M4, 2 MB OCRAM) |
| Analog Devices ADSP-21569 (SHARC+ DSP) | 1000 | 1664 | `26.6%` | `61.4%` | `COMFORTABLE` | ADI ADSP-21569 Datasheet Rev B (1 GHz SHARC+, 1.6 MB L1/L2 SRAM) |
| TI TMS320C6748 / AM2732 (C66x / C674x Floating-Point DSP) | 456 | 448 | `45.7%` | `227.9%` | `INSUFFICIENT` | TI SPRS590G (456 MHz C6748, 3648 MIPS / 2746 MFLOPS peak, 448 KB L1/L2/shared) |
| XMOS xcore.ai (XU316) Multicore Audio DSP | 600 | 1024 | `91.4%` | `99.7%` | `INSUFFICIENT` | XMOS XU316-1024 Datasheet (600 MHz, 1 MB SRAM, deterministic TDM/I2S) |
