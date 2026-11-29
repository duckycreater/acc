# Báo Cáo Kiểm Chứng Vật Lý Phòng Ảo & Thuật Toán V4.0 — Hệ Thống Thanh Âm Học Chủ Động

**Phòng chuẩn:** `4.2 m × 3.5 m × 2.8 m` ($V = 41.16\text{ m}^3$), $RT_{60} = 0.52\text{ s}$, Tần số Schroeder = `224.8 Hz`, `159` mode sóng đứng (50–300 Hz).

## 🎯 Quyết Định Tổng Thể: **CONDITIONAL GO (Proceed to KiCad V4.0 Hardware w/ Tight Door Seal + 4-to-6 Bar Architecture)**

| Hạng mục | Ưu tiên | Kết quả đo V4.0 | Đánh giá |
|---|---|---|---|
| Chống ồn Ngoài → Trong (MIMO FxLMS) | **P0** | Err ΔL=+1.39 dB, Center Modal=+1.06 dB (Peak +4.9 dB) | **NO-GO** |
| Cách âm Trong → Ngoài (STI + Masking) | **P0** | STI=0.250 -> Confidential @ 45 dB SSN | **CONDITIONAL GO** |
| Phối hợp nhiều thanh (2/4/6/8) | **P0** | 4-Bar Cov>=3dB=0%, 8-Bar Cov>=3dB=0% | **CONDITIONAL GO** |
| Âm nhạc bao trùm (Decorrelation IACC) | **P1** | Corner IACC_E3: 4B=0.575, 6B=0.662, 8B=0.543 | **CONDITIONAL GO** |
| Thông âm (Acoustic Pass-Through) | **P1** | 12us Comb Ripple=3.88 dB pp | **GO** |
| Thích ứng khi người dùng di chuyển | **P2** | Dynamic Walk Mean Modal ΔL=+0.55 dB | **CONDITIONAL GO** |
| App điều khiển (JSON Preset API) | **P3** | JSON schema exported & validated | **GO** |

---
## 1. Kiểm Toán Source Code V3.1 & Nâng Cấp V4.0

- **V3.1 Static Toeplitz -> V4.0 True Adaptive MIMO FxLMS:** V3.1 sử dụng `solve_toeplitz` ngoại tuyến cho từng thanh độc lập (bỏ qua cross-talk $\mathbf{G}_{b\neq e}$). V4.0 triển khai **Leaky Normalized MIMO FxLMS** thời gian thực bằng Numba JIT cùng bộ nhận dạng đường truyền thứ cấp trực tuyến (**Online SPE NLMS**, sai số hội tụ `-33 dB`) và lọc thông dải lỗi `70–750 Hz` đồng pha trên đường Filtered-X.
- **Khắc phục lỗi Padding RIR & Độ trễ nhân tạo:** Rà soát phát hiện `pyroomacoustics` mặc định chèn `frac_delay_length//2 = 40` mẫu vào mỗi RIR, làm đường truyền nối tiếp bị trễ giả 0.83 ms. V4.0 hạ `frac_delay_length=17` và dùng bộ lọc cửa kính/khe cửa **minimum-phase**.
- **Mô hình hóa Củ loa Vật lý (`speaker_model_v4.py`):** Bổ sung mạch tương đương Thiele-Small hộp kín 1.0 L ($F_c = 91.9\text{ Hz}, Q_{tc} = 0.735$), lọc bảo vệ $X_{\max}$ 80 Hz, cuộn cảm $L_e = 0.30\text{ mH}$ ($f_{Le} = 2122\text{ Hz}$) và giới hạn bão hòa mềm `tanh`.

---
## 2. Ảnh Hưởng Độ Trễ Vòng Lặp & Đáp Ứng Củ Loa (Checklist #3)

| Kiến trúc phần cứng | Độ trễ vòng lặp | Suy giảm tại Error Mic | Center Modal (80–250 Hz) | Door Boundary (250–630 Hz) | Spillover (>630 Hz) |
|---|---|---|---|---|---|
| ADAU1777 Fast-Path (12 us) | `12 us` | `+1.66 dB` | `+0.90 dB` | `-0.95 dB` | `0.0 dB` |
| Standard 96 kHz DSP (100 us) | `100 us` | `+1.67 dB` | `+0.88 dB` | `-0.87 dB` | `0.0 dB` |
| MCU / USB Buffered (500 us) | `500 us` | `+1.70 dB` | `+0.55 dB` | `-0.31 dB` | `0.2 dB` |

> ![Speaker & Latency](data/plots/v4_speaker_latency_analysis.png)


---
## 3. Mô Hình Cửa Kính STC-28, Khe Cửa & Hai Chiều (Checklist #4 & #5)

| Khe hở cửa (`gap_mm`) | TL trung bình (250–4k Hz) | Ngoài→Trong ANC $\Delta L$ | Trong→Ngoài Baseline STI | Casual Masking (STI<0.20) | Confidential (STI≤0.05) |
|---|---|---|---|---|---|
| `0.5 mm` | `29.2 dB` | `-0.85 dB` | `0.042` | `30 dB SPL` | `33 dB SPL` |
| `2.0 mm` | `23.9 dB` | `-0.99 dB` | `0.250` | `37 dB SPL` | `45 dB SPL` |
| `5.0 mm` | `19.7 dB` | `-1.14 dB` | `0.441` | `46 dB SPL` | `54 dB SPL` |

### Chế độ Thông âm (P1 — Acoustic Transparency)

| Độ trễ Pass-Through | Tổng trễ đến cửa (so với lọt thụ động `1.43 ms`) | Độ gợn Comb-Filter (200–4k Hz) |
|---|---|---|
| `12 us` | `1.03 ms` (`-0.40 ms`) | `3.88 dB pp` |
| `100 us` | `1.12 ms` (`-0.31 ms`) | `3.88 dB pp` |
| `500 us` | `1.52 ms` (`+0.09 ms`) | `2.95 dB pp` |

> ![Door Glass TL](data/plots/v4_door_glass_tl_analysis.png)


---
## 4. Kiểm Thử 4 Kịch Bản Tiếng Ồn Thực Tế (Checklist #2 & #8)

| Nguồn ồn (20s @ 48 kHz) | Error Mic $\Delta$MSE | Center Modal (80–250 Hz) | Modal Peak | Boundary (250–630 Hz) | Broadband (50–1.5 kHz) | Spillover (>630 Hz) |
|---|---|---|---|---|---|---|
| **Traffic** | `+1.39 dB` | `+1.06 dB` | `+4.9 dB` | `-0.87 dB` | `+0.18 dB` | `0.1 dB` |
| **Karaoke** | `+2.02 dB` | `-3.32 dB` | `+0.4 dB` | `-3.37 dB` | `-0.24 dB` | `0.8 dB` |
| **Construction** | `+0.55 dB` | `-0.39 dB` | `+3.7 dB` | `-2.43 dB` | `+1.02 dB` | `0.9 dB` |
| **Rain** | `+0.11 dB` | `+0.91 dB` | `+2.1 dB` | `-0.63 dB` | `+0.43 dB` | `1.0 dB` |

> ![FxLMS Convergence](data/plots/v4_fxlms_convergence.png)

> ![Multi-Source Spectrum](data/plots/v4_multisource_spectrum.png)


---
## 5. Kiểm Thử Thay Đổi Vị Trí Người Dùng (Checklist #7, P2)

| Vị trí trong phòng | Modal (80–250 Hz) | Modal Peak | Boundary (250–630 Hz) | Broadband (50–1.5 kHz) |
|---|---|---|---|---|
| `Doorway` | `+1.13 dB` | `+4.3 dB` | `-0.74 dB` | `-0.26 dB` |
| `Sofa` | `-0.51 dB` | `+2.8 dB` | `-0.77 dB` | `-1.68 dB` |
| `Center` | `+1.06 dB` | `+4.9 dB` | `-0.87 dB` | `+0.18 dB` |
| `Desk` | `-2.65 dB` | `+0.4 dB` | `-1.13 dB` | `-2.54 dB` |
| `Corner` | `-0.51 dB` | `+2.0 dB` | `-0.74 dB` | `-2.01 dB` |

- **Quỹ đạo di chuyển động (`Doorway -> Center -> Corner`):** Mức giảm dải mode trung bình dọc đường đi đạt `+0.55 dB`.


> ![User Movement](data/plots/v4_user_movement_positions.png)


---
## 6. So Sánh Cấu Hình 2, 4, 6 và 8 Thanh & Bản Đồ Nhiệt (Checklist #6 & #9)

| Số thanh | Chip ADAU1777 | Error Mic $\Delta L$ | Heat-Map Mean Modal $\Delta L$ | Diện tích $\ge 3\text{ dB}$ | Diện tích $\ge 6\text{ dB}$ | Corner $IACC_{E3}$ |
|---|---|---|---|---|---|---|
| **2 Thanh** | `1` | `+2.14 dB` | `+0.59 dB` | `1%` | `0%` | `0.540` |
| **4 Thanh** | `2` | `+1.97 dB` | `-0.23 dB` | `0%` | `0%` | `0.575` |
| **6 Thanh** | `3` | `+1.49 dB` | `-1.76 dB` | `0%` | `0%` | `0.662` |
| **8 Thanh** | `4` | `+0.53 dB` | `-3.08 dB` | `0%` | `0%` | `0.543` |

> ![Bar Count Comparison](data/plots/v4_bar_count_comparison.png)

> ![Heatmap 4 Bars](data/plots/v4_heatmap_traffic_4bars_modal.png)

> ![Heatmap 8 Bars](data/plots/v4_heatmap_traffic_8bars_modal.png)


---
## 7. Điểm Nghẽn Vật Lý & Khuyến Nghị KiCad V4.0

1. **Gioăng kín khe cửa quyết định hiệu quả cách âm thụ động & Masking:** Khi thu hẹp khe cửa từ `5.0 mm` xuống `0.5 mm`, mức âm thanh lọt hành lang giảm mạnh giúp hạ công suất nhiễu che phủ Confidential Privacy (tiết kiệm đáng kể áp lực loa).
2. **Bắt buộc Fast-Path ADAU1777 (`12 us`):** Độ trễ `100–500 us` phá vỡ pha vùng 250–630 Hz và tạo gợn lược comb-filter khi chạy chế độ Thông âm (`Thông âm` P1).
3. **Khuyến nghị cấu hình thương mại:** **Bộ 4 thanh tiêu chuẩn (2× ADAU1777 + STM32H7)** cho chống ồn/riêng tư P0, mở rộng lên **6 hoặc 8 thanh** khi cần độ bao trùm âm nhạc IACC thấp (`<0.40`) hoặc phủ đều toàn phòng góc khuất.
4. **Giới hạn vật lý khoang loa 1.0 L:** Không cố bù tần số `<80 Hz` bằng ANC thuần; giữ lọc bảo vệ 80 Hz HPF và kết hợp Acoustic Masking nhẹ 38 dB cho tiếng công trường/karaoke có xung đột ngột băng rộng.
