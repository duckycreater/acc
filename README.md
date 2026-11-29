# Active Acoustic Bar System Simulation Pipeline (V3.1 -> V4.0)

Pipeline Mô phỏng Vật lý Phòng Ảo & Kiểm chứng Thuật toán Hệ thống Thanh Âm học Chủ động (**V3.1 Baseline** & **V4.0 R&D Upgrade**).

## 1. Cấu trúc Thư mục

### Phiên bản V4.0 (Mới)
- `src/room_physics_v4.py`: Mô hình phòng ảo `4.2 × 3.5 × 2.8 m`, $RT_{60} = 0.52\text{ s}$, bổ sung kính STC-28, khe cửa (`0.5 / 2.0 / 5.0 mm`), truyền âm hai chiều (`Ngoài↔Trong`) và cấu hình 2/4/6/8 thanh.
- `src/speaker_model_v4.py`: Mô hình củ loa vật lý Thiele-Small hộp kín 1.0 L ($F_c = 91.9\text{ Hz}$), lọc bảo vệ $X_{\max}$ 80 Hz, cuộn cảm $L_e$, bão hòa mềm `tanh` và tham số độ trễ vòng lặp (`12 / 100 / 500 us`).
- `src/fxlms_adaptive_v4.py`: Bộ điều khiển **Adaptive Leaky Normalized MIMO FxLMS** thời gian thực (Numba JIT) + **Online Secondary-Path Estimation (NLMS)**.
- `src/noise_map_v4.py`: Sinh bản đồ nhiệt $\Delta L(x,y)$ trên lưới 20×15 toàn phòng (`PNG` + `CSV`).
- `src/dataset_generator_v4.py`: Bổ sung tập dữ liệu kiểm thử Karaoke hàng xóm và Công trường (cộng thêm 4 file V3.1).
- `src/scenario_tests_v4.py`: Bộ kiểm thử V4.0 toàn diện (Latency, Cửa kính/Khe cửa, Thông âm P1, 4 nguồn ồn, Di chuyển 5 vị trí, So sánh 2/4/6/8 thanh, Binaural A/B + App JSON P3).
- `src/run_pipeline_v4.py`: Trình điều phối toàn bộ Pipeline V4.0 và đánh giá **GO / NO-GO**.
- `acoustic_simulation_v40_report.md`: Báo cáo kiểm toán V3.1 & đánh giá GO/NO-GO V4.0.

### Phiên bản V3.1 (Gốc — được giữ nguyên)
- `src/dataset_generator.py`, `src/room_physics.py`, `src/anc_mimo_engine.py`, `src/privacy_sti_engine.py`, `src/decorrelation_surround_engine.py`, `src/binaural_renderer.py`, `src/run_simulation_pipeline.py`
- `acoustic_simulation_v31_report.md`

### Dữ liệu & Kết quả
- `data/input/`: 6 file `.wav` 48 kHz (Traffic, Speech, Music, Rain, Karaoke, Construction).
- `data/output/`: 14 file `.wav` binaural A/B stereo + 5 file `.csv` bản đồ nhiệt + `v4_quantitative_results.json` + `app_control_profile_v4.json`.
- `data/plots/`: 12 biểu đồ phân tích V3.1 & V4.0 (`.png`).

## 2. Chạy mô phỏng

```bash
pip install -r requirements.txt
python src/run_pipeline_v4.py
```
