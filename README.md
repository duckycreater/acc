# Active Acoustic 4-Bar System Simulation Pipeline (V3.1)

Pipeline Mô phỏng Vật lý Phòng Ảo & Kiểm chứng Thuật toán Bộ 4 Thanh Âm học Chủ động (V3.1).

## 1. Cấu trúc Thư mục

- `src/`: Toàn bộ mã nguồn Python mô phỏng và kiểm chứng thuật toán.
  - `dataset_generator.py`: Thu thập và chuẩn hóa 3 nhóm dữ liệu âm thanh mẫu (48 kHz).
  - `room_physics.py`: Mô phỏng phòng ảo $4,2 \times 3,5 \times 2,8$ m, $RT_{60} = 0,52$ s, 94 mode phòng trong dải 80–250 Hz, và tính đáp ứng xung RIR bằng ISM.
  - `anc_mimo_engine.py`: Thuật toán MIMO FxLMS 4 thanh dập mode phòng & triệt tiêu biên, so sánh độ trễ vòng lặp ADAU1777 (12 us) vs 96 kHz (100 us).
  - `privacy_sti_engine.py`: Chế độ riêng tư hội thoại, triệt pha biên + nhiễu che phủ SSN, tính chỉ số STI theo chuẩn IEC 60268-16.
  - `decorrelation_surround_engine.py`: Bộ lọc Velvet-Noise / All-Pass Decorrelator 4 kênh, tính hệ số IACC hai tai, xóa bỏ hiệu ứng Haas.
  - `binaural_renderer.py`: Kết xuất 8 file âm thanh hai tai stereo (A/B listening render).
  - `run_simulation_pipeline.py`: File điều phối chạy trọn vẹn toàn bộ pipeline.
- `data/`:
  - `input/`: 4 file âm thanh mẫu chuẩn hóa 48 kHz (Traffic noise, Speech, Ambient music, Nature rain).
  - `output/`: 8 file âm thanh kết xuất hai tai (.wav stereo) cho thẩm định A/B bằng tai nghe.
  - `plots/`: Các biểu đồ kết quả phân tích độ phân giải cao (.png):
    - `test1_anc_spectrum_comparison.png`
    - `test2_privacy_sti_curve.png`
    - `test3_decorrelation_iacc_comparison.png`
- `acoustic_simulation_v31_report.md`: Báo cáo kỹ thuật chi tiết toàn diện với bảng số liệu định lượng và khuyến nghị chốt phần cứng KiCad.

## 2. Hướng dẫn cài đặt & Chạy lại

```bash
pip install -r requirements.txt
python src/run_simulation_pipeline.py
```
