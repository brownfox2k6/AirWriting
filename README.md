# AirWriting

**Thiết kế và đánh giá cơ chế tương tác cho hệ thống viết chữ trên không bằng cử chỉ ngón tay**
*(Designing and Evaluating Interaction Mechanisms for a Finger-Based Air-Writing System)*

AirWriting là hệ thống nhận diện chữ viết trên không bằng webcam tiêu chuẩn (chạy hoàn toàn trên CPU, không cần thiết bị đeo), kết hợp **bài toán ứng dụng thực tế không chạm (Demo Mode)** với **nền tảng thực nghiệm đối chứng HCI (Experiment Runner)** nhằm giải quyết bài toán **phân đoạn nét viết (stroke segmentation)** và **lỗi nhầm chế độ (Mode Error)** theo mô hình 3 trạng thái của Buxton.

## 1. Persona & Kịch bản sử dụng (Scenario)

### Persona 1 — Kỹ thuật viên phòng thí nghiệm / xưởng sản xuất (`Demo Mode`)
- **Bối cảnh**: Đang đeo găng tay bảo hộ hoặc tay dính hóa chất/dầu mỡ, cần tra cứu nhanh mã hóa chất, dung dịch chuẩn, thiết bị hoặc mã mẫu thực tế (ví dụ `ETH96`, `PH7`, `H2O2`, `EQBAL01`, `SMP2026A`) mà không chạm bàn phím hay chuột.
- **Kịch bản**: Người dùng đưa ngón trỏ vào khung **Active ROI**, viết trực tiếp từng ký tự đa nét trong không trung. Hệ thống phản hồi trạng thái mã hóa kép (màu sắc + hình dạng con trỏ + nhãn chữ + âm thanh Earcon), hiển thị gợi ý **Top-3** & **Autocomplete không chạm** từ danh mục 24 mã phòng Lab (`config/lab_catalog.json`), kèm ô đối chiếu quỹ đạo **XAI** nhẹ và nút sao chép clipboard.

### Persona 2 — Điều phối viên & Người tham gia thực nghiệm HCI (`Experiment Runner`)
- **Bối cảnh**: Đánh giá đối chứng trong cùng chủ thể (*within-subjects*) 3 cơ chế phân đoạn nét:
  - **M1 (`Dwell-Velocity`)**: Dừng tại chỗ đủ ngưỡng thời gian để hạ bút/nhấc bút, tự động chốt ký tự sau thời gian chờ.
  - **M2 (`Gesture` — Pinch-to-Ink)**: Chụm đầu ngón cái và ngón trỏ để viết, mở nhẹ để nhấc bút (Hover an toàn), xòe 5 ngón giữ ngắn để chốt ký tự.
  - **M3 (`Spacebar` — Baseline)**: Nhấn giữ phím `Space` để viết, nhả `Space` để nhấc bút, nhấn `Enter` để chốt ký tự.
- **Kịch bản**: Hệ thống tự động chia lịch trình cân bằng 6 hoán vị (`P01–P12`), tách riêng lượt làm quen (*warm-up*) và lượt đo chính thức trên **16 ký tự cân bằng** (8 đơn nét + 8 đa nét), tự động phát hiện **False Start / False End**, ghi telemetry CSV thời gian thực, thu phiếu **Borg CR10**, **NASA-TLX**, **SUS** và xuất trọn bộ bảng thống kê (`Friedman`, `Wilcoxon + Bonferroni`) cùng biểu đồ báo cáo 300 DPI.

## 2. Cấu trúc mã nguồn & dữ liệu mẫu

```text
config/
  default_config.json          # Cấu hình khóa tham số (36 ký tự 0–9/A–Z, 16 ký tự thực nghiệm, ROI, M1/M2/M3, $P mặc định)
  lab_catalog.json             # Danh mục 24 mã hóa chất/thiết bị/mẫu phòng Lab thực tế cho Demo Mode
data/
  samples/                     # Bộ dữ liệu mẫu ẩn danh nhẹ (~140 KB, không ảnh/video/PII) để chạy tái lập ngay
    trajectories/              # 36 file JSON quỹ đạo chuẩn hóa ROI phủ đủ 0–9, A–Z (W01–W03)
    experiment/                # 3 file CSV thực nghiệm tổng hợp ẩn danh (N=12, P01–P12, 576 lượt đo, seed=42)
    ai_benchmark/              # benchmark_sample.json chuẩn schema #22 (36 lớp, $P vs MobileNetV3-Small)
src/airwriting/
  core/                        # Camera, Active ROI, MediaPipe tracking, One Euro Filter, JSON trajectory, collector
  interaction/                 # Máy trạng thái Buxton 0-1-2 + Commit và 3 cơ chế M1, M2, M3
  ui/                          # PyQt6 (Demo Mode, Data Collector, Experiment Runner, XAI, Earcons, Dwell Buttons)
  recognition/                 # $P Point-Cloud, dựng ảnh quỹ đạo màu, MobileNetV3-Small, benchmark & biểu đồ AI
  experiment/                  # Lịch trình 6 hoán vị, auto-detector False Start/End, tổng hợp CSV, thống kê & biểu đồ HCI
tests/                         # Bộ kiểm thử tự động (pytest, bao gồm kiểm thử gói tái lập Issue #30)
```

## 3. Cài đặt môi trường sạch

Yêu cầu **Python 3.12+** (đã kiểm chứng trên CPU với Python 3.13 / 3.14 / 3.15). Không yêu cầu GPU và không cần tải checkpoint ngoài để chạy mặc định (`recognition.active_model = "dollar_p"`).

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install

# Windows (PowerShell)
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pre-commit install
```

Kiểm tra nhanh môi trường và toàn bộ bộ test sau khi cài đặt:

```bash
.venv/bin/ruff format --check src tests
.venv/bin/ruff check src tests
.venv/bin/mypy src
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v
.venv/bin/pre-commit run --all-files
```

## 4. Khởi chạy & sử dụng ứng dụng GUI (3 chế độ)

```bash
airwriting
# Hoặc chỉ định chỉ số camera / file cấu hình riêng:
python -m airwriting --camera-index 0 --config config/default_config.json
```

Thanh công cụ trên cùng cho phép chuyển đổi nhanh giữa **3 chế độ làm việc** và tay thuận (**Phải / Trái**):

1. **Demo Mode**: Chạy trực tiếp cơ chế chụm ngón không chạm (Pinch-to-Ink) — chụm ngón cái + ngón trỏ để viết, mở nhẹ để nhấc bút, xòe 5 ngón để chốt, tra cứu trên `config/lab_catalog.json`, đối chiếu quỹ đạo ở ô **XAI**, và dùng các nút Dwell ảo ở vành đai ngoài (`Lùi nét`, `Xóa chữ`, `Xóa mã`, `Sao chép`).
   - Ngăn kéo `⚙ Điều phối` dùng để chuyển tay thuận (`Phải / Trái`), đổi mô hình nhận diện, tinh chỉnh ngưỡng hoặc chuyển sang **Thu thập mẫu** / **Thực nghiệm HCI** (nơi mở chọn so sánh 3 cơ chế `M1 Giữ` / `M2 Chụm ngón` / `M3 Space`).
   - Phím tắt: `Space` (giữ để viết ở M3), `Enter` (chốt ký tự ở M3), `1`/`2`/`3` (chọn nhanh ứng viên Top-3), `Ctrl+Z` (Undo 1 nét), `Esc` (Clear chữ), `Backspace` (xóa ký tự cuối), `Ctrl+Shift+C` (Copy chuỗi).
2. **Thu thập dữ liệu (`Data Collector`)**: Ghi mẫu quỹ đạo JSON chuẩn hóa ROI theo mã người viết ẩn danh (`W01`, `W02`, ...) vào `data/raw/` (không lưu ảnh hay video).
3. **Experiment Runner**: Chạy phiên thực nghiệm đối chứng theo mã người tham gia (`P01–P12`), tự động khóa cơ chế theo từng block và xuất CSV telemetry + phiếu hỏi.
   - Phím tắt điều phối viên: `F1` (gắn cờ quan sát *False Start*), `F2` (gắn cờ quan sát *False End*), `F3` (thêm ghi chú lượt đo), `R` (cho viết lại lượt hiện tại), `Backspace` (hoàn tác 1 nét).

## 5. Bộ lệnh CLI tái lập (chạy ngay trên `data/samples/`)

Mọi kết quả đầu ra được ghi vào thư mục `outputs/` (đã được khai báo trong `.gitignore` để không làm bẩn trạng thái Git).

### 5.1. Dữ liệu quỹ đạo & Nhận diện AI

```bash
# 1. Kiểm định 36 mẫu quỹ đạo ẩn danh (phải báo Missing classes: none, Invalid files: 0)
.venv/bin/python -m airwriting.recognition.dataset \
  --data-dir data/samples/trajectories \
  --validate-only

# 2. Xuất lưới ảnh xem trước 36 ký tự (ảnh gốc | ảnh augment hình học an toàn)
.venv/bin/python -m airwriting.recognition.renderer \
  --data-dir data/samples/trajectories \
  --output outputs/preview_36_chars.png

# 3. Xuất biểu đồ đánh giá AI 300 DPI (fig4 Confusion Matrix 36x36 & fig5 $P vs MobileNetV3)
.venv/bin/python -m airwriting.recognition.ai_plots \
  --input data/samples/ai_benchmark/benchmark_sample.json \
  --output-dir outputs/figures_ai \
  --dpi 300
```

Khi huấn luyện và benchmark mô hình `MobileNetV3-Small` trên tập dữ liệu thật bạn tự thu thập (`data/raw/`):

```bash
# Tạo split manifest tách hoàn toàn theo writer_id (không rò rỉ người viết)
.venv/bin/python -m airwriting.recognition.dataset \
  --data-dir data/raw \
  --manifest outputs/split_manifest.json

# Huấn luyện MobileNetV3-Small trên CPU (hoặc --device mps / cuda)
.venv/bin/python -m airwriting.recognition.train_mobilenet \
  --manifest outputs/split_manifest.json \
  --checkpoint models/mobilenet_v3_small.pt \
  --epochs 15 --device cpu

# Benchmark đối chứng công bằng $P vs MobileNetV3 trên cùng tập Test
.venv/bin/python -m airwriting.recognition.benchmark \
  --manifest outputs/split_manifest.json \
  --mobilenet-checkpoint models/mobilenet_v3_small.pt \
  --json-output outputs/benchmark.json \
  --markdown-output outputs/benchmark.md
```

### 5.2. Pipeline Thực nghiệm HCI (`aggregate → stats → plots`)

```bash
# 1. Tổng hợp & kiểm tra toàn vẹn dữ liệu thực nghiệm mẫu (N=12, 576 lượt đo, chế độ --strict)
.venv/bin/python -m airwriting.experiment.aggregate \
  --input-dir data/samples/experiment \
  --output-dir outputs/experiment_agg \
  --strict

# 2. Chạy kiểm định phi tham số (Friedman + Wilcoxon hậu kiểm hiệu chỉnh Bonferroni)
.venv/bin/python -m airwriting.experiment.stats \
  --participant-mechanism outputs/experiment_agg/by_participant_mechanism.csv \
  --chartype outputs/experiment_agg/by_participant_mechanism_chartype.csv \
  --output-dir outputs/experiment_stats

# 3. Xuất bộ 3 biểu đồ báo cáo HCI chuẩn in ấn (>= 300 DPI PNG + vector PDF)
.venv/bin/python -m airwriting.experiment.plots \
  --participant-mechanism outputs/experiment_agg/by_participant_mechanism.csv \
  --chartype outputs/experiment_agg/by_participant_mechanism_chartype.csv \
  --stats-json outputs/experiment_stats/stats_results.json \
  --output-dir outputs/figures_hci \
  --dpi 300
```

## 6. Quyền riêng tư & đạo đức dữ liệu

- Khung hình webcam được xử lý trực tiếp trên bộ nhớ (RAM) để trích xuất tọa độ 21 điểm mốc bàn tay bằng MediaPipe; ứng dụng **không bao giờ lưu ảnh khuôn mặt, ảnh bàn tay, video hay âm thanh** xuống ổ đĩa.
- Toàn bộ dữ liệu thu thập và mẫu đi kèm trong `data/samples/` chỉ chứa tọa độ quỹ đạo chuẩn hóa `(x, y, t)` và chỉ số thực nghiệm gắn mã ẩn danh (`W01–W03`, `P01–P12`), tuyệt đối không chứa thông tin định danh cá nhân (PII).
- Các thư mục dữ liệu thực nghiệm thô (`data/raw/`), đầu ra phân tích (`outputs/`) và trọng số mô hình (`models/*.pt`) đều được loại trừ trong `.gitignore`.
