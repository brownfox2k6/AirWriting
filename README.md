# AirWriting

[![CI](https://github.com/brownfox2k6/AirWriting/actions/workflows/ci.yml/badge.svg)](https://github.com/brownfox2k6/AirWriting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![GUI](https://img.shields.io/badge/GUI-PyQt6-41CD52?logo=qt&logoColor=white)
![Tracking](https://img.shields.io/badge/Tracking-MediaPipe%20CPU-0097A7)
![AI](https://img.shields.io/badge/Model-MobileNetV3--Small%20%7C%20%24P-EE4C2C)

**Thiết kế và đánh giá cơ chế tương tác cho hệ thống viết chữ trên không bằng cử chỉ ngón tay**
*(Designing and Evaluating Interaction Mechanisms for a Finger-Based Air-Writing System)*

**AirWriting** là hệ thống nhận diện chữ viết trên không (`0–9`, `A–Z`) bằng webcam tiêu chuẩn, chạy hoàn toàn trên **CPU** và không cần thiết bị đeo. Dự án kết hợp **Trạm tra cứu phòng Lab không chạm (`Demo Mode`)** với **Nền tảng thực nghiệm đối chứng HCI (`Experiment Runner`)** nhằm giải quyết bài toán **phân đoạn nét viết (stroke segmentation)** và **lỗi nhầm chế độ (Mode Error)** theo mô hình 3 trạng thái của Buxton.

## Mục lục

- [1. Bối cảnh, Persona & Kịch bản sử dụng (HCI)](#1-bối-cảnh-persona--kịch-bản-sử-dụng-hci)
- [2. Yêu cầu hệ thống & Cài đặt](#2-yêu-cầu-hệ-thống--cài-đặt)
- [3. Khởi chạy & Hướng dẫn sử dụng chương trình](#3-khởi-chạy--hướng-dẫn-sử-dụng-chương-trình)
- [4. Cấu trúc mã nguồn & dữ liệu mẫu](#4-cấu-trúc-mã-nguồn--dữ-liệu-mẫu)
- [5. Bộ lệnh CLI tái lập (AI & Thực nghiệm HCI)](#5-bộ-lệnh-cli-tái-lập-ai--thực-nghiệm-hci)
- [6. Quyền riêng tư & Đạo đức dữ liệu](#6-quyền-riêng-tư--đạo-đức-dữ-liệu)

---

## 1. Bối cảnh, Persona & Kịch bản sử dụng (HCI)

### 1.1. Bối cảnh ứng dụng — Mô hình "3 KHÔNG" (Phòng thí nghiệm Hóa sinh / Phòng sạch)
Tại trạm tra cứu đặt cạnh tủ hút khí độc hoặc khu vực cân pha mẫu, phương thức viết chữ trên không bằng cử chỉ một tay giải quyết khoảng trống nơi cả 3 kênh nhập liệu truyền thống đều bế tắc:
1. **Không chạm (Touchless)**: Người dùng đeo găng nitrile dính dung môi/hóa chất hoặc cần giữ vô trùng → không chạm bàn phím, chuột hay màn hình cảm ứng.
2. **Không giọng nói (No Voice)**: Quạt tủ hút và máy nén khí tạo tiếng ồn liên tục (> 70 dB), người dùng đeo khẩu trang lọc khí, và mã kỹ thuật chứa ký tự dễ nhầm âm (`0/O`, `B/P`, `H2O2`, `ETH96`, `PH7`).
3. **Không quét mã (No QR/Barcode)**: Cần tra cứu chủ động hướng dẫn an toàn (PPE/SOP), vị trí tủ lưu trữ khi tem chai bị dung môi làm mờ hoặc trước khi tiếp cận tủ hóa chất.

### 1.2. Persona người dùng cuối

#### Persona 1 — Kỹ thuật viên trực chính (Thành thạo, thuận tay phải)
- **Hồ sơ**: Phụ trách pha dung dịch chuẩn và vận hành phân tích mẫu hằng ngày; đứng cách màn hình Kiosk **60–80 cm**.
- **Nhu cầu**: Tra mã nhanh sau 2–3 ký tự qua **Autocomplete không chạm**, tự động chốt chữ sau nhịp dừng tự nhiên mà không phải làm cử chỉ rườm rà, xem ngay **mức độ nguy hiểm**, **PPE bắt buộc** và **thao tác SOP** cỡ chữ lớn.
- **Nỗi đau (Pain points)**: Mỏi vai (*Gorilla Arm*) nếu phải giơ tay quá lâu; lỗi nhầm chế độ (*Mode Error*) khi chuyển nét ở chữ đa nét (`A`, `H`, `E`, `X`).

#### Persona 2 — Thực tập sinh / Kỹ thuật viên mới (Hoặc thuận tay trái)
- **Hồ sơ**: Chưa thuộc vị trí toàn bộ hóa chất và thao tác chuẩn; viết chậm, hay thiếu nét hoặc viết chưa khép vòng tròn (`0/O`, `5/S`, `4`).
- **Nhu cầu**: Phản hồi trạng thái đa kênh (*Visibility of System Status*), bảng **đối chiếu quỹ đạo XAI kèm gợi ý chỉnh nét cụ thể**, ghi nhớ lỗi hay sửa cá nhân (*Adaptive XAI*), và tự động đảo vùng nút ảo sang **cạnh trái** khi chuyển tay thuận để tránh vướng tầm nhìn.

### 1.3. Kịch bản sử dụng End-to-End (`Demo Mode`)
1. **Hạ/nhấc bút theo Pinch-to-Ink tự nhiên**: Người dùng giơ tay trong **Active ROI**, **chụm ngón cái + ngón trỏ** để hạ bút, **mở nhẹ** để nhấc bút (Hover an toàn).
2. **Tự chốt không mỏi tay**: Sau khi nhấc bút, ngưng **~0.30s** (hiển thị vòng đếm ngược màu vàng) hoặc **hạ tay ra ngoài khung ROI** để chốt ký tự ngay lập tức (vẫn hỗ trợ xòe 5 ngón ~0.45s để chốt nhanh tùy chọn).
3. **Tra cứu hóa chất theo mã/tên & Hồ sơ Kiosk 3 tầng không chạm**: Viết mã (`H2SO4`, `ETH96`), công thức (`HCL`, `NAOH`) hoặc tên hóa chất không dấu (`ACETONE`, `METHANOL`) kèm chịu lỗi nhận diện mờ (`0↔O`, `1↔I`, `5↔S`) và phân giải tiền tố trùng (`H2O` vs `H2O2`). Khi khớp hóa chất, **Hồ sơ an toàn Kiosk** tự xổ nổi bật ngay trong vùng ROI với 3 tab không chạm (*Progressive Disclosure*: `1. Tổng quan` · `2. An toàn` · `3. Sơ cứu`), phân màu 3 mức (`● AN TOÀN` / `▲ LƯU Ý` / `🔴 NGUY HIỂM`), nhãn GHS, **Nhật ký phiên & Cảnh báo tương kỵ chéo** (vd `HCL1M + NAOH1M`, `HCL1M + NACLO`) và **âm báo đa mô thức theo mức nguy hại**.
4. **Thích ứng thông minh (Adaptive HCI)**:
   - **Gorilla Arm Awareness**: Theo dõi thời gian giơ tay liên tục trong ROI; quá **25s** hiển thị nhắc nhở nhẹ nhàng *"Hạ tay nghỉ vài giây"* và tự đặt lại sau khi nghỉ **≥ 2.5s**.
   - **Interactive XAI & Confusion Memory**: Khung XAI mở sẵn mặc định để đối chiếu trực tiếp nét viết với mẫu chuẩn, phân tích chênh lệch số nét, độ khép vòng, tỷ lệ khung chữ và ghi nhớ cặp hay sửa trong phiên (ví dụ hay sửa `0 → O` từ 2 lần trở lên) để nhắc chỉnh tay đúng chỗ.

### 1.4. Quy trình thiết kế lặp & Đối chứng thực nghiệm (`Experiment Runner`)
- **Tách riêng vai trò Đánh giá (Evaluator)**: Phục vụ kiểm định thực nghiệm *within-subjects* (`P01–P12`, cân bằng 6 hoán vị trên **16 ký tự** gồm 8 đơn nét + 8 đa nét).
- **Thiết kế lặp 2 vòng có bằng chứng định lượng**:
  - *Vòng 1*: Đối chứng `M1 (Dwell-Velocity)` vs `M2 (Cử chỉ ngón tay)` vs `M3 (Phím Space Baseline)`.
  - *Vòng 2*: Cải tiến `M2` từ "giơ 2 ngón" sang **Chụm ngón (Pinch-to-Ink)**, siết ngưỡng chống nhận nhầm (`PINCH_ENTER_RATIO = 0.26`, strict `OPEN_PALM`), loại bỏ bắt buộc "xòe 5 ngón sau mỗi chữ" bằng **tự chốt sau 0.30s + hạ tay khỏi ROI**, đồng thời bổ sung thẻ an toàn Kiosk và tính năng thích ứng.
- **Đo lường tự động**: Phát hiện **False Start / False End**, xuất telemetry CSV, thu phiếu **Borg CR10**, **NASA-TLX**, **SUS** và chạy kiểm định phi tham số (`Friedman`, `Wilcoxon + Bonferroni`) kèm biểu đồ 300 DPI.

---

## 2. Yêu cầu hệ thống & Cài đặt

### Yêu cầu tối thiểu
- **Python**: `3.12+` (CI kiểm thử tự động trên Python `3.13`, `3.14`, `3.15`).
- **Phần cứng**: CPU thông thường (không bắt buộc GPU) + 01 webcam gắn trong hoặc USB.
- **Mô hình nhận diện**: Mặc định dùng `mobilenet_v3` với trọng số đi kèm sẵn trong repo (`models/mobilenet_v3_small.pt`), có thể chuyển nóng sang thuật toán không cần trọng số `$P Point-Cloud` ngay trong giao diện hoặc cấu hình.

### Bước 1 — Tải mã nguồn về máy

```bash
git clone https://github.com/brownfox2k6/AirWriting.git
cd AirWriting
```

### Bước 2 — Tạo môi trường ảo và cài đặt gói

> Chọn `pip install -e .` nếu chỉ chạy ứng dụng và pipeline, hoặc `pip install -e ".[dev]"` nếu muốn chạy thêm `pytest`, `ruff`, `mypy`.

#### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

#### Linux (Ubuntu / Debian)

Cài các thư viện hệ thống cần cho `OpenCV`, `MediaPipe` và `PyQt6` (theo cấu hình CI):

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  libgl1 libglib2.0-0 libegl1 libgles2 libdbus-1-3 libxkbcommon-x11-0 \
  libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
  libxcb-randr0 libxcb-render-util0 libxcb-xinerama0 libxcb-xfixes0

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# (Khuyến nghị trên máy không có GPU NVIDIA để cài PyTorch bản CPU gọn nhẹ)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

#### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### Bước 3 — Kiểm tra nhanh sau khi cài đặt (tùy chọn)

```bash
# macOS / Linux (chạy trên Windows không cần QT_QPA_PLATFORM=offscreen hoặc dùng $env:QT_QPA_PLATFORM="offscreen")
ruff format --check src tests
ruff check src tests
mypy src
QT_QPA_PLATFORM=offscreen pytest -q
```

---

## 3. Khởi chạy & Hướng dẫn sử dụng chương trình

### 3.1. Lệnh khởi chạy

Sau khi đã kích hoạt `.venv`:

```bash
# Chạy bằng script đã đăng ký trong pyproject.toml
airwriting

# Hoặc chạy qua module Python kèm tham số tùy chọn
python -m airwriting --camera-index 0 --config config/default_config.json --fps 60
```

| Tham số CLI | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `--camera-index` | `0` | Chỉ số thiết bị webcam OpenCV (`0`, `1`, ...). |
| `--config` | `None` (`config/default_config.json`) | Đường dẫn tới file cấu hình JSON tùy chỉnh. |
| `--fps` | `60` | Tần số khung hình mục tiêu của webcam. |

### 3.2. Hướng dẫn 3 chế độ làm việc trên giao diện

Mặc định chương trình mở ở **Demo Mode (Trạm tra cứu Lab)** với cơ chế **Pinch-to-Ink**. Nhấn nút **`⚙ Điều phối`** ở góc trên phải (hoặc tổ hợp phím **`Ctrl+,`**) để mở ngăn kéo đổi **Tay thuận (`Phải / Trái`)**, đổi bộ nhận diện (**`MobileNetV3` / `$P`**), **Tinh chỉnh ngưỡng**, hoặc chuyển sang **Thu thập mẫu** / **Thực nghiệm HCI**.

#### A. Chế độ `Tra cứu Lab` (Demo Mode)
- **Thao tác tay (Pinch-to-Ink)**:
  - **Hạ bút viết**: Chụm đầu ngón cái và ngón trỏ trong khung **Active ROI** (con trỏ chuyển sang chấm xanh lá `VIẾT`).
  - **Nhấc bút (di chuyển an toàn)**: Mở nhẹ ngón cái và ngón trỏ để tách nét khi viết ký tự đa nét (`A`, `E`, `H`, `K`, `X`, ...).
  - **Chốt ký tự**: Ngưng **~0.30s** sau khi nhấc bút, hoặc **hạ tay ra ngoài khung ROI**, hoặc **xòe cả 5 ngón ~0.45s** để chốt nhanh.
- **Thao tác không chạm ở vành đai ngoài ROI**:
  - **Vành đai trên**: 3 nút Dwell `Lùi nét` (`Khôi phục` trong 4s sau khi xóa), `Xóa chữ`, `Xóa mã` (giữ **~0.95s** để chống bấm nhầm).
  - **Vành đai bên** (`Phải` khi thuận tay phải / `Trái` khi thuận tay trái): tối đa **3 gợi ý Autocomplete** (theo mã, tên/công thức hoặc gần đúng) từ `config/lab_catalog.json` (46 mục hóa chất & thiết bị Lab) và nút **`Sao chép`** / **`Tra mới`**; khi mở Hồ sơ Kiosk sẽ chuyển sang 3 nút đổi tab (`1. Tổng quan`, `2. An toàn`, `3. Sơ cứu`) + **`Tra mới`**.
  - **Vành đai đáy**: thanh **Top-3 ứng viên** nhận diện để chọn sửa nhanh khi điểm tự tin thấp.
- **Phím tắt hỗ trợ (tùy chọn)**: `1` / `2` / `3` (chọn Top-3), `Tab` (đổi vòng 3 tab khi đang mở Hồ sơ hóa chất), `Ctrl+Z` (hoàn tác 1 nét), `Backspace` (xóa ký tự cuối), `Esc` (xóa nét viết hoặc đóng Hồ sơ để tra mới), `Ctrl+Shift+C` (sao chép mã), `Space` / `Enter` (nếu chuyển sang cơ chế đối chứng `M3`). Có nút **`Xóa nhật ký phiên`** trong ngăn kéo `⚙ Điều phối` để đặt lại lịch sử kiểm tra tương kỵ.

#### B. Chế độ `Thu thập mẫu` (`Data Collector`)
- Ghi mẫu quỹ đạo JSON chuẩn hóa ROI theo mã người viết ẩn danh (`W01`, `W02`, ...) vào `data/raw/` (chỉ lưu tọa độ `(x, y, t)`, không lưu ảnh/video).
- Có thể chọn so sánh 3 cơ chế **`M1 Giữ` / `M2 Chụm ngón` / `M3 Space`** trong ngăn kéo `⚙ Điều phối`.

#### C. Chế độ `Thực nghiệm HCI` (`Experiment Runner`)
- Nhập mã người tham gia (`P01–P12`), hệ thống tự động chia lịch trình cân bằng 6 hoán vị cho `M1`, `M2`, `M3` (gồm lượt làm quen *Warm-up* + 16 ký tự đo chính thức), tự ghi CSV telemetry + phiếu **Borg CR10**, **NASA-TLX**, **SUS**.
- Phím tắt điều phối viên: `F1` (gắn cờ *False Start*), `F2` (gắn cờ *False End*), `F3` (thêm ghi chú), `R` (cho viết lại lượt hiện tại), `Backspace` (hoàn tác 1 nét).

### 3.3. Xử lý sự cố thường gặp

- **Webcam không lên hình trên macOS**: Vào *System Settings → Privacy & Security → Camera* và cấp quyền cho ứng dụng Terminal / IDE đang chạy Python, sau đó bấm **`↻ Thử lại camera`**.
- **Máy có nhiều camera (ví dụ Continuity Camera hoặc webcam rời)**: Chạy `python -m airwriting --camera-index 1` (hoặc thử `2`).
- **Lỗi thiếu plugin `xcb` trên Linux**: Cài đủ gói `libxcb-*` và `libxkbcommon-x11-0` ở Bước 2; nếu chỉ chạy kiểm thử không màn hình, đặt `QT_QPA_PLATFORM=offscreen`.
- **Muốn đổi sang thuật toán không dùng PyTorch/checkpoint**: Mở `⚙ Điều phối` → chọn **`$P`** hoặc đặt `"active_model": "dollar_p"` trong file cấu hình JSON rồi truyền qua `--config`.

---

## 4. Cấu trúc mã nguồn & dữ liệu mẫu

```text
config/
  default_config.json          # Tham số mặc định (36 ký tự 0–9/A–Z, 16 ký tự thực nghiệm, ROI, M1/M2/M3, mobilenet_v3)
  lab_catalog.json             # Danh mục 46 mục (hóa chất + thiết bị Lab) kèm aliases, SDS rút gọn, GHS & nhóm tương kỵ cho Demo Mode
models/
  mobilenet_v3_small.pt        # Checkpoint MobileNetV3-Small mặc định (chạy CPU, tracked sẵn trong Git)
data/
  samples/                     # Bộ dữ liệu mẫu ẩn danh nhẹ (không ảnh/video/PII) để tái lập pipeline
    trajectories/              # 36 file JSON quỹ đạo chuẩn hóa ROI phủ đủ 0–9, A–Z (W01–W03)
    experiment/                # 3 file CSV thực nghiệm mẫu mô phỏng ẩn danh (synthetic, N=12, P01–P12, 576 lượt đo)
    ai_benchmark/              # benchmark_sample.json chuẩn hóa (36 lớp, $P vs MobileNetV3-Small)
src/airwriting/
  __main__.py                  # Entrypoint GUI (`airwriting` / `python -m airwriting`)
  config.py                    # Nạp & kiểm định cấu hình JSON
  core/                        # Camera, Active ROI, MediaPipe tracking, One Euro Filter, JSON trajectory, collector
  interaction/                 # Máy trạng thái Buxton 0-1-2 + Commit, M1/M2/M3, GorillaArmMonitor & PersonalConfusionTracker
  ui/                          # Giao diện PyQt6 (Demo Mode, Data Collector, Experiment Runner, Interactive XAI, Earcons, Dwell)
  recognition/                 # $P Point-Cloud, dựng ảnh quỹ đạo màu, MobileNetV3-Small, benchmark & biểu đồ AI
  experiment/                  # Lịch trình 6 hoán vị, auto-detector False Start/End, tổng hợp CSV, thống kê & biểu đồ HCI
tests/                         # Bộ kiểm thử tự động pytest
```

---

## 5. Bộ lệnh CLI tái lập (AI & Thực nghiệm HCI)

Mọi kết quả đầu ra được ghi vào thư mục `outputs/` (đã khai báo trong `.gitignore` để giữ cây Git sạch).

### 5.1. Dữ liệu quỹ đạo & Nhận diện AI

```bash
# 1. Kiểm định 36 mẫu quỹ đạo ẩn danh (Missing classes: none, Invalid files: 0)
python -m airwriting.recognition.dataset \
  --data-dir data/samples/trajectories \
  --validate-only

# 2. Xuất lưới ảnh xem trước 36 ký tự (ảnh gốc | ảnh augment hình học an toàn)
python -m airwriting.recognition.renderer \
  --data-dir data/samples/trajectories \
  --output outputs/preview_36_chars.png

# 3. Xuất biểu đồ đánh giá AI 300 DPI (Confusion Matrix 36x36 & $P vs MobileNetV3)
python -m airwriting.recognition.ai_plots \
  --input data/samples/ai_benchmark/benchmark_sample.json \
  --output-dir outputs/figures_ai \
  --dpi 300
```

Huấn luyện lại và benchmark `MobileNetV3-Small` trên tập dữ liệu tự thu thập (`data/raw/`):

```bash
# Tạo split manifest tách hoàn toàn theo writer_id (không rò rỉ người viết)
python -m airwriting.recognition.dataset \
  --data-dir data/raw \
  --manifest outputs/split_manifest.json

# Huấn luyện MobileNetV3-Small trên CPU (hoặc --device mps / cuda)
python -m airwriting.recognition.train_mobilenet \
  --manifest outputs/split_manifest.json \
  --checkpoint models/mobilenet_v3_small.pt \
  --epochs 15 --device cpu

# Benchmark đối chứng công bằng $P vs MobileNetV3 trên cùng tập Test
python -m airwriting.recognition.benchmark \
  --manifest outputs/split_manifest.json \
  --mobilenet-checkpoint models/mobilenet_v3_small.pt \
  --json-output outputs/benchmark.json \
  --markdown-output outputs/benchmark.md
```

### 5.2. Pipeline Thực nghiệm HCI (`aggregate → stats → plots`)

```bash
# 1. Tổng hợp & kiểm tra toàn vẹn dữ liệu thực nghiệm mẫu (N=12, 576 lượt đo, --strict)
python -m airwriting.experiment.aggregate \
  --input-dir data/samples/experiment \
  --output-dir outputs/experiment_agg \
  --strict

# 2. Chạy kiểm định phi tham số (Friedman + Wilcoxon hậu kiểm hiệu chỉnh Bonferroni)
python -m airwriting.experiment.stats \
  --participant-mechanism outputs/experiment_agg/by_participant_mechanism.csv \
  --chartype outputs/experiment_agg/by_participant_mechanism_chartype.csv \
  --output-dir outputs/experiment_stats

# 3. Xuất bộ 3 biểu đồ báo cáo HCI (>= 300 DPI PNG + vector PDF)
python -m airwriting.experiment.plots \
  --participant-mechanism outputs/experiment_agg/by_participant_mechanism.csv \
  --chartype outputs/experiment_agg/by_participant_mechanism_chartype.csv \
  --stats-json outputs/experiment_stats/stats_results.json \
  --output-dir outputs/figures_hci \
  --dpi 300
```

---

## 6. Quyền riêng tư & Đạo đức dữ liệu

- Khung hình webcam được xử lý trực tiếp trên bộ nhớ (RAM) để trích xuất tọa độ 21 điểm mốc bàn tay bằng MediaPipe; ứng dụng **không bao giờ lưu ảnh khuôn mặt, ảnh bàn tay, video hay âm thanh** xuống ổ đĩa.
- Toàn bộ dữ liệu thu thập và mẫu đi kèm trong `data/samples/` chỉ chứa tọa độ quỹ đạo chuẩn hóa `(x, y, t)` và chỉ số thực nghiệm gắn mã ẩn danh (`W01–W03`, `P01–P12`), tuyệt đối không chứa thông tin định danh cá nhân (PII).
- Các thư mục dữ liệu thực nghiệm thô (`data/raw/`), đầu ra phân tích (`outputs/`) và file trọng số/metrics phát sinh thêm (`models/*.pt`, `models/*.metrics.json`, ngoại trừ `models/mobilenet_v3_small.pt` mặc định) đều được loại trừ trong `.gitignore`.
