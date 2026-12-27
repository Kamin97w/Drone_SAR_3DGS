# Drone SAR 3D

Gộp kết quả phát hiện người từ **nhiều ảnh nhiệt** chụp bằng drone (bộ dữ liệu JKU AOS) trong không gian 3D, để giảm báo nhầm và định vị người trên mặt đất.

Ý tưởng: một người thật xuất hiện ở nhiều ảnh và ở ảnh nào tia nhìn tới người đó cũng gặp nhau tại cùng một chỗ trên mặt đất. Nhận nhầm (gốc cây nóng, tán lá) thì mỗi ảnh chỉ về một chỗ khác nhau.

```
ảnh nhiệt + pose ──► YOLOX-s (2D) ──► pixel → tia 3D → giao mặt đất ──► M2: bộ lọc Bayes ──► M3: Huber-IRLS ──► người + vị trí
```

- **M1**: cộng confidence trên lưới mặt đất (đường cơ sở).
- **M2**: bộ lọc Bayes (log-odds mỗi ô lưới; mỗi detection cộng trọng số học từ confidence).
- **M3**: tinh chỉnh vị trí bằng Huber-IRLS (tham khảo Bai & Zhu 2026).

## Kết quả chính (ảnh lẻ, F0–F6, 55 người)

| | AP trung bình |
|---|---|
| YOLOX-s + M1 (cộng thô) | 0.824 |
| YOLOv3-SPP (JKU) + M2 | 0.907 |
| **YOLOX-s + M2** | **0.963** (khoảng tin cậy 95%: 0.92–1.00) |

Kết quả giữ nguyên khi bỏ từng chuyến bay ra ngoài (leave-one-flight-out). Đầy đủ số liệu, cách đánh giá và **hạn chế** nằm trong [docs/ket_qua_M1_M2.md](docs/ket_qua_M1_M2.md).

**Hạn chế chính:** dữ liệu công khai không có DEM hay tọa độ mét, nên mọi khoảng cách ở đây là **đơn vị COLMAP của từng chuyến bay, không phải mét**. Mặt đất được hiệu chỉnh từ nhãn thật. Chỉ có 7 scene, 55 người, một lần huấn luyện YOLOX.

## Cấu trúc

```
src/modules/   io_poses, io_detections, geometry, calibrate, fusion (M1), bayes_filter (M2), localize (M3), camera
scripts/       00–15: kiểm tra dữ liệu, hiệu chỉnh mặt đất, đánh giá M1/M2/M3, thí nghiệm bổ sung
exps/          cấu hình huấn luyện YOLOX-s
viz/           fusion_scene.py: xem 3D bằng Viser
tests/         pytest
outputs/       ground_plane*.json (đã tính sẵn), CSV xuất cho F0–F2, log thí nghiệm
docs/          ket_qua_M1_M2.md
```

## Cài đặt

Python 3.12.

```bash
pip install numpy scipy pillow viser pytest
pip install -e .          # để import được `modules` (hoặc đặt PYTHONPATH=src)
```

Chỉ phần huấn luyện/chạy YOLOX mới cần PyTorch (xem mục YOLOX bên dưới). `environment.yml` và `requirements-*.txt` phục vụ phần 3DGS, không cần cho pipeline này.

## Dữ liệu

Tải từ Zenodo (record 4024677 / 3894773) và giải nén vào `data/` (đã nằm trong `.gitignore`):

```
data/RAW_lowresRGB/   F0…F11, O1…O6 (ảnh nhiệt, pose, KML)
data/YOLO/            nhãn, cấu hình và kết quả detection của JKU
```

Chuyến bay F0–F7 có pose nhiệt dưới `data/RAW_lowresRGB/<F>/poses/thermal_poses.json`.

## Chạy lại kết quả

Chạy từ thư mục gốc của repo. Mặt đất đã tính sẵn trong `outputs/ground_plane*.json`, có thể bỏ qua bước hiệu chỉnh.

```bash
python scripts/01_table_b1.py                   # bảng B1: số ảnh, pose, detection mỗi chuyến bay
python scripts/07_calibrate_all.py              # (tùy chọn) hiệu chỉnh lại mặt đất từ nhãn

# detector: YOLOv3-SPP của JKU (có sẵn trong data/) hoặc YOLOX do bạn tự train (xem bên dưới)
export DET_JSON=outputs/yolox/yolox_test_noAHE.json     # bỏ dòng này để dùng detection JKU
python scripts/06_eval_m1.py --held-out         # M1
python scripts/08_eval_m2.py                    # M2 (học trên ảnh chẵn, thử trên ảnh lẻ)
python scripts/09_false_alarms.py               # báo nhầm trên F9, F11 (không có người)
python scripts/10_eval_localization.py          # M3: sai số vị trí
python scripts/11_normalize_m2.py               # chuẩn hóa điểm M2 theo số ảnh
python scripts/13_extra_experiments.py A        # A,B,C,D,E: AP theo N, tâm/đáy box, trọng số, thời gian, nhiễu camera
python scripts/15_robust_eval.py                # bỏ một chuyến bay ra ngoài + khoảng tin cậy
```

`DET_JSON` chọn file detection (định dạng JSON của JKU). Nếu không đặt, các script 06, 08, 13 dùng detection YOLOv3-SPP của JKU; còn `15_robust_eval.py` và `viz/fusion_scene.py` mặc định dùng YOLOX (cần đã chạy bước YOLOX bên dưới, hoặc đặt `DET_JSON` về file JKU).

## Xem 3D (Viser)

```bash
python viz/fusion_scene.py --flight F5          # rồi mở http://localhost:8080
```

Camera, detection chiếu xuống mặt đất, tia của một khung, người thật (đỏ) và các đỉnh M2 (xanh = đúng người, cam = báo nhầm). Thanh **N** cho M2 "bay" dần từng ảnh để thấy bằng chứng tích lũy. Thêm `--selftest` để kiểm tra mà không cần trình duyệt.

## YOLOX (tùy chọn)

Weights **không nằm trong repo** (xem `.gitignore`). Để tạo lại:

1. Clone YOLOX gốc vào `third_party_YOLOX/` (https://github.com/Megvii-BaseDetection/YOLOX), cài PyTorch (bản CUDA), `pycocotools`, rồi `pip install -e third_party_YOLOX`.
2. Trên Windows không có trình biên dịch C++: trong `third_party_YOLOX/yolox/evaluators/coco_evaluator.py`, thay dòng `from yolox.layers import COCOeval_opt as COCOeval` bằng `raise ImportError("fast COCOeval disabled")` (nằm sẵn trong khối `try/except`), để dùng `pycocotools`.
3. `python scripts/05_yolo_to_coco.py` đổi nhãn YOLO của JKU sang COCO.
4. Huấn luyện (khởi động từ `models/yolox_s.pth`, trọng số COCO của YOLOX-s):
   `python third_party_YOLOX/tools/train.py -f exps/yolox_s_sar.py -d 1 -b 16 --fp16 -c models/yolox_s.pth`
   (chạy từ thư mục gốc repo). 15 epoch, ảnh nhiệt 512×512, 1 lớp "person", tập TRAIN của JKU, chọn checkpoint theo valid O6.
5. `PYTHONPATH=. python scripts/12_yolox_infer_test.py` chạy trên 3016 ảnh TEST và ghi `outputs/yolox/yolox_test_noAHE.json`.

## Kiểm thử

```bash
python -m pytest tests
```

19 test: hình học (ray, mặt phẳng, RANSAC), bộ lọc Bayes (đỉnh đúng chỗ, báo nhầm điểm thấp hơn, ô ngoài ảnh không bị phạt), mô hình trọng số confidence, và định vị đa tia Huber.
