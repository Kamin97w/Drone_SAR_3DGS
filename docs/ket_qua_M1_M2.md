# Kết quả M1 và M2 (cập nhật 15/12/2026)

Detector: YOLOv3-SPP của JKU (kết quả có sẵn, không AHE, không lọc confidence). Đơn vị khoảng cách là
đơn vị COLMAP của từng chuyến bay, **chưa phải mét**. Bán kính khớp R = 0.5 đơn vị.

## Quy trình đánh giá
- Mặt đất của từng chuyến bay được hiệu chỉnh từ **nhãn thật** (các tia từ nhãn của nhiều ảnh gặp nhau
  tại cùng một chỗ trên mặt đất). Hiệu chỉnh trên nửa ảnh có chỉ số chẵn cho kết quả gần như trùng
  với hiệu chỉnh trên toàn bộ (sai khác dưới 0.01 ở F0-F6), nên mặt đất xác định ổn định.
- Mô hình trọng số của M2 và tham số (beta, rho) được học/chỉnh trên ảnh chẵn. Đánh giá chỉ dùng
  ảnh lẻ (held-out).
- Người thật (ground truth) = cụm các điểm nhãn trên mặt đất, giữ cụm thấy trong ít nhất 2 ảnh.
- F7 (31 ảnh) và F9, F11 (không có người) không tham gia hiệu chỉnh.

## AP trên ảnh lẻ (held-out)

| Scene | Số người | M1 (cộng confidence) | M2 (bộ lọc Bayes) |
|---|---|---|---|
| F0 | 3 | 1.000 | 1.000 |
| F1 | 10 | 1.000 | 1.000 |
| F2 | 10 | 0.900 | 1.000 |
| F3 | 6 | 0.833 | 0.853 |
| F4 | 6 | 0.433 | 0.505 |
| F5 | 10 | 0.900 | 1.000 |
| F6 | 10 | 0.800 | 1.000 |
| **Trung bình** | | **0.838** | **0.908** |

So với không fusion (AP từng ảnh, cùng bán kính): F0 0.04, F1 0.57, F2 0.24, F3 0.14, F4 0.03, F5 0.55, F6 0.71.
Hai cách đo khác đơn vị nên chỉ so sánh định tính.

Điểm vận hành (ngưỡng tối ưu F1 gộp F0-F6, ảnh lẻ, 55 người):
M1 precision 0.94, recall 0.80. M2 precision 0.93, recall 0.91.

## Báo nhầm trên scene không có người (F9, F11)
Không có nhãn nên mặt đất chưa biết: giả định pháp tuyến thẳng đứng và camera cách đất 8, 10, 12 đơn vị.
Ngưỡng lấy từ F0-F6. Số đỉnh vượt ngưỡng (đáng lẽ bằng 0):

| Scene | h=8 (M1 / M2) | h=10 | h=12 |
|---|---|---|---|
| F9 (222 khung, 1585 detection) | 4 / 3 | 3 / 2 | 2 / 1 |
| F11 (413 khung, 17197 detection) | 17 / 33 | 19 / 37 | 29 / 61 |

**Số trên là của điểm M2 thô (cộng log-odds), và ngưỡng chọn trên ảnh lẻ, nên không dùng làm kết luận.**
Xem phần "Chuẩn hóa điểm M2" bên dưới, đo lại đúng cách: ngưỡng chọn trên ảnh chẵn.

## Hạn chế cần ghi trong báo cáo
1. Thang mét chưa xác định (giả định camera cao 35 m cho ra 2.7 đến 3.7 m mỗi đơn vị, kiểm tra bằng kích thước người không nhất quán ở F1).
2. Số người mỗi scene ít (3 đến 10), nên AP dao động mạnh.
3. Mặt đất của F3 nghiêng khoảng 38°, chưa kiểm tra xem do địa hình hay do hiệu chỉnh.
4. Hệ số trọng số của M2 không đơn điệu theo confidence (ô 0.6-1.0 thấp hơn ô 0.3-0.6).
5. Scene validation O6 không có detection JKU ảnh đơn, nên tham số được chỉnh trên ảnh chẵn của F0-F6 thay vì O6.

## M3: tinh chỉnh vị trí bằng Huber-IRLS (tham khảo Bai & Zhu 2026, trong Code.rar)
Mỗi đỉnh M2 đã khớp với một người thật được tinh chỉnh từ các tia của những detection quanh nó: tìm điểm gần
nhất tới các tia theo bình phương tối thiểu có trọng số Huber, trọng số tia q = |r.n| / khoảng cách chéo, rồi chiếu
lên mặt đất. Sai số vị trí (đơn vị COLMAP, ảnh lẻ, F0-F6, 55 người đã khớp; nhân khoảng 3.3 để ra mét theo giả định 35 m):

| Phương pháp | Gom detection trong bán kính 0.4 (median / p90) | Bán kính 1.0, nhiều ngoại lai (median / p90) |
|---|---|---|
| Từng detection riêng lẻ | 0.160 / 0.313 | 0.396 / 0.942 |
| Đỉnh lưới M2 | 0.090 / 0.156 | 0.090 / 0.156 |
| Trung bình nhóm | 0.049 / 0.108 | 0.149 / 0.308 |
| Bình phương tối thiểu L2 | 0.053 / 0.107 | 0.175 / 0.360 |
| **Huber-IRLS** | 0.052 / 0.102 | **0.113 / 0.267** |

- Gộp nhiều ảnh giảm sai số vị trí khoảng 3 lần so với từng detection riêng lẻ.
- Khi nhóm sạch (bán kính 0.4), Huber-IRLS **không** tốt hơn trung bình nhóm hay L2 một cách rõ ràng (0.052 so với 0.049).
  Lưu ý "người thật" cũng được định nghĩa là trung bình điểm nhãn trên cùng mặt đất, nên thiên về phép trung bình.
- Khi nhóm lẫn ngoại lai (bán kính 1.0), Huber-IRLS tốt hơn rõ so với trung bình và L2 (0.113 so với 0.149 và 0.175).
  Giá trị của nó là độ bền khi gom nhóm chưa hoàn hảo, không phải độ chính xác tuyệt đối trên nhóm sạch.
- Hằng số delta (Huber) chỉnh trên ảnh chẵn: 0.1 khi bán kính 0.4, 0.05 khi bán kính 1.0.
- Không dùng điểm tiếp đất ở đáy box như bài gốc: ảnh JKU chụp từ trên xuống nên tâm box hợp lý hơn.
- Code: src/modules/localize.py, scripts/10_eval_localization.py.

## Chuẩn hóa điểm M2 theo số ảnh nhìn thấy (scripts/11_normalize_m2.py)
Điểm thô cộng dồn theo số ảnh nhìn thấy mỗi ô, nên scene có nhiều ảnh (F11: 413 ảnh) có điểm cao hơn và ngưỡng từ
scene khác không dùng được. Thử chia điểm cho số ảnh nhìn thấy (mean = L/N) và cho căn bậc hai (sqrt = L/sqrt(N)).
Ngưỡng chọn trên ảnh chẵn F0-F6 (F1 tối ưu), đo trên ảnh lẻ; báo nhầm đếm trên F9 và F11 ở 3 độ cao giả định 8/10/12:

| Điểm | AP (lẻ) | Precision | Recall | Báo nhầm F9 (8/10/12) | Báo nhầm F11 (8/10/12) |
|---|---|---|---|---|---|
| thô (raw) | 0.908 | 0.98 | 0.84 | 1 / 0 / 0 | 23 / 17 / 20 |
| mean | 0.718 | 0.71 | 0.64 | 0 / 0 / 0 | 0 / 0 / 2 |
| **sqrt** | 0.899 | 0.91 | 0.76 | 0 / 0 / 0 | **1 / 0 / 0** |

- Chuẩn hóa `sqrt` giữ gần nguyên AP (0.899 so với 0.908) và đưa báo nhầm trên F11 từ khoảng 20 xuống 0 đến 1.
  Đổi lại recall giảm (0.76 so với 0.84), vì ngưỡng chuẩn hóa chặt hơn.
- `mean` làm AP giảm mạnh (0.718): chia hẳn cho số ảnh làm mất lợi thế của việc nhìn thấy nhiều lần.
- Số báo nhầm ở scene không người phụ thuộc vào giả định mặt đất (pháp tuyến thẳng đứng, camera cao 8-12 đơn vị);
  kết quả ổn định ở 3 giá trị này.

## Thay detector: YOLOX-s huấn luyện trên dữ liệu JKU (scripts/05, 12; exps/yolox_s_sar.py)
YOLOX-s, một lớp người, ảnh nhiệt 512x512 không AHE, khởi động từ trọng số COCO, 15 epoch, tập TRAIN của JKU
(F8, F10, O1-O5: 26 633 ảnh, 68 744 box). Chọn checkpoint theo AP50:95 trên tập valid O6 (epoch 12). Chạy suy luận trên
đúng 3016 ảnh TEST không AHE như JSON của JKU, ngưỡng confidence 0.0001, NMS 0.45; ra 190 683 box (YOLOv3-SPP: 72 474).
Cùng giao thức train/valid/test như JKU, nên so sánh hai detector là công bằng. Mô hình trọng số M2 và ngưỡng được học lại
trên ảnh chẵn cho từng detector.

Tập valid O6 (đo theo IoU, không phải theo vị trí trên mặt đất): AP50 0.987, AP50:95 0.54.

AP sau fusion trên ảnh lẻ F0-F6 (cùng quy trình đánh giá như trên):

| Scene | YOLOv3-SPP M1 | YOLOv3-SPP M2 | YOLOX M1 | **YOLOX M2** |
|---|---|---|---|---|
| F0 | 1.000 | 1.000 | 1.000 | 1.000 |
| F1 | 1.000 | 1.000 | 1.000 | 1.000 |
| F2 | 0.900 | 1.000 | 0.800 | 0.900 |
| F3 | 0.833 | 0.853 | 0.667 | **1.000** |
| F4 | 0.433 | 0.505 | 0.500 | **0.840** |
| F5 | 0.900 | 1.000 | 0.900 | 1.000 |
| F6 | 0.800 | 1.000 | 0.900 | 1.000 |
| **Trung bình** | 0.838 | 0.908 | 0.824 | **0.963** |

Điểm vận hành (điểm chuẩn hóa raw, ngưỡng chọn trên ảnh chẵn, đo trên ảnh lẻ) và báo nhầm trên F9, F11:

| | AP | Precision | Recall | Báo nhầm F9 | Báo nhầm F11 |
|---|---|---|---|---|---|
| YOLOv3-SPP, raw | 0.908 | 0.98 | 0.84 | 0 đến 1 | 17 đến 23 |
| YOLOv3-SPP, sqrt | 0.899 | 0.91 | 0.76 | 0 | 0 đến 1 |
| YOLOX, raw | 0.963 | 1.00 | 0.93 | 0 | 0 đến 1 |
| YOLOX, sqrt | 0.953 | 0.96 | 0.95 | 0 đến 1 | 0 đến 1 |

- Cải thiện đến từ **bộ lọc Bayes M2**, không đến từ M1: M1 với YOLOX (0.824) không hơn M1 với YOLOv3-SPP (0.838).
  YOLOX cho nhiều box điểm thấp hơn; cộng confidence thô (M1) bị nhiễu, còn M2 học được trọng số theo confidence nên khai thác tốt.
- Đo từng ảnh riêng, YOLOX không vượt trội (F0 0.16, F1 0.42, F2 0.42, F3 0.25, F4 0.16, F5 0.54, F6 0.59, lẫn lộn so với YOLOv3-SPP).
  Đừng kết luận YOLOX là detector tốt hơn nói chung; chỉ kết luận được là phối hợp với M2 nó cho kết quả fusion tốt hơn.
- Một lần huấn luyện, một hạt giống ngẫu nhiên; mỗi scene chỉ có 3 đến 10 người, nên chưa có khoảng tin cậy.
- Giả định F9 và F11 như trước: pháp tuyến thẳng đứng, camera cao 8-12 đơn vị.
