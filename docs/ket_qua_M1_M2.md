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

## Thí nghiệm bổ sung (YOLOX-s, ảnh lẻ F0–F6, tham số chọn trên ảnh chẵn)

Script: `scripts/13_extra_experiments.py`, log trong `outputs/extra/`. Đơn vị là đơn vị COLMAP (không phải mét).

**A. AP theo số ảnh N (đường cong AP(N))** — N ảnh lấy ngẫu nhiên (4 lần/scene), gộp 7 scene.

| N | 1 | 2 | 3 | 5 | 8 | 12 | 20 | 32 | 50 | 79 | 158 (hết) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | 0.26 | 0.40 | 0.36 | 0.51 | 0.57 | 0.67 | 0.63 | 0.74 | 0.76 | 0.80 | 0.82 |
| M2 | 0.21 | 0.30 | 0.31 | 0.49 | 0.58 | 0.75 | 0.80 | 0.90 | 0.93 | 0.97 | 0.96 |

Khớp AP(N)=aN/(b+N): M1 a=0.80, b=2.7; M2 a=1.03, b=5.5. M2 **kém M1 khi N ≤ 5** (ít ảnh thì bộ lọc chưa kịp tích lũy bằng chứng), và **hơn rõ từ N ≈ 12 trở đi**. Không so trực tiếp với con số AP(N) của JKU vì khác độ đo (AP ở đây là AP trên vị trí mặt đất của từng người, không phải IoU trên ảnh).

**B. Tâm box so với đáy box** (điểm chạm đất): AP M2 0.963 (tâm) và 0.976 (đáy), chênh lệch nằm trong nhiễu (55 người). Sai số vị trí đỉnh: trung vị 0.072 (tâm) so với 0.256 (đáy), p90 0.117 và 0.390. Lưu ý: nhãn gốc được đánh dấu ở tâm người nên so với nhãn thì tâm có lợi sẵn; kết quả cho thấy chọn đáy gây lệch hệ thống ≈ 0.18 đơn vị (khoảng 0.6 m nếu 1 đơn vị ≈ 3.3 m), phù hợp với ảnh nhìn thẳng từ trên xuống.

**C. Thêm confidence vào trọng số của Huber (M3)**

| Bán kính nhóm | Trọng số | Trung vị | p90 |
|---|---|---|---|
| 0.4 (nhóm sạch) | q (bài báo) | 0.039 | 0.076 |
| | q × conf | 0.046 | 0.074 |
| | trung bình thường | 0.042 | 0.069 |
| 1.0 (lẫn nhiễu) | q (bài báo) | 0.113 | 0.270 |
| | q × conf | 0.061 | 0.526 |
| | q × √conf | 0.065 | 0.467 |
| | trung bình thường | 0.120 | 0.252 |

Nhóm sạch: không khác biệt. Nhóm lẫn nhiễu: confidence **giảm sai số trung vị khoảng một nửa** nhưng **làm đuôi (p90) xấu đi gấp đôi** — lợi ích không rõ ràng, không nên tuyên bố là cải thiện chung. 54 người, một lần chạy.

**D. Thời gian** (RTX 4050 Laptop, i5-13450HX): YOLOX-s fp16 batch 1 gồm NMS 13.9 ms/ảnh (≈72 FPS, ảnh đã nằm trong bộ nhớ); M2 3.9 ms/ảnh (F2, 8179 detection trên 130 ảnh); M3 0.33 ms/người.

**E. Nhiễu vị trí camera** (σ cộng vào tâm camera, đơn vị COLMAP; "cm" chỉ đúng nếu giả định 35 m):

| σ (đơn vị) | ≈ cm | AP M2 | Huber trung vị | Huber p90 | mean trung vị |
|---|---|---|---|---|---|
| 0 | 0 | 0.963 | 0.039 | 0.076 | 0.042 |
| 0.03 | 10 | 0.938 | 0.038 | 0.080 | 0.044 |
| 0.06 | 20 | 0.934 | 0.046 | 0.103 | 0.050 |
| 0.09 | 30 | 0.953 | 0.057 | 0.121 | 0.057 |
| 0.15 | 50 | 0.962 | 0.072 | 0.162 | 0.080 |

AP gần như không đổi (dao động trong nhiễu). Sai số vị trí tăng đều theo σ, và Huber tốt hơn trung bình thường một chút khi nhiễu lớn (0.072 so với 0.080). Chỉ một hạt giống ngẫu nhiên.

**Về mét và DEM.** Bộ dữ liệu công khai trên Zenodo (RAW_lowresRGB, RAW_highresRGB, YOLO) không có DEM và không có pose theo mét. Đã thử lấy tỉ lệ mét từ quỹ đạo GPS trong `SARAOS.kml`: không dùng được (không có mốc thời gian, gồm cả lúc cất cánh; kích thước vùng bay suy ra dao động từ 0.5 m đến 67 m cho cùng một kiểu bay). Do đó mọi số mét trong tài liệu vẫn là giả định camera cao 35 m.

## Đánh giá chặt hơn: bỏ một chuyến bay ra ngoài + khoảng tin cậy (scripts/15_robust_eval.py)

Trước đây tham số học trên ảnh chẵn và thử trên ảnh lẻ **của cùng chuyến bay**; hai tập này có chung những người giống nhau nên có thể hơi lạc quan. Ở đây, với mỗi chuyến bay H trong F0–F6: mô hình trọng số (LLR) và ngưỡng điểm chỉ học trên **6 chuyến còn lại**, rồi thử trên ảnh lẻ của H. (beta, rho cố định theo giá trị đã chọn trước đó; mặt đất của H vẫn hiệu chỉnh từ nhãn của chính H, xem hạn chế.) Log: `outputs/extra/robust_*.log`.

| Scene | Số người | YOLOX M1 | **YOLOX M2** | YOLOv3 M1 | YOLOv3 M2 |
|---|---|---|---|---|---|
| F0 | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| F1 | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| F2 | 10 | 0.800 | 0.900 | 0.900 | 1.000 |
| F3 | 6 | 0.667 | 1.000 | 0.833 | 0.840 |
| F4 | 6 | 0.500 | 0.843 | 0.433 | 0.507 |
| F5 | 10 | 0.900 | 1.000 | 0.900 | 1.000 |
| F6 | 10 | 0.900 | 1.000 | 0.800 | 1.000 |
| **Trung bình** | | 0.824 | **0.963** | 0.838 | 0.907 |
| Khoảng tin cậy 95% (bootstrap theo scene) | | 0.69–0.94 | **0.92–1.00** | 0.69–0.95 | 0.77–1.00 |

- Bỏ một chuyến bay ra ngoài **không làm thay đổi kết quả** (YOLOX M2 vẫn 0.963; YOLOv3 M2 0.907 so với 0.908). Trọng số confidence học được ổn định giữa các chuyến bay.
- Chọn ngẫu nhiên 80% số ảnh, lặp 20 lần: AP trung bình M2 YOLOX 0.961 ± 0.010 (YOLOv3: 0.915 ± 0.022). Kết quả không phụ thuộc vào một tập ảnh cụ thể.
- Điểm vận hành (ngưỡng học trên 6 chuyến còn lại, điểm chuẩn hóa sqrt, gộp 55 người): YOLOX TP 50, FP 2 → precision 0.96 (Wilson 95%: 0.87–0.99), recall 0.91 (0.80–0.96). YOLOv3: TP 41, FP 9 → precision 0.82 (0.69–0.90), recall 0.74 (0.62–0.84).
- **Khác biệt YOLOX và YOLOv3 sau M2 chưa đủ để khẳng định chắc chắn:** các khoảng tin cậy chồng lên nhau. Ghép theo scene: YOLOX hơn ở 2 scene (F3, F4), kém ở 1 (F2), hòa ở 4. Lợi thế tập trung ở hai scene khó (F3, F4); ở điểm vận hành thì YOLOX tốt hơn rõ (precision 0.96 so với 0.82, recall 0.91 so với 0.74).
- Điều không thay đổi được: chỉ 7 scene, 55 người, một lần huấn luyện YOLOX (chưa lặp nhiều seed), mặt đất vẫn hiệu chỉnh từ nhãn (khi triển khai thật cần DEM hoặc phương pháp khác), đơn vị chưa phải mét.

## Huber-IRLS làm bước gom chính ("single-target episodes", scripts/16_single_target_episodes.py)

Mô phỏng cách gom trong kế hoạch Chuyên đề: với mỗi người thật, lấy **mọi** detection (kể cả nhiễu) có điểm chạm đất cách người đó dưới `gate`, rồi định vị bằng từng phương pháp; không có M2 hỗ trợ. YOLOX, 55 người, ảnh lẻ, δ chọn trên ảnh chẵn, sai số theo đơn vị COLMAP (nhân 3.3 để ra mét nếu giả định 35 m đúng). Dùng nhãn để đặt tâm cổng nên đây là phép thử "oracle" (cận trên), không phải pipeline thật. Log: `outputs/extra/episodes_yolox.log`.

Sai số trung vị / p90 (conf ≥ 0.0001, tức giữ toàn bộ detection):

| Phương pháp | gate 0.5 | gate 1.0 | gate 2.0 |
|---|---|---|---|
| Detection conf cao nhất | 0.056 / 0.103 | 0.071 / 0.924 | 1.152 / 1.830 |
| Trung vị điểm chạm đất (điểm khởi tạo) | 0.036 / 0.061 | **0.078 / 0.189** | **0.312 / 0.664** |
| Trung bình điểm chạm đất | 0.037 / 0.072 | 0.100 / 0.199 | 0.322 / 0.520 |
| L2 đa tia | 0.044 / 0.080 | 0.139 / 0.246 | 0.533 / 0.774 |
| Huber-IRLS (δ chọn trên ảnh chẵn) | 0.041 / 0.086 | 0.107 / 0.207 | 0.578 / 0.896 |
| Huber-IRLS (δ theo kế hoạch ≈ 3 m ≈ 0.9 đơn vị) | 0.041 / 0.086 | 0.147 / 0.259 | 0.602 / 0.861 |

- Khi cổng chặt (0.5), mọi phương pháp gần như bằng nhau (0.04 đến 0.056); Huber-IRLS không tốt hơn trung vị hay trung bình.
- Khi cổng rộng (nhiễu và người lân cận lọt vào), Huber-IRLS **tốt hơn L2** (0.107 so với 0.139 ở gate 1.0) nhưng **không tốt hơn lấy trung vị đơn giản** (0.078), vì điểm khởi tạo bằng trung vị đã là phần bền vững nhất. Với conf ≥ 0.05, gate 1.0: Huber (δ=0.1) 0.062 so với trung vị 0.058, trung bình 0.138, L2 0.149: Huber bền hơn trung bình và L2 nhưng chỉ ngang trung vị.
- δ=3 m của kế hoạch tương ứng khoảng 0.9 đơn vị ở thang này, lớn đến mức Huber gần như thành L2; δ nhỏ (0.05 đến 0.1) mới có tác dụng. Con số này phụ thuộc giả định thang mét.
- Huber-IRLS cần có sẵn nhóm tia của đúng một người; nó không quyết định có người hay không, cũng không tách được người đứng gần nhau (gate 2.0 mọi phương pháp đều kém). Đó là phần M2 làm không cần nhãn.

## Đánh giá theo kế hoạch Chuyên đề (scripts/17_plan_eval.py)

Theo `Tong_quan.md` / `process.md`: tập test F2, F3, F6 (26 người) và F9 (rừng trống), YOLOX-s, Huber-IRLS tách trục Z, từng người một ("single-target episodes"). **Khác với kế hoạch:** không có DEM nên mặt đất là mặt phẳng tìm từ nhãn (ảnh chẵn), khoảng cách tính bằng đơn vị COLMAP (không phải mét), chỉ dùng ảnh lẻ, δ chỉnh trên chuyến validation F1 (F8 không có detection). YOLOX huấn luyện trên tập TRAIN của JKU (F8, F10, O1–O5), không phải F0, F4, F5, F10, F11 như kế hoạch, nhưng F2, F3, F6, F9 chưa từng được thấy khi huấn luyện. Log: `outputs/extra/plan_eval_yolox.log`.

**TN1: phát hiện 2D trên ảnh đơn** (conf ≥ 0.2, IoU ≥ 0.2, mọi khung của chuyến bay)

| Chuyến | Hộp nhãn | TP | FP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| F2 | 2203 | 422 | 33 | 0.927 | 0.192 | 0.318 |
| F3 | 1682 | 182 | 42 | 0.812 | 0.108 | 0.191 |
| F6 | 1816 | 664 | 29 | 0.958 | 0.366 | 0.529 |
| F9 (không người) | 0 | 0 | 1 | | | |

Precision cao, recall thấp: nhìn ảnh nhiệt đơn dưới tán rừng, phần lớn người bị che. Đây chính là lý do cần gộp nhiều ảnh.

**TN2: sai số định vị XY** (đơn vị COLMAP; 26 người; ảnh lẻ). Mức A = chỉ giữ detection khớp hộp nhãn của người đó (cận trên). Mức B = mọi detection trong bán kính 1.0 quanh người, bỏ những detection khớp người khác, **giữ nguyên nhiễu**.

| Phương pháp | Mức A: trung bình / P95 | Mức B: trung bình / P95 |
|---|---|---|
| Detection conf cao nhất (một khung) | 0.048 / 0.093 | 0.048 / 0.093 |
| Trung bình các điểm chạm đất | 0.028 / 0.057 | 0.075 / 0.163 |
| L2 đa tia | 0.030 / 0.066 | 0.097 / 0.225 |
| Huber-IRLS + mặt phẳng (δ=0.3, trọng số q) | 0.029 / 0.067 | 0.081 / 0.184 |
| Trung bình có trọng số conf | 0.035 / 0.074 | 0.046 / 0.102 |
| **Huber-IRLS, trọng số q × conf (δ=0.9)** | 0.034 / 0.067 | **0.044 / 0.089** |

- Mức A (sạch): gộp nhiều ảnh giảm sai số khoảng 40% so với một khung (0.048 xuống 0.028); Huber, trung bình và L2 gần như bằng nhau.
- Mức B (có nhiễu): **gộp mọi tia tệ hơn chỉ lấy detection conf cao nhất** (0.075 đến 0.097 so với 0.048). Huber-IRLS với trọng số q của bài báo (0.081) tốt hơn L2 (0.097) nhưng vẫn kém. Thêm **confidence vào trọng số** (giả thuyết số 3 trong `process.md`) kéo sai số xuống 0.044, nhỉnh hơn cả một khung (RMSE 0.052 so với 0.057, P95 0.089 so với 0.093). Lưu ý kết quả này chỉ trên 26 người, δ chỉnh trên F1 (10 người), và kết quả ở `scripts/10` (trọng số conf làm p90 xấu đi) có thiết lập khác nên không mâu thuẫn trực tiếp.
- Sai số tái chiếu 2D (pixel) 7.3 (mức A) và 28 (mức B): mức B chứa nhiều detection nhiễu nên các tia không cùng đi qua một điểm.

**TN3: nhiễu vị trí camera σ** (mức B; σ tính bằng đơn vị COLMAP, "cm" chỉ đúng nếu giả định 35 m): với σ đến 0.06 (≈ 20 cm) Huber × conf giữ sai số trung bình 0.043 đến 0.047, ổn định. Tại σ = 0.09 (≈ 30 cm) lợi thế biến mất (trung bình 0.094, P95 0.278, kém hơn các phương pháp còn lại về P95) và tại σ = 0.15 (≈ 50 cm) Huber × conf (0.104) chỉ còn ngang Huber và L2 (0.113 và 0.114), trung bình nhóm thì vẫn 0.088. Một hạt giống ngẫu nhiên.

**TN4: thời gian** đã đo ở phần thí nghiệm bổ sung: YOLOX-s fp16 13.9 ms/ảnh (≈ 72 FPS), Huber-IRLS 0.33 ms/người.

## DEM và thang mét (scripts/18_dem_scale.py)

DEM công khai có sẵn: **BEV ALS DTM 1 m, toàn nước Áo, giấy phép CC-BY 4.0** (https://data.bev.gv.at/download/ALS/DTM/20240915/ALS_DTM_CRS3035RES50000mN2800000E4600000.tif, ô 50 km × 50 km nặng 10 GB, nhưng server cho đọc từng đoạn nên chỉ tải cửa sổ 800 m quanh khu bay; lưu ở `data/dem/`, nằm ngoài git). Toàn bộ F1–F11 nằm trong khu 48.333°N, 14.3305°E; F0 ở 48.421°N, 14.303°E; cùng ô lưới.

Dùng DEM cùng độ cao GPS trong KML để ước lượng độ cao camera so với mặt đất ngay bên dưới (H1: độ cao tính từ điểm cất cánh; H2: độ cao đã là so với mặt đất), rồi chia cho độ cao camera tính bằng đơn vị COLMAP:

| Chuyến | Địa hình trong khu bay | Độ cao camera so với đất (H1, mét) | Mét mỗi đơn vị (H1) | (H2) | (giả định 35 m) |
|---|---|---|---|---|---|
| F0 | 766–781 m | 64.5 | 4.92 | 3.68 | 2.67 |
| F1 | 321–323 | 41.2 | 4.39 | 4.25 | 3.73 |
| F2 | 315–324 | 39.6 | 3.60 | 3.40 | 3.18 |
| F3 | 317–322 | 38.6 | 3.88 | 3.91 | 3.52 |
| F4 | 318–322 | 43.2 | 4.14 | 3.76 | 3.35 |
| F5 | 323–326 | 34.9 | 3.71 | 3.95 | 3.72 |
| F6 | 323–326 | 36.4 | 3.60 | 3.78 | 3.46 |

Thang mét ước lượng khoảng **3.6 đến 4.4 mét mỗi đơn vị** (F1 đến F6), cao hơn 10–20% so với giả định 35 m (3.2 đến 3.7). Độ không chắc chắn còn khoảng ±10% (không rõ độ cao GPS tính từ đâu; F0 lệch nhiều, 3.7 đến 4.9). **Chưa thay thế được tọa độ mét thật:** muốn tia giao DEM trong hệ ENU cần vị trí camera đã quy chiếu theo mét/địa lý (poses.json), mà dữ liệu công khai không có.

**Kiểm tra lại bằng DGM 10 m của chính người dùng** (`data/dgm_10m.tif`, hệ MGI Austria GK Central EPSG:31255, Land Oberösterreich; scripts/19_dgm_scale.py): so với DEM 1 m của BEV, độ cao đất lệch trung bình +0.3 m (độ lệch chuẩn 0.7 đến 1.1 m, 95% điểm lệch dưới 2.5 m); địa hình trong một vùng bay 30 m chỉ chênh khoảng 1.4 m (dốc khoảng 2.5 độ). Ước lượng thang mét gần như trùng với bản BEV (chênh không quá 0.01 mét mỗi đơn vị ở mọi chuyến bay): F1–F6 trung bình **3.89 mét mỗi đơn vị** (H1; khoảng 3.60 đến 4.41), H2 trung bình 3.84, so với 3.49 theo giả định camera cao 35 m. Nguồn DEM không làm đổi kết luận; độ không chắc chắn chính còn lại là độ cao GPS (tính từ đâu) chứ không phải DEM. Kết quả: `outputs/dgm_scale.json`.

## Pose trong dữ liệu và ghép với quỹ đạo GPS (scripts/20_georegister.py)

`RGB_poses.json` / `thermal_poses.json` (và thư mục `COLMAP/`) đến từ phần mềm dựng ảnh COLMAP (`project.ini` ghi đường dẫn "VisualPoseEstimation"): đúng hình học nhưng **tỉ lệ tùy ý, chưa quy chiếu địa lý**. File KML (`_flights/`) chỉ có đường bay GPS, không có mốc thời gian theo ảnh. Cách thử: ghép quỹ đạo camera (chiếu lên mặt đất) với đường bay GPS bằng phép đồng dạng (tỉ lệ, góc xoay quanh phương thẳng đứng, tịnh tiến, có thể lật), tối thiểu hóa khoảng cách chamfer hai chiều.

| Chuyến | Tỉ lệ từ ghép hình dạng (mét/đơn vị) | Sai khớp trung bình (m) | Tỉ lệ từ độ cao GPS + DGM | Chênh |
|---|---|---|---|---|
| F1 | 3.30 | 0.42 | 4.41 | −25% |
| F2 | 3.37 | 0.24 | 3.60 | −6% |
| F3 | 4.17 | 0.28 | 3.88 | +7% |
| F4 | 4.20 | 0.26 | 4.14 | +1% |
| F5 | 3.25 | 0.23 | 3.71 | −12% |
| F6 | 3.29 | 0.24 | 3.60 | −9% |

Hai ước lượng độc lập (hình dạng đường bay, và độ cao bay) cho kết quả cùng bậc **3.3 đến 4.4 mét mỗi đơn vị**, lệch nhau dưới 12% ở 5/6 chuyến (F1 lệch 25%). Ghép hình dạng có nghiệm thứ hai kém hơn khoảng 1.3 đến 2 lần (đường bay dạng lưới có thể gần đối xứng), nên chưa phải nghiệm duy nhất chắc chắn. Kết luận: có thể báo **thang mét xấp xỉ, sai số khoảng ±15%**; **chưa có pose chuẩn theo mét** (ENU) nên chưa làm được phần tia giao DEM chính xác. Kết quả: `outputs/georegister.json`.

## Kết quả quy ra mét (xấp xỉ)

Thang **3.9 mét mỗi đơn vị COLMAP** (trung bình hai ước lượng ở các phần trên; khoảng 3.3 đến 4.4, sai số khoảng ±15%). Mọi số mét dưới đây chỉ là **nhân số đơn vị với 3.9**, số trong ngoặc là khoảng khi thang nằm trong 3.3–4.4. Không phải đo mét trực tiếp.

**Sai số định vị theo kế hoạch Chuyên đề** (scripts/17, F2/F3/F6, 26 người), mét:

| Phương pháp | Mức A: trung bình | Mức A: P95 | Mức B: trung bình | Mức B: P95 |
|---|---|---|---|---|
| Detection conf cao nhất (một khung) | 0.19 (0.16–0.21) | 0.36 (0.31–0.41) | 0.19 (0.16–0.21) | 0.36 (0.31–0.41) |
| Trung bình các điểm chạm đất | 0.11 (0.09–0.12) | 0.22 (0.19–0.25) | 0.29 (0.25–0.33) | 0.64 (0.54–0.72) |
| L2 đa tia | 0.12 (0.10–0.13) | 0.26 (0.22–0.29) | 0.38 (0.32–0.43) | 0.88 (0.74–0.99) |
| Huber-IRLS (trọng số q) | 0.11 (0.10–0.13) | 0.26 (0.22–0.29) | 0.32 (0.27–0.36) | 0.72 (0.61–0.81) |
| Huber-IRLS (trọng số q × conf) | 0.13 (0.11–0.15) | 0.26 (0.22–0.29) | 0.17 (0.15–0.19) | 0.35 (0.29–0.39) |

**Các đại lượng khác theo mét** (trung vị, ảnh lẻ F0–F6, scripts/10 và 08):

| Đại lượng | Đơn vị COLMAP | Mét |
|---|---|---|
| Bán kính khớp người thật (R) | 0.5 | 1.95 (1.65–2.20) |
| Sai số một detection riêng lẻ | 0.16 | 0.62 (0.53–0.70) |
| Sai số đỉnh lưới M2 | 0.09 | 0.35 (0.30–0.40) |
| Sai số Huber-IRLS, nhóm sạch | 0.052 | 0.20 (0.17–0.23) |
| Sai số Huber-IRLS, nhóm lẫn nhiễu (bán kính 1.0) | 0.113 | 0.44 (0.37–0.50) |

**Nhiễu vị trí camera đã thử** (σ = 0.03, 0.06, 0.09, 0.15 đơn vị) tương ứng khoảng 12, 23, 35 và 59 cm ở thang 3.9 (bản ghi trước ghi 10, 20, 30, 50 cm theo thang 3.3). Kết luận định tính không đổi: ổn định đến khoảng 20 cm, mất lợi thế từ khoảng 30 cm.

**Hiểu đúng:** sai số định vị khoảng 0.1 đến 0.4 mét tùy phương pháp, nhỏ hơn thân người (khoảng 0.5 mét bề ngang), nhưng cần nhớ nhãn "người thật" cũng là tâm của các điểm nhãn chiếu xuống mặt đất, nên sai số này đo độ nhất quán so với nhãn, không phải so với vị trí đo bằng GPS mặt đất.

## Kiểm tra nội tham số camera nhiệt

Công cụ làm phẳng ảnh đi kèm dữ liệu (`data/RAW_lowresRGB/_rectification/src/undistort.cpp`) dựng ma trận camera mới cho ảnh 512×512 với tiêu cự f = 512 / 0.95 = **538.9 pixel** và điểm chính ở giữa ảnh (256, 256), không méo. Đây trùng với giá trị mà `PinholeCamera.from_fov(512, 512, 50.82)` đang dùng (538.9). Vậy nội tham số dùng trong toàn bộ pipeline là đúng với cách tạo ảnh `thermal_rect_meanAdj`; không cần sửa gì, các kết quả không đổi. (Tiêu cự 533 pixel trong file `Pinhole_Calib_Calibration_FLIR.yml` là của ảnh nhiệt gốc 640×512 trước khi làm phẳng, không áp dụng cho ảnh 512×512.)

## Huấn luyện lại YOLOX-s với 3 seed (độ tin cậy)

Cùng cấu hình, 15 epoch, chỉ đổi seed; AP trung bình F0–F6 trên các frame lẻ (script 15):

| Seed | M1 AP | M2 AP |
|---|---|---|
| 0 (gốc) | 0.824 | 0.963 |
| 1 | 0.786 | 0.976 |
| 2 | 0.838 | 0.973 |
| **Trung bình ± độ lệch** | **0.816 ± 0.027** | **0.971 ± 0.007** |

M2 vẫn cao hơn M1 rõ ràng ở cả 3 seed, và kết quả M2 ổn định giữa các lần huấn luyện. Giới hạn: vẫn chỉ 7 cảnh / 55 người.

## Kiểm tra chiếu ngược (back-projection)

Script 21 chiếu vị trí 3D của từng người (Huber-IRLS, trọng số q×conf, vòng gom 0.5) về lại ảnh nhiệt, vẽ lên khung GT (`outputs/backproj/F0..F6.png`). Sai khác tới tâm khung GT gần nhất trên frame lẻ: trung vị 1.0–3.4 px, ≥98% trong 10 px ở cả 7 cảnh.

Lần chạy đầu với vòng gom 1.0 cho lệch lớn ở F3/F4/F6 (12–19 px). Kiểm tra (script 22, 23): chiếu từ chính nhãn GT thì lệch <1 px (mặt phẳng và pose nhất quán); nguyên nhân là người đứng cách nhau chỉ ~0.9 đơn vị nên vòng 1.0 hút phát hiện của người bên cạnh (sai số Huber 0.29–0.38 ở vòng 1.0 so với 0.04–0.05 ở vòng 0.5). Vòng gom phải nhỏ hơn khoảng cách giữa hai người liền kề.
