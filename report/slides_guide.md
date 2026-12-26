# Kịch bản slide bảo vệ đồ án (15 phút, 18 slide) — Canva

Tài liệu này là **hướng dẫn dựng slide**, không phải slide. Bạn dựng trong Canva theo từng mục dưới đây: mỗi slide có tiêu đề, nội dung trên slide (tối đa 5 gạch đầu dòng), hình/bảng dùng sẵn, và kịch bản nói (~80 từ, nói khoảng 1 phút).

**Quy tắc số:** mọi số liệu lấy từ bảng trong `report/assets/numbers.json` (tự sinh bởi `scripts/make_report_assets.py`). Không Edit số bằng tay. Nếu bạn muốn hiện bảng, chụp bảng đó trong PDF báo cáo hoặc gõ lại đúng số đó.

**Ảnh dùng sẵn — sáu file, đường dẫn tính từ thư mục gốc của repo:**
- `report/paper/figures/fig1_auroc_last_token.png` — AUROC theo tầng (chính); trong báo cáo là Hình 1, trang 4
- `report/paper/figures/fig2_alignment_last_token.png` — cosine giữa các probe; Hình 2, trang 5
- `report/paper/figures/fig3_auroc_mean_token.png` — AUROC khi gộp mean-token; Hình 3, trang 14
- `report/paper/figures/fig4_auroc_sraq.png` — AUROC theo tầng trên bộ dữ liệu thứ hai (SRAQ); Hình 4, trang 17
- `report/paper/figures/fig5_transfer_rq_to_sraq.png` — chuyển giao: probe học từ RQ chấm điểm SRAQ; Hình 6, trang 20
- `report/paper/figures/fig6_transfer_cosine.png` — cosine giữa hướng của cùng một probe học ở hai bộ; Hình 5, trang 19

**Bảng:** không có dạng ảnh, chụp màn hình từ PDF báo cáo (`outputs/paper/main.pdf`, hoặc bản render trên Overleaf). Mỗi slide dưới đây ghi số bảng, số trang và file nguồn `report/paper/tables/….tex`. Số trang theo bản PDF dựng local (20 trang); bản trên Overleaf có thể lệch một trang, khi đó tìm theo số bảng.

## Bảng thuật ngữ Việt–Anh (dùng xuyên suốt)

| Anh | Việt dùng khi nói | Ghi chú |
|---|---|---|
| rhetorical question | câu hỏi tu từ | hỏi để thuyết phục/thể hiện thái độ, không phải để xin thông tin |
| informational question | câu hỏi tìm kiếm thông tin | lớp còn lại của bộ dữ liệu |
| representation | biểu diễn (vector ẩn) | trạng thái ẩn của mô hình tại một tầng |
| layer / hidden state | tầng / trạng thái ẩn | 37 "tầng" = tầng embedding + 36 tầng transformer |
| probe | probe (bộ dò tuyến tính) | giữ nguyên tiếng Anh, giải thích = "mô hình tuyến tính nhỏ đọc thông tin từ vector ẩn" |
| diffMean / logistic / hinge | giữ nguyên | 3 probe: không cần huấn luyện / hồi quy logistic / SVM tuyến tính |
| AUROC | AUROC | 0.5 = ngẫu nhiên, 1.0 = phân tách hoàn hảo |
| PCA | phân tích thành phần chính (PCA-64) | nén 2,560 chiều còn 64 chiều, làm từng tầng |
| pooling / last-token | gộp / token cuối | last-token = lấy vector của token cuối cùng |
| confidence interval (CI) | khoảng tin cậy 95% | dải mờ quanh đường AUROC trong hình |
| seed | giá trị ngẫu nhiên cố định | 42 là seed chính, kiểm tra thêm seed 1 và 2 |
| cross-dataset transfer | chuyển giao giữa hai bộ dữ liệu | lấy hướng probe học từ bộ này, mang sang chấm điểm bộ kia; không học gì từ bộ đích |
| fine-tune / steer | — | KHÔNG dùng: đồ án không huấn luyện lại hay can thiệp mô hình |

---

## Slide 1 — Trang bìa

**Trên slide:**
- Tên đồ án: *Câu hỏi tu từ trong biểu diễn của mô hình ngôn ngữ lớn — tái lập ở quy mô 4B*
- Tác giả, MSSV, môn DS310 (NLP), giảng viên, ngày
- 1 dòng nhỏ: tái lập bài báo Yao et al., ACL 2026

**Ảnh/bảng:** không cần; nền đơn giản.

**Kịch bản nói (~80 từ):**
"Xin chào thầy/cô và các bạn. Mình là Khoa, đồ án của mình là tái lập một phần bài báo 'Rhetorical Questions in LLM Representations' đăng tại ACL 2026. Câu hỏi nghiên cứu của bài báo rất hay: khi mô hình ngôn ngữ đọc một câu hỏi tu từ, thông tin 'đây là câu tu từ' có nằm gọn trong một hướng tuyến tính nào đó của không gian biểu diễn không? Mình tái lập cả hai kết luận chính của bài báo ở quy mô nhỏ hơn nhiều — mô hình 4B thay vì 32B và 70B, trên cả hai bộ dữ liệu của bài báo — và thêm phần kiểm định chắc chắn hơn gốc."

## Slide 2 — Nội dung trình bày

**Trên slide:**
1. Bài báo gốc & thiết kế tái lập
2. Kết quả: 3 câu hỏi nghiên cứu
3. Kiểm định độ chắc chắn (robustness)
4. Bộ dữ liệu thứ hai & chuyển giao giữa hai bộ
5. Kết luận & hạn chế

**Ảnh/bảng:** không cần.

**Kịch bản:** "Trình bày của mình gồm năm phần. Phần một là động cơ, tóm tắt bài báo gốc và thiết kế tái lập: mình giữ nguyên quy trình gốc, đổi mô hình xuống 4B, và bổ sung các phép kiểm soát mà bản gốc không có. Phần hai là kết quả theo đúng ba câu hỏi nghiên cứu của bài báo. Phần ba là kiểm tra xem kết quả có phụ thuộc vào cách chia dữ liệu PCA, độ dài câu, hay giá trị ngẫu nhiên không. Phần bốn là bộ dữ liệu thứ hai và phép chuyển giao giữa hai bộ. Cuối cùng là kết luận và hạn chế."

## Slide 3 — Câu hỏi tu từ là gì?

**Trên slide:**
- Ví dụ: "Do you really believe that?" → thể hiện hoài nghi, KHÔNG chờ câu trả lời
- Đối lập: "What time does the store open?" → xin thông tin
- Bộ dữ liệu RQ: 4,997 câu trên Twitter, 2,332 câu tu từ / 2,665 câu thông tin
- Chia sẵn: 3,200 train / 797 validation / 1,000 test
- Bộ dữ liệu SRAQ (thứ hai của bài gốc): 971 đoạn thảo luận, 609 câu tu từ / 362 câu thông tin — chia sẵn 384 train / 103 validation / 484 test

**Ảnh/bảng:** không cần ảnh. Trong repo không có file ảnh tweet nào sẵn (dữ liệu không được phân phối lại); nếu muốn minh họa, dùng hai ví dụ ở slide 4.

**Kịch bản:** "Câu hỏi tu từ khác câu hỏi thường ở mục đích: người nói không cần câu trả lời, mà muốn thuyết phục hoặc bày tỏ thái độ. Bộ dữ liệu RQ gồm 4,997 câu hỏi Twitter do Zhuang và Riloff gắn nhãn, trong đó 2,332 câu tu từ. Mọi kết quả dưới đây đều chỉ tính trên 1,000 câu test mà mô hình chưa từng thấy — train và validation chỉ dùng để huấn luyện và dừng sớm. Điều này quan trọng vì kết quả không thể là học vẹt. Bài báo gốc còn có bộ dữ liệu thứ hai, SRAQ — 971 đoạn thảo luận — mình sẽ quay lại ở phần tư."

## Slide 4 — Tu từ hay tìm kiếm thông tin? (~40 giây)

**Trên slide:** bảng 2 cột với ví dụ THẬT lấy từ tập train của bộ RQ (nguyên văn, chỉ bỏ @tài khoản và sửa khoảng trắng trước dấu câu):

| Câu hỏi tu từ (nhãn 1) | Câu hỏi tìm kiếm thông tin (nhãn 0) |
|---|---|
| Tweet trước: "Started limiting my caffeine intake. I do not like it."<br>Hỏi: **"why do something so foolish?"** — để chê, không chờ trả lời (id 838) | Tweet trước: "Service has been restored. Have fun!"<br>Hỏi: **"what service was exactly restored?"** — người hỏi cần câu trả lời (id 466) |
| Tweet trước: "Sometimes you just gotta run before you can walk"<br>Hỏi: **"in what circumstance is that a good philosophy?"** — để phản bác (id 718) | Tweet trước: "who's going to the game tomorrow"<br>Hỏi: **"what time is the game?"** — xin thông tin (id 827) |

- Cùng hình thức (đều là câu hỏi WH trả lời một tweet trên Twitter), khác ở CHỨC NĂNG: có chờ câu trả lời hay không
- Nghĩa tu từ phụ thuộc ngữ cảnh và ý định người nói (Yao et al., 2026, §1) → đầu vào của bài gốc và của đồ án: tweet trước + câu hỏi (`question_with_context`)
- Nhãn do Zhuang và Riloff (2020) gắn sẵn: 1 = tu từ (2,332 câu), 0 = thông tin (2,665 câu) — đồ án không đổi nhãn nào

**Ảnh/bảng:** bảng 2 cột ở trên (khung "So sánh" trong Canva); tô riêng 2 ô "Hỏi" để mắt nhìn đối chiếu ngay.

**Kịch bản (~105 từ):**
"Hai ví dụ thật trong bộ dữ liệu. Bên trái: người viết vừa bảo 'mình đang cắt cà phê, không thích một chút nào', rồi hỏi 'tại sao lại làm điều ngu ngốc vậy?' — không ai cần trả lời; câu hỏi để chê. Bên phải: tweet trước báo 'đã khôi phục dịch vụ', câu hỏi là 'khôi phục dịch vụ nào?' — người hỏi thật sự cần câu trả lời. Hai loại này giống nhau về hình thức, khác nhau về chức năng: có chờ câu trả lời hay không. Và để phân biệt, thường phải đọc ngữ cảnh — nên đầu vào của bài gốc và của đồ án là tweet trước cộng câu hỏi."

**Nếu bị hỏi "có câu khó không?":** id 1979 — tweet trước "Matthew McConnaughy talking silently is not a commercial, Lincoln." → hỏi "how does one talk silently?" được gắn nhãn TU FROM. Câu này không có câu trả lời theo nghĩa đen: nhãn dựa trên chức năng trong ngữ cảnh, không phải dạng câu.

## Slide 5 — Bài báo gốc và 3 câu hỏi nghiên cứu

**Trên slide:**
- RQ1: tín hiệu "tu từ" xuất hiện ở tầng nào của mô hình?
- RQ2: probe có huấn luyện (logistic, hinge) có hơn diffMean không?
- RQ3: hai probe có AUROC giống nhau có chỉ cùng MỘT hướng không?
- Kết luận gốc: giải mã được — nhưng các probe tìm ra hướng KHÁC nhau
- Bài gốc còn kiểm tra trên bộ dữ liệu thứ hai (SRAQ) và chuyển giao hướng giữa hai bộ

**Ảnh/bảng:** không có file ảnh sẵn. Nếu muốn: chụp Fig. 1 và Fig. 2 của bài báo gốc từ `2026.acl-long.5.pdf` (thư mục gốc của repo) — Fig. 1 ở trang 5 của file (trang 159 của tạp chí), Fig. 2 ở trang 6 (trang 160).

**Kịch bản:** "Bài báo gốc đặt ba câu hỏi. Một: tín hiệu tu từ nằm ở tầng nào? Hai: probe có huấn luyện có tốt hơn hướng diffMean tính bằng hiệu hai trung bình lớp không? Ba — câu hay nhất — hai probe có điểm AUROC gần như nhau có thực sự tìm ra cùng một hướng trong không gian biểu diễn? Câu trả lời gốc là KHÔNG: logistic và hinge trùng nhau gần hoàn toàn, còn diffMean chỉ trùng một nửa. Đây là phân biệt giữa 'phân tách được' và 'cùng một biểu diễn' — phần mình kiểm tra kỹ nhất. Bài gốc còn làm thêm trên một bộ dữ liệu thứ hai và chuyển hướng probe từ bộ này sang bộ kia; đồ án cũng làm đủ hai phần đó."

## Slide 6 — Thiết kế tái lập

**Trên slide:**
- Mô hình: Qwen3-4B (fp16) — thay cho Qwen3-32B / Llama-3.3-70B
- Dữ liệu: RQ (4,997 câu Twitter) + SRAQ (971 đoạn thảo luận) — như hai bộ của bài gốc
- Biểu diễn: 37 tầng × 2,560 chiều; last-token + mean-token; PCA-64 mỗi tầng
- 3 probe × 2 pooling; trên RQ thêm 2 kiểu fit PCA (toàn bộ dữ liệu / riêng tập train — kiểm tra rò rỉ)
- Hyperparameters: dùng mặc định của `train.py` gốc + kiểm tra độ nhạy lr

**Ảnh/bảng:** không có file ảnh sẵn. Nếu muốn: Bảng 4 trong PDF báo cáo (trang 14), nguồn `report/paper/tables/tab_design.tex`.

**Kịch bản:** "Mình giữ nguyên từng bước của quy trình gốc, chỉ hạ mô hình xuống 4B để chạy được trên Colab T4 miễn phí. Sau buổi báo cáo tiến độ, mình chạy thêm cả bộ dữ liệu thứ hai của bài gốc, SRAQ, bên cạnh bộ RQ. Dữ liệu giữ nguyên file gốc, kiểm tra checksum trước mỗi lần chạy. Mỗi tầng nén bằng PCA-64 — bài báo gốc có phụ lục chứng minh điều này gần như không mất thông tin. Với probe, mình tái sử dụng nguyên code gốc nhưng sửa 5 lỗi, trong đó có lỗi làm code gốc crash ngay trên dữ liệu gốc của chính nó."

## Slide 7 — Pipeline

**Trên slide:**
- Sơ đồ 7 bước: kiểm tra dữ liệu → trích xuất vector ẩn (GPU T4) → nén PCA → huấn luyện probe → đánh giá AUROC → đo độ thẳng hàng → phân tích lỗi; thêm 1 bước cuối: chuyển giao hướng probe giữa hai bộ dữ liệu
- Ghi chú: chỉ bước trích xuất cần GPU; còn lại chạy CPU nội bộ khoảng 1 giờ
- Mỗi bước ghi đủ thông tin: seed, kiểu fit PCA, hash dữ liệu

**Ảnh/bảng:** dán prompt dưới đây vào ChatGPT hoặc Gemini, lấy ảnh về và đưa thẳng vào Canva:

```text
Hãy vẽ một sơ đồ quy trình (flowchart) nằm ngang gồm 7 hộp bo tròn nối bằng mũi
tên từ trái sang phải, dùng cho slide thuyết trình nền trắng. Thứ tự 7 hộp:

1. "Kiểm tra dữ liệu" — ghi chú nhỏ: 4,997 câu hỏi Twitter + 971 đoạn SRAQ
2. "Trích xuất vector ẩn" — NỀN XANH DƯƠNG ĐẬM, chữ trắng, nhãn nhỏ dưới hộp:
   "GPU · Colab T4 · 5–7 phút"
3. "Nén PCA-64 (từng tầng)" — nhãn nhỏ: "CPU"
4. "Huấn luyện 3 probe × 37 tầng" — nhãn: "CPU"
5. "Đánh giá AUROC trên test" — nhãn: "CPU · vài giây"
6. "Đo độ thẳng hàng giữa probe" — nhãn: "CPU · ~2 phút"
7. "Phân tích lỗi & kiểm soát nhiễu" — nhãn: "CPU"

Phong cách: phẳng tối giản, không đổ bóng; riêng hộp 2 nền xanh dương đậm
(#2563EB) chữ trắng để làm nổi bật bước duy nhất cần GPU, 6 hộp còn lại nền
xám nhạt (#F1F5F9) chữ đen; mũi tên xám đậm; tiêu đề phía trên: "Pipeline tái
lập — chỉ 1/7 bước cần GPU"; mọi chữ ≥ 14pt. Xuất PNG tỷ lệ 16:9; nếu không vẽ
ảnh được, cho mình code SVG hoàn chỉnh để mở bằng trình duyệt rồi chụp màn hình.
```

**Kịch bản:** "Toàn bộ pipeline gồm bảy bước. Bước cần GPU duy nhất là trích xuất vector ẩn: đẩy 4,997 câu qua mô hình, lấy vector ẩn ở cả 37 tầng — mất khoảng 5–7 phút trên T4. Sau đó mọi bước đều chạy CPU: PCA nén từng tầng xuống 64 chiều, huấn luyện 3 probe × 37 tầng, đánh giá AUROC trên test, đo độ thẳng hàng giữa các probe, và chạy các phép kiểm soát. Cùng pipeline đó chạy nguyên bản cho bộ dữ liệu thứ hai, rồi thêm một bước chuyển giao hướng probe giữa hai bộ. Mỗi bước ghi đủ thông tin — seed, kiểu fit PCA, hash dữ liệu — nên mỗi con số trong báo cáo đều truy được về nguồn."

## Slide 8 — Ba probe và các phép đo

**Trên slide:**
- diffMean: hiệu trung bình hai lớp (không huấn luyện)
- logistic: cross-entropy; hinge: margin loss — tuyến tính, không bias
- Đo: AUROC + khoảng tin cậy Hanley–McNeil 95%; cosine; Spearman; Jaccard top/bottom-20%
- Quy tắc: test chỉ đọc MỘT lần mỗi (probe, tầng)

**Ảnh/bảng:** không có file ảnh sẵn. Nếu muốn: Bảng 5 trong PDF báo cáo (trang 15), nguồn `report/paper/tables/tab_metrics.tex`.

**Kịch bản:** "Ba probe giống hệt bài báo gốc. diffMean là hướng hiệu giữa trung bình hai lớp — không cần huấn luyện. Logistic và hinge là hai mô hình tuyến tính không bias, huấn luyện chỉ trên train, dừng sớm theo validation. Ba phép đo sự đồng thuận: cosine giữa hai hướng probe, Spearman giữa hai bảng điểm, và Jaccard giữa 20% xếp cao nhất/thấp nhất. Mọi khoảng tin cậy là dạng phân tích Hanley–McNeil. Lưu ý quan trọng: test chỉ được chạm một lần mỗi cặp probe–tầng, không bao giờ feed ngược."

## Slide 9 — RQ1: AUROC theo tầng

**Trên slide:**
- Tín hiệu có sớm: tầng 0 đã 0.63–0.64
- Giữa mô hình: logistic 0.825, hinge 0.825, diffMean 0.771 (trung bình tầng 13–25)
- Đỉnh: logistic 0.867 [0.844, 0.890] ở tầng 28
- So với gốc (32B/70B: ~0.85–0.9): cùng hình dạng, thấp hơn một chút

**Ảnh/bảng:** `report/paper/figures/fig1_auroc_last_token.png` (Hình 1, trang 4) chiếm 2/3 slide; góc phải: Bảng 6 chụp từ PDF báo cáo (trang 15), nguồn `report/paper/tables/tab_auroc.tex`.

**Kịch bản:** "Đây là kết quả chính. Nhìn hình: AUROC đã trên 0.63 ngay từ tầng embedding, tăng nhanh qua các tầng đầu, rồi ổn định ở giữa mô hình. Trung bình vùng giữa, logistic và hinge đạt 0.825, đỉnh 0.867 ở tầng 28 — nằm trong khoảng tin cậy 95% vẽ bằng dải mờ. diffMean thấp hơn rõ ở vùng giữa và tại đỉnh, đỉnh chỉ 0.799. Hình dạng này đúng như bài báo gốc ở mô hình 32B và 70B — kết luận thứ nhất của gốc tái lập thành công ở 4B, với giá trị thấp hơn một chút."

## Slide 10 — RQ2: so sánh probe

**Trên slide:**
- trained > diffMean: rõ ở vùng giữa và tại đỉnh (không phải mọi tầng)
- Đỉnh không giao CI: logistic 0.867 [0.844, 0.890] vs diffMean 0.799 [0.770, 0.827]
- Logistic ≈ hinge (trung bình tầng bằng nhau đến 3 chữ số)
- Khoảng cách nhỏ hơn gốc → quan sát về quy mô, không phải kết luận

**Ảnh/bảng:** Bảng 6 chụp từ PDF báo cáo (trang 15), nguồn `report/paper/tables/tab_auroc.tex`, phóng to ba hàng cuối: "TB tầng 13–25", "Tầng tốt nhất", "AUROC tốt nhất".

**Kịch bản:** "So sánh ba probe: hai probe có huấn luyện hơn diffMean rõ ở vùng giữa và tại đỉnh. Tại tầng đỉnh, hai khoảng tin cậy không giao nhau — 0.867 so với 0.799 — nên khác biệt này thật, không phải nhiễu. logistic và hinge gần như trùng nhau, đúng như gốc. Điểm khác với gốc: khoảng cách trained-vs-diffMean của mình hẹp hơn (0.054 so với khoảng 0.1–0.2 trong hình gốc). Mình không kết luận gì từ điểm này ngoài ghi nhận: ở mô hình 4B, hướng không cần huấn luyện tương đối mạnh hơn."

## Slide 11 — RQ3: alignment (kết quả chính)

**Trên slide:**
- logistic + hinge: cosine trung bình 0.922 → gần như MỘT hướng
- diffMean + trained: cosine 0.52 / 0.55 → HAI hướng khác nhau
- Spearman: 0.803 vs 0.631 / 0.683
- Jaccard top-20% < bottom-20% ở mọi cặp (29–33/37 tầng)
- ⇒ AUROC giống nhau ≠ cùng hướng — đúng kết luận gốc

**Ảnh/bảng:** `report/paper/figures/fig2_alignment_last_token.png` (Hình 2, trang 5); kèm Bảng 7 chụp từ PDF báo cáo (trang 16), nguồn `report/paper/tables/tab_alignment.tex`.

**Kịch bản:** "Đây là kết quả hay nhất. Hai probe có AUROC gần bằng nhau, nhưng nhìn vào hướng của chúng: logistic và hinge trùng nhau với cosine 0.92 — thực chất là một hướng. diffMean chỉ trùng 0.52 với cả hai, dù tại tầng đỉnh của nó nó cũng phân tách được 0.80. Rồi nhìn xếp hạng: 20% câu 'tu từ nhất' theo hai probe chỉ chồng lấn 0.30–0.53, trong khi 20% câu 'thông tin nhất' chồng lấn nhiều hơn, ở 29–33 trên 37 tầng. Nghĩa là: câu thông tin được nhận diện nhất quán, câu tu từ thì không — đúng kết luận 'không phải một hướng duy nhất' của bài báo gốc."

## Slide 12 — Mean pooling thua last-token

**Trên slide:**
- Trung bình tầng: 0.825 → 0.582 (logistic); 0.771 → 0.589 (diffmean)
- Đỉnh giảm: 0.867 → 0.743; vài tầng giữa dưới 0.5
- Không phải do nén PCA: không gian mean-token giữ 96.8% phương sai
- Dissociation vẫn đúng trong không gian này (cos 0.976)

**Ảnh/bảng:** `report/paper/figures/fig3_auroc_mean_token.png` (Hình 3, trang 14).

**Kịch bản:** "Bài báo gốc nói mean pooling không có lợi thế. Ở 4B, kết quả mạnh hơn nhiều: nó là mất mát rõ rệt. Trung bình vùng giữa giảm từ 0.825 xuống 0.582 với logistic; có tầng xuống dưới 0.5. Mình đã loại một nghi ngờ hiển nhiên: không phải do nén PCA làm hỏng không gian, vì không gian mean-token giữ tới 96.8% phương sai — gần như không mất gì khi nén. Và kết luận alignment vẫn đúng trong không gian này. Giải thích hợp lý: tín hiệu tu từ tập trung ở token cuối, gộp trung bình làm loãng nó đi."

## Slide 13 — Robustness: kiểm soát nhiễu

**Trên slide:**
- Negative control: train nhãn xáo trộn → AUROC 0.29–0.69 (mean 0.556)
- Đọc đúng cách: hướng NGẪU NHIÊN trong không gian này cũng đạt 0.31–0.70 (95%)
- Probe thật > phân vị 97.5% của hướng ngẫu nhiên: 36/37 tầng
- Độ dài: AUROC của riêng độ dài 0.576; AUROC trong từng nhóm độ dài 0.855/0.888/0.844

**Ảnh/bảng:** không có file ảnh sẵn. Bảng 8 chụp từ PDF báo cáo (trang 16), nguồn `report/paper/tables/tab_robustness.tex` — chụp 4 hàng: "Đối chứng xáo trộn nhãn", "Các hướng ngẫu nhiên", "Chỉ dùng độ dài", "Probe logistic trong từng nhóm độ dài".

**Kịch bản:** "Phần kiểm soát. Một: huấn luyện logistic trên nhãn xáo trộn thì không đạt 0.5 như tưởng — nó dao động 0.29 đến 0.69. Lý do thú vị: trong không gian 64 chiều này, một hướng ngẫu nhiên bất kỳ cũng phân tách được test đến ±0.2 — mình đo trên 500 hướng ngẫu nhiên mỗi tầng. Probe thật vượt phân vị 97.5% của hướng ngẫu nhiên ở 36 trên 37 tầng. Hai: liệu probe chỉ học độ dài? Độ dài một mình chỉ đạt 0.576, còn AUROC của probe trong từng nhóm độ dài gần như phẳng. Cả hai kiểm soát đều qua."

## Slide 14 — Seed stability và lời cảnh báo

**Trên slide:**
- Chạy lại toàn bộ với seed 42 / 1 / 2
- Trung bình vùng giữa: logistic 0.825 / 0.820 / 0.798 — vùng tầng chắc chắn
- Nhưng từng tầng: độ lệch chuẩn tới 0.133 > CI 0.056 (11/37 tầng)
- ⇒ tin các con số THEO VÙNG TẦNG, đừng tin một tầng đơn lẻ

**Ảnh/bảng:** không có file ảnh sẵn. Bảng 8 chụp từ PDF báo cáo (trang 16), nguồn `report/paper/tables/tab_robustness.tex` — hai hàng cuối ("Seed 42, 1, 2" và "Biến thiên theo seed"); có thể vẽ mini-bar 3 seed.

**Kịch bản:** "Kiểm soát cuối cùng là phần trung thực nhất. Mình huấn luyện lại toàn bộ 37 tầng với ba giá trị ngẫu nhiên khác nhau. Trung bình vùng giữa gần như không đổi: 0.825, 0.820, 0.798 — kết luận theo vùng chắc chắn. Nhưng nhìn từng tầng riêng lẻ: có tầng mà ba seed cho 0.84, 0.83 và 0.61 — độ lệch chuẩn 0.133, lớn hơn cả khoảng tin cậy 0.056. Bài học phương pháp: khoảng tin cậy Hanley–McNeil chỉ đo nhiễu lấy mẫu, không đo nhiễu huấn luyện. Vì vậy mọi kết luận của đồ án đều nói theo vùng tầng, không theo tầng đơn."

## Slide 15 — Bộ dữ liệu thứ hai: SRAQ (~45 giây)

**Trên slide:**
- SRAQ: 971 đoạn văn bản thảo luận (384 train / 103 validation / 484 test), 609 nhãn tu từ
- AUROC tầng 0 đã 0.68; không tầng nào dưới 0.5
- Vùng giữa (tầng 13–25): logistic 0.788, hinge 0.780, diffMean 0.779
- diffMean lệch nửa hướng so với probe có huấn luyện (cosine 0.50 / 0.51); top-20% chồng lấn ít hơn bottom-20% ở mọi cặp
- ⚠ Độ dài là tín hiệu nền mạnh: riêng số từ đã đạt AUROC 0.676

**Ảnh/bảng:** `report/paper/figures/fig4_auroc_sraq.png` (Hình 4, trang 17) chiếm 2/3 slide; góc phải: Bảng 1 chụp từ PDF báo cáo (trang 6), nguồn `report/paper/tables/tab_sraq.tex`.

**Kịch bản (~95 từ):** "Đây là phần thêm sau buổi báo cáo tiến độ: bộ dữ liệu thứ hai của bài báo gốc, SRAQ — 971 đoạn thảo luận. Kết quả lặp lại đúng điều bài gốc mô tả cho bộ này. Probe đều trên ngẫu nhiên ngay từ tầng đầu, nhưng hai probe có huấn luyện chỉ hơn diffMean một chút: 0.788 so với 0.779 ở vùng giữa. diffMean chỉ trùng nửa hướng với hai probe kia — cosine khoảng 0.5, đúng con số bài gốc báo cáo. Và phần 'câu tu từ nhất' vẫn được xếp khác nhau giữa các probe. Một điểm cần nói thẳng: ở bộ này độ dài là tín hiệu nền mạnh — chỉ đếm số từ đã đạt 0.676 — nên mình không tách probe khỏi độ dài ở SRAQ."

**Nếu bị hỏi "vậy trên SRAQ probe có chỉ học độ dài không?":** trong từng nhóm độ dài của tập test (ngắn / vừa / dài), probe logistic ở tầng đỉnh vẫn đạt 0.804 / 0.736 / 0.828; nhưng vì nền độ dài cao (0.676 so với 0.576 trên RQ), đồ án không đưa ra kết luận tách probe khỏi độ dài trên bộ này. Nếu hỏi về mean pooling trên SRAQ: chỉ tốt ở tầng đầu (0.797 ở tầng 3), giữa mô hình không ổn định (có tầng xuống 0.33) — cùng dạng như bài gốc.

## Slide 16 — Chuyển giao giữa hai bộ dữ liệu (~45 giây)

**Trên slide:**
- Lấy hướng probe học từ bộ NÀY → chấm điểm bộ KIA (chỉ tập test); không học gì từ bộ đích
- RQ → SRAQ: 0.763 / 0.767 / 0.795 (logistic / hinge / diffMean) so với probe riêng của SRAQ 0.788 / 0.780 / 0.779
- SRAQ → RQ: 0.714 / 0.697 / 0.748 so với 0.825 / 0.825 / 0.771
- Cùng một probe học ở hai bộ: hai hướng gần vuông góc — cosine 0.14 (logistic), 0.13 (hinge), 0.37 (diffMean)
- ⇒ đúng bài gốc: giảm một chút, vẫn 0.7–0.8 — hai bộ chỉ chia sẻ MỘT PHẦN thành phần tuyến tính

**Ảnh/bảng:** `report/paper/figures/fig5_transfer_rq_to_sraq.png` (trái, cắt lấy ô trên cùng nếu cần gọn; Hình 6, trang 20) + `report/paper/figures/fig6_transfer_cosine.png` (phải; Hình 5, trang 19); hoặc Bảng 2 chụp từ PDF báo cáo (trang 7), nguồn `report/paper/tables/tab_transfer.tex`.

**Kịch bản (~95 từ):** "Phép cuối cùng theo bài báo gốc: lấy hướng probe học từ bộ dữ liệu này, mang sang chấm điểm bộ dữ liệu kia — không học thêm gì từ bộ đích. Hướng học từ RQ sang SRAQ vẫn đạt 0.76 đến 0.80, chỉ thay đổi khoảng 0.01–0.03 so với probe riêng của SRAQ — giảm với hai probe có huấn luyện. Ngược lại, hướng từ SRAQ sang RQ giảm rõ hơn với hai probe có huấn luyện, còn khoảng 0.70–0.71. Điểm thú vị nhất: cùng một probe nhưng học ở hai bộ thì hai hướng gần như vuông góc — cosine chỉ 0.13–0.14. Tức là hai bộ chia sẻ một thành phần tuyến tính chung, nhưng chỉ một phần — đúng kết luận của bài gốc."

**Nếu bị hỏi thêm:** (a) diffMean chuyển giao tốt bằng hoặc hơn hai probe có huấn luyện ở cả hai chiều; (b) chuyển giao vào SRAQ không độc lập với độ dài — điểm của probe RQ trên SRAQ vẫn theo độ dài (|ρ| 0.44–0.61 ở vùng giữa); (c) cosine 0.13–0.14 của probe có huấn luyện thấp hơn khoảng 0.2–0.4 mà bài gốc báo cáo.

## Slide 17 — Khác biệt với gốc & hạn chế

**Trên slide:**
- Giá trị tuyệt đối không so sánh được: 4B vs 32B/70B — chỉ so HÌNH DẠNG
- PCA fit: bản gốc fit trên tất cả dòng (mâu thuẫn với phụ lục chính nó) → mình chạy cả 2 biến thể; trung bình vùng tầng lệch ≤0.015
- SRAQ: nhỏ (384 dòng train), độ dài là tín hiệu nền (0.676); dữ liệu gốc có 10 đoạn nằm cả ở train lẫn test (22/484 dòng test) — đồ án giữ nguyên nhãn và cách chia, chỉ ghi nhận
- Hạn chế: 1 mô hình, 2 bộ dữ liệu, 3 seed; hyperparameters của gốc không được công bố
- Không bao giờ có claim nhân quả: probe chỉ chứng minh "đọc được", không chứng minh "mô hình dùng"

**Ảnh/bảng:** không có file ảnh sẵn. Nếu muốn: Bảng 11 chụp từ PDF báo cáo (trang 18), nguồn `report/paper/tables/tab_deviations.tex`.

**Kịch bản:** "Vài điểm khác với gốc cần nói thẳng. Một, mình không so số tuyệt đối với 32B — chỉ so hình dạng và thứ tự. Hai, phát hiện thêm của đồ án: code gốc fit PCA trên cả dòng test, mâu thuẫn với phụ lục của chính bài báo; mình chạy cả hai biến thể, và may mắn là trung bình vùng tầng chỉ lệch dưới 0.015 — dù có những tầng đơn lẻ lệch tới 0.2. Hạn chế rõ ràng nhất: một mô hình duy nhất. Bộ SRAQ nhỏ — chỉ 384 dòng train — và dữ liệu gốc của nó có những đoạn lặp lại cả ở train lẫn test; mình giữ nguyên dữ liệu như bài gốc và ghi rõ điều đó trong báo cáo. Và giới hạn vào bản thân phép probe: nó chứng minh thông tin nằm trong vector, không chứng minh mô hình có dùng nó."

## Slide 18 — Kết luận

**Trên slide:**
- ✔ RQ1 + RQ2: tín hiệu tu từ giải mã được ở 4B, cùng hình dạng tầng như gốc; trained > diffMean (RQ: rõ ở vùng giữa và tại đỉnh; SRAQ: chỉ hơn một chút — như bài gốc)
- ✔ RQ3: AUROC giống nhau ≠ cùng hướng (0.922 vs 0.52) — kết luận gốc giữ vững ở quy mô nhỏ
- ✔ SRAQ + chuyển giao: cùng dạng ở bộ dữ liệu thứ hai; chuyển giao giữa hai bộ 0.70–0.80 dù hai hướng gần vuông góc (0.13–0.14)
- ✔ Pipeline: 95 test, mọi số truy được về nguồn, checklist tái lập trong repo
- Câu chốt: "rhetorical intent is encoded heterogeneously" — nhất quán từ 4B đến 70B

**Ảnh/bảng:** không cần; hoặc icon checkmark.

**Kịch bản (~100 từ, chậm lại ở câu cuối):** "Tổng kết. Ba câu hỏi nghiên cứu đều có câu trả lời ở quy mô 4B, và cả ba đều nhất quán với bài báo gốc: tín hiệu tu từ tuyến tính giải mã được, tập trung ở token cuối; probe có huấn luyện tốt hơn diffMean; và quan trọng nhất — các probe có AUROC tương đương không cùng chỉ vào một hướng, cosine 0.922 so với 0.52. Điều này giữ nguyên trên bộ dữ liệu thứ hai, và hướng probe chuyển giao được giữa hai bộ ở mức 0.70 đến 0.80 dù hai hướng gần như vuông góc. Toàn bộ pipeline có 95 test, mọi con số truy ngược được về artifact. Hạn chế lớn nhất là quy mô mô hình. Xin cảm ơn thầy cô và các bạn — mình sẵn sàng nhận câu hỏi."

---

## Checklist trước khi dựng

1. [ ] Chạy `uv run python scripts/make_report_assets.py` và lấy số từ `report/assets/numbers.json` (đừng chép số từ file này nếu đã chạy lại pipeline).
2. [ ] Dựng 18 slide theo thứ tự trên; mỗi slide ≤ 5 gạch đầu dòng, cỡ chữ ≥ 24.
3. [ ] Sáu hình trong `report/paper/figures/` — tải lên Canva nguyên bản PNG (150 dpi, nền trắng).
4. [ ] Mỗi slide số: ghi nguồn nhỏ ở góc (vd. "tab_auroc, L28").
5. [ ] Tập nói với đồng hồ: 18 slide — slide 2 (mục lục) nói trong 20 giây, slide 4 trong 40 giây, slide 15–16 (SRAQ, chuyển giao) trong 45 giây mỗi slide, các slide còn lại ~50 giây ≈ 14 phút, chưa kể dự phòng. Slide 11 và 14 là hai slide dài nhất — nếu thiếu giờ, gộp slide 15 và 16 thành một slide (bỏ hình AUROC của SRAQ, giữ hình cosine).
6. [ ] Chuẩn bị trước câu trả lời cho 4 câu hỏi dễ bị hỏi: (a) "Sao không chạy 32B?" — T4 16GB không đủ; bài báo gốc có phụ lục xác nhận xu hướng giữ nguyên ở mô hình nhỏ; (b) "PCA fit trên cả test có phải leakage?" — có, nên mình chạy thêm biến thể fit-train; kết luận vùng tầng không đổi; (c) "Probe tìm ra hướng = mô hình dùng hướng đó?" — không, giới hạn này được nêu trong phần Hạn chế của báo cáo, bài gốc cũng dừng ở đó; (d) "Trên SRAQ probe có chỉ học độ dài không?" — riêng độ dài đã đạt 0.676, nên đồ án không kết luận tách probe khỏi độ dài ở bộ này; trong từng nhóm độ dài probe vẫn đạt 0.73–0.83 ở tầng đỉnh.
7. [ ] Biên dịch file LaTeX trên Overleaf trước (báo cáo phải khớp số với slide).
