# Kịch bản slide BÁO CÁO TIẾN ĐỘ (5 phút, 5 slide) — Canva

Bản rút gọn từ `report/slides_guide.md` (guide 15 phút cho bảo vệ cuối). Báo cáo tiến độ trình theo **trạng thái**: đã làm gì — kết quả gì — còn gì. Mỗi slide có tiêu đề, nội dung (≤ 5 gạch), hình/bảng dùng sẵn, kịch bản nói ~60 từ.

**Số liệu:** lấy từ `report/assets/numbers.json` (sinh bởi `scripts/make_report_assets.py`). Thuật ngữ xem bảng Việt–Anh trong `report/slides_guide.md`.

**Ảnh dùng sẵn (trong `report/paper/figures/`):**
- `fig1_auroc_last_token.png` — AUROC theo tầng
- `fig2_alignment_last_token.png` — cosine giữa các probe

---

## Slide 1 — Đồ án là gì? (~45 giây)

**Trên slide:**
- Tái lập một phần bài báo *Yao et al., ACL 2026* — "Rhetorical Questions in LLM Representations"
- Quy mô giảm: Qwen3-4B thay vì 32B/70B; dataset RQ (4,997 câu hỏi Twitter)
- Câu hỏi cốt lõi: thông tin "câu hỏi tu từ" nằm ở đâu trong biểu diễn của mô hình — và các probe có AUROC giống nhau có tìm ra **cùng một hướng** không?

**Ảnh/bảng:** không cần.

**Kịch bản (~55 từ):**
"Báo cáo tiến độ của đồ án tái lập bài báo ACL 2026 về câu hỏi tu từ trong biểu diễn của LLM. Bài gốc chạy mô hình 32B và 70B; đồ án chạy Qwen3-4B trên dataset RQ gồm 4,997 câu hỏi Twitter, để trả lời: thông tin 'câu này tu từ' có giải mã tuyến tính được không, và các probe có điểm số giống nhau có chỉ vào cùng một hướng trong không gian biểu diễn không."

## Slide 2 — Hiện trạng: đã xong gì? (~70 giây)

**Trên slide:**
- Pipeline 7 bước đã chạy trọn vẹn trên dữ liệu thật: kiểm tra dữ liệu → trích xuất vector ẩn (GPU) → nén PCA → huấn luyện probe → đánh giá AUROC → đo độ thẳng hàng → phân tích lỗi
- Đã xong: kiểm tra & chuẩn hóa dữ liệu; 2 lần trích xuất trên T4 (last-token + mean-token); PCA 2 biến thể; 3 probe × 37 tầng; đánh giá; alignment; phân tích lỗi + 3 phép kiểm soát
- Ba mốc nghiệm thu đều ĐẠT: AUROC khớp hình dạng bài gốc; phân ly "giống điểm số ≠ cùng hướng" tái lập thành công; mean pooling không hơn last-token
- 77 test tự động đều xanh; mọi con số truy ngược được về artifact

**Ảnh/bảng:** dán prompt dưới đây vào ChatGPT hoặc Gemini, lấy ảnh về và đưa thẳng vào Canva:

```text
Hãy vẽ một sơ đồ quy trình (flowchart) nằm ngang gồm 7 hộp bo tròn nối bằng mũi
tên từ trái sang phải, dùng cho slide thuyết trình nền trắng. Thứ tự 7 hộp:

1. "Kiểm tra dữ liệu" — ghi chú nhỏ: 4,997 câu hỏi Twitter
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

**Kịch bản (~70 từ):**
"Tiến độ: toàn bộ pipeline đã chạy trọn vẹn trên dữ liệu thật. Chỉ bước trích xuất vector ẩn cần GPU — chạy trên Colab T4, khoảng 5–7 phút cho 4,997 câu, làm hai lần cho hai kiểu gộp token; mọi bước sau đều chạy CPU. Các nhóm việc từ kiểm tra dữ liệu đến phân tích lỗi và viết báo cáo đều đã hoàn tất, ba mốc nghiệm thu khoa học đều đạt, 77 test tự động đều xanh. Chỉ còn bước cuối: kiểm chứng tái lập từ bản clone sạch."

## Slide 3 — Kết quả chính (~80 giây)

**Trên slide:**
- AUROC đỉnh 0.867 [0.844, 0.890] ở tầng 28 — cùng hình dạng tầng như bài gốc
- Trained > diffMean ở mọi tầng
- Phân ly: cosine logistic+hinge **0.922** vs diffMean **0.52** — AUROC giống ≠ cùng hướng
- Mean pooling thua last-token (trung bình tầng giảm 0.18–0.24)

**Ảnh/bảng:** `fig1_auroc_last_token.png` (trái, lớn) + `fig2_alignment_last_token.png` (phải); hoặc bảng `tab_auroc`/`tab_alignment` thu nhỏ.

**Kịch bản (~80 từ):**
"Ba kết quả chính. Một: tín hiệu tu từ giải mã tuyến tính được — AUROC đỉnh 0.867 ở tầng 28, hình dạng theo tầng khớp bài báo gốc. Hai: probe có huấn luyện thắng diffMean ở mọi tầng, khoảng tin cậy không giao nhau tại đỉnh. Ba — kết quả cốt lõi: logistic và hinge gần như trùng một hướng, cosine 0.922, trong khi diffMean chỉ 0.52 dù điểm số tương đương; và 20% câu xếp cao nhất chồng lấn ít hơn 20% câu xếp thấp nhất ở mọi cặp probe. Đúng phân ly 'decodability không đồng nghĩa alignment' của bài gốc."

## Slide 4 — Độ tin cậy: kiểm soát nhiễu (~70 giây)

**Trên slide:**
- Negative control đọc đúng cách: hướng ngẫu nhiên trong không gian này đạt 0.31–0.70; probe thật > phân vị 97.5% ở 36/37 tầng
- Độ dài bị loại trừ: AUROC của riêng độ dài 0.576; trong từng nhóm độ dài 0.844–0.888
- Cảnh báo seed: từng tầng lệch tới 0.133 giữa 3 seed → tin theo VÙNG TẦNG

**Ảnh/bảng:** chụp 4 hàng đầu của bảng `tab_robustness` (bản sinh trong `report/paper/tables/`).

**Kịch bản (~65 từ):**
"Độ chắc chắn được kiểm bằng ba phép kiểm soát. Một: huấn luyện trên nhãn xáo trộn không cho 0.5 như tưởng — vì một hướng ngẫu nhiên trong không gian 64 chiều này đã đạt 0.31–0.70; chuẩn so đúng là đó, và probe thật vượt phân vị 97.5% ở 36 trên 37 tầng. Hai: probe không học độ dài — độ dài một mình chỉ 0.576. Ba: lệch giữa 3 seed tới 0.133 ở từng tầng, nên mọi kết luận nói theo vùng tầng, không theo tầng đơn."

## Slide 5 — Còn lại và kế hoạch (~45 giây)

**Trên slide:**
- Kiểm chứng tái lập (việc cuối): clone repo về máy mới, chạy lại toàn bộ pipeline theo checklist; buổi Colab GPU chưa được chạy lại lần hai (chưa kiểm chứng)
- Biên dịch báo cáo LaTeX trên Overleaf (PDF chưa biên dịch lần nào)
- Dựng bộ slide chính thức trong Canva từ guide 15 phút cho bảo vệ
- Tiến độ: 9/10 nhóm việc xong — đúng kế hoạch 10 tuần

**Ảnh/bảng:** không cần.

**Kịch bản (~60 từ):**
"Việc còn lại gói trong một việc cuối: kiểm chứng tái lập. Từ một bản clone sạch, chạy lại toàn bộ pipeline theo checklist có sẵn — một buổi Colab cho bước GPU và khoảng nửa ngày kiểm tra CPU; buổi Colab này chưa chạy lần hai nên đang ở trạng thái chưa kiểm chứng. Báo cáo LaTeX đã viết xong, đang chờ biên dịch trên Overleaf. Sau đó dựng bộ slide chính thức từ guide 15 phút. Tiến độ đang bám đúng kế hoạch 10 tuần."

---

## Ghi chú dàn dựng

- Tổng ~5:10. Nếu chỉ có 4 phút: gộp slide 3+4 thành một slide "Kết quả & độ tin cậy" (chỉ giữ 3 gạch đầu: AUROC đỉnh, cosine 0.922 vs 0.52, seed caveat).
- Slide 1 có thể cắt còn 30 giây (bỏ câu cuối) nếu mở đầu bị trễ.
- Đừng hiện bảng số nếu chữ nhỏ hơn 20pt — chụp hàng cần nói thôi.
- Trả lời sẵn 2 câu hỏi: "Sao không chạy 32B?" (T4 16GB không đủ; phụ lục gốc xác nhận xu hướng giữ nguyên ở mô hình nhỏ) và "PCA fit trên cả test có leakage?" (có — nên chạy thêm biến thể fit-train; kết luận theo vùng tầng không đổi, lệch ≤0.015).
