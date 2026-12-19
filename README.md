# tsp-lab

Mô phỏng bài báo **"A Subexponential-Time Algorithm for the Traveling
Salesperson Problem"** (Afrouz Jabal Ameli, Niklas Mohrin, Jesper
Nederlof, Shengzhe Wang, arXiv:2612.27184, nộp 16/12/2026). Bài báo cho
thuật toán ngẫu nhiên giải TSP có hướng, trọng số nguyên mã hóa nhị
phân, trong thời gian `O*(2^{O(n log log n / (log n)^{1/36})})` với xác
suất hằng số (Định lý 1.2) — phá vỡ mốc `O*(2^n)` của Bellman/Held–Karp
từ thập niên 1960, dựa trên việc bác bỏ ETH (thuật toán dưới mũ cho
3-SAT / sparse Boolean CSP). Đóng góp mới chính là rút gọn bản **có
trọng số** của sparse CSP về bản không trọng số (Định lý 1.1): lộ các
bit trọng số từng vòng, và biểu diễn tập nghiệm gần tối ưu `A_j` bằng
một danh sách ngắn các vector tổng K lần (K-fold sumset). Trước đó,
sparsification (mục 3) rút đồ thị về `O(nr)` cạnh bằng họ linkage giữ
lại theo độc lập tuyến tính trên F2.

> English summary: a toy-scale simulation of the subexponential-time
> TSP algorithm. Implements Held-Karp/brute-force oracles, the
> bit-revelation bookkeeping of Section 2 (OPT_j, A_j, Lemma 2.2, the
> 3N weight window, the modulus P = 2KN + N + 1, Lemma 2.3 slack),
> K-fold sumset representations R_F(a, K) with greedy compression,
> Algorithm 1 end-to-end with exact represent/compress oracles, the
> Section 3 linkage family S(A, B) with greedy F2-independence
> (verifying Claim 3.5 and rank_F2(H) = 2^{k-1} exactly), classical
> heuristics, and the exponent arithmetic showing how astronomically
> large n must be before 2^{o(n)} beats 2^n.

## Cài đặt những gì

- **Oracle** brute-force `(n-1)!` tour và Held–Karp DP tập con đếm
  trạng thái/chuyển đổi, đối chiếu nhau; cạnh thiếu, trọng số âm
  (dịch hằng số như bài báo), tour trồng sẵn, đếm số tour tối ưu.
- **Lộ bit từng vòng** (mục 2) trên họ `F` = vector liên thuộc của mọi
  tour (`N = n(n-1)` biến cạnh) và họ CSP tổng quát: `w^(j)`, `OPT_j`,
  `A_j = {x : w^(j)(x) ≤ OPT_j + N}`; kiểm chứng Lemma 2.2
  (`2OPT_j ≤ OPT_{j+1} ≤ 2OPT_j + N`, `A_{j+1} ⊆ A_j`), cửa sổ trọng
  số `[2OPT_j, 2OPT_j + 3N]`, modulus `P = 2KN + N + 1` của Lemma 2.4.
- **Representation** `R_F(a, k) = {x ∈ F : a − x ∈ (k−1)F}` bằng liệt
  kê phân rã quay lui có memo; nén tham lam `A_j` thành ít vector
  `a ∈ K·A_j` (bản đồ chơi của represent/compress, Lemma 2.5–2.6);
  đo slack thật so cận `KN` của Lemma 2.3.
- **Algorithm 1 nguyên văn** với oracle `sat` chính xác: mỗi vòng, mỗi
  vector dò `r ∈ [0, N]` tìm `OPT_{j+1}`, rồi nén `A_{j+1}`; đếm số
  lần gọi quyết định không trọng số. Chạy cả trên họ tour lẫn họ
  assignment (perfect matching `K_{5,5}`) để thấy tính tổng quát CSP.
- **Họ linkage mục 3**: `S(A, B)` đúng định nghĩa bài báo (điều kiện
  xóa một cạnh (5), xử lý theo trọng số tăng dần, giữ khi vector
  connectivity độc lập tuyến tính trên F2). Bài báo dùng vector phân
  tích `a_P` chiều `2^{k-1}` của Bodlaender et al. (Định lý 3.3); ở
  đây `a_P` là hàng của chính ma trận connectivity `H` — chứng minh
  Claim 3.5 vẫn nguyên văn, cận kích thước yếu đi từ `2^{k-1}` thành
  `k!`, và ta đo `rank_F2(H)` trực tiếp.
- **Heuristic cổ điển**: nearest neighbour, greedy cạnh, 2-opt có
  hướng (đảo đoạn lật cạnh nội bộ), Or-opt, simulated annealing.
- **Số học số mũ**: `t = ⌈(log N)^{1/18}⌉`, `K = t²`,
  `r = ⌊(log n)^{1/36}⌋`, tỉ số số mũ/n theo `log2 n`.

## Phát hiện chính (benchmark 15 bảng, ~99 giây)

- **Rank connectivity chạm đúng cận định lý 3.3**: `rank_F2(H) =
  2^{k-1}` chính xác mọi `k ≤ 6` (1, 2, 4, 8, 16, 32) trong khi số
  matching là `k!` (720 tại k=6) — chiều `2^{k-1}` không rút thêm được.
- **Claim 3.5 đúng tuyệt đối**: mọi tập con thật của tour tối ưu đều
  nằm trong `S` (0 thiếu, n=5,6), họ đóng dưới phép xóa cạnh,
  `|S| = 281` (n=5) / `1281` (n=6), `max|S(A,B)| = 4` tại j=3 đúng
  `2^{k-1}`; kích thước theo j không đổi giữa các instance trọng số
  khác nhau (bão hòa rank). Nhưng cận đếm sparsification `d^ℓ` lỏng
  3–4 bậc độ lớn ở quy mô đồ chơi (tỉ số 8,6e-5–2,0e-3) và
  `2ℓd = 864–2304` cạnh/instance còn lớn hơn cả `n²`.
- **Slack N nuốt trọn các vòng đầu**: `A_j = F` nguyên vẹn 4 vòng đầu
  (n=7, trọng số <256), rồi sụp nhanh 0,69–0,95 → 0,001–0,006 ở vòng
  cuối; `OPT_{j+1} − 2OPT_j` chỉ dùng 0–12% ngân sách N của Lemma 2.2.
  Cửa sổ 3N+1=127 giá trị phân biệt không bao giờ chạm trần ở vòng
  đầu (tối đa ~75), nhưng vòng cuối cắt 433 giá trị trên toàn F xuống
  còn 8 trên `A_j` — đúng chỗ cơ chế modulus phát huy.
- **Nén representation mạnh theo K**: `A_j` 120 phần tử nén còn 38
  vector (K=2, 3,5 nghiệm/vector), 14 vector (K=4, 13,4/vec), chỉ
  **3 vector** (K=6, 65 nghiệm/vector). Slack thật của Lemma 2.3 chỉ
  28–45% cận KN.
- **Algorithm 1 chạy đúng đầu-cuối**: OPT khớp Held–Karp mọi vòng,
  ~700 lần gọi quyết định cho n=6 (≤21/vector/vòng, trần N+1=31), số
  vector đỉnh 13 rồi co về 1; trên họ assignment cũng đúng (210 lần
  gọi, đỉnh 7 vector).
- **Held–Karp thực tế nhẹ hơn cận**: chuyển đổi chỉ 0,065–0,099 của
  `n²2^n`; nhưng thời gian tường tăng ×2,25–2,43 mỗi đỉnh (n=18:
  4,9 giây) — bức tường 2^n là thật ở phía thực hành.
- **Heuristic bị bẫy đúng chỗ bài toán có hướng**: trên instance bất
  đối xứng n=12, 2-opt gần như vô dụng (gap TB 44,7% vs NN 53,4%,
  max cùng 121,7% — đảo đoạn lật mọi cạnh nội bộ), Or-opt cứu còn
  8,5%; instance trồng tour rẻ bẫy mọi heuristic (NN gap TB 160%,
  max 1442%) trong khi Euclid thì SA/Or-opt chạm tối ưu ~0,0–0,1%.
- **`2^{o(n)}` thắng `2^n` ở n không tưởng**: tỉ số số mũ/n =
  `loglog n/(log n)^{1/36}` đạt đỉnh 18 tại `log2 n = 2^36`, chỉ
  xuống dưới 1 khi `log2 n ≈ 2^360`; `t` rời sàn 2 khi
  `log2 N > 262144`, `r` rời sàn 2 khi `log2 n > 2^36`. Ở mọi n
  thực tế, thuật toán của bài báo là một kết quả cấu trúc, không
  phải một chương trình chạy được — và các cơ chế của nó (lộ bit,
  representation, linkage độc lập tuyến tính) đều kiểm chứng được
  chính xác ở quy mô đồ chơi như trên.

## Chạy

```bash
PYTHONPATH=. python3 -m unittest discover -s tests   # 28 test
PYTHONPATH=. python3 benchmarks/bench_tsp.py         # 15 bảng, ~99 giây
```

## Nguồn

- Jabal Ameli, Mohrin, Nederlof, Wang, "A Subexponential-Time
  Algorithm for the Traveling Salesperson Problem",
  arXiv:2612.27184 (16/12/2026). Đọc abstract + full text HTML.
- Bellman (1962), Held–Karp (1962): DP `O*(2^n)` cổ điển.
- Bodlaender, Cygan, Kratsch, Nederlof (2015): phân tích ma trận
  connectivity matching, chiều `2^{k-1}` (Định lý 3.3 trong bài báo).
