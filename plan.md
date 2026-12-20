Berikut **Full Product Requirements Document (PRD)** untuk Final Project **COMP6826001 / Deep Learning** (BINUS University) — dirancang lengkap, *straightforward*, sesuai rubrik penilaian, dan siap langsung dieksekusi sekarang.

---

# Product Requirements Document (PRD)

**Project Title:** Autonomous T-Rex Dino Runner Agent Using Feature-Based Deep Q-Network (DQN) and Double DQN

**Course:** COMP6826001 / Deep Learning — Final Project

**Academic Year:** 2025/2026

**Author:** Wisely Janson Halim

---

## 1. Executive Summary & Problem Statement

* **Background:** Pada game *endless runner* seperti Chrome T-Rex Dino Runner (`chrome://dino`), pemain harus mengambil keputusan reaksi cepat (`Jump`, `Duck`, `Run`) di tengah kecepatan permainan yang terus meningkat (*dynamic acceleration*) dan variasi rintangan (*cactus* tunggal/grup serta *pterodactyl* di ketinggian berbeda).
* **Problem Statement:** Pendekatan *rule-based* atau *heuristic* statis (misal: *"lompat jika jarak obstacle < X"*) sering gagal beradaptasi ketika kecepatan game naik drastis atau saat dua rintangan muncul berdekatan. Di sisi lain, agen Reinforcement Learning berbasis *Computer Vision* (pixel/screenshot input dengan CNN) memerlukan waktu *training* lama dan beban komputasi tinggi.
* **Proposed Solution:** Membangun *custom 2D simulation environment* berbasis Python yang mengekspos **11 fitur numerik (*state vector*)**, lalu melatih agen **DQN** dan **Double DQN** (PyTorch) yang ringan namun mampu mempelajari kebijakan optimal secara *trial-and-error*. Hasilnya disajikan dalam **Streamlit Web App** interaktif di mana pengguna bisa **menonton langsung bot bermain secara real-time**, membandingkannya dengan *baseline*, dan melihat analitik Q-value serta *training curve*.

---

## 2. Project Objectives & Learning Outcomes Alignment

| Objective | Aligned LO |
| --- | --- |
| Membangun *environment* simulasi deterministik (Gymnasium-compatible) dan alur eksperimen RL terstruktur (*training*, *logging*, *evaluation*). | LO 1

 |
| Mengimplementasikan arsitektur **DQN** dan **Double DQN** menggunakan PyTorch serta membangun antarmuka web fungsional dengan Streamlit. | LO 2

 |
| Menganalisis pengaruh *hyperparameter*, *reward shaping*, dan perbandingan DQN vs Double DQN terhadap stabilitas *learning curve* serta *overestimation bias*. | LO 3

 |
| Mengevaluasi keunggulan dan keterbatasan agen RL berbasis *feature-vector* dibanding *Random* dan *Rule-Based Heuristic Baseline* pada berbagai kecepatan game. | LO 4

 |

---

## 3. Scope of Work

### In-Scope

* Custom 2D physics & collision environment (`env.py`) untuk T-Rex Dino Runner (kaktus kecil/besar/grup + burung 3 ketinggian).
* Mode **Headless** (tanpa render gambar, untuk *training* super cepat di CPU) dan mode **Visual Render** (untuk demo real-time).
* Implementasi 4 agen: `Random Agent`, `Rule-Based Heuristic Agent`, `Standard DQN Agent`, dan `Double DQN Agent`.
* Aplikasi web **Streamlit** (`app.py`) dengan visualisasi gameplay langsung, Q-value monitor, tab benchmark, dan grafik *training*.
* Artefak akademik: Proposal (1–2 halaman), GitHub Repository, Written Report (10–15 halaman), dan Demo Video (< 5 menit).



### Out-of-Scope

* Tidak menggunakan *screenshot/pixel input* maupun CNN (*Computer Vision*).
* Tidak melakukan injeksi/otomasi langsung ke browser Chrome (`chrome://dino`).
* Tidak menggunakan algoritma *continuous control* atau *multi-agent RL*.

---

## 4. Technical Architecture & MDP Formulation

### A. Tech Stack

* **Language:** Python 3.10+


* **Deep Learning Framework:** PyTorch


* **UI Platform:** Streamlit


* **Libraries:** `numpy`, `pandas`, `matplotlib` / `plotly`, `Pillow` (untuk render frame 2D cepat ke Streamlit).

### B. State Space (11 Fitur Numerik — Normalized)

1. `dino_y` — posisi vertikal Dino (tanah vs udara).
2. `dino_vel_y` — kecepatan vertikal Dino saat melompat/turun.
3. `dino_is_ducking` — status biner apakah Dino sedang menunduk (`0`/`1`).
4. `game_speed` — kecepatan horizontal rintangan saat ini.
5. `obs1_dist` — jarak horizontal ke rintangan terdekat ke-1.
6. `obs1_width` — lebar rintangan ke-1.
7. `obs1_height` — tinggi rintangan ke-1.
8. `obs1_y` — ketinggian/posisi vertikal rintangan ke-1 (membedakan kaktus vs burung).
9. `obs2_dist` — jarak horizontal ke rintangan terdekat ke-2.
10. `obs2_width` — lebar rintangan ke-2.
11. `obs2_y` — ketinggian/posisi vertikal rintangan ke-2.

### C. Action Space (Discrete — 3 Aksi)

* `0`: **RUN / IDLE** (lari normal)
* `1`: **JUMP** (lompat, hanya aktif jika berada di tanah)
* `2`: **DUCK** (nunduk, bisa mempercepat jatuh saat di udara / *fast-fall*)

### D. Reward Function

* `+0.1` setiap *frame/step* Dino bertahan hidup.
* `+10.0` setiap berhasil melewati satu rintangan tanpa tabrakan.
* `-100.0` ketika terjadi tabrakan (*Game Over*).
* `-0.05` penalti ringan jika melakukan `JUMP` atau `DUCK` saat tidak ada rintangan dalam jarak dekat (mencegah *spamming* aksi).

### E. Model Architecture & Training Setup

* **Network (MLP):** `Linear(11, 128) → ReLU → Linear(128, 128) → ReLU → Linear(128, 3)`
* **Optimizer & Loss:** Adam (`lr = 1e-3`), Smooth L1 Loss (Huber Loss).
* **Stabilization:**
* *Experience Replay Buffer* (kapasitas `50.000`, `batch_size = 64`).
* *Target Network* (hard update setiap `500` step / `10` episode).
* *Epsilon-Greedy Decay:* `1.0 → 0.01` (`decay = 0.995` per episode).
* **Variasi Eksperimen:** Standard DQN vs **Double DQN** (action selection oleh *policy net*, evaluation oleh *target net*).


* **Target Training:** `1.000 – 1.500` episode (±2–3 menit di CPU standar).

---

## 5. System & Functional Requirements (Streamlit App — 40%)

| ID | Fitur | Prioritas | Deskripsi |
| --- | --- | --- | --- |
| **FR-01** | **Agent & Checkpoint Selector** | Must Have | Dropdown untuk memilih agen: `Random`, `Rule-Based`, `DQN`, atau `Double DQN`, serta pilihan *checkpoint* progres belajar (misal: Ep 50, Ep 300, Final). |
| **FR-02** | **Live Gameplay Viewer** | Must Have | Kanvas 2D real-time di Streamlit yang menampilkan Dino berlari, melompati kaktus, dan menunduk dari burung secara langsung, lengkap dengan tombol `Start`, `Pause`, dan `Reset`. |
| **FR-03** | **Live Telemetry & Q-Value Inspector** | Must Have | Panel samping yang menampilkan skor berjalan, `game_speed`, *action* yang sedang dipilih, dan *bar chart* nilai Q-value real-time untuk `Run`, `Jump`, dan `Duck`. |
| **FR-04** | **Batch Benchmark Tab** | Must Have | Menjalankan evaluasi otomatis (misal 50–100 episode tanpa eksplorasi) dan menampilkan tabel perbandingan: *Mean Score*, *Max Score*, *Min Score*, dan *Avg Survival Steps*. |
| **FR-05** | **Training Analytics Tab** | Should Have | Menampilkan grafik interaktif hasil training: *Reward per Episode*, *Moving Average Score (50 ep)*, *Loss Curve*, dan *Epsilon Decay*. |
| **FR-06** | **Simulation Speed Control** | Nice to Have | Slider FPS (15–60 FPS) agar user/dosen bisa menonton gerakan Dino lebih pelan (*slow motion*) atau cepat. |

---

## 6. Non-Functional Requirements

* **Reliability:** Aplikasi tidak boleh *crash* saat pengguna menekan `Reset` di tengah episode atau mengganti model *checkpoint*.


* **Latency:** Inferensi satu *step* PyTorch di CPU harus `< 5 ms` agar simulasi real-time mulus.
* **Reproducibility:** Menyediakan *random seed* tetap untuk evaluasi benchmark dan menyimpan seluruh *hyperparameter* + log training dalam file CSV/JSON di repositori GitHub.

---

## 7. Evaluation Plan & Success Criteria

* **Evaluasi:** 100 episode uji dengan `epsilon = 0` pada *seed* yang sama untuk semua agen.
* **Metrik:** Mean Score, Max Score, Standard Deviation, Survival Steps, dan Collision Type (*Cactus* vs *Pterodactyl*).
* **Success Criteria:**
1. `DQN` dan `Double DQN` mengungguli `Random Agent` secara signifikan (> 10× Mean Score).
2. `Double DQN` mencapai skor rata-rata yang **lebih tinggi atau lebih stabil** dibandingkan `Rule-Based Heuristic` terutama pada fase kecepatan tinggi (*high-speed regime*).
3. Aplikasi Streamlit berjalan stabil end-to-end dengan input, eksekusi model, dan output visual yang jelas.





---

## 8. Deliverables & Structure Checklist

1. **GitHub Repository:**
```text
trex-rl-project/
├── env.py            # Custom T-Rex physics, state vector, collision, & PIL frame renderer
├── agent.py          # ReplayBuffer, MLP network, DQN & Double DQN logic
├── train.py          # Training loop, baseline evaluation, save checkpoints (.pth) & logs (.csv)
├── app.py            # Streamlit interactive UI
└── requirements.txt  # torch, numpy, pandas, matplotlib, streamlit, pillow

```


2. **Project Proposal (Week 6):** 1–2 halaman berisi *problem statement*, *environment*, metode, metrik, dan referensi IEEE.


3. **Written Report (Week 14):** 10–15 halaman sesuai struktur wajib (Abstract s/d Appendix & Team Contribution).


4. **Demo Video (Week 14):** `< 5` menit memperlihatkan evolusi agen (Ep 0 vs Ep 300 vs Final), Q-value real-time, dan tabel benchmark.



---

## 9. Key References (IEEE Format)

1. V. Mnih *et al.*, "Human-level control through deep reinforcement learning," *Nature*, vol. 518, no. 7540, pp. 529–533, Feb. 2015, doi: 10.1038/nature14236.
2. H. van Hasselt, A. Guez, and D. Silver, "Deep Reinforcement Learning with Double Q-learning," in *Proc. 30th AAAI Conf. Artificial Intelligence (AAAI)*, Phoenix, AZ, USA, Feb. 2016, pp. 2094–2100.
3. D. Marwah, S. Srivastava, A. Gupta, and S. Verma, "Chrome Dino Run using Reinforcement Learning," *arXiv preprint arXiv:2008.06799*, Aug. 2020.
4. K. Zhao and W. Wei, "AI for Chrome Offline Dinosaur Game," CS229 Machine Learning Project Report, Stanford Univ., Stanford, CA, USA, 2016.

---

Kalau PRD ini sudah *approved*, langsung bilang aja — gua buatin **`env.py`, `agent.py`, `train.py`, dan `app.py`** sekarang juga biar bisa langsung lu *run*!