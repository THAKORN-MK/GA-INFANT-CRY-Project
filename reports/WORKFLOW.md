# Dual GA Open-Set Infant Cry — Workflow

เอกสารนี้แสดง workflow หลักของระบบตั้งแต่ข้อมูลเสียงเข้า จนถึงการจำแนกคลาสที่รู้จัก การสร้าง Unknown Pool การค้นพบกลุ่มด้วย GA-2/HDBSCAN และการตรวจสอบโดยมนุษย์หรือข้อมูลภายนอก

## 1. Research workflow

```mermaid
flowchart TD
    A[Audio Dataset<br/>development 1,045 clips] --> B[Data audit]
    B --> B1[Verify manifest, fold, label and SHA-256]
    B1 --> C[Audio cleaning and preprocessing]
    C --> C1[Mono 22,050 Hz<br/>trim silence<br/>peak normalization]
    C1 --> D[Acoustic feature extraction]
    D --> D1[Baseline 392 features]
    D1 --> D2[Dual GA 4.0: extended 574 features]
    D2 --> E{Hide one class}
    E --> E1[Known classes: train/search]
    E --> E2[Hidden class: unknown evaluation]
    E1 --> F[GA-1 feature selection]
    F --> F1[One-vs-rest RBF SVM on GPU]
    F1 --> G[Calibration fold]
    G --> G1[Estimate max decision-score threshold]
    G1 --> H[Known evaluation + hidden evaluation]
    H --> I{max score >= threshold?}
    I -->|Yes| J[Known class prediction]
    I -->|No| K[Unknown Pool]
    K --> L[GA-2 representation / feature search]
    L --> M[HDBSCAN clustering on GPU]
    M --> N[Stability audit]
    N --> N1[Jaccard, DBCV, silhouette, coverage]
    N1 --> O{Qualifying cluster?}
    O -->|No| P[Noise / unstable candidate]
    O -->|Yes| Q[Candidate novel pattern]
    Q --> R[Open labels for evaluation only]
    R --> S[Purity, Discovery Recall and per-class report]
    S --> T[Human and external validation]
```

## 2. ขั้นตอนโดยละเอียด

### ขั้นที่ 1 — Audio Dataset

ใช้เสียง development ของ Stage 2 จำนวน 1,045 คลิปจาก 5 คลาส

```text
belly_pain = 117
burping    = 175
discomfort = 97
hungry     = 145
tired      = 511
```

ไม่ใช้ test set ในการเลือก feature, threshold, GA candidate หรือ HDBSCAN parameter

### ขั้นที่ 2 — Data audit

ตรวจสอบก่อนรันทุกครั้ง

- manifest และ assignments
- label และ fold
- path ของไฟล์เสียง
- SHA-256 ของไฟล์และรายการข้อมูล
- จำนวนคลิปในแต่ละ class
- ความถูกต้องของ hidden-class round

หาก hash หรือจำนวนข้อมูลไม่ตรง ให้หยุดการทดลองทันที ไม่ตัดข้อมูลออกเงียบ ๆ

### ขั้นที่ 3 — Data cleaning and preprocessing

1. แปลงเสียงเป็น mono 22,050 Hz
2. trim ช่วง silence ด้วย `top_db=20`
3. normalize ด้วย peak absolute amplitude
4. ตรวจ empty, silent และ non-finite signal
5. คำนวณ FFT, MFCC, delta, delta-delta, log-Mel และ chroma
6. สรุป frame-level track เป็น clip-level feature vector

ผลลัพธ์ baseline คือ 392 มิติ ส่วน Dual GA 4.0 เพิ่ม feature ด้านพลังงาน, YIN, spectral change, rhythm และ periodicity รวมเป็น 574 มิติ

### ขั้นที่ 4 — Hide-one-class protocol

หมุนซ่อนทีละหนึ่งคลาสจนครบ 5 รอบ

```mermaid
flowchart LR
    A[Round 1: hide belly_pain] --> B[Round 2: hide burping]
    B --> C[Round 3: hide discomfort]
    C --> D[Round 4: hide hungry]
    D --> E[Round 5: hide tired]
```

ในแต่ละรอบ

| ชุดข้อมูล | บทบาท |
|---|---|
| Known fold 1–3 | ค้นหา feature และฝึก SVM |
| Known fold 4 | calibration threshold |
| Known fold 5 | ประเมิน known class |
| Hidden class ทั้งหมด | ประเมิน Unknown และ discovery |

### ขั้นที่ 5 — GA-1 และ SVM

GA-1 สร้าง binary feature mask แล้วประเมินด้วย inner validation โดยไม่เห็น outer hidden class

```mermaid
flowchart TD
    A[Candidate feature mask] --> B[Fit scaler on train only]
    B --> C[Fit one-vs-rest RBF SVMs on GPU]
    C --> D[Score validation clips]
    D --> E[Simulated Unknown rejection]
    E --> F[Fitness: Recall + Macro-F1 + known acceptance]
    F --> G[Selection, crossover and mutation]
    G --> A
```

เมื่อเลือก mask แล้ว จะฝึก SVM ใหม่บน known fold 1–3 และตั้ง threshold จาก known fold 4 เท่านั้น

```text
max_score(x) = max(decision_score_class_i(x))

if max_score(x) < threshold:
    prediction = Unknown
else:
    prediction = argmax(decision_score_class_i(x))
```

SVM ใช้ cuML บน NVIDIA GPU, `C=1`, `gamma=scale`, และ `StandardScaler` ที่ fit เฉพาะข้อมูลฝึกของรอบนั้น

### ขั้นที่ 6 — Known prediction และ Unknown Pool

ผลจาก SVM แบ่งเป็นสองทาง

- **Known branch:** score ผ่าน threshold → ส่งชื่อ known class
- **Unknown branch:** score ต่ำกว่า threshold → ส่ง vector เข้า Unknown Pool

Unknown Pool ต้องไม่รวมข้อมูลข้าม hidden-class round และต้องไม่ส่ง label, filename, record ID หรือ SVM score เข้า GA-2

Dual GA 4.0 มีสองวิธีสร้าง pool

| วิธี | หลักการ |
|---|---|
| `solo` | ตัดสิน Unknown ทีละคลิปด้วย SVM |
| `batch` | ใช้บริบทของชุดคลิปที่เข้ามาพร้อมกันร่วมกับ reference representation |

### ขั้นที่ 7 — GA-2 representation search

GA-2 รับเฉพาะ matrix ของ Unknown Pool และปรับสเกลภายใน pool

```mermaid
flowchart TD
    A[Unknown Pool matrix] --> B[Pool-only scaling]
    B --> C[Generate feature subset / representation]
    C --> D[Sample HDBSCAN parameters]
    D --> E[Cluster candidate]
    E --> F{At least two non-noise clusters?}
    F -->|No| G[Candidate rejected]
    F -->|Yes| H[Compute label-free quality]
    H --> I[DBCV + silhouette + stable coverage]
    I --> J[Subsample 80% repeatedly]
    J --> K[Jaccard stability]
    K --> L[Shortlist candidate]
```

ใน Dual GA 4.0 ใช้หลาย seed, screen draws, selection draws และ audit draws แยกกัน เพื่อไม่เลือก candidate จาก label จริงหลังเห็นผล

### ขั้นที่ 8 — HDBSCAN stability audit

candidate จะถูกตรวจซ้ำด้วยการสุ่มสมาชิก 80% ของ pool แบบไม่คืนตัวอย่าง แล้วจับคู่กลุ่มที่มีสมาชิกซ้อนทับกันมากที่สุด

ตัวชี้วัดหลัก

- **Jaccard:** ความคงที่ของสมาชิกกลุ่ม
- **DBCV:** ความแยกของ density-based cluster
- **Silhouette:** ระยะห่างของสมาชิกระหว่างกลุ่ม
- **Stable coverage:** สัดส่วนตัวอย่างที่อยู่ในกลุ่ม stable
- **Purity gain:** กลุ่มต้องบริสุทธิ์กว่าสัดส่วน target ใน pool

### ขั้นที่ 9 — Qualifying discovery

กลุ่มจะถูกนับเป็น discovery ก็ต่อเมื่อผ่านเงื่อนไขทั้งหมด

1. DBCV รวมและ DBCV รายกลุ่มเป็นบวก
2. Jaccard stability ≥ 0.75
3. Purity ≥ 80%
4. Purity สูงกว่าสัดส่วนของ target ใน Unknown Pool
5. ครอบคลุมอย่างน้อย 10% ของ hidden class ทั้งหมด

ค่า label จริงจะถูกเปิดหลัง freeze candidate เพื่อคำนวณผลเท่านั้น ไม่ได้ใช้ในการเลือก candidate

### ขั้นที่ 10 — Evaluation and reporting

รายงานผลสองระดับเสมอ

#### ระดับ Unknown detection

- Unknown Recall
- Unknown Precision
- Known false rejection rate (FRR)
- Known Macro-F1
- Unknown AUROC
- ขนาด Unknown Pool

#### ระดับ Discovery

- จำนวนคลาสที่มี qualifying cluster
- Cluster Purity
- Discovery Recall
- Jaccard
- DBCV
- จำนวนกลุ่มและจำนวน noise
- ผลแยกตาม hidden class

## 3. Deployment / inference workflow

```mermaid
flowchart TD
    A[New WAV files] --> B[Stage 1 infant-cry gate]
    B -->|Not baby / reject| C[Not Baby]
    B -->|Baby cry| D[Use frozen feature extractor]
    D --> E[Load frozen GA-1 mask and SVM]
    E --> F[Compute max decision score]
    F --> G{Known threshold}
    G -->|Known| H[Return known class]
    G -->|Unknown| I[Append to Unknown Pool]
    I --> J[Run frozen GA-2/HDBSCAN plan]
    J --> K{Stable candidate?}
    K -->|No| L[Unknown / review queue]
    K -->|Yes| M[Candidate novel pattern]
    M --> N[Human and external validation]
```

การใช้งานจริงต้องแยกจากการทดลอง hidden-class evaluation เพราะชื่อกลุ่ม HDBSCAN ไม่ได้เป็นชื่อ class อัตโนมัติ และการยืนยัน category ใหม่ต้องใช้ human/external evidence

## 4. Workflow การรันผ่าน VS Code และ GPU

```mermaid
flowchart LR
    A[Open GA_OpenSet_InfantCry in VS Code] --> B[Select WSL Ubuntu task]
    B --> C[Activate ~/.venvs/ga-openset-cry]
    C --> D[Run preflight without --execute]
    D --> E{Preflight passed?}
    E -->|No| F[Fix data/config/GPU issue]
    F --> D
    E -->|Yes| G[Run VS Code task with --execute]
    G --> H[cuML SVM/HDBSCAN on NVIDIA GPU]
    H --> I[Save run directory]
    I --> J[Verify complete.json and result files]
    J --> K[Replay with verify script]
    K --> L[Write report and compare versions]
```

คำสั่งตรวจสอบตัวอย่าง

```bash
cd "/mnt/d/INFANT CRY/GA_OpenSet_InfantCry"
python -B src/dual_ga_4.py
python -B src/verify_dual_ga_4.py runs/<completed-run>
```

การฝึกจริงต้องใช้ VS Code task ที่ส่ง `--execute` และต้องมี `complete.json` จึงถือว่า run สมบูรณ์

## 5. จุดควบคุม leakage

| จุดเสี่ยง | วิธีควบคุม |
|---|---|
| hidden label เข้า feature selection | ใช้ simulated unknown ใน inner protocol เท่านั้น |
| calibration ปน evaluation | ใช้ fold 4 ตั้ง threshold, fold 5 ประเมิน |
| scaler เห็นข้อมูลนอก train | fit scaler ใหม่เฉพาะ train/pool ตามขั้นตอน |
| GA-2 ใช้ SVM score เป็น feature | ส่งเฉพาะ audio feature matrix |
| เลือก seed จากผลเฉลย | freeze candidate ก่อนเปิด label |
| ใช้ผล test ปรับ protocol | ไม่เปิด test set ระหว่าง development |
| rerun ทับผลเก่า | สร้าง run directory ใหม่และเก็บ snapshot |

## 6. Output ที่ควรได้จาก workflow

```text
runs/<timestamp>_<run-id>/
├── complete.json
├── environment.json
├── config.json / protocol.json
├── results.csv
├── comparison.csv
├── predictions.csv
├── memberships.csv
├── clusters.csv
├── seeds.csv
└── snapshot/
```

## 7. การตีความ workflow

- การผ่าน SVM threshold หมายถึง “จัดเป็น known class” ไม่ได้ยืนยันว่าเสียงถูกต้อง 100%
- การเข้า Unknown Pool หมายถึง “ไม่มั่นใจว่าเป็น known class” ไม่ได้แปลว่าเป็นคลาสใหม่
- การมี stable cluster หมายถึง “มีโครงสร้างที่ทำซ้ำได้ใน pool เดิม” ไม่ได้แปลว่าค้นพบสาเหตุการร้องใหม่
- การเป็น qualifying discovery ต้องพิจารณา Purity และ Discovery Recall พร้อมกัน
- ผลที่น่าเชื่อถือควรทำซ้ำบน external hold-out และ split ตามเด็ก/session

## 8. เอกสารที่เกี่ยวข้อง

- [Methodology รวม](METHODOLOGY.md)
- [ผลรวมทุกเวอร์ชัน](RESULTS.md)
- [รายงาน Dual GA 4.0 แบบละเอียด](RESULTS_DUAL_GA_4_DETAILED.md)
- [วิธี Dual GA 4.0](METHODS_DUAL_GA_4.md)
