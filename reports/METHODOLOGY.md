# Methodology — GA Open-Set Infant Cry และ Dual GA

เอกสารนี้เป็นวิธีการรวมของโครงการ ตั้งแต่การเตรียมข้อมูล การสกัดคุณลักษณะ การฝึกตัวจำแนกแบบ open-set การเลือกคุณลักษณะด้วย Genetic Algorithm (GA) การสร้าง Unknown Pool การค้นหากลุ่มด้วย GA-2/HDBSCAN การประเมินผล และการทำซ้ำผลผ่าน VS Code บน GPU

เอกสารนี้อธิบาย **วิธีทดลอง** ไม่ใช่การรับรองว่าระบบค้นพบสาเหตุการร้องใหม่ได้จริง การทดลองซ่อนคลาสเป็นการจำลอง open-set โดยใช้คลาสเดิมที่มีป้ายกำกับ แล้วเปิดป้ายเฉพาะตอนประเมินผล

## 1. วัตถุประสงค์และคำถามวิจัย

โครงการแบ่งคำถามเป็นสามระดับ

1. **LOCO / GA-1:** การเลือกคุณลักษณะด้วย GA ช่วยให้ SVM แยกคลาสที่รู้จักและปฏิเสธคลาสที่ไม่เคยเห็นได้ดีกว่า feature ครบหรือ Random Search หรือไม่
2. **Dual GA:** เมื่อ SVM ปฏิเสธตัวอย่างเป็น Unknown Pool แล้ว GA-2 และ HDBSCAN สามารถจัดกลุ่มตัวอย่างของคลาสที่ถูกซ่อนให้เป็นกลุ่มที่บริสุทธิ์และเสถียรได้หรือไม่
3. **การพัฒนา 2.0–4.0:** การปรับ threshold, feature representation, จำนวน seed, การสุ่มตรวจเสถียรภาพ และพารามิเตอร์ HDBSCAN ช่วยเพิ่ม Unknown Recall และ Discovery Recall โดยไม่ทำให้ Purity ลดลงมากเกินไปหรือไม่

## 2. ขอบเขตข้อมูลและการควบคุมการรั่วไหล

### 2.1 ชุดข้อมูล

ใช้เฉพาะเสียง development ของ Stage 2 จำนวน 1,045 คลิป ไม่ใช้โฟลเดอร์ test ในการค้นหา feature, threshold, hyperparameter หรือเลือกคำตอบสุดท้าย คลาสที่ใช้ในการจำลองมี 5 คลาส

| Class | จำนวนคลิป |
|---|---:|
| `belly_pain` | 117 |
| `burping` | 175 |
| `discomfort` | 97 |
| `hungry` | 145 |
| `tired` | 511 |
| **รวม** | **1,045** |

รายการคลิป, fold, label และบทบาทของข้อมูลเก็บไว้ใน `manifests/LOCO-1.0/` และ `manifests/source_fold_assignments.csv` โดยตรวจ SHA-256 ของ manifest และไฟล์เสียงก่อนเริ่มการทดลอง

`group` ใน manifest คือ SHA-256 ของไบต์ไฟล์ ไม่ใช่รหัสเด็กหรือ session ดังนั้นผลที่ได้ไม่ควรตีความว่าเป็นผลแบบ subject-independent หรือ session-independent

### 2.2 Outer protocol: ซ่อนทีละหนึ่งคลาส

ทำการทดลอง 5 รอบ โดยแต่ละรอบซ่อนคลาสหนึ่งคลาสออกจากการฝึกทั้งหมด

| บทบาท | ข้อมูลที่ใช้ | วัตถุประสงค์ |
|---|---|---|
| `search/train` | known classes, fold 1–3 | คัด feature และฝึก SVM |
| `calibration` | known classes, fold 4 | ตั้ง threshold ปฏิเสธ Unknown |
| `known_eval` | known classes, fold 5 | วัดการรักษาคลาสที่รู้จัก |
| `unknown_eval` | คลาสที่ซ่อนทั้งหมด | วัด Unknown Recall และ Discovery Recall |

คลาสที่ซ่อนจะไม่ปรากฏในชุดฝึกหรือ calibration ของรอบนั้น โมเดลและ Unknown Pool แยกกันทุก hidden class และผลทั้ง 5 รอบถือเป็น 5 เงื่อนไขการทดลอง ไม่ใช่กลุ่มตัวอย่างอิสระ 5 กลุ่ม

### 2.3 Inner protocol

การเลือก GA-1 ใช้เฉพาะ fold 1–3 ของ known classes ในแต่ละ outer round โดยหมุนซ่อน known class อีกหนึ่งคลาสเป็น simulated unknown รวม 4 คลาส × 3 สถานการณ์ การเลือก mask และ threshold จึงไม่เห็น `unknown_eval`, fold 4 หรือ fold 5

## 3. ภาพรวมระบบ Dual GA

```mermaid
flowchart TD
    A[Audio development set] --> B[Data audit and preprocessing]
    B --> C[Stage 1 infant-cry gate, when used]
    C --> D[Acoustic feature extraction]
    D --> E[GA-1 feature selection]
    E --> F[One-vs-rest RBF SVM on GPU]
    F --> G{max decision score >= threshold?}
    G -->|Yes| H[Known class prediction]
    G -->|No| I[Unknown Pool]
    I --> J[GA-2 unsupervised feature/representation search]
    J --> K[HDBSCAN on GPU]
    K --> L[Stability, DBCV, silhouette and coverage checks]
    L -->|stable| M[Candidate cluster for review]
    L -->|unstable/noise| N[Do not claim discovery]
    M --> O[Open labels only for evaluation]
```

หลักสำคัญคือ GA-2 ไม่ได้รับ label, ชื่อไฟล์, record ID หรือคะแนน SVM ของตัวอย่างใน pool ระหว่างการค้นหา การเปิด label ทำหลังการ freeze คำตอบเพื่อคำนวณผลประเมินเท่านั้น

## 4. Preprocessing และการสกัดคุณลักษณะ

### 4.1 การเตรียมสัญญาณ

- แปลงเป็น mono ที่ 22,050 Hz ด้วย `soxr_hq`
- trim ช่วงเงียบด้วย `top_db=20`
- normalize ด้วยค่าสูงสุดของ absolute amplitude
- หยุดการรันทันทีเมื่อไฟล์ว่าง เงียบทั้งไฟล์ หรือมีค่าไม่ finite
- ใช้ FFT 2,048 และ hop length 512
- จำกัดเฟรมที่ใช้ไม่เกิน 128 เฟรม และ pad เฉพาะกรณีสั้นเกินไปเพื่อให้คำนวณ delta ได้
- ไม่ใช้ augmentation, Mixup หรือ class weight ใน protocol หลัก เพื่อแยกผลของ feature selection ออกจากการเพิ่มข้อมูล

### 4.2 Baseline feature vector: 392 มิติ

คุณลักษณะพื้นฐานประกอบด้วย MFCC, delta-MFCC, delta-delta-MFCC, log-Mel spectrogram และ chroma โดยสรุปแต่ละ track ด้วยสถิติระดับคลิป (เช่น mean และ population standard deviation) ได้เวกเตอร์ 392 มิติ ลำดับ feature ถูกบันทึกใน `features.json` ของแต่ละ run และต้องใช้ลำดับเดิมเมื่อโหลดโมเดลกลับมาใช้

### 4.3 Extended feature vector ของ Dual GA 4.0

Dual GA 4.0 เพิ่มคุณลักษณะ 182 ค่า รวมเป็น 574 มิติ โดยมาจากระดับเสียง/พลังงาน, YIN และความเป็นคาบ, ลักษณะสเปกตรัม, การเปลี่ยนแปลง MFCC, จังหวะ และสถิติของ temporal tracks คุณลักษณะเหล่านี้คำนวณจากเสียงรายคลิปโดยไม่ใช้ชื่อไฟล์หรือ label

## 5. GA-1 และตัวจำแนก Known/Unknown

### 5.1 โมเดล

ใช้ one-vs-rest RBF SVM แยกหนึ่งตัวต่อ known class โดยมี `C=1` และ `gamma=scale` ตาม config ของแต่ละ protocol การปรับสเกลใช้ `StandardScaler` ที่ fit จากชุดฝึกของ fit นั้นเท่านั้น จากนั้นนำคะแนน `decision_function` ของทุกตัวจำแนกมารวมเป็น

```text
max_score(x) = max(decision_score_class_i(x))
```

ถ้า `max_score` ต่ำกว่า threshold ให้ตอบ `Unknown`; มิฉะนั้นตอบ class ที่มีคะแนนสูงสุด คะแนนนี้เป็น margin ไม่ใช่ probability

### 5.2 การตั้ง threshold

threshold คำนวณจาก distribution ของ `max_score` บน known calibration (fold 4) ด้วย percentile ที่กำหนดใน protocol ห้ามใช้คลาสที่ซ่อนหรือ known evaluation ในการตั้ง threshold

- LOCO-1.0/2.0 ใช้ percentile ที่กำหนดล่วงหน้า (เช่น q=.05)
- LOCO-2.1 ประเมิน q = 5%, 7.5% และ 10% ในวงใน แล้ว freeze ระดับที่เลือกก่อน outer evaluation
- Dual GA 4.0 สำรวจ q 8–35% ในวงใน และรายงาน threshold 10% เพิ่มเป็นจุดเปรียบเทียบที่กำหนดไว้ล่วงหน้า

### 5.3 GA-1 feature selection

Chromosome คือ binary mask ของ feature ทั้งหมด ตัวอย่างที่ถูกประเมินด้วย mask เดียวกันใช้ scaler และ SVM ที่ fit ใหม่ภายในชุดฝึกของสถานการณ์นั้น

- LOCO-2.0/2.1: งบ 60 masks ต่อวิธีต่อ outer round; GA ใช้ประชากร, elite, uniform crossover และ mutation ส่วน Random Search สุ่ม mask อิสระด้วยความน่าจะเป็นเปิดบิต .5
- Dual GA 1.0/2.0: ใช้ protocol GA-1 เดิมและเลือกจาก fitness วงในที่รวม known Macro-F1, simulated Unknown Recall และ known acceptance
- Dual GA 4.0: ใช้ 32 candidate masks และ ensemble 5 ชุด โดย fitness วงในรวม AUROC, Recall, known acceptance และ balanced accuracy ที่อัตรา rejection ที่กำหนด

เมื่อคะแนนเสมอกันเลือก mask ที่มีจำนวนมิติน้อยกว่า จากนั้นฝึกโมเดลใหม่บน known fold 1–3 และตั้ง thresholdจริงจาก fold 4 ก่อนประเมิน fold 5 กับคลาสที่ซ่อน

## 6. การสร้าง Unknown Pool

Unknown Pool คือเวกเตอร์ของคลิปที่ SVM ปฏิเสธว่าไม่ใช่ known class ตาม threshold ของรอบนั้น

- Dual GA 1.0/2.0/3.0 ใช้การตัดสินแบบ `solo` เป็นหลัก: ตัดสินทีละคลิปด้วย SVM
- Dual GA 4.0 เพิ่มแขน `batch`: ผสมคะแนน SVM กับ kernel-ridge leave-one-out และความแตกต่างจาก reference bank เพื่อให้การตัดสินใช้บริบทของชุดที่เข้ามาพร้อมกันได้
- `solo` ยังเก็บไว้เป็นแขนเปรียบเทียบเพื่อวัดว่าการเพิ่มบริบทแบบ batch ช่วย Unknown Recall หรือเพียงเพิ่มขนาด pool

ก่อนส่งให้ GA-2 ต้องตรวจว่า pool มาจากรอบเดียวกัน ไม่มีการรวม pool ข้าม hidden class และมีจำนวนตัวอย่างถึงขั้นต่ำของ protocol หาก pool เล็กเกินไปให้รายงานว่าไม่สามารถจัดกลุ่มตามเกณฑ์ ไม่เติมข้อมูลเทียม

## 7. GA-2 และ HDBSCAN

### 7.1 ข้อมูลเข้าและการป้องกัน leakage

GA-2 รับเฉพาะ matrix ของ feature จาก Unknown Pool ปรับสเกลใหม่ภายใน pool เท่านั้น ห้ามใช้ label, hidden-class name, SVM score, filename หรือ record ID เป็น feature หรือเงื่อนไขค้นหา

### 7.2 Candidate representation และ HDBSCAN

GA-2 ค้นหา subset ของ feature และ/หรือ representation พร้อมพารามิเตอร์ HDBSCAN ได้แก่

- `min_cluster_size`
- `min_samples`
- `cluster_selection_method` (`eom` หรือ `leaf`)
- `cluster_selection_epsilon` ในรุ่นที่เปิดให้ค้นหา

HDBSCAN รันด้วย cuML บน GPU ระยะ Euclidean ตาม config ส่วน DBCV และ metric ที่ต้องใช้ไลบรารี CPU คำนวณหลัง clustering โดยบันทึกผลแยกจากการ fit GPU

### 7.3 Stability evaluation

สำหรับ candidate ที่มีอย่างน้อยสองกลุ่มที่ไม่ใช่ noise ให้สุ่มสมาชิก 80% แบบไม่คืนตัวอย่างหลายครั้ง แล้วจับคู่กลุ่มจากการซ้อนทับของสมาชิก วัด Jaccard ของกลุ่มที่ตรงที่สุด ไม่จับ noise เป็น cluster และตรึง seed ของการสุ่มเพื่อ replay ได้

คุณภาพ candidate ประกอบด้วย

- **DBCV:** ความแยกของ density-based clusters; ต้องคำนวณได้และเป็นบวก
- **Silhouette:** ใช้เป็นตัวชี้วัดเสริม โดยตัด noise ตาม protocol
- **Jaccard stability:** ความคงที่ของสมาชิกเมื่อสุ่ม subset ใหม่
- **Stable coverage:** สัดส่วนสมาชิกที่อยู่ในกลุ่มเสถียร
- **Feature reduction:** ใช้เป็น tie-break/องค์ประกอบคะแนน ไม่ให้เลือกกลุ่มเล็กที่บริสุทธิ์เพียงเพราะลดมิติมาก

การเลือก candidate ทำจากคะแนนที่ไม่ใช้ label จริง และ freeze ก่อนเปิดป้ายเพื่อประเมิน

## 8. ลำดับการพัฒนา Dual GA

| รุ่น | การเปลี่ยนแปลงหลัก | การประเมิน |
|---|---|---|
| Dual GA 1.0 | pipeline สองด่าน, GA-1, HDBSCAN baseline | 5-class development, กลุ่มเสถียรและ review queue |
| Dual GA 2.0 | ซ่อนทีละคลาสครบ 5 รอบ | วัด Unknown Recall, Purity และ Discovery Recall |
| Dual GA 3.0 ระยะ 1 | เพิ่ม seed 5 ค่า, GA-2 300 candidates/seed, ค้น feature และ HDBSCAN ร่วม | ใช้ Unknown Pool เดิมทั้ง 5 รอบ |
| Dual GA 3.0 ระยะ 2 | เปรียบเทียบ `joint` กับ `fixed`, screen/validation/audit แยกกัน | เลือกจากผล label-free ก่อนเปิดป้าย |
| Dual GA 4.0 | feature 574 มิติ, batch-vs-solo, ensemble SVM, adaptive discovery | เป้าหมาย Unknown Recall ≥70%, Discovery Recall ≥50%, Purity ≥90% |
| Dual GA 4.0 refine | q=10%, reference-bank novelty, seed/budget ใหม่ | exploratory follow-up; ไม่แทนที่ผลหลัก |

### 8.1 Dual GA 2.0 เกณฑ์ค้นพบ

ถือว่ากลุ่มหนึ่งเป็น candidate discovery เมื่อ

1. DBCV รวมและ DBCV รายกลุ่มเป็นบวก
2. Jaccard stability เฉลี่ย ≥ 0.75
3. สัดส่วนคลาสเป้าหมายที่ซ่อนในกลุ่ม ≥ 0.80 และสูงกว่าสัดส่วนของคลาสนั้นใน pool อย่างเคร่งครัด
4. กลุ่มครอบคลุมคลิปของคลาสซ่อนอย่างน้อย 10% ของคลาสซ่อนทั้งหมด

เกณฑ์นี้เป็นเกณฑ์ของการทดลอง ไม่ใช่มาตรฐานสากล และไม่ได้หมายความว่ากลุ่มนั้นเป็นสาเหตุทางการแพทย์ใหม่

### 8.2 Dual GA 3.0

ใช้ seed `[42, 123, 256, 512, 999]` และ 300 candidate ต่อ seed โดยเลือก feature 8–64 มิติ ปรับ mutation/immigrant ตามการไม่ดีขึ้น และสำรวจ `min_cluster_size`, `min_samples`, epsilon และ selection method

ระยะที่ 2 มีสองแขน

- `fixed`: HDBSCAN ฐาน `min_cluster_size=6`, `min_samples=3`, `eom`, epsilon 0 แต่ GA-2 ยังเลือก feature
- `joint`: ค้นทั้ง feature และพารามิเตอร์ HDBSCAN

การคัดเลือกใช้ screen draws, validation draws และ audit draws คนละ seed เพื่อแยกการค้นหาออกจากการตรวจเสถียรภาพสุดท้าย

### 8.3 Dual GA 4.0

แขนหลักคือ `batch`; `solo` เป็น comparator ใช้ GA-2 budget 100, shortlist 6, screen 5, selection 25 และ audit 50 draws ต่อ seed ตาม `configs/dual_ga_4.json` เป้าหมายที่ประกาศไว้ล่วงหน้าคือ

- Unknown Recall เฉลี่ยรายคลาส ≥ 0.70
- Discovery Recall เฉลี่ยรายคลาส ≥ 0.50
- Purity ของกลุ่มที่ผ่าน ≥ 0.90

เป้าหมายเหล่านี้เป็น acceptance targets ไม่ใช่การปรับผลย้อนหลัง หากไม่ถึงต้องรายงานค่าจริงและข้อจำกัด

## 9. ตัวชี้วัด

### 9.1 Open-set classification

ให้ `H` เป็นจำนวนคลิปคลาสที่ซ่อนทั้งหมด, `R_H` เป็นจำนวนที่ถูก SVM ปฏิเสธ, และ `K` เป็น known evaluation

```text
Unknown Recall = R_H / H
Unknown Precision = hidden clips rejected / all rejected clips
Known FRR = known clips rejected / K
Known acceptance = 1 - Known FRR
Known Macro-F1 = mean F1 ของ known classes
Unknown AUROC = AUROC(-max_score, unknown=positive)
```

Known ที่ถูกตอบ `Unknown` นับเป็นความผิดพลาดของ known classification ไม่ใช่ผลดีของ Macro-F1

### 9.2 Discovery และ clustering

```text
Cluster Purity = hidden-class members in qualifying cluster / all members in that cluster
Discovery Recall = hidden-class members in qualifying clusters / all hidden-class members before SVM
Pool prevalence = hidden-class members in pool / all members in pool
```

Discovery Recall ต้องใช้ตัวหารเป็นคลิป hidden ทั้งหมดก่อน SVM เพื่อไม่ให้การเพิ่ม threshold ทำให้ recall ดูสูงเกินจริง หากไม่มี qualifying cluster ให้ Discovery Recall เป็น 0 หรือระบุ `not discovered` ตามตารางรายงาน ไม่ตัดกลุ่ม noise มารวมเป็น discovery

รายงานทั้งค่าเฉลี่ยแบบไม่ถ่วงน้ำหนักของ 5 hidden-class rounds และค่ารายคลาส ได้แก่ จำนวนคลิปใน pool, จำนวนกลุ่ม, noise, Purity, Discovery Recall, Jaccard และ DBCV

## 10. GPU, VS Code และการทำซ้ำผล

### 10.1 Environment

- รันผ่าน WSL Ubuntu-22.04 หรือ terminal ที่ VS Code task กำหนด
- Python 3.10 environment: `~/.venvs/ga-openset-cry`
- cuML/cuPy/CUDA ตาม `requirements-gpu.txt`
- SVM และ HDBSCAN ใช้ GPU; feature extraction, scaler preparation, DBCV และ reporting บางส่วนใช้ CPU
- ไม่มี CPU fallback สำหรับงานที่ประกาศว่าเป็น GPU run; หากตรวจ GPU ไม่ได้ให้หยุด

ติดตั้งครั้งแรก

```bash
python3.10 -m venv ~/.venvs/ga-openset-cry
source ~/.venvs/ga-openset-cry/bin/activate
python -m pip install -U pip
python -m pip install -r requirements-dual.txt
```

### 10.2 Preflight และ execution

เปิดโฟลเดอร์ `GA_OpenSet_InfantCry` ใน VS Code แล้วใช้ **Tasks → Run Task** ตามรุ่นที่ต้องการ หรือรันคำสั่งตรวจข้อมูลก่อน

```bash
cd "/mnt/d/INFANT CRY/GA_OpenSet_InfantCry"
python -B src/dual_ga_2.py                 # ตรวจ protocol 2.0
python -B src/dual_ga_3.py                 # ตรวจ protocol 3.0 phase 1
python -B src/dual_ga_3_phase2.py          # ตรวจ protocol 3.0 phase 2
python -B src/dual_ga_4.py                 # ตรวจ protocol 4.0
```

งานฝึก/ค้นหาจริงต้องใช้ task ที่ส่ง `--execute` เพื่อบังคับ GPU และสร้าง run ใหม่ ห้ามใช้ปุ่ม Run Python File แบบไม่ส่ง `--execute` แล้วนำผล preflight ไปอ้างเป็นผลฝึก

### 10.3 Acceptance ของ run

ถือว่า run สมบูรณ์เมื่อมีอย่างน้อย

- `complete.json`
- `environment.json` ที่บันทึก GPU, Python, package versions และ command
- config/protocol snapshot และ hash ของ inputs
- `results.csv` ตามจำนวนรอบที่ protocol กำหนด
- predictions/memberships และ metrics รายคลิป/รายกลุ่ม

สคริปต์ตรวจผลที่มีให้ใช้ ได้แก่ `verify_dual_ga_3.py`, `verify_dual_ga_3_phase2.py` และ `verify_dual_ga_4.py` การตรวจเป็น read-only และต้องใช้ environment GPU เดิมเมื่อมีการ replay โมเดล

## 11. การบันทึกผลและโครงสร้างไฟล์

- `configs/`: protocol และ hyperparameters ที่ freeze ก่อนรัน
- `manifests/`: assignments, folds, audit และ hash
- `src/`: implementation ของ feature extraction, GA, SVM, HDBSCAN และ verification
- `reports/`: วิธีทดลอง ผลลัพธ์ ตารางเทียบ และ changelog
- `runs/`: ผลรันจริง; โครงการตั้งใจ ignore เนื้อหาภายใน runs ขนาดใหญ่และเก็บเฉพาะ `.gitignore`

ห้ามแก้ผลลัพธ์เดิมทับด้วยการ rerun หากต้องทดลองใหม่ให้สร้าง run directory ใหม่พร้อม timestamp/UUID และเก็บ `complete.json` แยก

## 12. การตีความ ข้อจำกัด และสิ่งที่ระบบยังสรุปไม่ได้

1. คลาสที่ซ่อนคือคลาสเดิมที่ผู้วิจัยรู้คำตอบอยู่แล้ว จึงเป็นการทดสอบ open-set detection/discovery ไม่ใช่การค้นพบ category ใหม่จากโลกจริง
2. การใช้ SHA-256 ของไฟล์ไม่รับประกันการแยกเด็กหรือ session หากมีไฟล์จากเด็กเดียวกันในหลาย fold ผลอาจ optimistic
3. HDBSCAN เป็น unsupervised แต่การเลือกวิธี/seed/representation ต้องกำหนดโดย label-free score ก่อนเปิดป้าย มิฉะนั้นจะเกิด selection leakage
4. การสุ่ม 80% ซ้ำจาก Unknown Pool เดิมวัดความคงที่ภายในชุดเดียวกัน ไม่ใช่ external reproducibility
5. การเพิ่ม Unknown Recall ด้วย threshold ที่ผ่อนคลายอาจเพิ่ม false rejection ของ known และทำให้ pool มี noise/หลายคลาสปะปนมากขึ้น
6. Purity สูงของกลุ่มเล็กไม่ได้แปลว่าค้นพบคลาสครบ เพราะ Discovery Recall อาจต่ำ จึงต้องรายงาน Purity และ Discovery Recall คู่กันเสมอ
7. ผลจาก cuML อาจต่างจาก scikit-learn แม้ค่า hyperparameter เหมือนกัน ต้องบันทึก backend และ GPU ใน `environment.json`
8. กลุ่มที่ผ่านเกณฑ์เป็นเพียง candidate สำหรับ human/external validation ไม่ควรใช้เป็นการวินิจฉัยหรือยืนยันสาเหตุการร้องของทารก

## 13. Checklist ก่อนรายงานผล

- [ ] ใช้ development manifest และตรวจ hash สำเร็จ
- [ ] แยก hidden class, known train, calibration และ known evaluation ถูกต้อง
- [ ] ไม่มี hidden label/filename/SVM score เข้าสู่ GA-2 search
- [ ] scaler และ threshold fit จากข้อมูลที่ protocol อนุญาตเท่านั้น
- [ ] GPU backend ถูกบันทึกและไม่มี CPU fallback
- [ ] run มี `complete.json`, environment, config snapshot และผลครบทุก hidden round
- [ ] เลือก candidate ก่อนเปิด label จริง
- [ ] รายงาน Unknown Recall, Known FRR, Purity, Discovery Recall, Jaccard และ DBCV รายคลาสและค่าเฉลี่ย
- [ ] แยกผลหลักออกจาก exploratory refine และระบุข้อจำกัดเรื่อง subject/session

## 14. เอกสารอ้างอิงภายในโครงการ

- [วิธี LOCO-1.0](METHODS.md)
- [วิธี LOCO-2.0](METHODS_LOCO_2.md)
- [วิธี LOCO-2.1](METHODS_LOCO_2_1.md)
- [วิธี Dual GA 1.0](METHODS_DUAL_GA.md)
- [วิธี Dual GA 2.0](METHODS_DUAL_GA_2.md)
- [วิธี Dual GA 3.0 ระยะที่ 1](METHODS_DUAL_GA_3.md)
- [วิธี Dual GA 3.0 ระยะที่ 2](METHODS_DUAL_GA_3_PHASE2.md)
- [วิธี Dual GA 4.0](METHODS_DUAL_GA_4.md)
- [Dual GA 4.0 refine](METHODS_DUAL_GA_4_REFINE.md)
- [ผลเปรียบเทียบ Dual GA 4.0](RESULTS_DUAL_GA_4.md)
