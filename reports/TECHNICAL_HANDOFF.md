# Technical Handoff สำหรับผู้เขียนรายงานและเปเปอร์

เอกสารนี้สรุปสิ่งที่ผู้ดำเนินการเทรนต้องส่งต่อให้ผู้เขียนรายงาน โดยแยก **ผลที่ freeze สำหรับการรายงาน**, **หลักฐานทางเทคนิค**, และ **ข้อมูลที่ยังขาด** ออกจากกัน

## 1. การ freeze ผลสุดท้าย

### 1.1 ผลหลักที่แนะนำสำหรับเนื้อหา discovery

ให้ใช้ **Dual GA 3.0 Phase 2 — Fixed HDBSCAN** เป็นผลหลักด้านการค้นพบกลุ่ม เพราะ

- พบ qualifying cluster ครบ **5/5 hidden classes**
- Discovery Recall เฉลี่ย **22.51%**
- Discovery Recall ตามจำนวนคลิป **32.06%**
- กลุ่มที่ผ่านมี Purity **86.96–100%**
- Unknown Recall คงที่ที่ **43.78%** ตาม Unknown Pool เดิม

### 1.2 ผลพัฒนาด้าน Unknown Detection

ให้รายงาน **Dual GA 4.0 Batch** เป็นผลพัฒนาที่แยกต่างหาก ไม่ใช้แทนผล discovery หลัก เพราะ

- Unknown Recall เฉลี่ยเพิ่มเป็น **92.65%**
- Known FRR เฉลี่ย **14.17%**
- Purity ของกลุ่มที่ qualifying **98.61–100%**
- แต่มี qualifying discovery เพียง **3/5 classes**
- Discovery Recall เฉลี่ย **23.29%** ยังต่ำกว่าเป้าหมาย 50%

### 1.3 ข้อควรระวังทางวิธีวิจัย

ใน protocol ของ run 3.0 phase 2 ค่า `joint_selected` ถูกกำหนดเป็น primary ก่อนรัน และได้ 4/5 classes ที่ Discovery Recall 19.58% ส่วน `fixed_selected` เป็นแขนเปรียบเทียบที่ได้ 5/5 และ 22.51%

ดังนั้นเมื่อนำ Fixed HDBSCAN ไปใช้เป็น headline result ต้องเขียนอย่างโปร่งใสว่าเป็น **predefined comparison arm ที่เลือกใช้เป็นผลหลักสำหรับคำถาม discovery หลังพิจารณาผล** ไม่ควรเขียนว่าเป็นผล primary ที่กำหนดไว้ก่อนรัน

ข้อเสนอการเขียนที่ปลอดภัยคือ

> ผลหลักตามคำถามการค้นพบกลุ่มคือ Fixed HDBSCAN ซึ่งค้นพบครบทั้ง 5 hidden-class rounds ขณะที่ joint-selected ซึ่งเป็น primary arm ตาม protocol พบ 4/5 rounds ผล Dual GA 4.0 ถูกนำเสนอเป็นการพัฒนาขั้น Unknown detection และยังไม่ผ่านเกณฑ์ discovery coverage

## 2. Technical evidence ที่ต้องส่งให้ผู้เขียน

### 2.1 Dataset และจำนวน class

ใช้ development set จำนวน 1,045 คลิป

| Class | จำนวน |
|---|---:|
| `belly_pain` | 117 |
| `burping` | 175 |
| `discomfort` | 97 |
| `hungry` | 145 |
| `tired` | 511 |
| **รวม** | **1,045** |

แหล่งข้อมูลที่มีในโครงการคือ manifest และ assignment files ต่อไปนี้

- `manifests/LOCO-1.0/assignments.csv`
- `manifests/LOCO-1.0/audit.json`
- `manifests/source_fold_assignments.csv`

### 2.2 Train / calibration / evaluation split

ใช้ hidden-one-class protocol 5 รอบ

| บทบาท | ข้อมูล | ใช้ทำอะไร |
|---|---|---|
| Search/train | known classes, folds 1–3 | GA-1, scaler และ SVM training |
| Calibration | known classes, fold 4 | ตั้ง Unknown threshold |
| Known evaluation | known classes, fold 5 | ประเมิน known classification |
| Unknown evaluation | hidden class ทั้งหมด | ประเมิน Unknown Recall และ Discovery Recall |

ข้อจำกัดสำคัญ: `group` เป็น SHA-256 ของไฟล์ ไม่ใช่ subject/session ID จึงยังไม่รับรอง subject-independent split

### 2.3 Feature representation

| รุ่น | จำนวน feature | รายละเอียด |
|---|---:|---|
| LOCO / Dual GA 2–3 | 392 | MFCC, delta, delta-delta, log-Mel และ chroma statistics |
| Dual GA 4.0 | 574 | 392 baseline + energy, YIN/periodicity, spectral change, MFCC dynamics และ rhythm |

การ normalize ใช้ `StandardScaler` โดย fit เฉพาะ train หรือ pool ตามขั้นตอน ห้ามใช้สถิติจาก evaluation set

### 2.4 GPU และ software environment

| รายการ | ค่าใน run ที่บันทึก |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti |
| CUDA runtime | 12.9.0 (`12090`) |
| cuML | 26.02.000 |
| cuPy | 13.6.0 |
| Python executable | `/home/adminuser/.venvs/ga-openset-cry/bin/python` |
| NumPy | 1.26.4 |
| SciPy | 1.15.3 |
| scikit-learn | 1.7.2 |
| librosa | 0.11.0 |
| joblib | 1.6.0 (Dual GA 4.0 run) |
| hdbscan | 0.8.44 |

SVM ใช้ `cuml.svm.SVC` และ HDBSCAN ใช้ `cuml.cluster.HDBSCAN` บน GPU ไม่มี CPU fallback ใน GPU protocol

### 2.5 Seed และ hyperparameters

#### Dual GA 3.0 Phase 2

- Seeds: `42, 123, 256, 512, 999`
- Arms: `joint`, `fixed`
- 300 candidate ต่อ seed ต่อ pool
- Population 32, elite 8, immigrants 20%
- Feature range 8–64 มิติ
- Screen draws 5, validation draws 30, audit draws 50
- Subsample 80% ของ pool แบบไม่คืนตัวอย่าง
- Fixed HDBSCAN: `min_cluster_size=6`, `min_samples=3`, `eom`, `epsilon=0`

#### Dual GA 4.0 Batch

- Hidden rounds: 5
- Arms: `batch`, `solo`
- GA-1 budget 32, ensemble 5
- Quantile grid 8–35%
- Batch weights: `0.25, 0.5, 0.75, 1.0`
- GA-2 budget 100 ต่อ seed
- Seeds: `42, 123, 256, 512, 999`
- Shortlist 6, screen draws 5, selection draws 25, audit draws 50
- เป้าหมาย: Unknown Recall ≥70%, Discovery Recall ≥50%, Purity ≥90%

### 2.6 ผลรายคลาสที่ต้องใช้ในเปเปอร์

#### Dual GA 3.0 Phase 2 — Fixed HDBSCAN

| Hidden class | เป้าหมายใน qualifying cluster | ทั้งหมด | Discovery Recall | Purity | Jaccard |
|---|---:|---:|---:|---:|---:|
| `belly_pain` | 20 | 117 | 17.09% | 86.96% | 0.782 |
| `burping` | 21 | 175 | 12.00% | 100.00% | 0.890 |
| `discomfort` | 18 | 97 | 18.56% | 90.00% | 0.901 |
| `hungry` | 22 | 145 | 15.17% | 95.65% | 0.775 |
| `tired` | 254 | 511 | 49.71% | 96.95% | 0.980 |
| **เฉลี่ย** | **335** | — | **22.51%** | — | — |

#### Dual GA 4.0 — Batch

| Hidden class | Unknown Recall | Known FRR | Discovery Recall | Qualifying discovery | Purity |
|---|---:|---:|---:|---|---:|
| `belly_pain` | 91.45% | 11.70% | 13.68% | Yes | 100.00% |
| `burping` | 94.86% | 12.94% | **81.14%** | Yes | 98.61% |
| `discomfort` | 83.51% | 14.58% | 21.65% | Yes | 100.00% |
| `hungry` | 96.55% | 18.89% | 0.00% | No | — |
| `tired` | 96.87% | 12.73% | 0.00% | No | — |
| **เฉลี่ย** | **92.65%** | **14.17%** | **23.29%** | **3/5** | — |

### 2.7 Runtime และจำนวนการทดลอง

| Run | Runtime | รอบ hidden | ปริมาณการค้นหา |
|---|---:|---:|---|
| Dual GA 3.0 Phase 2 | 703.82 วินาที | 5 | 2 arms × 5 seeds × 300 candidates ต่อ pool |
| Dual GA 4.0 | 624.01 วินาที | 5 | batch/solo, GA-1 ensemble 5, GA-2 100 candidates/seed |

หลักฐาน run ในเครื่องอยู่ที่

- `runs/20261219T012430Z_dual3p2_c8281bcbfd`
- `runs/20261219T020613Z_dual4_2d419a2fb8`

โฟลเดอร์ `runs/` ถูก ignore ใน Git เพราะมี model และ artifact ขนาดใหญ่ ดังนั้นควรส่ง `complete.json`, `environment.json`, CSV และ hash ให้ผู้เขียนผ่าน shared storage แยกต่างหาก หากต้องใช้เป็น supplementary evidence

## 3. การประเมิน methodology

### จุดแข็ง

- มี hidden-one-class protocol ครบทั้ง 5 classes
- แยก train, calibration และ evaluation ชัดเจน
- GA-2 ค้นหาโดยไม่ใช้ label, filename หรือ SVM score
- มี stability audit ด้วย Jaccard และ DBCV
- มี baseline, Random Search, Fixed HDBSCAN และ Joint Search ให้เปรียบเทียบ
- บันทึก GPU, package version, seed, config และ hash ใน run

### จุดอ่อน

- group เป็น file hash ไม่ใช่ subject/session ID
- ใช้ development set เดิมในการพัฒนาและเปรียบเทียบหลายรุ่น
- ไม่มี external hold-out หรือ cross-dataset validation
- ไม่มี confidence interval จาก subject-level resampling
- การทดลอง hidden class ใช้คลาสเดิมที่มี label ไม่ใช่ novel class จริง
- Fixed HDBSCAN ให้ผลดีกว่า joint แต่ถูกนำมาเลือกเป็นผลหลักหลังเห็นผล จึงต้องเปิดเผย post-hoc selection
- Unknown Recall สูงขึ้นใน Dual GA 4.0 พร้อมกับ Known FRR ที่เพิ่มขึ้น

## 4. ข้อมูลที่ยังขาดและผู้รับผิดชอบ

| ข้อมูลที่ขาด | สถานะ | ผู้รับผิดชอบหลัก | สิ่งที่ต้องเติม |
|---|---|---|---|
| แหล่งที่มา dataset | ยังขาดใน handoff | ผู้เขียน/อาจารย์ | ชื่อ dataset, URL/DOI, เจ้าของข้อมูล |
| สิทธิ์การใช้ข้อมูล | ยังขาด | ผู้เขียน/อาจารย์ | license, permission, ethics statement |
| Subject-independent หรือไม่ | ยังยืนยันไม่ได้ | ผู้ดำเนินการทดลอง + ผู้เขียน | subject/session ID หรือระบุ limitation |
| External validation | ยังไม่ได้ทำ | ทีมทดลอง/อาจารย์ | ชุดข้อมูลจากแหล่งหรืออุปกรณ์อื่น |
| Confidence interval | ยังไม่มี | ผู้ดำเนินการทดลอง | subject-level bootstrap หรือ repeated independent split |
| Multi-seed variation | มี seed trace แต่ยังไม่สรุป CI | ผู้ดำเนินการทดลอง | mean, SD, min/max และ seed sensitivity |
| Human validation | ยังไม่ได้ทำ | อาจารย์/ผู้เชี่ยวชาญ | blinded listening และ external evidence |
| นิยาม novel class | ต้องปรับภาษา | ผู้เขียน/อาจารย์ | ใช้คำว่า hidden-class discovery หรือ candidate pattern |

## 5. สิ่งที่ผู้ดำเนินการเทรนต้องส่งมอบ

1. `reports/TECHNICAL_HANDOFF.md` ฉบับนี้
2. `reports/METHODOLOGY.md`
3. `reports/WORKFLOW.md`
4. `reports/RESULTS.md`
5. `reports/RESULTS_DUAL_GA_4_DETAILED.md`
6. configs ที่ freeze ก่อนรัน
7. ตาราง CSV รายคลาสและราย cluster
8. run manifest/hash และ `environment.json` ผ่าน shared storage
9. ข้อจำกัดที่ห้ามผู้เขียนสรุปเกินหลักฐาน

## 6. ข้อความสรุปสำหรับส่งให้ผู้เขียนเปเปอร์

> งานส่วนการทดลองดำเนินการด้วย Dual GA open-set pipeline บน GPU โดยใช้ hidden-one-class protocol ครบ 5 รอบ ผลหลักด้าน discovery ใช้ Dual GA 3.0 Phase 2 Fixed HDBSCAN ซึ่งพบ qualifying cluster ครบ 5/5 hidden classes และมี Discovery Recall เฉลี่ย 22.51% ขณะที่ Dual GA 4.0 Batch เพิ่ม Unknown Recall เป็น 92.65% แต่ค้นพบผ่านเกณฑ์เพียง 3/5 classes จึงรายงานเป็นผลพัฒนาด้าน Unknown Detection ไม่ใช่ผลยืนยันว่า discovery ครบทุกคลาส การทดลองยังใช้ development set เดิมและยังขาด subject-independent split, external validation และ human validation

## 7. สถานะการส่งต่อ

- [x] Freeze ผลหลักและผลรอง
- [x] รวบรวม dataset/class counts
- [x] รวบรวม split protocol
- [x] รวบรวม feature dimensions
- [x] รวบรวม GPU/package environment
- [x] รวบรวม seed/hyperparameters
- [x] รวบรวมผลรายคลาส
- [x] รวบรวม runtime และจำนวนรอบค้นหา
- [x] ระบุ limitation และ leakage control
- [ ] เติมแหล่งที่มาและสิทธิ์ใช้ dataset
- [ ] ตรวจ subject/session independence
- [ ] ทำ external validation
- [ ] คำนวณ confidence interval
- [ ] ทำ human/expert validation
- [ ] ผู้เขียนนำข้อมูลไปจัดทำ research gap, objectives และ manuscript
