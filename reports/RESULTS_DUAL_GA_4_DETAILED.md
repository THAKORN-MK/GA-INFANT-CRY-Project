# Dual GA 4.0 — รายงานผลแบบละเอียด

## บทสรุปผู้บริหาร

Dual GA 4.0 **ดีขึ้นอย่างชัดเจนในขั้นตรวจจับ Unknown** แต่ยัง **ไม่ดีพอในขั้นค้นพบคลาสที่ซ่อนครบทั้ง 5 คลาส**

| เป้าหมาย | ผลที่ได้ | สรุป |
|---|---:|---|
| Unknown Recall เฉลี่ย ≥70% | **92.65%** | ผ่าน |
| Discovery Recall เฉลี่ย ≥50% | **23.29%** | ไม่ผ่าน |
| Purity ของกลุ่มที่ผ่าน ≥90% | **98.61–100%** | ผ่านสำหรับกลุ่มที่ qualifying |
| ค้นพบครบ 5/5 คลาส | **3/5 คลาส** | ไม่ผ่าน |

คำตอบสั้น ๆ คือ **Dual GA 4.0 เหมาะขึ้นมากสำหรับการดึงเสียงที่อาจเป็น Unknown ออกมา แต่ยังไม่สามารถแยกกลุ่ม Unknown ให้เป็นคลาสที่ค้นพบได้ครบและครอบคลุมสูง** ผลจึงถือว่าเป็น improvement ของ open-set gate แต่ยังไม่ใช่ final discovery system

## 1. แหล่งข้อมูลและขอบเขตการสรุป

รายงานนี้สรุปผลจากไฟล์ผลลัพธ์ที่มีอยู่แล้วในโครงการ ไม่ได้ฝึก Dual GA 4.0 ใหม่ในเอกสารฉบับนี้ โดยใช้หลักฐานหลักดังนี้

- `reports/DUAL_GA_4_COMPARISON.csv`
- `reports/DUAL_GA_4_CLUSTERS.csv`
- `reports/DUAL_GA_4_THRESHOLDS.csv`
- `reports/DUAL_GA_4_BATCH_SIZE.csv`
- ผลอ้างอิงจาก `reports/RESULTS_DUAL_GA_3_PHASE2.md`

การทดลองใช้ development set 1,045 คลิป และซ่อนทีละหนึ่งคลาสครบ 5 รอบ ได้แก่ `belly_pain`, `burping`, `discomfort`, `hungry` และ `tired` ไม่ใช้ test set และไม่ใช้ label ของคลาสซ่อนระหว่างการค้นหา candidate

## 2. Dual GA 4.0 ทำอะไรเพิ่มจาก 3.0 ระยะที่ 2

Dual GA 4.0 เปลี่ยน 3 ส่วนหลัก

1. เพิ่ม feature จาก 392 เป็น 574 มิติ โดยเพิ่มคุณลักษณะด้านพลังงาน, YIN/ความเป็นคาบ, spectral dynamics, MFCC change และ rhythm
2. เพิ่มการตัดสินแบบ `batch` ซึ่งใช้บริบทของคลิปที่เข้ามาพร้อมกันและ reference representation นอกเหนือจาก SVM score รายคลิป
3. ให้ GA-2 ค้นหา feature/representation และพารามิเตอร์ HDBSCAN ด้วยหลาย seed พร้อม screen, selection และ audit draws

มีสองแขนการทดลอง

- **batch:** วิธีหลักของ Dual GA 4.0
- **solo:** วิธีเปรียบเทียบ ใช้การตัดสิน Unknown ทีละคลิปคล้ายรุ่นก่อน

เกณฑ์ discovery ยังคงเข้มงวด: กลุ่มต้อง stable, Jaccard ≥0.75, DBCV เป็นบวก, Purity ≥80% และต้องมี Purity สูงกว่าสัดส่วนของ target ใน pool อย่างเคร่งครัด รวมทั้งต้องครอบคลุมอย่างน้อย 10% ของคลาสซ่อน

## 3. ผลรวม Batch เทียบกับ Solo

| วิธี | Unknown Recall เดิม | Unknown Recall ใหม่ | Known FRR เดิม | Known FRR ใหม่ | Discovery Recall ใหม่ | คลาสที่ผ่าน |
|---|---:|---:|---:|---:|---:|---:|
| `batch` | 43.78% | **92.65%** | 11.76% | **14.17%** | **23.29%** | **3/5** |
| `solo` | 43.78% | 88.53% | 11.76% | 32.37% | 7.74% | 2/5 หรือไม่สม่ำเสมอ |

Batch เหนือกว่า Solo ในการทดลองนี้ เพราะเพิ่ม Unknown Recall ได้มากกว่าและเพิ่ม Known FRR น้อยกว่า อย่างไรก็ตาม batch ทำให้ขนาด pool เพิ่มมาก จึงมีปัญหาใหม่คือกลุ่มขนาดใหญ่ที่มี target เยอะ แต่ไม่ได้บริสุทธิ์กว่าพื้นฐานของ pool อย่างมีนัยสำคัญ

## 4. ผลแยกตาม hidden class

### 4.1 ตารางหลักรายคลาส

| Hidden class | ทั้งหมด | Pool เดิม | Pool ใหม่ | Unknown Recall เดิม | Unknown Recall ใหม่ | Known FRR ใหม่ | Discovery Recall เดิม | Discovery Recall ใหม่ | สถานะ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `belly_pain` | 117 | 63 | 129 | 32.48% | **91.45%** | 11.70% | 17.09% | 13.68% | ผ่าน |
| `burping` | 175 | 92 | 188 | 41.14% | **94.86%** | 12.94% | 12.00% | **81.14%** | ผ่าน |
| `discomfort` | 97 | 66 | 109 | 41.24% | **83.51%** | 14.58% | 18.56% | **21.65%** | ผ่าน |
| `hungry` | 145 | 90 | 174 | 48.28% | **96.55%** | 18.89% | 15.17% | 0.00% | ไม่ผ่าน |
| `tired` | 511 | 295 | 509 | 55.77% | **96.87%** | 12.73% | 49.71% | 0.00% | ไม่ผ่าน |
| **เฉลี่ย** | — | — | — | 43.78% | **92.65%** | 14.17% | 22.51% | **23.29%** | 3/5 ผ่าน |

### 4.2 Belly Pain

**ผล:** Unknown Recall เพิ่มจาก 32.48% เป็น 91.45% แต่ Discovery Recall ลดจาก 17.09% เป็น 13.68%

กลุ่มที่ผ่านคือกลุ่มขนาด 16 คลิป มี `belly_pain` 16 คลิปเต็ม (Purity 100%, Jaccard 0.774, DBCV กลุ่ม 0.192) จึงเป็นกลุ่มที่บริสุทธิ์มาก แต่ครอบคลุมเพียง 16/117 คลิป

มีอีกกลุ่มขนาด 87 คลิปที่มี target 71 คลิป (Purity 81.61%) และมี Jaccard สูง แต่ไม่ผ่านเพราะ Purity ต่ำกว่าสัดส่วน target ใน pool ประมาณ 82.95% กลุ่มนี้จึงเป็นตัวอย่างชัดเจนว่า “กลุ่มใหญ่และ stable” ยังไม่เท่ากับ discovery

**ประเมิน:** ดีในด้านการดึง Unknown และสร้าง pure micro-cluster แต่ coverage ยังต่ำ

### 4.3 Burping

**ผล:** เป็นคลาสที่ Dual GA 4.0 ทำได้ดีที่สุด Discovery Recall เพิ่มจาก 12.00% เป็น 81.14%

กลุ่มที่ผ่านมีขนาด 144 คลิป เป็น `burping` 142 คลิป (Purity 98.61%, Jaccard 0.868, DBCV กลุ่ม 0.164) และครอบคลุม 142/175 คลิป จึงผ่านทั้งความบริสุทธิ์ ความเสถียร และ coverage อย่างชัดเจน

Unknown Recall เพิ่มเป็น 94.86% โดย Known FRR อยู่ที่ 12.94% ซึ่งเป็นต้นทุนที่ยอมรับได้เมื่อเทียบกับการเพิ่มการค้นพบในรอบนี้

**ประเมิน:** ดีมากและเป็นหลักฐานว่าการเพิ่ม batch context ช่วยได้จริงในคลาสที่มี acoustic structure แยกจากคลาสอื่น

### 4.4 Discomfort

**ผล:** Unknown Recall เพิ่มจาก 41.24% เป็น 83.51% และ Discovery Recall เพิ่มเล็กน้อยจาก 18.56% เป็น 21.65%

กลุ่มที่ผ่านมีขนาด 21 คลิปและเป็น `discomfort` ทั้งหมด (Purity 100%, Jaccard 0.956, DBCV กลุ่ม 0.376) กลุ่มนี้มีความบริสุทธิ์และเสถียรภาพสูง แต่ครอบคลุมเพียง 21/97 คลิป

อีกกลุ่มขนาด 80 คลิปมี target 57 คลิป (Purity 71.25%) แม้ stable และ Jaccard สูง แต่มีคลาสอื่นปนมาก จึงไม่ผ่าน

**ประเมิน:** ดีด้านคุณภาพของกลุ่ม แต่ยังไม่ดีด้าน coverage

### 4.5 Hungry

**ผล:** Unknown Recall เพิ่มจาก 48.28% เป็น 96.55% แต่ Discovery Recall กลายเป็น 0% ตามเกณฑ์ qualifying

มี candidate ขนาด 162 คลิปที่ประกอบด้วย `hungry` 130 คลิป (Purity 80.25%, Jaccard 0.902, DBCV กลุ่ม 0.176) และมี candidate ขนาดเล็ก 10/10 คลิปที่บริสุทธิ์ 100%

สาเหตุที่ไม่ผ่านคือสัดส่วน `hungry` ใน pool ใหม่อยู่ประมาณ 80.46% อยู่แล้ว กลุ่มใหญ่มี Purity 80.25% ซึ่ง **ต่ำกว่าสัดส่วนใน pool** จึงไม่ใช่การแยกกลุ่มที่ดีกว่า baseline แม้จะจับ target ได้ถึง 130 คลิป

**ประเมิน:** ตรวจ Unknown ได้ดีมาก แต่ HDBSCAN ยังแยก Hungry ออกจากคลาสปนเปื้อนไม่ได้ตามเกณฑ์

### 4.6 Tired

**ผล:** Unknown Recall เพิ่มจาก 55.77% เป็น 96.87% แต่ Discovery Recall เป็น 0% ตามเกณฑ์ qualifying

มี candidate ขนาด 499 คลิปที่มี `tired` 485 คลิป (Purity 97.19%, Jaccard 0.875, DBCV กลุ่ม 0.234) ดูเหมือนบริสุทธิ์สูง แต่สัดส่วน `tired` ใน pool ใหม่อยู่ประมาณ 97.25% อยู่แล้ว ดังนั้น Purity ของกลุ่มต่ำกว่าสัดส่วน pool เล็กน้อย และไม่ผ่าน strict purity gain

นี่เป็นกรณีสำคัญ: ถ้าอนุญาตให้กลุ่มใหญ่เกือบทั้ง pool ผ่าน ระบบจะรายงานว่าค้นพบ Tired ทั้งที่เพียงสะท้อน class imbalance ของ pool ไม่ใช่โครงสร้างย่อยที่ HDBSCAN ค้นพบ

**ประเมิน:** Unknown gate ดีมาก แต่ discovery ยังไม่พิสูจน์ว่าดีกว่าการเลือกคลิป Tired จาก pool โดยตรง

## 5. การเปลี่ยนแปลงเมื่อเทียบกับ 3.0 ระยะที่ 2

| Hidden class | Δ Unknown Recall | Δ Known FRR | Δ Discovery Recall | ความหมาย |
|---|---:|---:|---:|---|
| `belly_pain` | +58.97 จุด | −1.28 จุด | −3.41 จุด | pool ดีขึ้น แต่ coverage กลุ่มลดลง |
| `burping` | +53.71 จุด | +1.18 จุด | **+69.14 จุด** | improvement ชัดเจนที่สุด |
| `discomfort` | +42.27 จุด | +1.04 จุด | +3.09 จุด | pure cluster ดี แต่เล็ก |
| `hungry` | +48.28 จุด | +7.78 จุด | −15.17 จุด | pool ใหญ่ขึ้นแต่แยกไม่ออก |
| `tired` | +41.09 จุด | +3.64 จุด | −49.71 จุด | กลุ่มใหญ่สะท้อน prevalence ใน pool |

ค่าเฉลี่ย Unknown Recall เพิ่ม **48.87 จุดเปอร์เซ็นต์** แต่ Discovery Recall เพิ่มเพียง **0.78 จุดเปอร์เซ็นต์** นี่คือเหตุผลที่ไม่ควรสรุปว่า Dual GA 4.0 “ค้นพบดีขึ้นมาก” จาก Unknown Recall เพียงตัวเดียว

## 6. ผลของขนาด Batch

การทดสอบ batch-size sensitivity แสดงว่า batch context มีผลต่อการตัดสิน Unknown

| การตั้งค่า | Unknown Recall เฉลี่ย | Known FRR เฉลี่ย |
|---|---:|---:|
| Full batch | **92.65%** | 14.17% |
| Small batch | 89.57% | 14.39% |

Full batch ให้ Unknown Recall สูงกว่า small batch 3.08 จุดเปอร์เซ็นต์โดยเฉลี่ย แต่ผลเปลี่ยนตามคลาส โดยเฉพาะ Belly Pain และ Hungry การนำวิธี batch ไปใช้กับ deployment จริงจึงควรกำหนดขนาดชุดข้อมูลและ reference bank ให้ชัดเจน มิฉะนั้นผลอาจไม่คงที่เมื่อจำนวนคลิปที่ส่งเข้ามาพร้อมกันเปลี่ยน

## 7. ตัดสินว่า Dual GA 4.0 ดีหรือไม่

### สิ่งที่ดีขึ้น

1. **ดึงคลาสที่ซ่อนเข้า Unknown Pool ได้ดีมาก:** จาก 43.78% เป็น 92.65%
2. **Batch ดีกว่า Solo:** Solo มี Known FRR 32.37% ขณะที่ batch 14.17%
3. **ยังรักษา Purity สูงของกลุ่มที่ยอมรับ:** กลุ่มที่ผ่านมี Purity 98.61–100%
4. **Burping ประสบความสำเร็จจริง:** Discovery Recall 81.14% และ Purity 98.61%
5. **ไม่ปล่อยให้กลุ่มใหญ่ของ Hungry/Tired ผ่านง่าย:** strict purity gain ช่วยป้องกัน false discovery จาก class prevalence

### สิ่งที่ยังไม่ดี

1. **Discovery Recall เฉลี่ย 23.29% ต่ำกว่าเป้าหมาย 50% มาก**
2. **ยังค้นพบครบเพียง 3/5 คลาส** เมื่อใช้เกณฑ์ qualifying
3. **Known FRR เพิ่มเป็น 14.17%** และ Hungry สูงถึง 18.89%
4. **ผลไม่สมดุลระหว่างคลาส:** Burping ดีมาก แต่ Hungry/Tired ไม่ผ่าน discovery แม้ Unknown Recall สูง
5. **การเพิ่ม pool ไม่ได้เพิ่ม discovery ตามสัดส่วน:** target จำนวนมากถูกส่งเข้า pool แต่ปะปนกับคลาสอื่นในอัตราใกล้เคียงเดิม

### Verdict

**Dual GA 4.0 เป็นรุ่นที่ดีขึ้นสำหรับ Unknown detection แต่ยังไม่ผ่านเกณฑ์สำหรับ open-set discovery ที่ต้องการค้นพบครบ 5 คลาสและ Discovery Recall ≥50%**

จึงควรเรียกผลนี้ว่า

> **High-recall Unknown gate with partial class discovery**

ไม่ควรเรียกว่า “ระบบค้นพบคลาสที่ซ่อนได้ครบ” จากผล batch run นี้

## 8. ข้อเสนอปรับปรุงรอบถัดไป

1. แยก objective ของ GA-2 เป็นสองขั้น: คัด candidate ที่ purity gain สูงก่อน แล้วจึง optimize coverage เพื่อไม่ให้กลุ่มใหญ่ชนะด้วยจำนวนสมาชิก
2. เพิ่ม penalty เมื่อ `cluster_purity <= pool_purity` โดยเฉพาะ Tired และ Hungry
3. ใช้ multi-cluster coverage รวมอย่างมีเงื่อนไข เพื่อให้คลิปหลาย sub-mode ของคลาสเดียวกันไม่ถูกทิ้งเพราะอยู่คนละกลุ่ม
4. calibrate threshold แยกตามคลาส/กลุ่มเสียง เพื่อลด Known FRR ของ Hungry ที่สูงถึง 18.89%
5. ประเมินด้วย external hold-out หรือ split ตามเด็ก/session ก่อนสรุปว่า discovery generalize ได้
6. ทำ ablation แยกผลของ 574 features, batch context, threshold และ HDBSCAN search ไม่เปลี่ยนหลายส่วนพร้อมกัน
7. รายงาน candidate ที่ไม่ผ่านแยกจาก qualifying discovery เสมอ เพื่อป้องกันการตีความ over-optimistic

## 9. ไฟล์หลักฐาน

- [ผลเปรียบเทียบรายรอบ](DUAL_GA_4_COMPARISON.csv)
- [รายละเอียดทุก cluster](DUAL_GA_4_CLUSTERS.csv)
- [ผล threshold](DUAL_GA_4_THRESHOLDS.csv)
- [ผล sensitivity ของ batch size](DUAL_GA_4_BATCH_SIZE.csv)
- [ผลรวมทุกเวอร์ชัน](RESULTS.md)
- [วิธีการ Dual GA 4.0](METHODS_DUAL_GA_4.md)
- [Methodology รวม](METHODOLOGY.md)
