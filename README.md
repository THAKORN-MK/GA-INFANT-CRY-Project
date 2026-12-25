# GA Open-Set InfantCry — บันทึกเริ่มงาน 15 ธันวาคม 2026

## วิธีการรวมของโครงการ

อ่าน [ระเบียบวิธีวิจัยฉบับที่ 2 พร้อมแผนภาพ Mermaid](reports/METHODOLOGY_V2.md) สำหรับ [ขั้นตอนที่รันจริง](reports/METHODOLOGY_V2.md#method) · [ประเมินผลรายขั้นและรายคลาส](reports/METHODOLOGY_V2.md#evaluation) · [ทบทวนข้อมูลรั่วไหลและการทำซ้ำ](reports/METHODOLOGY_V2.md#review)

อ่าน [Methodology รวม](reports/METHODOLOGY.md) สำหรับวิธีการทั้งหมด ตั้งแต่ LOCO/GA-1, การซ่อนคลาส, Dual GA 1.0–4.0, GA-2/HDBSCAN, ตัวชี้วัด, การรันบน GPU และข้อจำกัดของการตีความผล

อ่าน [ผลการทดลองรวม](reports/RESULTS.md) สำหรับผลเปรียบเทียบ LOCO, GA กับ Random Search, Dual GA 2.0–4.0 และผลแยกรายคลาส

อ่าน [รายงาน Dual GA 4.0 แบบละเอียด](reports/RESULTS_DUAL_GA_4_DETAILED.md) สำหรับการวิเคราะห์รายคลาส, batch เทียบ solo, target ที่ผ่าน/ไม่ผ่าน และข้อเสนอปรับปรุง

ดู [Workflow ระบบ](reports/WORKFLOW.md) สำหรับแผนภาพและขั้นตอนตั้งแต่ Audio Dataset ถึง GA-2/HDBSCAN และ human/external validation

ดู [Technical Handoff](reports/TECHNICAL_HANDOFF.md) สำหรับผลที่ freeze, หลักฐานการเทรน, ข้อมูลรายคลาส, runtime และรายการข้อมูลที่ยังต้องเติมในเปเปอร์

## Dual GA 4.0 — ฝึกใหม่และค้นหากลุ่มจาก Unknown Pool ใหม่

เปิดโฟลเดอร์ GA ใน VS Code ผ่าน WSL Ubuntu-22.04 แล้วกด **Ctrl+Shift+B** เลือกงาน **Dual GA 4.0 | LOCO training and discovery on GPU** ใช้ environment `~/.venvs/ga-openset-cry` เดิมและข้อมูล development เดิม ต้องมีผล 3.0 ระยะ 2 ตาม [ไฟล์ตั้งค่า](configs/dual_ga_4.json)

- [แผนการทดลอง](reports/METHODS_DUAL_GA_4.md) · [รายงานเทียบ 3.0 ระยะ 2](reports/RESULTS_DUAL_GA_4_DETAILED.md)
- ใช้ `python -B src/dual_ga_4.py` เพื่อตรวจข้อมูลอย่างเดียว งาน VS Code เพิ่ม `--execute` เพื่อรันเต็ม เมื่อเสร็จตรวจรอบที่มี `runs/*_dual4_*/complete.json` และ `results.csv` 10 แถว พร้อม `seeds.csv` 50 แถว
- `batch` ใช้บริบทจากเวกเตอร์ของคลิปที่นำมาประเมินพร้อมกัน ส่วน `solo` ตัดสิน Unknown ทีละคลิป ทั้งคู่จัดกลุ่มในแต่ละ pool หลังคัดกรอง ดูผลรายคลิปใน `<คลาสที่ซ่อน>/<วิธี>/predictions.csv`
- ตรวจโมเดลที่บันทึกเองในเครื่องด้วย `python -B src/verify_dual_ga_4.py <โฟลเดอร์ผลที่เชื่อถือได้>` สคริปต์ใช้ GPU โหลดโมเดลซ้ำผ่าน joblib

## Dual GA 3.0 ระยะที่ 2 — เลือกผู้สมัครด้วยชุดสุ่มแยกจากการตรวจผล

เปิดโฟลเดอร์ GA ผ่าน VS Code ใน WSL Ubuntu-22.04 เลือก **Tasks → Run Task → Dual GA 3.0 | Phase 2 - GA-2 and HDBSCAN on GPU** ใช้ environment เดิมและต้องมีผล 2.0 และ 3.0 ระยะแรกตรงตามไฟล์ตั้งค่า

- [สรุปสำหรับนำเสนอ](reports/BRIEF_DUAL_GA_3_PHASE2.md) · [รายงานเปรียบเทียบ](reports/RESULTS_DUAL_GA_3_PHASE2.md) · [วิธีและเกณฑ์](reports/METHODS_DUAL_GA_3_PHASE2.md)
- ตรวจข้อมูลอย่างเดียวด้วย `python -B src/dual_ga_3_phase2.py` งาน VS Code เพิ่ม `--execute` ใช้ cuML บน GPU และเก็บผลแยกใน `runs/*_dual3p2_*`
- ดูผลหลักที่ `comparison.csv` จำนวน 5 แถว และผลแยก 70 แถวที่ `results.csv` ตรวจผลหลังมี `complete.json` ด้วย `python -B src/verify_dual_ga_3_phase2.py <โฟลเดอร์ผล>` ใน WSL

## Dual GA 3.0 ระยะแรก — จัดกลุ่ม Unknown Pool เดิมทั้งห้ารอบ

เปิด `GA_OpenSet_InfantCry` ผ่าน VS Code ใน WSL Ubuntu-22.04 แล้วเลือก **Tasks → Run Task → Dual GA 3.0 | Phase 1 - GA-2 and HDBSCAN on GPU** ใช้ environment เดิม `~/.venvs/ga-openset-cry` และ `requirements-dual.txt` ต้องมีผลรอบ 2.0 ที่ระบุใน [config](configs/dual_ga_3.json) และไฟล์เสียง development เดิม

- [วิธีและเกณฑ์](reports/METHODS_DUAL_GA_3.md) · [ผลเทียบกับรุ่น 2.0](reports/RESULTS_DUAL_GA_3.md)
- ตรวจข้อมูลอย่างเดียวด้วย `python -B src/dual_ga_3.py` งาน VS Code เพิ่ม `--execute` เพื่อค้นหาฟีเจอร์และพารามิเตอร์ HDBSCAN บน pool เดิมโดยไม่ฝึก SVM อีก
- ดูรอบที่มี `runs/*_dual3_*/complete.json` และ `comparison.csv` ครบ 5 แถว ผลราย seed อยู่ใน `results.csv` พร้อมผลร่วม รวม 30 แถว และตรวจการจัดกลุ่มรายคลิปใน `memberships.csv` ของแต่ละรอบ

## Dual GA 2.0 — หมุนซ่อนทีละคลาสและตรวจกลุ่มที่ค้นพบ

เปิดโฟลเดอร์ `GA_OpenSet_InfantCry` ใน VS Code ผ่าน WSL Ubuntu-22.04 แล้วเลือก **Tasks → Run Task → Dual GA 2.0 | LOCO and discovery on GPU** ใช้ environment GA เดิมและ `requirements-dual.txt` งานนี้ใช้เสียงร้อง development เท่านั้น ไม่ต้องเรียกโมเดล Stage 1 หรือเปิดโฟลเดอร์ test

- [วิธีแบ่งชุดและเกณฑ์ค้นพบ](reports/METHODS_DUAL_GA_2.md) · [ผลครบ 5 คลาส](reports/RESULTS_DUAL_GA_2.md)
- ตรวจข้อมูลก่อนฝึกด้วย `python -B src/dual_ga_2.py` หากส่ง `--execute` จะฝึกและบันทึกผลรอบใหม่ใน `runs/*_dual2_*`
- ใช้รอบที่มี `complete.json` และ `results.csv` ครบ 5 แถว แต่ละโฟลเดอร์คลาสเก็บโมเดลสี่คลาส, `predictions.csv` รายคลิป, `discovery.json` ก่อนเทียบป้าย และ `evaluation.json` หลังเทียบป้าย
- การทำนาย WAV ชุดใหม่ด้วยโมเดลครบ 5 คลาสเป็นงานของ Dual GA 1.0 แยกจากการทดลองซ่อนคลาสนี้

## Dual GA 1.0 สำหรับ 5 คลาสและกลุ่มที่ระบบปฏิเสธ

เปิดโฟลเดอร์ GA ใน VS Code ผ่าน WSL Ubuntu-22.04 ใช้ environment เดิม `~/.venvs/ga-openset-cry` และติดตั้ง `python -m pip install -r requirements-dual.txt` ครั้งแรก เลือก **Tasks: Run Task** ใน Command Palette แล้วเลือก **Dual GA 1.0 | Train and cluster on GPU** ต้องใช้ผลทำนาย Stage 1 เดิมในโฟลเดอร์พี่น้อง `Models_dbl/binary` ดู [วิธีทดลองและผัง](reports/METHODS_DUAL_GA.md) และ [รายงานผล](reports/RESULTS_DUAL_GA.md)

ตรวจความตรงกันของข้อมูลโดยไม่ฝึกด้วย `python -B src/dual_ga.py` ใช้ผลจากโฟลเดอร์ `runs/*_dual_*` ที่มี `complete.json` เท่านั้น การตรวจการติดตั้งรวม GPU ใช้ `GA_TEST_GPU=1 python -B -m unittest discover -s tests -v`

### ทำนายไฟล์ WAV ชุดใหม่ในเครื่อง

ใช้ `python -B src/predict_dual.py <โฟลเดอร์ผล-dual-ที่เชื่อถือได้> <โฟลเดอร์-WAV> --fold 1` จาก WSL ใน environment ของ GA ระบุโฟลเดอร์ที่มีไฟล์ WAV โดยตรงและไม่มีไฟล์ซ้ำ สคริปต์เรียกโมเดล Stage 1 เดิมและตัวปรับสเกลผ่าน `~/.venvs/audio-ml-gpu/bin/python` ของ CryInsight เปลี่ยนตำแหน่งด้วย `--tf-python` ได้ ส่วนนี้ใช้โค้ด `cryinsight` ในโปรเจกต์แม่แบบอ่านอย่างเดียว

สคริปต์ใช้ SVM ของ fold ที่ระบุและเกณฑ์ประจำโมเดล ค่าเริ่มต้นใช้ fold 1 โดยไม่ได้เลือกจากคะแนน สร้าง `runs/batch_*` แยกทุกครั้ง และจัดกลุ่มเฉพาะคลิปที่ถูกปฏิเสธในชุดนั้นเมื่อมีอย่างน้อย 24 คลิป หมายเลขกลุ่มไม่เชื่อมกันข้ามชุด การใช้งานนี้เป็นต้นแบบงานวิจัย

## เทรน LOCO-2.1 ด้วย GPU ใน VS Code

เปิดโฟลเดอร์ `GA_OpenSet_InfantCry` โดยตรงใน VS Code ผ่าน WSL Ubuntu-22.04 หรือ Windows แล้วเลือก **Tasks: Run Task** ใน Command Palette ตามด้วย **GA LOCO-2.1 | Train on GPU** หน้าต่าง Terminal จะแสดงชื่อ GPU ความคืบหน้าและโฟลเดอร์ผลรอบใหม่ งานนี้ใช้ Python ใน WSL โดยตรง แม้ตัวแก้ไขจะเลือก interpreter อื่น ปุ่ม Run Python File ที่ไม่ส่ง `--execute` จะตรวจข้อมูลอย่างเดียว

อ่าน [ผลเปรียบเทียบ GA และ Random Search](reports/RESULTS_GA_LOCO.md) และ [แผน LOCO-2.1](reports/METHODS_LOCO_2_1.md) งานใหม่ส่ง `--protocol 2.1` ถ้าต้องการทำซ้ำรุ่นเดิม เลือก **Tasks → Run Task → GA LOCO-2.0 | Train on GPU** ใน Command Palette การเรียกสคริปต์โดยไม่ระบุรุ่นยังคงใช้ 2.0

ตั้งค่าเฉพาะครั้งแรกใน WSL ด้วย Python 3.10 จากโฟลเดอร์ GA

```bash
python3.10 -m venv ~/.venvs/ga-openset-cry
source ~/.venvs/ga-openset-cry/bin/activate
python -m pip install -U pip
python -m pip install -r requirements-gpu.txt
GA_TEST_GPU=1 python -B -m unittest discover -s tests -v
```

งานนี้ใช้ cuML สำหรับ SVM ทุกตัวและหยุดถ้าใช้ GPU ไม่ได้ ส่วนการสกัดเสียง StandardScaler การสร้าง mask และการคำนวณตัวชี้วัดทำบน CPU รายละเอียดอยู่ใน [วิธีทดลอง LOCO-2.0](reports/METHODS_LOCO_2.md) ตรวจชื่อการ์ดใน `environment.json` และใช้ผลเมื่อมี `complete.json` พร้อม 15 แถวใน `results.csv` เท่านั้น

## ข้อมูลและคำสั่งเดิมของ LOCO-1.0 (CPU)
คำถาม: การคัด feature ด้วย GA ช่วยให้ SVM ปฏิเสธเสียงร้องที่ไม่เคยเรียน โดยยังจำแนก 4 คลาสที่รู้จักได้หรือไม่? ไม่รับประกันว่าดีกว่าเดิม ใช้เฉพาะเสียงร้อง Stage 2 ไม่ประเมิน Stage 1 หรือระบบสองระยะ ไม่ค้นหาคลาสที่ 6

**อ่านก่อน:** [วิธีทดลองและข้อจำกัด](reports/METHODS.md) · [บันทึกการเปลี่ยนแปลง](reports/CHANGELOG.md) · [จำนวนข้อมูลจากการตรวจ](manifests/LOCO-1.0/audit.json) · [ตารางสำหรับรายงาน](reports/REPORT_TEMPLATE.md)

การทดลอง LOCO ไม่ import โค้ดของงานเดิม ใช้เสียงจาก data_set_dbl_split/train แบบอ่านอย่างเดียว ไม่อ่านเสียงจากโฟลเดอร์ test และไม่แก้ไฟล์เสียง รายชื่อที่มาจาก Models_dbl/Main/runs/20260821T164332Z_490383ff/fold_assignments.csv ถูกเก็บสำเนาตรงตามไบต์ไว้ที่ manifests/source_fold_assignments.csv และตรวจ hash ก่อนใช้ จึงไม่ต้องเปิดโฟลเดอร์โมเดลเดิมเวลารัน LOCO

## คำสั่ง WSL จากโฟลเดอร์โครงการ
```bash
cd "/mnt/d/INFANT CRY/GA_OpenSet_InfantCry"
python3.10 -m venv ~/.venvs/ga-openset-cry-cpu
source ~/.venvs/ga-openset-cry-cpu/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B src/experiment.py
```
คำสั่งสุดท้ายตรวจ hash, split และ config เท่านั้น คำสั่งสร้าง manifest คือ `python -B src/protocol.py --save` ซึ่งได้ทำแล้ว **ไม่ต้องทำซ้ำ** และจะปฏิเสธหากปลายทางมีอยู่แล้ว

**เฉพาะเมื่อผู้วิจัยพร้อมเริ่มฝึกเอง** ใช้ `python -B src/experiment.py --execute` (CPU) จะสร้าง runs/<เวลา UTC>_<รหัสสุ่ม>/ เสมอ ถ้าไม่มี complete.json ให้ถือว่ารันไม่ครบ ห้ามนำมารายงานเป็นผลสมบูรณ์

แต่ละ run เก็บ snapshot โค้ด โปรโตคอล รายชื่อคลิป/กลุ่ม/บทบาท dependency เวอร์ชันจริง โมเดลพร้อม scaler รายชื่อ feature ตามลำดับ เกณฑ์ปฏิเสธ คะแนนรายคลิป fitness และ mask ที่ลองทุกรุ่น รวมทั้งผล 5 รอบ ก่อน reuse โมเดลต้องเลือก feature ตาม features.json และใช้ threshold ของวิธีและรอบนั้นจาก metrics.json ข้อมูลในโครงการอื่นและ run เก่าไม่ถูกเขียนทับ
