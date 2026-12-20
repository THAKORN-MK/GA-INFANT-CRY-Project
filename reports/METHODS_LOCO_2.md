# LOCO-2.0: GA และ Random Search สำหรับ open-set

ใช้ข้อมูล development ตามแผนเดิม ไม่ใช้ test set และไม่เปลี่ยนผลหรือไฟล์ LOCO-1.0

## ข้อมูลและคำถาม

ใช้ 1,045 คลิป Stage 2 development และ assignments ของ LOCO-1.0 โดยตรวจ hash ไฟล์และ manifest ก่อนรัน กลุ่มเป็น exact-file SHA-256 ไม่ใช่ ID เด็ก ผลจึงอธิบายการแยกประเภทเสียงในชุดข้อมูลนี้ ไม่ยืนยันผลกับเด็กหรือ session ใหม่

หมุนซ่อน 1 คลาสจาก 5 คลาสเป็น unknown จริงในรอบนั้น อีก 4 คลาสเป็น known: fold 1–3 สำหรับค้นหาและฝึก, fold 4 สำหรับตั้ง threshold, fold 5 วัด known; คลาสที่ซ่อนทั้งหมดใช้วัด unknown ผล 5 รอบไม่ใช่ 5 กลุ่มคนอิสระ Unknown เป็นคลาสเดิมที่จงใจซ่อน ไม่ใช่การยืนยันสาเหตุใหม่หรือ external validation

## Fitness ภายในชุดค้นหา

เฉพาะ fold 1–3 ของ 4 known หมุนซ่อน known 1 คลาสเป็น simulated unknown รวม 4 คลาส × 3 validation folds = 12 เงื่อนไข แต่ละเงื่อนไขใช้ fold หนึ่งฝึก 3 known, fold ถัดไปตั้ง threshold จาก 3 known และ fold ที่เหลือประเมิน 3 known กับ simulated unknown โดยไม่ใช้ outer hidden หรือ fold 4–5 เลือก mask

แต่ละเงื่อนไขตั้ง threshold ที่ 5th percentile ของ max one-vs-rest decision score ใน calibration แบบเดียวกับ outer protocol คำนวณ fitness = 0.4 × known Macro-F1 + 0.3 × simulated unknown recall + 0.3 × known acceptance แล้วเฉลี่ย 12 เงื่อนไข น้ำหนักเป็นค่าที่กำหนดก่อนทดลอง ไม่ใช่ค่าที่พิสูจน์ว่าดีที่สุด known ที่ถูกปฏิเสธนับเป็นพลาดใน Macro-F1 และ acceptance เพื่อไม่ให้การปฏิเสธทุกตัวชนะได้ง่าย

## แขนเปรียบเทียบ

ทุกแขนใช้ 392 features, StandardScaler เฉพาะ train และ one-vs-rest RBF-SVM ค่า C=1, gamma=scale; All ใช้ครบ ส่วน GA และ Random Search เลือก mask จาก fitness เดียวกันและแต่ละวิธีประเมิน 60 mask ไม่ซ้ำต่อ outer class GA ใช้ประชากร 12, elite 4, เก็บตัวดีที่สุดและ crossover/mutation ส่วน random สุ่มเปิดแต่ละบิตด้วยความน่าจะเป็น 0.5 ใช้ seed แยกกัน ค่าที่เท่ากันเลือกมิติน้อยกว่า การใช้งบเท่ากันหมายถึงจำนวน mask ไม่ซ้ำ ไม่รับประกันเวลาเท่ากัน ควรใช้หลาย seed ถ้าต้องการความมั่นใจในความแปรปรวนของการค้นหา

แต่ละวิธีฝึกใหม่ด้วย known fold 1–3 ตั้ง threshold รวมจาก known fold 4 แล้วประเมิน outer known fold 5 และ outer unknown โดยบันทึก known Macro-F1, unknown recall, known false rejection, unknown AUROC, feature reduction, predictions และ per_class.csv อัตราปฏิเสธของ known แยกคลาส Threshold ไม่ใช่ probability และ 95% acceptance เป็นเป้าหมายเฉพาะ calibration ไม่รับประกันผล evaluation การตั้ง threshold แยกคลาสไม่รวมอยู่ใน protocol นี้

## การตรวจและการรัน

`python -B src/experiment_loco_2.py` ตรวจไฟล์ แผน และ inner roles โดยไม่สกัดหรือฝึก ใช้ `--check-features` เพื่อสกัดครบทุกคลิปและตรวจ finite โดยไม่ fit โมเดล เริ่มฝึกจริงด้วยงาน GPU ของ VS Code ที่ส่ง `--execute` และสร้าง run แยก ต้องมี `complete.json` และ 15 แถวใน results.csv จึงถือว่ารันถึงท้าย

ใช้ cuML SVC แบบ binary บน GPU ทีละคลาสสำหรับ one-vs-rest ทั้งตอนค้นหาและประเมินรอบนอก ใช้ float64 หลัง StandardScaler และเรียงคอลัมน์คะแนนตาม `classes_` ตัวแก้ปัญหาของ cuML อาจให้คะแนนและ mask ต่างจาก scikit-learn แม้ใช้ค่า C, gamma, seed และข้อมูลเดิม บันทึก backend และอุปกรณ์ใน `environment.json` จำนวน binary fits ตาม config ปัจจุบันเท่ากับ 5 × (2 × 60 × 12 × 3 + 3 × 4) = 21,660

เมื่อโหลด `scaler_svm.joblib` ให้ใช้ environment GPU เดิมและเพิ่ม `src` หรือ snapshot ของ run ใน Python path เพื่อให้พบ `gpu_svm` ใช้ feature ตามลำดับใน `features.json` แล้วเทียบค่าสูงสุดจาก `decision_function` กับ threshold ใน `metrics.json` ของโมเดลนั้น เมื่อต่ำกว่า threshold ให้ตอบ Unknown ส่วน `predict` ให้เฉพาะคลาสที่รู้จัก
