# Policy Recommender — DSI490

เว็บแอป Streamlit สำหรับแนะนำกรมธรรม์ประกันรถยนต์ Top-3 ด้วย XGBClassifier จาก `Model_9_FE_FS_v3`

## โครงสร้างไฟล์

```
app.py                         เว็บแอป (4 หน้า)
train_export.py                เทรนโมเดลจาก CSV ดิบ และสร้างไฟล์ใน model/ และ data/
model/xgb_classifier_v3.joblib encoder + scaler + XGBClassifier (train 80:20)
data/dashboard.json            ตัวเลขสำหรับ dashboard
data/distributions.json        การกระจายของฟีเจอร์ตัวเลข
data/sample_customers.csv      ลูกค้าตัวอย่าง 200 ราย สำหรับทดลองหน้า CSV
requirements.txt
```

## รันบนเครื่อง

```bash
pip install -r requirements.txt
streamlit run app.py
```

แล้วเปิด http://localhost:8501

## Deploy ฟรีบน Streamlit Community Cloud

1. อัปโหลดโฟลเดอร์นี้ขึ้น GitHub repository (ไม่ต้องอัปโหลด CSV ดิบ)
2. ไปที่ https://share.streamlit.io แล้วเลือก "Create app"
3. เลือก repository, branch และไฟล์ `app.py` แล้วกด Deploy

## เทรนโมเดลใหม่

```bash
python train_export.py "A detailed dataset of motor insurance policies with coverage-specific financial information.csv"
```

สคริปต์จะทำ cleaning, split และสร้าง ratio features แบบเดียวกับ v3 แล้วเทรน XGBClassifier ทั้ง 70:30 และ 80:20
ผลที่ควรได้คือ NDCG@3 = 0.8198 / 0.8210 (ตรงกับโน้ตบุ๊ก) และจะบันทึกโมเดลชุด 80:20 ไว้ให้แอปใช้

หมายเหตุ: เวอร์ชัน `xgboost` และ `scikit-learn` ต้องตรงกับใน `requirements.txt` ถ้าต่างกัน อาจโหลดไฟล์ `.joblib` ไม่ได้ ให้รัน `train_export.py` ใหม่

## หน้า Individual Recommendation: SHAP และ Knowledge Graph

- **Why This Recommendation? (SHAP)** คำนวณด้วย TreeSHAP ที่มีใน XGBoost (`pred_contribs=True`) จาก XGBClassifier ตัวเดียวกับที่ใช้จัดอันดับ จึงไม่ต้องติดตั้งไลบรารีเพิ่ม ค่าเป็นผลต่อคะแนนดิบ (log-odds ก่อน softmax) ไม่ใช่ความน่าจะเป็น ฟีเจอร์ one-hot ถูกรวมกลับเป็นฟีเจอร์เดิม
- **Customer Knowledge Graph** ดัดแปลงจากหน้า Apps Script ของทีม (`gas/Index.html`) แสดง Customer → Profile / Vehicle → ค่าที่กรอก คลิกโหนดหรือเส้นเพื่อดูรายละเอียด สร้างจากข้อมูลที่กรอกครั้งนั้นเท่านั้น ไม่บันทึกเก็บ
- `age_driving_licence` ใช้ความหมาย "จำนวนปีที่ถือใบขับขี่" ตามที่ทีมตกลง
