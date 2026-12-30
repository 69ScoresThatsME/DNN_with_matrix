# DNN with Matrix (Sequential Neural Network from Scratch)

> **หมายเหตุ:**
> - เนื้อหาและโครงสร้างของ `README.md` ฉบับนี้เรียบเรียงและจัดคำให้อ่านง่ายโดยใช้ AI ช่วยขัดเกลาภาษา จากแนวคิด โค้ด และบันทึกการทดสูตรคณิตศาสตร์ของผู้พัฒนาเองทั้งหมด
> - **โค้ดทั้งหมดใน `custom_lib/` เขียนด้วยตัวเองทั้งหมดโดยไม่มีการใช้ AI เขียนหรือสร้างโค้ดจาก prompt** มีเพียงการใช้ AI ในการปรึกษาแผนการเรียนรู้และวิธีทำความเข้าใจแนวคิดทางคณิตศาสตร์เท่านั้น

โปรเจกต์นี้สร้างขึ้นเพื่อศึกษาและทำความเข้าใจการทำงานของ **Sequential Neural Network** ตั้งแต่พื้นฐาน (from scratch) โดยใช้ความรู้ด้าน **Linear Algebra**, **Multivariable Calculus** และ **Matrix Calculus** ร่วมกับการประมวลผลบน GPU ด้วย **CuPy** ครอบคลุมตั้งแต่การคูณเมทริกซ์, Backpropagation, Optimizers (`SGD + Momentum/EMA`, `RMSprop`, `Adam`, `AdamW`), Regularization (`L1`, `L2`, `Dropout`) ไปจนถึงการเตรียมต่อยอดสู่ **DQN**

---

## ที่มาและแรงบันดาลใจ

ก่อนหน้านี้ผมเคยทดลองสร้าง Neural Network ด้วยแนวคิด OOP แบบ **1 Perceptron ต่อ 1 Class** และคำนวณผ่าน **NumPy** (สามารถดูได้จากโปรเจกต์ก่อนหน้า: [MachineLearning-from-scratch-until-it-able-to-do-DQN](https://github.com/69ScoresThatsME/MachineLearning-from-scratch-until-it-able-to-do-DQN)) ซึ่งช่วยให้เห็นภาพการทำงานระดับโหนดได้ดี แต่มีข้อจำกัดด้านความเร็วและการประมวลผลที่ค่อนข้างช้าเมื่อโครงข่ายมีขนาดใหญ่ขึ้น

หลังจากที่ได้ศึกษา **Linear Algebra** เพิ่มเติม ผมจึงกลับมาออกแบบและพัฒนาใหม่โดยเปลี่ยนจากการคำนวณทีละโหนด มาเป็นการคูณเมทริกซ์ (Matrix Operations) ทั้งหมด และเปลี่ยนมาใช้ **CuPy** แทน NumPy ทำให้โครงข่ายทำงานได้มีประสิทธิภาพและรวดเร็วขึ้นอย่างชัดเจน รวมถึงขยายความเข้าใจให้ครอบคลุมองค์ประกอบสำคัญของ Deep Learning สมัยใหม่ครบถ้วนยิ่งขึ้น

---

## สิ่งที่ได้เรียนรู้จากโปรเจกต์นี้

1. **Linear Algebra & Matrix Operations พร้อมระบบ Auto `input_dim`**
   - แปลงการคำนวณ Forward Pass ของทั้ง Layer ให้อยู่ในรูปสมการเมทริกซ์ $Z = XW + b$ และ $A = f(Z)$ พร้อมกำหนดน้ำหนักเริ่มต้นแยกตามชนิดของ Activation (He Initialization $\sqrt{2 / n_{\text{in}}}$ สำหรับ `ReLU`/`LeakyReLU` และ $\sqrt{1 / n_{\text{in}}}$ สำหรับ `Sigmoid`/`Softmax`/`Tanh`/`Linear`)
   - พัฒนาระบบให้แต่ละชั้นของโมเดลส่งต่อขนาดมิติ **`output_dim → input_dim` ให้อัตโนมัติ** (จากเดิมตอนเริ่มต้นทำที่ต้องคำนวณและกรอก `input_dim` ด้วยมือทีละชั้น) พร้อมรองรับ `strict_dim` สำหรับชั้นแรกเมื่อต้องการสร้างน้ำหนักไว้ล่วงหน้าก่อน `fit()`

2. **Multivariable Chain Rule, Matrix Backpropagation และการพิสูจน์อนุพันธ์ด้วยตัวเอง**
   - เข้าใจหลักการของ **Chain Rule แบบหลายตัวแปร** และ **Chain Rule บนเมทริกซ์** ในการส่ง Gradient ย้อนกลับจาก Output Layer ผ่านทีละ Layer เพื่อคำนวณ $\frac{\partial L}{\partial W}$ และ $\frac{\partial L}{\partial b}$
   - ฝึกวิเคราะห์และพิสูจน์อนุพันธ์ของ **Activation Functions** (`Sigmoid`, `Tanh`, `Softmax` โดยไล่แก้จาก Chain Rule แยกกรณี $i = k$ และ $i \neq k$ แล้วจัดรูปด้วย Dot Product) และ **Loss Functions** (`MSE`, `MAE`, `BCE`, `CCE`) ก่อนนำไปเขียนเป็นโค้ดจริง
   - เข้าใจชัดเจนว่าทำไมขาไป (`forward`) ของ Loss Function จึงคืนค่าเป็นสเกลาร์ (`float`) แต่ขากลับ (`backward`) จึงต้องคืนค่าเป็นเมทริกซ์ (`matrix`) รวมถึงการจัดการเสถียรภาพทางตัวเลขด้วยการ clip ค่าความน่าจะเป็นที่ `Sigmoid` และ `Softmax` เพื่อป้องกัน $\log(0)$

3. **เข้าใจกลไกเบื้องหลังของ Optimizers (`SGD + Momentum / EMA`, `RMSprop`, `Adam`, `AdamW`)**
   - ทำความเข้าใจ **`Adam`** และ **`AdamW`** อย่างลึกซึ้งผ่านการลงมือสร้างองค์ประกอบย่อยทีละตัวด้วยตัวเอง ตั้งแต่ **`SGD` + Momentum**, **EMA (Exponential Moving Average)**, **`RMSprop`** ไปจนถึงการประกอบร่างเป็น **`Adam`** และเพิ่ม Decoupled Weight Decay เป็น **`AdamW`**
   - เห็นภาพชัดว่าไส้ในของ **Adam** คือการนำ **`Momentum (EMA) + RMSprop`** มารวมกัน แล้วเสริม **Bias Correction** ($\hat{m}_t, \hat{v}_t$) เพื่อปรับค่าในช่วง step แรกๆ ให้พุ่งเร็วขึ้น กลบข้อเสียของ Momentum/EMA และ RMSprop ที่ช่วงเริ่มต้นค่าสะสมเริ่มจากศูนย์ทำให้ก้าวแรกๆ เคลื่อนที่ช้า

4. **หลักการของ Penalty (`L1`, `L2`) และ `Dropout` เพื่อลด Overfitting**
   - เข้าใจว่าทำไม **Regularization Penalty** จึงจำเป็นในการควบคุมขนาดของ Weight เพื่อลดปัญหา **Overfitting** โดยลงมือเขียนครบทั้งสองฝั่ง:
     - **Forward Penalty Loss:** คำนวณค่า Penalty ของแต่ละ `Dense` ($l_1 \sum |W| + \frac{1}{2} l_2 \sum W^2$) ผ่าน `penalty()` แล้วนำไปรวมใน Loss ที่แสดงผลระหว่างเทรน
     - **Backward Penalty Loss:** นำอนุพันธ์ของ Penalty ($l_1 \cdot \text{sign}(W) + l_2 W$) บวกเข้าไปใน Gradient ตอนอัปเดตพารามิเตอร์ใน Optimizer
   - จากการศึกษาแนวทางลด Overfitting จึงตัดสินใจเพิ่มชั้น **`Dropout`** (Inverted Dropout) เข้ามาด้วย โดยสุ่มปิดสัญญาณและสเกลค่ากลับด้วย $1 / p$ เฉพาะตอนเทรน (`training=True`) และปล่อยผ่านตรงตอนทำนาย (`training=False`)

5. **การจัดการ Batch, Model Utilities และ CuPy บน GPU**
   - ออกแบบ Mini-Batch Training ใน `fit()` ตั้งแต่การสุ่มเรียงข้อมูลในแต่ละ Epoch (`cp.random.permutation`), การตัดแบ่ง Batch, การคำนวณ Loss เฉลี่ยรวม Penalty ไปจนถึงการจัดการมิติใน `Dense.backward()`
   - เพิ่มเครื่องมือจัดการโมเดลอย่าง `copy()` (สำหรับคัดลอกโมเดลด้วยน้ำหนักเริ่มต้นชุดเดียวกันเพื่อเปรียบเทียบการทดลองอย่างยุติธรรม) รวมถึง `save()` และ `load()` ด้วย `joblib` / `pickle` พร้อมประมวลผลเมทริกซ์บน GPU ด้วย `cupy`

---

## โครงสร้างไฟล์ของโปรเจกต์ (Project Structure)

```text
DNN_with_matrix/
├── custom_lib/
│   ├── activation_func.py   # Activation functions (Relu, LeakyRelu, Linear, Sigmoid, Tanh, Softmax)
│   ├── layer.py             # Layer base class, Dense (Auto input_dim, He/Xavier Init, L1/L2 penalty), Dropout
│   ├── loss_func.py         # Loss functions (Mse_loss, Mae_loss, Bce_loss, Cce_loss)
│   ├── model.py             # Sequential Model (insert_Layer, compile, fit, predict, penalty, copy, save, load)
│   └── optimizer.py         # Optimizers (Sgd + Momentum/EMA, Rmsprop, Adam, AdamW via weight_decay=True)
├── custom_game/
│   └── to_point.py          # สภาพแวดล้อมเกม 3D (WIP) สำหรับเตรียมต่อยอดพัฒนา DQN
├── docs/
│   ├── notes/               # ภาพบันทึกการทดและพิสูจน์สูตรคณิตศาสตร์ด้วยลายมือ
│   │   ├── matrix_forward_backprop.png
│   │   ├── activation_derivatives.jpg
│   │   └── loss_derivatives.png
│   └── results/             # ภาพและ GIF แสดงผลการทดลองเทรน XOR ทั้ง 4 Loss (1,000 โมเดลต่อ Loss)
│       ├── xor_4_losses.png
│       └── xor_4_losses_race.gif
├── xor_Adam_vs_AdamW.py     # สคริปต์ทดลองเปรียบเทียบ Adam vs AdamW บน XOR (1,000 โมเดล)
└── README.md
```

### ความสามารถที่รองรับในปัจจุบัน

| หมวดหมู่ | คลาส / ฟีเจอร์ที่รองรับ |
| :--- | :--- |
| **Layers** | `Dense` (Auto `input_dim`, เปิด/ปิด `bias`, ระบุ `activation`, รองรับ `l1`/`l2` และ `penalty()`), `Dropout` (Inverted Dropout) |
| **Activation Functions** | `Relu`, `LeakyRelu`, `Linear`, `Sigmoid` (with clip), `Tanh`, `Softmax` (with floor + re-normalize) |
| **Loss Functions** | `Mse_loss`, `Mae_loss`, `Bce_loss`, `Cce_loss` |
| **Optimizers** | `Sgd` (รองรับ Momentum & EMA), `Rmsprop`, `Adam` (รองรับโหมด `AdamW` ผ่าน `weight_decay=True, lamda=...`) |
| **Model** | `Model` (Sequential: `insert_Layer` พร้อม Auto `input_dim`/`strict_dim`, Mini-Batch `fit()` รวม Penalty Loss, `predict()`, `copy()`, `save()`/`load()` ด้วย `joblib` หรือ `pickle`) |

---

## บันทึกการทดและพิสูจน์สูตรคณิตศาสตร์ (Handwritten Notes)

ภาพด้านล่างคือบันทึกการทดสูตรด้วยตัวเองระหว่างการศึกษาและออกแบบโค้ดในโปรเจกต์นี้

### 1. Matrix Forward Pass & Backpropagation Chain Rule
แสดงมิติของเมทริกซ์ใน Forward Pass ($X \cdot W + b = Z$) และการไล่ Chain Rule ย้อนกลับข้าม Layer

![Matrix Forward Pass and Backpropagation Chain Rule](docs/notes/matrix_forward_backprop.png)

### 2. การหาอนุพันธ์ของ Activation Functions (`Sigmoid`, `Tanh`, `Softmax`)
แสดงการหาอนุพันธ์ของ `Sigmoid`, `Tanh` และการแก้สูตร `Softmax` โดยใช้วิธีไล่ Chain Rule แบบปกติแยกกรณี $i = k$ และ $i \neq k$ แล้วจัดรูปด้วย Dot Product จนได้ $\frac{\partial L}{\partial z_i} = a_i (g_i - g \cdot a)$ เพราะมองภาพและทำความเข้าใจได้ง่ายกว่า

> **หมายเหตุ:** ที่ไม่ได้ทด `ReLU`, `LeakyReLU` และ `Linear` ลงในกระดาษ เนื่องจากเป็นฟังก์ชันที่สามารถคิดอนุพันธ์ในใจได้โดยไม่ต้องทด

![Activation Function Derivatives](docs/notes/activation_derivatives.jpg)

### 3. การหาอนุพันธ์ของ Loss Functions (`CCE`, `BCE`, `MSE`, `MAE`)
แสดงการหาอนุพันธ์ $\frac{\partial L}{\partial a}$ ของ Loss Function แต่ละตัวเพื่อใช้เป็นจุดเริ่มต้นในการส่ง Gradient ย้อนกลับ

> **หมายเหตุ:** จากการทดสูตรในส่วนนี้ทำให้เข้าใจชัดเจนว่าทำไมขาไป (`forward`) จึงคืนค่าเป็นเลขตัวเดียว (`float`) เพื่อบอกภาพรวมความคลาดเคลื่อนทั้งหมด แต่ขากลับ (`backward`) จึงต้องคืนค่าเป็นเมทริกซ์ (`matrix`) ที่มีขนาดเท่ากับผลทำนาย เพราะต้องเก็บอนุพันธ์ย่อย $\frac{\partial L}{\partial a_{ij}}$ ของทุกตำแหน่งสำหรับส่งย้อนกลับไปอัปเดตพารามิเตอร์ในแต่ละ Layer

![Loss Function Derivatives](docs/notes/loss_derivatives.png)

---

## ผลการทดลองกับ XOR (ทดสอบครบทั้ง 4 Loss Functions — เฉลี่ยจาก 1,000 โมเดล)

การทดลองนี้ทดสอบ `custom_lib/` ครบทั้ง 4 Loss Functions ด้วย Optimizer **`Adam(lr=0.01)`** โดยรันทั้งหมด **1,000 โมเดลต่อ Loss** จากน้ำหนักเริ่มต้นชุดเดียวกัน (ใช้ `strict_dim=(4, 2)` ร่วมกับ `model.copy()`) แล้วนำค่า Loss มาหา**ค่าเฉลี่ย (Mean Loss) และส่วนเบี่ยงเบนมาตรฐาน (± SD)** เพื่อเปรียบเทียบความเร็วและเสถียรภาพในการลู่เข้าของแต่ละ Loss Function อย่างยุติธรรม

### พารามิเตอร์และการตั้งค่าที่ใช้ในการทดลอง
- **Dataset:** `XOR` จำนวน 4 ตัวอย่าง — `X = [[0, 0], [1, 0], [0, 1], [1, 1]]`
- **จำนวนโมเดลที่รันเฉลี่ย:** **1,000 โมเดล** ต่อ Loss Function (แชร์ชุดน้ำหนักเริ่มต้นชุดเดียวกัน)
- **Label (`y`):**
  - แบบปกติ (ใช้กับ `MSE`, `MAE`, `BCE`): `[[0], [1], [1], [0]]` (shape `(4, 1)`)
  - แบบ One-Hot (ใช้กับ `CCE`): `[[1, 0], [0, 1], [0, 1], [1, 0]]` (shape `(4, 2)`)
- **โครงสร้างโมเดล (ต่อมิติอัตโนมัติ + แชร์น้ำหนักเริ่มต้นด้วย `model.copy()`):**
  - Hidden Layer: `Dense(layer=16, bias=True, activation=Relu())` (สร้างด้วย `strict_dim=(4, 2)` และแชร์น้ำหนักเริ่มต้นเดียวกันทุกโมเดลทั้ง 4 Loss)
  - Output Layer:
    - สำหรับ `MSE`, `MAE`, `BCE`: `Dense(layer=1, bias=True, activation=Sigmoid())` (แชร์น้ำหนักเริ่มต้นเดียวกันทั้ง 3 Loss)
    - สำหรับ `CCE`: `Dense(layer=2, bias=True, activation=Softmax())`
- **Compile & Fit Parameters:**
  - `optimizer = Adam(lr=0.01)`
  - `loss = Mse_loss() / Mae_loss() / Bce_loss() / Cce_loss()`
  - `batch_size = 4`, `epochs = 500`, `seed = 42`

### สรุปผลลัพธ์เฉลี่ยจาก 1,000 โมเดล หลังเทรนครบ 500 Epochs

| Loss Function | Output Layer | Label Format | Start Mean Loss | Final Mean Loss (± SD) | Solved 4/4 | Mean Prediction (`[0,0], [1,0], [0,1], [1,1]`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`Mse_loss`** | `Sigmoid` (1) | ปกติ `[0, 1, 1, 0]` | `0.2734` | **`0.0010`** (± `0.0008`) | **`1,000 / 1,000`** | `[0.0457, 0.9816, 0.9816, 0.0172]` |
| **`Mae_loss`** | `Sigmoid` (1) | ปกติ `[0, 1, 1, 0]` | `0.5006` | **`0.0860`** (± `0.1183`) | `675 / 1,000` | `[0.0164, 0.9542, 0.9531, 0.2348]` |
| **`Bce_loss`** | `Sigmoid` (1) | ปกติ `[0, 1, 1, 0]` | `0.7526` | **`0.0066`** (± `0.0055`) | **`1,000 / 1,000`** | `[0.0191, 0.9977, 0.9976, 0.0021]` |
| **`Cce_loss`** | `Softmax` (2) | One-Hot | `0.7964` | **`0.0032`** (± `0.0111`) | **`999 / 1,000`** | `[[0.9917, 0.0083], [0.0017, 0.9983], [0.0013, 0.9987], [0.9989, 0.0011]]` |

### 4. กราฟเปรียบเทียบค่าเฉลี่ย Loss ทั้ง 4 แบบ จาก 1,000 โมเดล (Static)

![XOR 4 Loss Functions Comparison](docs/results/xor_4_losses.png)

### 5. แอนิเมชันแข่งลด Loss เฉลี่ยจาก 1,000 โมเดล ในกราฟเดียว (Race Tracking GIF)
แสดงการลดลงของค่าเฉลี่ย Loss ทั้ง 4 แบบ (จาก 1,000 โมเดล ด้วย `Adam`) ในกราฟเดียว พร้อมซูมและติดตามแกน X/Y แบบ Real-time และ Photo-Finish Zoom ช่วงท้าย เพื่อดูว่า Loss ตัวไหนลู่เข้าได้ต่ำสุดในแต่ละช่วง Epoch

![XOR 4 Loss Functions Race Tracking GIF](docs/results/xor_4_losses_race.gif)

---

## Roadmap (แผนการพัฒนาและการปรับปรุง)

- [x] อัปเกรด `Sgd` ให้รองรับ **Momentum** และ **EMA**
- [x] เพิ่ม Optimizer: **`Rmsprop`**
- [x] เพิ่ม Optimizer: **`Adam`** (Momentum-EMA + RMSprop + Bias Correction)
- [x] เพิ่ม Optimizer: **`AdamW`** (Decoupled Weight Decay ผ่าน `Adam(weight_decay=True)`)
- [x] เพิ่ม Regularization: **`L1` / `L2`** (ทั้ง Forward Penalty Loss และ Backward Penalty Gradient)
- [x] เพิ่ม Regularization Layer: **`Dropout`** (Inverted Dropout พร้อมแยกลอจิก `training=True/False`)
- [x] พัฒนาระบบ **Auto `output_dim → input_dim`** ให้แต่ละชั้นของโมเดลต่อมิติกันอัตโนมัติ (พร้อม `strict_dim` สำหรับชั้นแรก)
- [x] เพิ่ม Model Utilities: **`copy()`**, **`save()` / `load()`** (`joblib` / `pickle`) และปรับเสถียรภาพการ clip ใน `Sigmoid` / `Softmax`
- [ ] พัฒนาสภาพแวดล้อมเกม 3D (`custom_game/to_point.py`) ให้ครบวงจรและต่อยอดไปจนถึง **`DQN` (Deep Q-Network)**

---

## สเปกเครื่องและสภาพแวดล้อมที่ใช้พัฒนา (Hardware & Environment)

| รายการ | รายละเอียด |
| :--- | :--- |
| **OS** | Windows 11 Home (รันโค้ดผ่าน WSL + Conda) |
| **CPU** | Intel Core i5-14600K |
| **GPU** | NVIDIA GeForce GTX 1080 Ti (11 GB VRAM) |
| **RAM** | 32 GB |
| **Python / CuPy** | Python 3.11.15, CuPy 14.3.0 (CUDA 12.9) |

---

## ตัวอย่างการใช้งาน (Quick Start)

### สิ่งที่ต้องติดตั้ง
- Python 3.11+
- [CuPy](https://cupy.dev/) (เลือกเวอร์ชันที่ตรงกับ CUDA ในเครื่อง เช่น `cupy-cuda12x`)
- `joblib`, `numpy`, `matplotlib` (สำหรับ `save()`/`load()` และสคริปต์พล็อตผลการทดลอง)

### ตัวอย่างการสร้างและเทรนโมเดลด้วย API ปัจจุบัน

```python
import cupy as cp
from custom_lib.activation_func import Relu, Softmax
from custom_lib.layer import Dense, Dropout
from custom_lib.optimizer import Adam
from custom_lib.loss_func import Cce_loss
from custom_lib.model import Model

x = cp.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=cp.float32)
y = cp.array([[1, 0], [0, 1], [0, 1], [1, 0]], dtype=cp.float32)

model = Model()
model.insert_Layer(Dense(layer=16, bias=True, activation=Relu(), l2=1e-4), strict_dim=(4, 2))
# model.insert_Layer(Dropout(pass_=0.8))  # เปิดใช้ได้เมื่อต้องการลด Overfitting
model.insert_Layer(Dense(layer=2, bias=True, activation=Softmax()))

# ใช้ Adam ปกติ หรือเปิด weight_decay=True สำหรับ AdamW
model.compile(Adam(lr=0.01, weight_decay=False), Cce_loss())
model.fit(x, y, verbos=True, batch_size=4, epochs=500)

result = model.predict(x)
print(result)

# บันทึกและโหลดโมเดล
model.save("xor_model", method="joblib")
loaded = model.load("xor_model", method="joblib")
```

รันสคริปต์เปรียบเทียบ `Adam` vs `AdamW` ได้ด้วยคำสั่ง:

```bash
python xor_Adam_vs_AdamW.py
```
