# DNN with Matrix (Sequential Neural Network from Scratch)

> **หมายเหตุ:**
> - เนื้อหาและโครงสร้างของ `README.md` ฉบับนี้เรียบเรียงและจัดคำให้อ่านง่ายโดยใช้ AI ช่วยขัดเกลาภาษา จากแนวคิด โค้ด และบันทึกการทดสูตรคณิตศาสตร์ของผู้พัฒนาเองทั้งหมด
> - **โค้ดทั้งหมดใน `custom_lib/` เขียนด้วยตัวเองทั้งหมดโดยไม่มีการใช้ AI เขียนหรือสร้างโค้ดจาก prompt** มีเพียงการใช้ AI ในการปรึกษาแผนการเรียนรู้และวิธีทำความเข้าใจแนวคิดทางคณิตศาสตร์เท่านั้น

โปรเจกต์นี้สร้างขึ้นเพื่อศึกษาและทำความเข้าใจการทำงานของ **Sequential Neural Network** ตั้งแต่พื้นฐาน (from scratch) โดยใช้ความรู้ด้าน **Linear Algebra**, **Multivariable Calculus** และ **Matrix Calculus** ร่วมกับการประมวลผลบน GPU ด้วย **CuPy**

---

## ที่มาและแรงบันดาลใจ

ก่อนหน้านี้ผมเคยทดลองสร้าง Neural Network ด้วยแนวคิด OOP แบบ **1 Perceptron ต่อ 1 Class** และคำนวณผ่าน **NumPy** (สามารถดูได้จากโปรเจกต์ก่อนหน้า: [MachineLearning-from-scratch-until-it-able-to-do-DQN](https://github.com/69ScoresThatsME/MachineLearning-from-scratch-until-it-able-to-do-DQN)) ซึ่งช่วยให้เห็นภาพการทำงานระดับโหนดได้ดี แต่มีข้อจำกัดด้านความเร็วและการประมวลผลที่ค่อนข้างช้าเมื่อโครงข่ายมีขนาดใหญ่ขึ้น

หลังจากที่ได้ศึกษา **Linear Algebra** เพิ่มเติม ผมจึงกลับมาออกแบบและพัฒนาใหม่โดยเปลี่ยนจากการคำนวณทีละโหนด มาเป็นการคูณเมทริกซ์ (Matrix Operations) ทั้งหมด และเปลี่ยนมาใช้ **CuPy** แทน NumPy ทำให้โครงข่ายทำงานได้มีประสิทธิภาพและรวดเร็วขึ้นอย่างชัดเจน

---

## สิ่งที่ได้เรียนรู้จากโปรเจกต์นี้

1. **Linear Algebra & Matrix Operations ใน Neural Network**
   - แปลงการคำนวณ Forward Pass ของทั้ง Layer ให้อยู่ในรูปสมการเมทริกซ์ $Z = XW + b$ และ $A = f(Z)$
   - การกำหนดน้ำหนักเริ่มต้นแบบ He Initialization และจัดการมิติของเมทริกซ์ระหว่าง Layer

2. **Multivariable Chain Rule & Matrix Backpropagation**
   - เข้าใจหลักการของ **Chain Rule แบบหลายตัวแปร** และ **Chain Rule บนเมทริกซ์**
   - เข้าใจอย่างถ่องแท้ว่าเหตุใดจึงสามารถส่งค่า Gradient ย้อนกลับ (Backpropagation) จาก Output Layer ผ่านทีละ Layer เพื่อนำไปคำนวณ $\frac{\partial L}{\partial W}$ และ $\frac{\partial L}{\partial b}$ สำหรับอัปเดตพารามิเตอร์ได้อย่างถูกต้อง

3. **Calculus & การพิสูจน์อนุพันธ์ด้วยตัวเอง**
   - ฝึกวิเคราะห์และพิสูจน์อนุพันธ์ของ **Activation Functions** (`Sigmoid`, `Tanh`, `Softmax` โดยไล่แก้จาก Chain Rule ปกติแยกกรณี $i = k$ และ $i \neq k$ แล้วจัดรูปด้วย Dot Product เพื่อให้มองภาพและเข้าใจได้ง่าย) และ **Loss Functions** (`MSE`, `MAE`, `BCE`, `CCE`) ก่อนนำไปเขียนเป็นโค้ดจริง
   - เข้าใจชัดเจนว่าทำไมขาไป (`forward`) ของ Loss Function จึงคืนค่าเป็นสเกลาร์ (`float`) แต่ขากลับ (`backward`) จึงต้องคืนค่าเป็นเมทริกซ์ (`matrix`)

4. **การจัดการ Batch ภายใน Sequential Model**
   - ออกแบบการทำงานแบบ Mini-Batch ในเมธอด `fit()` ตั้งแต่การสุ่มเรียงลำดับข้อมูลในแต่ละ Epoch (`cp.random.permutation`), การตัดแบ่งข้อมูลตาม `batch_size`, การสะสมค่า Loss เฉลี่ยตามขนาด Batch ไปจนถึงการจัดการรูปทรงเมทริกซ์ (Reshape / Transpose / Sum across batch axis) ภายใน `Dense.backward()`

5. **การใช้งาน CuPy**
   - เรียนรู้การเขียนโค้ดคำนวณเมทริกซ์ด้วย `cupy` เพื่อประมวลผลบน GPU แทน CPU

---

## โครงสร้างไฟล์ของโปรเจกต์ (Project Structure)

```text
DNN_with_matrix/
├── custom_lib/
│   ├── activation_func.py   # Activation functions (ReLU, LeakyReLU, Linear, Sigmoid, Tanh, Softmax)
│   ├── layer.py             # Dense layer (Forward & Backward pass ด้วยเมทริกซ์ + He Init)
│   ├── loss_func.py         # Loss functions (MSE, MAE, BCE, CCE) พร้อมอนุพันธ์สำหรับ Backprop
│   ├── model.py             # Sequential Model (insert_Dense, compile, fit แบบ mini-batch, predict)
│   └── optimizer.py         # Optimizer (SGD) สำหรับอัปเดต Weight และ Bias
├── docs/
│   ├── notes/               # ภาพบันทึกการทดและพิสูจน์สูตรคณิตศาสตร์ด้วยลายมือ
│   │   ├── matrix_forward_backprop.png
│   │   ├── activation_derivatives.jpg
│   │   └── loss_derivatives.png
│   └── results/             # ภาพและ GIF แสดงผลการทดลองเทรน XOR ทั้ง 4 Loss
│       ├── xor_4_losses.png
│       └── xor_4_losses_race.gif
├── xor.py                   # ตัวอย่างการเทรนโมเดลแก้ปัญหา XOR
└── README.md
```

### ความสามารถที่รองรับในปัจจุบัน

| หมวดหมู่ | คลาสที่รองรับ |
| :--- | :--- |
| **Layer** | `Dense` (รองรับการเปิด/ปิด `bias` และระบุ `activation`) |
| **Activation Functions** | `Relu`, `LeakyRelu`, `Linear`, `Sigmoid`, `Tanh`, `Softmax` |
| **Loss Functions** | `Mse_loss`, `Mae_loss`, `Bce_loss`, `Cce_loss` |
| **Optimizer** | `SGD` |
| **Model** | `Model` (Sequential, รองรับ Mini-Batch Training ใน `fit()`) |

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

> **หมายเหตุ:**
> - การทดลองทั้งหมดด้านล่างใช้ Optimizer เป็น **`SGD`** (ณ ปัจจุบันยังไม่ได้เพิ่ม Adam / AdamW)
> - เนื่องจาก ณ ตอนนี้ Optimizer ยังเป็น `SGD` พื้นฐานซึ่งอาจติด Local Minimum หรือผันผวนตามค่าน้ำหนักสุ่มเริ่มต้นได้ง่าย จึงทำการรันทดลองทั้งหมด **1,000 โมเดลต่อ Loss** แล้วนำค่า Loss มาหา**ค่าเฉลี่ย (Mean Loss)** เพื่อทดแทนข้อจำกัดของ Optimizer และให้เห็นแนวโน้มการลู่เข้าของแต่ละ Loss Function ได้อย่างยุติธรรมและชัดเจนขึ้น

### พารามิเตอร์และการตั้งค่าที่ใช้ในการทดลอง
- **Dataset:** `XOR` จำนวน 4 ตัวอย่าง — `X = [[0, 0], [1, 0], [0, 1], [1, 1]]`
- **จำนวนโมเดลที่รันเฉลี่ย:** **1,000 โมเดล** ต่อ Loss Function (แชร์ชุดน้ำหนักเริ่มต้นชุดเดียวกันทุก Loss)
- **Label (`y`):**
  - แบบปกติ (ใช้กับ `MSE`, `MAE`, `BCE`): `[[0], [1], [1], [0]]` (shape `(4, 1)`)
  - แบบ One-Hot (ใช้กับ `CCE`): `[[1, 0], [0, 1], [0, 1], [1, 0]]` (shape `(4, 2)`)
- **โครงสร้างโมเดล (แชร์น้ำหนักเริ่มต้นเดียวกันด้วยแนวคิด `deepcopy`):**
  - Hidden Layer: `Dense(input_dim=(4, 2), layer=16, bias=True, activation=Relu())` (แชร์น้ำหนักเริ่มต้นเดียวกันทุกโมเดลทั้ง 4 Loss)
  - Output Layer:
    - สำหรับ `MSE`, `MAE`, `BCE`: `Dense(input_dim=(4, 16), layer=1, bias=True, activation=Sigmoid())` (แชร์น้ำหนักเริ่มต้นเดียวกันทั้ง 3 Loss)
    - สำหรับ `CCE`: `Dense(input_dim=(4, 16), layer=2, bias=True, activation=Softmax())`
- **Compile & Fit Parameters:**
  - `optimizer = SGD(lr=0.1)`
  - `loss = Mse_loss() / Mae_loss() / Bce_loss() / Cce_loss()`
  - `batch_size = 4`, `epochs = 1500`, `seed = 42`

### สรุปผลลัพธ์เฉลี่ยจาก 1,000 โมเดล หลังเทรนครบ 1,500 Epochs

| Loss Function | Output Layer | Label Format | Start Mean Loss | Final Mean Loss (± SD) | Solved 4/4 | Mean Prediction (`[0,0], [1,0], [0,1], [1,1]`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`Mse_loss`** | `Sigmoid` (1) | ปกติ `[0, 1, 1, 0]` | `0.2844` | **`0.0057`** (± `0.0138`) | `997 / 1,000` | `[0.1056, 0.9466, 0.9468, 0.0509]` |
| **`Mae_loss`** | `Sigmoid` (1) | ปกติ `[0, 1, 1, 0]` | `0.4983` | **`0.0816`** (± `0.1113`) | `719 / 1,000` | `[0.0309, 0.9625, 0.9597, 0.2176]` |
| **`Bce_loss`** | `Sigmoid` (1) | ปกติ `[0, 1, 1, 0]` | `0.7936` | **`0.0094`** (± `0.0031`) | **`1,000 / 1,000`** | `[0.0222, 0.9946, 0.9947, 0.0041]` |
| **`Cce_loss`** | `Softmax` (2) | One-Hot | `0.4439` | **`0.0065`** (± `0.0015`) | **`1,000 / 1,000`** | `[[0.9713, 0.0287], [0.0080, 0.9920], [0.0080, 0.9920], [0.9934, 0.0066]]` |

### 4. กราฟเปรียบเทียบค่าเฉลี่ย Loss ทั้ง 4 แบบ จาก 1,000 โมเดล (Static)

![XOR 4 Loss Functions Comparison](docs/results/xor_4_losses.png)

### 5. แอนิเมชันแข่งลด Loss เฉลี่ยจาก 1,000 โมเดล ในกราฟเดียว (Race Tracking GIF)
แสดงการลดลงของค่าเฉลี่ย Loss ทั้ง 4 แบบ (จาก 1,000 โมเดล) ในกราฟเดียว พร้อมซูมและติดตามแกน X/Y แบบ Real-time คล้ายกล้องตามการแข่งขันเพื่อดูว่า Loss ตัวไหนกำลังนำอยู่ล่างสุดในแต่ละช่วง Epoch

![XOR 4 Loss Functions Race Tracking GIF](docs/results/xor_4_losses_race.gif)

---

## Roadmap (แผนการพัฒนาต่อ)

- [ ] เพิ่ม Optimizer: **`Adam`**
- [ ] เพิ่ม Optimizer: **`AdamW`**
- [ ] เพิ่ม Regularization Layer: **`Dropout`**
- [ ] พัฒนาต่อยอดไปจนถึง **`DQN` (Deep Q-Network)**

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
- Python 3.10+
- [CuPy](https://cupy.dev/) (เลือกเวอร์ชันที่ตรงกับ CUDA ในเครื่อง เช่น `cupy-cuda12x`)

### ตัวอย่างการสร้างและเทรนโมเดล (`xor.py`)

```python
import cupy as cp
from custom_lib.activation_func import Relu, Softmax
from custom_lib.layer import Dense
from custom_lib.optimizer import SGD
from custom_lib.loss_func import Cce_loss
from custom_lib.model import Model

x = cp.array([[0, 0], [1, 0], [0, 1], [1, 1]]).reshape(4, 2)
y = cp.array([[1, 0], [0, 1], [0, 1], [1, 0]]).reshape(4, 2)

model = Model()
model.insert_Dense(Dense(activation=Relu(), bias=True, layer=16, input_dim=(4, 2)))
model.insert_Dense(Dense(activation=Softmax(), bias=True, layer=2, input_dim=(4, 16)))
model.compile(SGD(), Cce_loss())
model.fit(x, y, verbos=True, batch_size=4, epochs=1000)

result = model.predict(x)
print(result)
```

รันตัวอย่างได้ด้วยคำสั่ง:

```bash
python xor.py
```
