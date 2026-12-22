# DNN with Matrix (Sequential Neural Network from Scratch)

> **หมายเหตุ:** เนื้อหาและโครงสร้างของ `README.md` ฉบับนี้เรียบเรียงและจัดคำให้อ่านง่ายโดยใช้ AI ช่วยขัดเกลาภาษา จากแนวคิด โค้ด และบันทึกการทดสูตรคณิตศาสตร์ของผู้พัฒนาเองทั้งหมด

โปรเจกต์นี้สร้างขึ้นเพื่อศึกษาและทำความเข้าใจการทำงานของ **Sequential Neural Network** ตั้งแต่พื้นฐาน (from scratch) โดยใช้ความรู้ด้าน **Linear Algebra**, **Multivariable Calculus** และ **Matrix Calculus** ร่วมกับการประมวลผลบน GPU ด้วย **CuPy**

---

## ที่มาและแรงบันดาลใจ

ก่อนหน้านี้ผมเคยทดลองสร้าง Neural Network ด้วยแนวคิด OOP แบบ **1 Perceptron ต่อ 1 Class** และคำนวณผ่าน **NumPy** (สามารถดูได้จากโปรเจกต์ก่อนหน้า `personalproject/perceptron`) ซึ่งช่วยให้เห็นภาพการทำงานระดับโหนดได้ดี แต่มีข้อจำกัดด้านความเร็วและการประมวลผลที่ค่อนข้างช้าเมื่อโครงข่ายมีขนาดใหญ่ขึ้น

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
   - ฝึกวิเคราะห์และพิสูจน์อนุพันธ์ของ **Activation Functions** (`Sigmoid`, `Tanh`, `Softmax` รวมถึงการจัดรูป Jacobian ของ Softmax ด้วย Dot Product) และ **Loss Functions** (`MSE`, `MAE`, `BCE`, `CCE`) ก่อนนำไปเขียนเป็นโค้ดจริง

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
│   └── notes/               # ภาพบันทึกการทดและพิสูจน์สูตรคณิตศาสตร์ด้วยลายมือ
│       ├── matrix_forward_backprop.png
│       ├── activation_derivatives.jpg
│       └── loss_derivatives.png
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
แสดงการหาอนุพันธ์ของ Sigmoid, Tanh และการพิสูจน์ Softmax Gradient ทั้งกรณี $i = k$ และ $i \neq k$ จนลดรูปเหลือ $\frac{\partial L}{\partial z_i} = a_i (g_i - g \cdot a)$

![Activation Function Derivatives](docs/notes/activation_derivatives.jpg)

### 3. การหาอนุพันธ์ของ Loss Functions (`CCE`, `BCE`, `MSE`, `MAE`)
แสดงการหาอนุพันธ์ $\frac{\partial L}{\partial a}$ ของ Loss Function แต่ละตัวเพื่อใช้เป็นจุดเริ่มต้นในการส่ง Gradient ย้อนกลับ

![Loss Function Derivatives](docs/notes/loss_derivatives.png)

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
