import cupy as cp 
import numpy as np
from typing import Self
from custom_lib.activation_func import Relu,LeakyRelu,Linear,Sigmoid,Softmax,Tanh
from custom_lib.layer import Dense
from custom_lib.optimizer import Optimizer,Sgd
from custom_lib.loss_func import Loss_func,Mae_loss,Mse_loss,Bce_loss,Cce_loss
from custom_lib.model import Model
import joblib
import pickle
import matplotlib.pyplot as plt

x=[[0,0],[1,0],[0,1],[1,1]]
y=[[1,0],[0,1],[0,1],[1,0]]
x=cp.array(x).reshape(4,2)
y=cp.array(y).reshape(4,2)
loss = []
loss_alt = []
for i in range(1000) :
    model=Model()
    model.insert_Dense(Dense(activation=Relu(),bias=True,layer=16,input_dim=(4,2)))
    model.insert_Dense(Dense(activation=Softmax(),bias=True,layer=2,input_dim=(4,16)))
    model_alt = model.copy()
    model.compile(Sgd(),Cce_loss())
    model_alt.compile(Sgd(momentum=0.9),Cce_loss())
    loss_r     = []
    loss_r_alt = []

    for j in range(100) :
        model.fit(x,y,verbos=False,batch_size=4,epochs=1)
        model_alt.fit(x,y,verbos=False,batch_size=4,epochs=1)
        loss_r.append(model.loss_show)
        loss_r_alt.append(model_alt.loss_show)
    print(i)
    loss.append(loss_r)
    loss_alt.append(loss_r_alt)











# Gemini Helium Plot Generate
loss_np = np.array([[float(cp.asnumpy(v)) if isinstance(v, cp.ndarray) else float(v) for v in run] for run in loss])
loss_alt_np = np.array([[float(cp.asnumpy(v)) if isinstance(v, cp.ndarray) else float(v) for v in run] for run in loss_alt])

# คำนวณ Avg และ SD ของแต่ละรอบ
avg_sgd = np.mean(loss_np, axis=0)
sd_sgd = np.std(loss_np, axis=0)

avg_mom = np.mean(loss_alt_np, axis=0)
sd_mom = np.std(loss_alt_np, axis=0)

x_axis = np.arange(1, loss_np.shape[1] + 1)

# สร้างกราฟ 3 ช่องเรียงแนวนอน
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

# กราฟที่ 1: SGD ปกติ
axes[0].fill_between(x_axis, avg_sgd - sd_sgd, avg_sgd + sd_sgd, color='gray', alpha=0.3, label='SD')
axes[0].plot(x_axis, avg_sgd, color='#007BFF', linewidth=2.5, label='Avg')
axes[0].set_title('SGD')
axes[0].set_xlabel('Step')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.5)

# กราฟที่ 2: SGD Momentum 0.9
axes[1].fill_between(x_axis, avg_mom - sd_mom, avg_mom + sd_mom, color='gray', alpha=0.3, label='SD')
axes[1].plot(x_axis, avg_mom, color='#FF4500', linewidth=2.5, label='Avg')
axes[1].set_title('SGD (momentum=0.9)')
axes[1].set_xlabel('Step')
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.5)

# กราฟที่ 3: เปรียบเทียบ Avg ทั้ง 2 ตัว
axes[2].plot(x_axis, avg_sgd, color='#007BFF', linewidth=2.5, label='SGD Avg')
axes[2].plot(x_axis, avg_mom, color='#FF4500', linewidth=2.5, label='SGD (momentum=0.9) Avg')
axes[2].set_title('Compare Avg')
axes[2].set_xlabel('Step')
axes[2].legend()
axes[2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
