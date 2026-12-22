import cupy as cp
import numpy as np
import matplotlib.pyplot as plt
from custom_lib.activation_func import Relu
from custom_lib.layer import Dense
from custom_lib.optimizer import SGD
from custom_lib.loss_func import Mse_loss
from custom_lib.model import Model

X=np.array([[0,0],[1,0],[0,1],[1,1]])
Y=np.array([0,0,0,1])
x=cp.array(X).reshape(4,2)
y=cp.array(Y).reshape(4,1)

dense=Dense(activation=Relu(),bias=False,layer=1,input_dim=(4,2))
dense.w=cp.array([[2.0],[-0.8]],dtype=cp.float32)   # จุดปล่อยลูกบอล (ลบบรรทัดนี้ = สุ่ม)

model=Model()
model.insert_Dense(dense)
model.compile(SGD(),Mse_loss())

def loss_at(w1,w2) :
    total=0
    for (x1,x2),t in zip(X,Y) :
        total=total+(np.maximum(w1*x1+w2*x2,0)-t)**2
    return total/len(X)

# วาดพื้นผิวครั้งเดียวก่อนเริ่มเทรน
W1,W2=np.meshgrid(np.linspace(-1.5,2.5,60),np.linspace(-1.5,2.5,60))
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(projection="3d",computed_zorder=False)
ax.plot_surface(W1,W2,loss_at(W1,W2),cmap="viridis",alpha=0.7,zorder=1)
ax.set_xlabel("w1") ; ax.set_ylabel("w2") ; ax.set_zlabel("loss")
ax.view_init(elev=40,azim=-120)
line,=ax.plot([],[],[],color="red",lw=2.5,zorder=5)
ball,=ax.plot([],[],[],"o",color="red",ms=10,zorder=6)

epochs=500
show_every=5
path=[]

for epoch in range(epochs+1) :
    if epoch > 0 :
        model.fit(x,y,batch_size=4,epochs=1)

    w1,w2=float(dense.w[0,0]),float(dense.w[1,0])
    path.append((w1,w2,loss_at(w1,w2)))

    if epoch%show_every == 0 :
        if not plt.fignum_exists(fig.number) :      # ปิดหน้าต่าง = หยุด
            break
        p1,p2,pz=np.array(path).T
        line.set_data_3d(p1,p2,pz)
        ball.set_data_3d(p1[-1:],p2[-1:],pz[-1:])
        ax.set_title(f"epoch {epoch}/{epochs}  w1={w1:.2f} w2={w2:.2f}  loss={pz[-1]:.4f}")
        plt.pause(0.01)

print(model.predict(x))
plt.show()                                          # ค้างหน้าต่างไว้ตอนจบ