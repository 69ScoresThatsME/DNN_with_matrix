import numpy as np
import math
from abc import ABC, abstractmethod
from typing import Self
import random

class To_point :

    def __init__(self) :
        self.x:float    = 1080 - 1
        self.z:float    = 1080 - 1
        self.y:float    = 1080 - 1
        self.player_pos = np.array([[self.x / 2.0], 
                                    [self.y / 2.0], 
                                    [self.z / 2.0]]).astype(np.float32)
        self.base_forward_vec = np.array([[1],
                                          [0],
                                          [0]]).astype(np.float32)
        self.forward_vec = self.base_forward_vec
        # shape 3,1
        self.build_check = False
        self.pitch:float = 0.0
        self.yaw:float   = 0.0
        self.goal_list:list[np.ndarray] = []
        self.goal_status:list[bool] = []


    def build(self,number:int = 1) -> bool:
        if number <= 0 :
            return False
        
        for _ in range(number):    
            temp:Goal = Goal()
            temp.spawn(self.goal_list,self.player_pos,(random.random()*539)+1)
            self.goal_list.append(temp.pos)
            self.goal_status.append(True)
        return True



    def rotate(self, params:np.ndarray = np.array([0.0, 0.0]).astype(np.float32)) -> np.ndarray:
        
        if not self.build_check :
            self.build_check = self.build()
        if params.shape != (2,) :
            params = params.reshape(2,)
            
        delta_pitch = float(params[0])
        delta_yaw = float(params[1])
        self.pitch = (self.pitch + delta_pitch) % (2 * math.pi)
        self.yaw   = (self.yaw + delta_yaw) % (2 * math.pi)

        rotate_z = self.pitch
        rotate_y = self.yaw
        rotate_matrix = [[  math.cos(rotate_z) * math.cos(rotate_y),  -(math.sin(rotate_z) * math.cos(rotate_y)),     -math.sin(rotate_y)  ],
                         [  math.sin(rotate_z),                         math.cos(rotate_z),                            0.0],
                         [  math.cos(rotate_z) * math.sin(rotate_y),  -(math.sin(rotate_z) * math.sin(rotate_y)),      math.cos(rotate_y)  ]]
        rotate_matrix = np.array(rotate_matrix).astype(np.float32)
        # rotate shape 3,3
        self.forward_vec = (rotate_matrix @ self.base_forward_vec)
        # vec shap 3,1
        return self.forward_vec



    def move(self, scale:float = 0) -> np.ndarray :
        scale = max(0, scale)
        self.player_pos += self.forward_vec * scale
        return self.player_pos

    

    def outOfBorder(self) -> bool :
        x = self.player_pos[0, 0]
        y = self.player_pos[1, 0]
        z = self.player_pos[2, 0]
        if x > self.x or x < 0 or y > self.y or y < 0 or z > self.z or z < 0:
            return True
        else :
            return False

    

    def check(self) :

    def get_state(self,number:int = 1) -> np.ndarray :
        if not self.build_check :
            self.build_check = self.build(number)
            
        dist_np = []
        for i in range(len(self.goal_list)) :
            dist_np.append(dist(self.goal_list[i], 
                                self.player_pos,
                                value=True))
        dist_np = np.array(dist_np).reshape(1, len(self.goal_list))
        dist_np = np.array(dist_np, dtype=np.float32).flatten()

        state = np.concatenate([
                np.array(self.goal_status, dtype=np.float32).flatten(),
                self.player_pos.astype(np.float32).flatten() / self.x, # ตำแหน่งผู้เล่น = ตำแหน่งผู้เล่น / 1079
                dist_np / math.sqrt(3 * (self.x ** 2)), # ระยะทาง = ระยะทาง / maxระยะทาง
                np.array([self.pitch, self.yaw], dtype=np.float32) / (2 * math.pi),]).reshape(1, -1)
                # shape = (1, (2*n)+5)

        return state



    def step(self, degree_:np.ndarray, move_:float) -> np.ndarray :
        self.rotate(degree_.reshape(2,))
        self.move(move_)
        return np.zeros(4)




# -------------------------------------------------------------------------------------------------------------------------------------------------------------------





class Goal :

    def __init__(self):
        self.pos = np.array([[0.0],
                             [0.0],
                             [0.0]])



    def spawn(self, 
              dot_pos:list[np.ndarray], 
              player_pos:np.ndarray, 
              range:float,) -> bool :
        range = min(range, 539 - 30)

        while True :
            offset = np.array([[1.0], 
                                       [0.0], 
                                       [0.0]], dtype=np.float32) * range
            
            rotate_z:float = random.random() * 2 * math.pi
            rotate_y:float = random.random() * 2 * math.pi
            rotate_matrix =         [[  math.cos(rotate_z) * math.cos(rotate_y),  -(math.sin(rotate_z) * math.cos(rotate_y)),     -math.sin(rotate_y)  ],
                                 [  math.sin(rotate_z),                         math.cos(rotate_z),                            0.0                 ],
                                 [  math.cos(rotate_z) * math.sin(rotate_y),  -(math.sin(rotate_z) * math.sin(rotate_y)),      math.cos(rotate_y)  ]]
            rotate_offset = rotate_matrix @ offset
            self.pos = rotate_offset + player_pos
            
            valid = True
            for other_pos in dot_pos :
                if not dist(other_pos, self.pos) :
                    valid = False
                    break
            if valid :
                break

        return True
                    




def dist(x:np.ndarray, 
            y:np.ndarray,
            value:bool = False) -> bool|float :
    dist = math.sqrt(np.sum((x-y)**2))
    if value :
        return dist
    return True if dist >= 70 else False 