import numpy as np
import math
from abc import ABC, abstractmethod
from typing import Self
import random

class To_point :

    def __init__(self,rnge:int = 5) :
        self.x:float                            = 1080 - 1
        self.z:float                            = 1080 - 1
        self.y:float                            = 1080 - 1
        self.player_pos                         = np.array([[self.x / 2.0], 
                                                            [self.y / 2.0], 
                                                            [self.z / 2.0]]).astype(np.float32)
        self.base_forward_vec                   = np.array([[1],
                                                            [0],
                                                            [0]]).astype(np.float32)
        self.forward_vec                        = self.base_forward_vec.copy()
        self.prev_player_pos                    = self.player_pos.copy()
        # shape 3,1
        self.build_check                        = False
        self.pitch:float                        = 0.0
        self.yaw:float                          = 0.0
        self.goal_list:list[np.ndarray]         = []
        self.goal_status:list[int]              = []
        self.max_step:int                       = 0
        self.current_step:int                   = 0
        self.rotate_matrix:np.ndarray           = np.eye(3, dtype=np.float32)
        self.earn:bool                          = False
        self.rnge                               = rnge
        self.wrong_order: bool                  = False


    def build(self,number:int = 1) -> bool:
        self.number = number
        if number <= 0 :
            return False
        former_pos=self.player_pos
        for _ in range(self.rnge):    
            temp:Goal = Goal()
            temp.spawn(self.goal_list,self.player_pos,(random.random() * (539 - 200)) + 170)
            if _+1 > number :
                            self.goal_list.append(np.zeros((3, 1), dtype=np.float32))
                            self.goal_status.append(0)
                            continue
            else :
                self.goal_status.append(-1)
                self.goal_list.append(temp.pos)
            self.max_step += int(dist(temp.pos, former_pos,value=True) / 11)
            former_pos = temp.pos
        self.max_step = max(40, self.max_step)
        self.goal_status[0] = 1
        return True



    def rotate(self, params:np.ndarray = np.array([0.0, 0.0]).astype(np.float32)) -> np.ndarray:
        
        if not self.build_check :
            self.build_check = self.build()
        if params.shape != (2,) :
            params = params.reshape(2,)
            
        delta_pitch = float(params[0])
        delta_yaw = float(params[1])
        tem_p = 0.45 * math.pi
        temp = (self.pitch + (delta_pitch * tem_p))
        if temp > tem_p :
            temp = tem_p 
        elif temp < -tem_p :
            temp = -tem_p
        self.pitch = temp
        temp = (self.yaw + (delta_yaw * 0.45 * math.pi))
        if temp > math.pi :
            temp = -math.pi + (temp % math.pi)
        elif temp < -math.pi :
            temp = math.pi - (-temp % math.pi)
        self.yaw = temp

        rotate_z = self.pitch
        rotate_y = self.yaw
        rotate_matrix = [[  math.cos(rotate_z) * math.cos(rotate_y),  -(math.sin(rotate_z) * math.cos(rotate_y)),     -math.sin(rotate_y)  ],
                         [  math.sin(rotate_z),                         math.cos(rotate_z),                            0.0],
                         [  math.cos(rotate_z) * math.sin(rotate_y),  -(math.sin(rotate_z) * math.sin(rotate_y)),      math.cos(rotate_y)  ]]
        rotate_matrix = np.array(rotate_matrix).astype(np.float32)
        self.rotate_matrix = rotate_matrix
        # rotate shape 3,3
        self.forward_vec = (rotate_matrix @ self.base_forward_vec)
        # vec shap 3,1
        return self.forward_vec



    def move(self, scale:float = 0) -> np.ndarray :
        self.player_pos += self.forward_vec * scale
        return self.player_pos



    def _check(self) -> None :
        for pos,i in zip(self.goal_list,range(len(self.goal_list))) :
            if self.goal_status[i] == 0:
                continue
            if dist(pos,self.player_pos,value=True) <= 0.0 :
                if self.goal_status[i] == 1:
                    self.goal_status[i] = 0
                    if i + 1 < len(self.goal_status) and self.goal_status[i + 1] == -1:
                        self.goal_status[i + 1] = 1
                    self.earn = True
                elif self.goal_status[i] == -1:
                    self.wrong_order = True

    def outOfBorder(self) -> bool :
        x = self.player_pos[0, 0]
        y = self.player_pos[1, 0]
        z = self.player_pos[2, 0]
        if x > self.x or x < 0 or y > self.y or y < 0 or z > self.z or z < 0:
            return True
        else :
            return False

    

    def is_over(self) -> tuple :
        if len(self.goal_status) == 0 :
            raise IndexError("status list == 0 !!!!!")
        if self.outOfBorder() :
            return True,1

        if self.wrong_order:
            return True, 3
        
        if np.sum(np.where(np.array(self.goal_status)==0,True,False)) == self.rnge :
            return True,-1
        
        if (self.max_step - self.current_step <= 0) :
            return True,2
        
        return False,0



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
        goal_list = np.array(self.goal_list).reshape(-1,3) - self.player_pos.reshape(-1,3)
        if self.rotate_matrix is None :
                    raise TypeError("rotate_matrix is None!!!!!!!!!")
        a = np.array(self.goal_status, dtype=np.float32).flatten() #0,1 
        b = dist_np / math.sqrt(3 * (self.x ** 2)) # ระยะทาง = ระยะทาง / maxระยะทาง ~[0,1) + mask[[0],[0],[0]]
        c = ((goal_list.reshape(-1, 3) @ self.rotate_matrix) / np.sqrt(np.sum(goal_list**2,axis=1,keepdims=True)+1e-8)) #ตำแหน่ง target-playerpos rotateเข้าแกนผู้เล่น unit vector -1,1
        for i in range(len(b)) :
            if self.goal_status[i] == 0 :
                b[i] = 0.0
                c[i,:] = 0.0
        state = np.concatenate([
                a, 
                b, 
                c.flatten(),
                self.player_pos.astype(np.float32).flatten() / self.x, # ตำแหน่งผู้เล่น = ตำแหน่งผู้เล่น / 1079 [0,1)
                np.array([math.cos(self.pitch), math.sin(self.pitch), math.cos(self.yaw), math.sin(self.yaw)], dtype=np.float32) ]).reshape(1, -1).astype(np.float32) #pitch,yaw [0,1]
        return state



    def get_reward(self,case:int) -> float :
        reward:float = 0.0
        for i in range(len(self.goal_status)) :
            
            if self.goal_status[i] == 1 :
                dist_ = dist(self.player_pos, self.goal_list[i], value = True)
                prev_dist_ = dist(self.prev_player_pos, self.goal_list[i], value = True)
                reward += (prev_dist_ - dist_ ) / 150.0
                
                if case == 1 :
                    reward = -10 #เดินออก
                elif case == 2 :
                    reward = -5 #เดินเต็ม
                elif case == 3 :
                    reward = -10 #เก็บไม่เรียง
                elif self.earn :
                    reward = 5   
                break

        if case == -1 :
            reward += 10 

        self.earn = False

        return reward



    def step(self, degree_:np.ndarray, move_:float) -> tuple :
        self.prev_player_pos = self.player_pos.copy()
        self.rotate(degree_.reshape(2,))
        self.move((move_ + 1.1) * 22)
        self.current_step += 1
        self._check()
        over,case = self.is_over()
        return (self.get_state(),over,self.get_reward(case))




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
            value:bool = False,
            bypass:bool = False) -> bool|float :
    dist = math.sqrt(np.sum((x-y)**2))
    if value :
        return dist if bypass else max(0.0, dist - 60.0)
    return True if dist >= 100 else False 