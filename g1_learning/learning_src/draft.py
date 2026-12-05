import torch
import numpy as np


pole_vel = torch.tensor([0.1, 0.2, 0.3])
# print(pole_vel)  # 输出原始张量
# print(pole_vel.unsqueeze(dim=1))  # 在第 1 个维度增加一个维度，变成 shape=(3, 1)
# print(pole_vel.unsqueeze(dim=0))  # 在第 0 个维度增加一个维度，变成 shape=(1, 3)
# print(pole_vel.shape)  # 输出原始张量的形状
# print(pole_vel.unsqueeze(dim=1).shape)
# print(pole_vel.unsqueeze(dim=0).shape)

data = [
    {"timestamp": 0.0, "joint": [0.1, 0.2], "success": True},
    {"timestamp": 0.1, "joint": [0.2, 0.3], "success": False},
    {"timestamp": 0.2, "joint": [0.3, 0.4], "success": True}
]
#1. 提取指定字段
result = []
for item in data:
    if item["success"]==True:
        result.append(item)
#print(result)
# 2. 两组数据按照时间戳合并
images=[{"ts":0.0,"image": "img0"},
        {"ts":0.1,"image": "img1"},
        {"ts":0.2,"image": "img2"},]
joints = [
    {"ts": 0.0, "q": [1, 2]},
    {"ts": 0.2, "q": [3, 4]},
    {"ts": 0.3, "q": [5, 6]}
]
#使用字典简历时间戳索引
joints_map = {
    item["ts"]: item["q"]
    for item in joints
}
#print(joints_map) #名字没了
result = []
for img in images:
    ts=img["ts"]
    if ts in joints_map:
        result.append({
            "ts":ts,
            "image":img["image"],
            "q":joints_map[ts],
        })
#print(result)

data = [
    {"id": 0, "error": 0.01},
    {"id": 1, "error": 0.05},
    {"id": 2, "error": 0.02}
]
result=[]
for item in data:
    if item["error"]<0.03:
        result.append(item["id"])
#print(result)

#找到邻近帧,并返回时间戳
image_ts = 0.035

joint_ts = np.array([
    0.01, 0.02, 0.04, 0.06
])
def find_nearest(image_ts,joint_ts,threshold=0.01):
    near = np.abs(joint_ts-image_ts)
    # if np.min(near)<threshold:
    #     idx=np.argmin(near)
    #     return joint_ts[idx]
    # elif np.min(near)>threshold:
    #     return None
    idx = np.argmin(near)
    if near[idx]>threshold:
        return None
    return joint_ts[idx]


#print(find_nearest(image_ts,joint_ts))

#统计成功率，用字典的方法
success = [True, False, True, True, False, True]
# def success_rate(success):

#     if len(success) == 0:
#         return None

#     count = {}

#     for x in success:
#         count[x] = count.get(x, 0) + 1

#     return count.get(True, 0) / len(success)
# # 如果不用字典
# def success_rate1(success):
#     return sum(success)/len(success)
def success_rate(success):
    counts={}
    for x in success:
        counts[x] = counts.get(x,0) + 1#遇到一次就+1
    return counts.get(True,0)/len(success)
print(success_rate(success))
