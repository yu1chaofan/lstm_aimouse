import matplotlib.pyplot as plt
import numpy as np

def simulate_human_trajectory(start, target):
    """
    模拟人类鼠标从 start 移动到 target 的轨迹
    包含：快速甩动 + 过冲/欠冲 + 微小修正
    """
    start = np.array(start, dtype=float)
    target = np.array(target, dtype=float)
    vector = target - start
    distance = np.linalg.norm(vector)
    direction = vector / distance
    
    points = [start]
    
    # 1. 爆发阶段 (Flick) - 快速移动大部分距离，但带有噪声和轻微弧度
    flick_steps = int(distance * 0.05) # 步长与距离相关
    if flick_steps < 5: flick_steps = 5
    
    current_pos = start.copy()
    
    # 模拟主要移动过程
    for i in range(flick_steps):
        progress = (i + 1) / flick_steps
        # 基础位移
        move = direction * (distance * 0.9) / flick_steps 
        
        # 添加人类特有的噪声 (垂直于移动方向的轻微抖动 + 前进方向的变速)
        noise_perp = np.random.normal(0, distance * 0.02) # 垂直抖动
        noise_para = np.random.normal(0, distance * 0.01) # 速度不均
        
        # 简单的垂直向量
        perp_dir = np.array([-direction[1], direction[0]])
        
        current_pos += move + (perp_dir * noise_perp) + (direction * noise_para)
        points.append(current_pos)
    
    # 2. 修正阶段 (Correction) - 通常会有过冲或欠冲，然后回拉
    # 假设停在了目标附近的某个地方
    overshoot = np.random.uniform(-0.1, 0.1) * distance
    current_pos = current_pos + direction * overshoot
    points.append(current_pos)
    
    # 3. 微调阶段 (Micro-adjustment) - 螺旋或震荡收敛到目标
    adjust_steps = 10
    for i in range(adjust_steps):
        remaining = target - current_pos
        dist_rem = np.linalg.norm(remaining)
        if dist_rem < 1.0: break # 足够近了
        
        # 向目标移动一小步，带衰减
        step_size = dist_rem * 0.4
        move = (remaining / dist_rem) * step_size
        
        # 加入高频微抖
        micro_noise = np.random.normal(0, 1.5)
        perp_dir = np.array([-direction[1], direction[0]])
        
        current_pos += move + (perp_dir * micro_noise * 0.2)
        points.append(current_pos)
        
    points.append(target) # 确保最后到达目标
    return np.array(points)

# 设置场景
start_point = (500, 500)
target_point = (233, 322)

# 生成轨迹
trajectory = simulate_human_trajectory(start_point, target_point)

# 绘图
plt.figure(figsize=(8, 8))
plt.plot(trajectory[:, 0], trajectory[:, 1], 'b-o', label='Simulated Human Trajectory', linewidth=1.5, markersize=3, alpha=0.6)
plt.scatter([start_point[0]], [start_point[1]], c='green', s=100, label='Start (500,500)', zorder=5)
plt.scatter([target_point[0]], [target_point[1]], c='red', s=100, label='Target (233,322)', zorder=5)

# 绘制理想直线作为对比
plt.plot([start_point[0], target_point[0]], [start_point[1], target_point[1]], 'k--', label='Ideal Straight Line', alpha=0.3)

plt.title('FPS Mouse Movement Simulation\n(Start -> Target with Human Noise & Correction)')
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.legend()
plt.grid(True, alpha=0.3)
plt.gca().set_aspect('equal')
plt.show()

print(f"轨迹点数: {len(trajectory)}")
print(f"起点: {start_point}, 终点: {target_point}")
print(f"最终到达点: ({trajectory[-1][0]:.2f}, {trajectory[-1][1]:.2f})")
