# ==================== 导入必要的库 ====================
import os          # 操作系统接口，用于文件路径处理
import sys         # 系统相关参数和函数，用于获取命令行参数
import time        # 时间相关函数，用于记录时间戳
import pygame      # 游戏开发库，用于创建图形界面和处理用户交互
import pandas as pd # 数据处理库，用于读取和保存CSV数据

# ==================== 初始化Pygame ====================
pygame.init()  # 初始化所有pygame模块

# ==================== 窗口配置 ====================
WIDTH, HEIGHT = 1920, 1080  # 窗口尺寸（全高清分辨率）
screen = pygame.display.set_mode((WIDTH, HEIGHT))  # 创建显示窗口
pygame.display.set_caption("Mouse Data Collector + Reviewer")  # 设置窗口标题

# ==================== 颜色定义 ====================
WHITE = (255, 255, 255)  # 白色：用于文字和边框
GREEN = (0, 255, 0)      # 绿色：用于起始点
RED = (255, 0, 0)        # 红色：用于结束点
BLUE = (0, 120, 255)     # 蓝色：用于轨迹连线
YELLOW = (255, 255, 0)   # 黄色：用于提示文字
CYAN = (0, 255, 255)     # 青色：用于实时鼠标位置
BLACK = (0, 0, 0)        # 黑色：背景色

# ==================== 系统参数配置 ====================
POINT_RADIUS = 12         # 点的半径大小（像素）
COLLECT_INTERVAL = 0.001  # 数据采集间隔（秒），每4毫秒采集一次鼠标位置
MIN_FINISH_TIME = 0.03    # 最小完成时间（秒），防止误点击

# ==================== 字体配置 ====================
font = pygame.font.Font(None, 34)      # 大字体：用于标题
small_font = pygame.font.Font(None, 26) # 小字体：用于说明文字

# ==================== 数据文件处理 ====================
# 从命令行参数获取CSV文件名，如果没有提供则为None
csv_file = sys.argv[1] if len(sys.argv) > 1 else None
all_records = []  # 存储所有轨迹记录的列表

# 检查并加载现有的CSV文件
if csv_file and os.path.exists(csv_file):
    # 如果文件存在，读取现有数据
    loaded = pd.read_csv(csv_file)
    all_records = loaded.to_dict("records")  # 转换为字典列表格式
    print(f"Loaded {len(all_records)} rows from: {csv_file}")
elif csv_file:
    # 如果文件不存在，将创建新文件
    print(f"Will create new file: {csv_file}")

# ==================== 轨迹组ID管理 ====================
# 获取现有数据中的所有组ID
existing_group_ids = sorted({int(r["group_id"]) for r in all_records}) if all_records else []
# 设置下一个要使用的组ID（如果存在数据则为最大ID+1，否则为0）
current_group_id = existing_group_ids[-1] + 1 if existing_group_ids else 0

# ==================== 全局状态变量 ====================
mode = "collect"  # 当前模式："collect"（收集）或"review"（回顾）
collecting = False  # 是否正在收集轨迹数据
status_text = "Collect mode: click anywhere to set START"  # 状态提示文字
start_pos = None   # 起始点坐标
start_time = 0.0   # 开始时间戳
last_collect_time = 0.0  # 上次采集数据的时间
pending_moves = []  # 待处理的移动轨迹数据
trajectory_points = []  # 轨迹点列表（用于绘制）
review_index = 0   # 当前回顾的轨迹组索引


def normalize_coord(pos):
    """
    坐标归一化函数
    
    参数说明：
    - pos: 屏幕坐标 (x, y)
    
    返回值：
    - 归一化坐标 (norm_x, norm_y)，范围在[0,1]之间
    
    作用：
    将屏幕像素坐标转换为相对坐标，便于模型训练
    """
    return pos[0] / WIDTH, pos[1] / HEIGHT


def denormalize_coord(norm_x, norm_y):
    """
    坐标反归一化函数
    
    参数说明：
    - norm_x: 归一化的x坐标
    - norm_y: 归一化的y坐标
    
    返回值：
    - 屏幕坐标 (x, y)
    
    作用：
    将归一化坐标转换回屏幕像素坐标，用于绘制
    """
    return int(float(norm_x) * WIDTH), int(float(norm_y) * HEIGHT)


def get_group_ids():
    """
    获取所有轨迹组ID
    
    返回值：
    - 排序后的组ID列表
    
    作用：
    用于回顾模式中浏览不同的轨迹组
    """
    return sorted({int(r["group_id"]) for r in all_records})


def get_group_rows(group_id):
    """
    获取指定轨迹组的所有记录
    
    参数说明：
    - group_id: 轨迹组ID
    
    返回值：
    - 该组的所有记录，按sequence_id排序
    
    作用：
    用于绘制特定轨迹组的完整轨迹
    """
    rows = [r for r in all_records if int(r["group_id"]) == int(group_id)]
    rows.sort(key=lambda x: int(x["sequence_id"]))  # 按序列号排序
    return rows


def draw_multiline(lines, x=20, y=20, step=28):
    """
    绘制多行文字
    
    参数说明：
    - lines: 文字行列表
    - x, y: 起始坐标
    - step: 行间距
    
    作用：
    在屏幕上绘制多行提示文字，用于显示操作说明
    """
    yy = y
    for text in lines:
        surface = small_font.render(text, True, YELLOW)
        screen.blit(surface, (x, yy))
        yy += step


def draw_collect_screen():
    """
    绘制数据收集界面
    
    功能：
    1. 清空屏幕为黑色
    2. 绘制已记录的轨迹连线
    3. 绘制起始点
    4. 如果正在收集，显示实时鼠标位置
    5. 显示操作说明和状态信息
    """
    # 清空屏幕为黑色背景
    screen.fill(BLACK)
    
    # 绘制已记录的轨迹连线（蓝色）
    if len(trajectory_points) > 1:
        pygame.draw.lines(screen, BLUE, False, trajectory_points, 2)
    
    # 绘制所有采集点（小圆点）
    for i, (x, y) in enumerate(trajectory_points):
        if i == 0:  # 起始点已经在后面绘制，这里跳过
            continue
        else:
            # 采集点用淡蓝色小圆点
            pygame.draw.circle(screen, (100, 150, 255), (x, y), 3)
            # 添加白色边框让点更明显
            pygame.draw.circle(screen, WHITE, (x, y), 3, 1)
    
    # 绘制起始点（绿色圆圈带白色边框）
    if start_pos:
        pygame.draw.circle(screen, GREEN, start_pos, POINT_RADIUS)
        pygame.draw.circle(screen, WHITE, start_pos, POINT_RADIUS, 2)
    
    # 如果正在收集轨迹，显示实时鼠标位置（青色小圆点）
    if collecting:
        current_mouse = pygame.mouse.get_pos()
        pygame.draw.circle(screen, CYAN, current_mouse, 5)
    
    # 显示标题
    title = font.render("Collect Mode", True, WHITE)
    screen.blit(title, (20, 15))
    
    # 显示下一个轨迹组ID
    group_surface = small_font.render(f"Next group_id: {current_group_id}", True, WHITE)
    screen.blit(group_surface, (20, 50))
    
    # 显示操作说明和状态信息
    draw_multiline(
        [
            status_text,  # 当前状态
            "Left Click: set START / set END",  # 左键操作说明
            "V: switch to review mode",         # 切换到回顾模式
            "Q: save and quit",                 # 保存并退出
        ],
        x=20,
        y=90,
    )
    # 更新显示
    pygame.display.flip()


def draw_review_screen():
    """
    绘制轨迹回顾界面
    
    功能：
    1. 清空屏幕为黑色
    2. 显示标题
    3. 如果没有数据，显示提示信息
    4. 如果有数据，显示当前轨迹组的信息和轨迹
    5. 显示操作说明
    """
    # 清空屏幕为黑色背景
    screen.fill(BLACK)
    
    # 获取所有轨迹组ID
    ids = get_group_ids()
    
    # 显示标题
    title = font.render("Review Mode", True, WHITE)
    screen.blit(title, (20, 15))
    
    # 如果没有轨迹数据，显示提示信息
    if not ids:
        draw_multiline(
            [
                "No groups available",           # 没有可用轨迹组
                "C: switch to collect mode",      # 切换到收集模式
                "Q: save and quit",                # 保存并退出
            ],
            x=20,
            y=90,
        )
        pygame.display.flip()
        return
    
    # 确保当前索引在有效范围内
    idx = max(0, min(review_index, len(ids) - 1))
    gid = ids[idx]  # 当前轨迹组ID
    
    # 获取当前轨迹组的所有记录
    rows = get_group_rows(gid)
    trajectory = []  # 轨迹点列表
    start_point = None  # 起始点
    end_point = None   # 结束点
    
    # 遍历记录，提取轨迹信息
    for row in rows:
        # 将归一化坐标转换为屏幕坐标
        x, y = denormalize_coord(row["current_x"], row["current_y"])
        tp = int(row["type"])  # 记录类型
        trajectory.append((x, y))  # 添加到轨迹点列表
        
        # 根据类型识别起始点和结束点
        if tp == 1:  # 起始点
            start_point = (x, y)
        elif tp == 2:  # 结束点
            end_point = (x, y)
    
    # 绘制轨迹连线（蓝色，较粗）
    if len(trajectory) > 1:
        pygame.draw.lines(screen, BLUE, False, trajectory, 3)
    
    # 绘制所有采集点（小圆点）
    for i, (x, y) in enumerate(trajectory):
        # 根据点在轨迹中的位置使用不同颜色
        if i == 0:  # 起始点已经在后面绘制，这里跳过
            continue
        elif i == len(trajectory) - 1:  # 结束点已经在后面绘制，这里跳过
            continue
        else:
            # 中间的采集点用淡蓝色小圆点
            pygame.draw.circle(screen, (100, 150, 255), (x, y), 3)
            # 可以选择性地添加白色边框让点更明显
            pygame.draw.circle(screen, WHITE, (x, y), 3, 1)
    
    # 绘制起始点（绿色圆圈带白色边框）
    if start_point:
        pygame.draw.circle(screen, GREEN, start_point, POINT_RADIUS)
        pygame.draw.circle(screen, WHITE, start_point, POINT_RADIUS, 2)
    
    # 绘制结束点（红色圆圈带白色边框）
    if end_point:
        pygame.draw.circle(screen, RED, end_point, POINT_RADIUS)
        pygame.draw.circle(screen, WHITE, end_point, POINT_RADIUS, 2)
    
    # 显示轨迹信息和操作说明
    draw_multiline(
        [
            f"Group {gid} ({idx + 1}/{len(ids)})",  # 组ID和位置
            f"Rows: {len(rows)}",                    # 记录数量
            "A/Left: previous group",               # 上一组
            "D/Right: next group",                  # 下一组
            "X/Delete: delete current group",        # 删除当前组
            "C: switch to collect mode",            # 切换到收集模式
            "Q: save and quit",                     # 保存并退出
        ],
        x=20,
        y=90,
    )
    # 更新显示
    pygame.display.flip()


def begin_collection(mouse_pos):
    """
    开始收集轨迹数据
    
    参数说明：
    - mouse_pos: 鼠标点击位置 (x, y)
    
    功能：
    1. 设置收集状态为True
    2. 记录起始点位置
    3. 记录开始时间
    4. 初始化相关变量
    5. 更新状态提示文字
    """
    global collecting, start_pos, start_time, last_collect_time, pending_moves, trajectory_points, status_text
    
    # 设置收集状态
    collecting = True
    
    # 记录起始点信息
    start_pos = mouse_pos
    start_time = time.time()
    last_collect_time = start_time  # 初始化上次采集时间
    
    # 清空待处理数据
    pending_moves = []
    trajectory_points = [mouse_pos]  # 起始点作为第一个轨迹点
    
    # 更新状态提示
    status_text = "Recording... move mouse and click again to set END"


def finish_collection(end_pos):
    """
    完成轨迹数据收集
    
    参数说明：
    - end_pos: 鼠标结束位置 (x, y)
    
    功能：
    1. 计算轨迹持续时间
    2. 过滤过短的轨迹（防止误点击）
    3. 将轨迹数据转换为标准格式
    4. 保存到全局记录列表
    5. 重置收集状态
    """
    global collecting, start_pos, pending_moves, trajectory_points, status_text, current_group_id, review_index
    
    # 计算轨迹持续时间
    elapsed_time = time.time() - start_time
    
    # 如果时间太短，可能是误点击，直接返回
    if elapsed_time < MIN_FINISH_TIME:
        return
    
    # 将起始点和结束点坐标归一化
    start_norm = normalize_coord(start_pos)
    end_norm = normalize_coord(end_pos)
    
    # 创建轨迹组数据
    group_rows = []
    
    # 添加起始点记录（type=1）
    group_rows.append(
        {
            "group_id": current_group_id,      # 轨迹组ID
            "sequence_id": 0,                  # 序列ID（起始点为0）
            "start_time": 0.0,                # 开始时间（相对时间）
            "current_x": start_norm[0],        # 当前x坐标
            "current_y": start_norm[1],        # 当前y坐标
            "target_x": end_norm[0],           # 目标x坐标
            "target_y": end_norm[1],           # 目标y坐标
            "type": 1,                         # 记录类型（1=起始点）
        }
    )
    
    # 添加移动轨迹记录（type=0）
    seq = 1  # 序列ID从1开始
    for sample_time, norm_x, norm_y in pending_moves:
        group_rows.append(
            {
                "group_id": current_group_id,      # 轨迹组ID
                "sequence_id": seq,                 # 序列ID
                "start_time": round(sample_time, 4), # 开始时间（保留4位小数）
                "current_x": norm_x,               # 当前x坐标
                "current_y": norm_y,               # 当前y坐标
                "target_x": end_norm[0],           # 目标x坐标
                "target_y": end_norm[1],           # 目标y坐标
                "type": 0,                         # 记录类型（0=移动点）
            }
        )
        seq += 1
    
    # 添加结束点记录（type=2）
    group_rows.append(
        {
            "group_id": current_group_id,      # 轨迹组ID
            "sequence_id": seq,                 # 序列ID
            "start_time": round(elapsed_time, 4), # 总时间
            "current_x": end_norm[0],           # 当前x坐标（结束点）
            "current_y": end_norm[1],           # 当前y坐标（结束点）
            "target_x": end_norm[0],           # 目标x坐标（结束点）
            "target_y": end_norm[1],           # 目标y坐标（结束点）
            "type": 2,                         # 记录类型（2=结束点）
        }
    )
    
    # 将轨迹组数据添加到全局记录列表
    all_records.extend(group_rows)
    
    # 打印保存信息
    print(f"Saved group {current_group_id}: rows={len(group_rows)}, duration={elapsed_time:.3f}s")
    
    # 更新下一个轨迹组ID
    current_group_id += 1
    
    # 更新回顾索引到最新轨迹
    ids = get_group_ids()
    review_index = len(ids) - 1 if ids else 0
    
    # 重置收集状态
    collecting = False
    start_pos = None
    pending_moves = []
    trajectory_points = []
    status_text = "Collect mode: click anywhere to set START"


def delete_current_group():
    """
    删除当前回顾的轨迹组
    
    功能：
    1. 获取当前轨迹组ID
    2. 从全局记录中删除该组的所有记录
    3. 更新回顾索引
    4. 打印删除信息
    """
    global all_records, review_index
    
    # 获取所有轨迹组ID
    ids = get_group_ids()
    
    # 如果没有轨迹组，直接返回
    if not ids:
        return
    
    # 获取当前轨迹组ID
    gid = ids[review_index]
    
    # 从全局记录中删除该组的所有记录
    all_records = [r for r in all_records if int(r["group_id"]) != int(gid)]
    
    # 更新回顾索引
    ids_after = get_group_ids()
    if ids_after:
        # 如果还有轨迹组，确保索引在有效范围内
        review_index = min(review_index, len(ids_after) - 1)
    else:
        # 如果没有轨迹组了，重置索引
        review_index = 0
    
    # 打印删除信息
    print(f"Deleted group {gid}")


def save_data():
    """
    保存轨迹数据到CSV文件
    
    功能：
    1. 检查是否有数据需要保存
    2. 创建DataFrame并排序
    3. 生成输出文件名
    4. 保存到CSV文件
    5. 打印保存信息
    """
    # 如果没有数据，直接返回
    if not all_records:
        print("No data to save")
        return
    
    # 创建DataFrame，指定列顺序
    df = pd.DataFrame(
        all_records,
        columns=[
            "group_id",    # 轨迹组ID
            "sequence_id", # 序列ID
            "start_time",  # 开始时间
            "current_x",   # 当前x坐标
            "current_y",   # 当前y坐标
            "target_x",    # 目标x坐标
            "target_y",    # 目标y坐标
            "type",        # 记录类型
        ],
    )
    
    # 按组ID和序列ID排序，重置索引
    df = df.sort_values(["group_id", "sequence_id"]).reset_index(drop=True)
    
    # 生成输出文件名
    output_file = csv_file if csv_file else f"mouse_data_{int(time.time())}.csv"
    
    # 保存到CSV文件
    df.to_csv(output_file, index=False)
    
    # 打印保存信息
    print(f"Saved: {output_file}")
    print(f"Rows: {len(df)}, Groups: {df['group_id'].nunique()}")


# ==================== 主程序开始 ====================

# 初始化运行状态和时钟
running = True
clock = pygame.time.Clock()  # 用于控制帧率

# 打印操作说明
print("Controls:")
print("Collect mode: LeftClick(start/end), V(review), Q(quit)")
print("Review mode: A/D(prev/next), X(delete), C(collect), Q(quit)")

# ==================== 主循环 ====================
while running:
    # 获取当前时间和鼠标位置
    now = time.time()
    mouse_pos = pygame.mouse.get_pos()
    
    # 处理事件
    for event in pygame.event.get():
        # 退出事件
        if event.type == pygame.QUIT:
            running = False
        
        # 键盘事件
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_q:
                # Q键：退出程序
                running = False
            elif event.key == pygame.K_v:
                # V键：切换到回顾模式
                mode = "review"
            elif event.key == pygame.K_c:
                # C键：切换到收集模式
                mode = "collect"
            
            # 回顾模式下的键盘操作
            elif mode == "review":
                ids = get_group_ids()
                if event.key in (pygame.K_a, pygame.K_LEFT) and ids:
                    # A键或左箭头：上一个轨迹组
                    review_index = (review_index - 1) % len(ids)
                elif event.key in (pygame.K_d, pygame.K_RIGHT) and ids:
                    # D键或右箭头：下一个轨迹组
                    review_index = (review_index + 1) % len(ids)
                elif event.key in (pygame.K_x, pygame.K_DELETE):
                    # X键或Delete键：删除当前轨迹组
                    delete_current_group()
        
        # 鼠标事件
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            # 左键点击
            if mode == "collect":
                if not collecting:
                    # 如果没有在收集，开始收集
                    begin_collection(event.pos)
                else:
                    # 如果正在收集，完成收集
                    finish_collection(event.pos)
    
    # 实时采集鼠标轨迹数据
    if mode == "collect" and collecting and now - last_collect_time >= COLLECT_INTERVAL:
        # 计算相对开始时间
        elapsed = now - start_time
        
        # 获取归一化坐标
        norm_x, norm_y = normalize_coord(mouse_pos)
        
        # 只有当鼠标位置有明显变化时才记录（避免重复记录）
        if not trajectory_points or abs(mouse_pos[0] - trajectory_points[-1][0]) >= 1 or abs(mouse_pos[1] - trajectory_points[-1][1]) >= 1:
            # 添加到待处理移动列表
            pending_moves.append((elapsed, norm_x, norm_y))
            # 添加到轨迹点列表（用于绘制）
            trajectory_points.append(mouse_pos)
        
        # 更新上次采集时间
        last_collect_time = now
    
    # 根据当前模式绘制相应界面
    if mode == "collect":
        draw_collect_screen()
    else:
        draw_review_screen()
    
    # 控制帧率为60FPS
    # clock.tick(60)

# ==================== 程序结束 ====================

# 保存数据
save_data()

# 退出Pygame
pygame.quit()
