import pygame
import numpy as np
import pandas as pd
import random
import time
import os
import sys

pygame.init()

WIDTH, HEIGHT = 1920, 1080
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Mouse Movement Data Collection")
screen.fill((0, 0, 0))
pygame.display.flip()

csv_file = None
if len(sys.argv) > 1:
    csv_file = sys.argv[1]
    if os.path.exists(csv_file):
        print(f"Loading existing data from: {csv_file}")
    else:
        print(f"File not found: {csv_file}, will create new file")
        csv_file = None

WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 100, 255)
YELLOW = (255, 255, 0)

POINT_RADIUS = 15
COLLECT_INTERVAL = 0.001
DETECT_RADIUS = 30

data_records = []

if csv_file and os.path.exists(csv_file):
    existing_df = pd.read_csv(csv_file)
    max_group_id = int(existing_df['group_id'].max())
    current_group_id = max_group_id + 1
    print(f"Continuing from group_id: {current_group_id}")
else:
    current_group_id = 0

is_collecting = False

start_pos = None
end_pos = None
start_time = 0
sequence_counter = 0

trajectory_points = []
status_text = "Click GREEN to start"

def generate_points():
    margin = 100
    x = random.randint(margin, WIDTH - margin)
    y = random.randint(margin, HEIGHT - margin)
    return (x, y)

def draw_points(start, end, trajectory=None):
    screen.fill((0, 0, 0))
    
    if trajectory and len(trajectory) > 1:
        pygame.draw.lines(screen, BLUE, False, trajectory, 2)
    
    if start:
        pygame.draw.circle(screen, GREEN, start, POINT_RADIUS)
        pygame.draw.circle(screen, WHITE, start, POINT_RADIUS, 2)
    
    if end:
        pygame.draw.circle(screen, RED, end, POINT_RADIUS)
        pygame.draw.circle(screen, WHITE, end, POINT_RADIUS, 2)
    
    font = pygame.font.Font(None, 36)
    text = font.render(status_text, True, YELLOW)
    screen.blit(text, (WIDTH // 2 - text.get_width() // 2, 50))
    
    group_text = f"Group ID: {current_group_id}"
    group_surf = font.render(group_text, True, YELLOW)
    screen.blit(group_surf, (WIDTH // 2 - group_surf.get_width() // 2, 90))
    
    pygame.display.flip()

def normalize_coord(coord):
    return (coord[0] / WIDTH, coord[1] / HEIGHT)

def save_data():
    if not data_records:
        print("No data to save")
        return
    
    df = pd.DataFrame(data_records, columns=[
        'group_id', 'sequence_id', 'start_time', 
        'current_x', 'current_y', 'target_x', 'target_y', 'type'
    ])
    
    os.makedirs('.', exist_ok=True)
    
    if csv_file and os.path.exists(csv_file):
        existing_df = pd.read_csv(csv_file)
        combined_df = pd.concat([existing_df, df], ignore_index=True)
        combined_df.to_csv(csv_file, index=False)
        print(f"Data appended to: {csv_file}")
    else:
        filename = f'mouse_data_{int(time.time())}.csv'
        df.to_csv(filename, index=False)
        print(f"Data saved to: {filename}")
    
    print(f"Total records: {len(df)}, Groups: {df['group_id'].nunique()}")

def check_point_in_radius(pos, target, radius=DETECT_RADIUS):
    if pos is None or target is None:
        return False
    dist = ((pos[0] - target[0])**2 + (pos[1] - target[1])**2)**0.5
    return dist <= radius

print("Instructions:")
print("  - Click GREEN point to START recording")
print("  - Move mouse to RED point to FINISH recording (auto)")
print("  - Press 'R' to reset and generate new points")
print("  - Press 'Q' to quit and save data")
print()

running = True
last_collect_time = 0

while running:
    current_time = time.time()
    mouse_pos = pygame.mouse.get_pos()
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_q:
                running = False
            elif event.key == pygame.K_r:
                start_pos = None
                end_pos = None
                is_collecting = False
                trajectory_points.clear()
                status_text = "Click GREEN to start"
                draw_points(None, None)
                print("Reset - new points generated")
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1 and not is_collecting and start_pos and end_pos:
                click_pos = pygame.mouse.get_pos()
                if check_point_in_radius(click_pos, start_pos):
                    is_collecting = True
                    start_time = current_time
                    trajectory_points.clear()
                    status_text = "Recording... Move to RED!"
                    
                    norm_start = normalize_coord(start_pos)
                    norm_end = normalize_coord(end_pos)
                    
                    data_records.append([
                        current_group_id, 0, 0.0,
                        norm_start[0], norm_start[1],
                        norm_end[0], norm_end[1], 1
                    ])
                    
                    sequence_counter = 1
                    last_collect_time = current_time
                    print(f"Group {current_group_id}: Started")
    
    if is_collecting and start_pos and end_pos:
        if check_point_in_radius(mouse_pos, end_pos):
            is_collecting = False
            
            elapsed_time = current_time - start_time
            norm_end = normalize_coord(end_pos)
            norm_current = normalize_coord(mouse_pos)
            # if elapsed_time < 0.03:
            #     is_collecting = False
            #     start_pos = None
            #     end_pos = None
            #     trajectory_points.clear()
            #     status_text = "Click GREEN to start"
            #     draw_points(None, None)
            #     continue
            data_records.append([
                current_group_id, sequence_counter, round(elapsed_time, 4),
                norm_current[0], norm_current[1],
                norm_current[0], norm_current[1], 2
            ])
            
            print(f"Group {current_group_id}: Finished! Time: {elapsed_time:.3f}s, Points: {sequence_counter + 1}")
            current_group_id += 1
            
            time.sleep(0.3)
            start_pos = None
            end_pos = None
            trajectory_points.clear()
            status_text = "Click GREEN to start"
            draw_points(None, None)
        
        elif current_time - last_collect_time >= COLLECT_INTERVAL:
            elapsed_time = current_time - start_time
            norm_current = normalize_coord(mouse_pos)
            norm_end = normalize_coord(end_pos)
            
            if len(trajectory_points) > 0:
                last_x, last_y = trajectory_points[-1]
                # 更小的位置变化阈值，适应0.001秒采样
                if abs(mouse_pos[0] - last_x) < 1 and abs(mouse_pos[1] - last_y) < 1:
                    last_collect_time = current_time
                    continue
            
            data_records.append([
                current_group_id, sequence_counter, round(elapsed_time, 4),
                norm_current[0], norm_current[1],
                norm_end[0], norm_end[1], 0
            ])
            
            trajectory_points.append(mouse_pos)
            sequence_counter += 1
            last_collect_time = current_time
        
        draw_points(start_pos, end_pos, trajectory_points)
    else:
        if start_pos is None and end_pos is None:
            start_pos = generate_points()
            end_pos = generate_points()
            while end_pos == start_pos:
                end_pos = generate_points()
            draw_points(start_pos, end_pos)
        else:
            draw_points(start_pos, end_pos)

    time.sleep(0.0001)

save_data()
pygame.quit()
