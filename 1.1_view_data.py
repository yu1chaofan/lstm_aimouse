import pygame
import pandas as pd
import sys
import os
import time

pygame.init()

WIDTH, HEIGHT = 1920, 1080
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Mouse Movement Data Viewer")
screen.fill((0, 0, 0))
pygame.display.flip()

pygame.key.set_repeat(200, 50)

WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 100, 255)
YELLOW = (255, 255, 0)
CYAN = (0, 255, 255)

POINT_RADIUS = 10

if len(sys.argv) < 2:
    print("Usage: python 1.1_view_data.py <csv_file>")
    print("Example: python 1.1_view_data.py mouse_data_1773813299.csv")
    pygame.quit()
    sys.exit(1)

csv_file = sys.argv[1]
if not os.path.exists(csv_file):
    print(f"File not found: {csv_file}")
    pygame.quit()
    sys.exit(1)

df = pd.read_csv(csv_file)
print(f"Loaded: {csv_file}")
print(f"Total groups: {df['group_id'].nunique()}")
print(f"Total records: {len(df)}")

group_ids = sorted(df['group_id'].unique())
current_idx = 0

def denormalize_coord(norm_x, norm_y):
    return (int(norm_x * WIDTH), int(norm_y * HEIGHT))

def draw_group(group_id):
    screen.fill((0, 0, 0))
    
    group_data = df[df['group_id'] == group_id].sort_values('sequence_id')
    
    if len(group_data) == 0:
        return
    
    start_point = None
    end_point = None
    trajectory = []
    
    for _, row in group_data.iterrows():
        x, y = denormalize_coord(row['current_x'], row['current_y'])
        
        if row['type'] == 1:
            start_point = (x, y)
            trajectory.append((x, y))
        elif row['type'] == 2:
            end_point = (x, y)
            trajectory.append((x, y))
        elif row['type'] == 0:
            trajectory.append((x, y))
    
    if len(trajectory) > 1:
        pygame.draw.lines(screen, BLUE, False, trajectory, 3)
    
    if start_point:
        pygame.draw.circle(screen, GREEN, start_point, POINT_RADIUS)
        pygame.draw.circle(screen, WHITE, start_point, POINT_RADIUS, 2)
    
    if end_point:
        pygame.draw.circle(screen, RED, end_point, POINT_RADIUS)
        pygame.draw.circle(screen, WHITE, end_point, POINT_RADIUS, 2)
    
    for i, row in group_data.iterrows():
        if row['type'] == 0:
            x, y = denormalize_coord(row['current_x'], row['current_y'])
            pygame.draw.circle(screen, CYAN, (x, y), 3)
    
    font_title = pygame.font.Font(None, 48)
    font_info = pygame.font.Font(None, 36)
    
    title = f"Group {group_id} ({current_idx + 1}/{len(group_ids)})"
    title_surf = font_title.render(title, True, WHITE)
    screen.blit(title_surf, (WIDTH // 2 - title_surf.get_width() // 2, 30))
    
    move_points = len(group_data[group_data['type'] == 0])
    info_lines = [
        f"Records: {len(group_data)}",
        f"Start: {start_point} (type=1)",
        f"End: {end_point} (type=2)",
        f"Move points: {move_points}",
        "",
        "Controls: [A] Previous | [D] Next | [R] Delete | [Q] Quit"
    ]
    
    for i, line in enumerate(info_lines):
        text = font_info.render(line, True, YELLOW)
        screen.blit(text, (50, 120 + i * 35))
    
    pygame.display.flip()

def delete_group(group_id):
    global df, group_ids, current_idx
    
    df = df[df['group_id'] != group_id]
    group_ids = sorted(df['group_id'].unique())
    
    if current_idx >= len(group_ids):
        current_idx = max(0, len(group_ids) - 1)
    
    print(f"Deleted group {group_id}")

print("\nControls:")
print("  [A] Previous group")
print("  [D] Next group")
print("  [R] Delete current group")
print("  [Q] Quit and save")
print()

draw_group(group_ids[current_idx])

running = True
clock = pygame.time.Clock()

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE or event.key == pygame.K_q:
                running = False
            elif event.key == pygame.K_a or event.key == pygame.K_LEFT:
                if group_ids:
                    current_idx = (current_idx - 1) % len(group_ids)
                    draw_group(group_ids[current_idx])
                    print(f"Viewing group {group_ids[current_idx]}")
            elif event.key == pygame.K_d or event.key == pygame.K_RIGHT:
                if group_ids:
                    current_idx = (current_idx + 1) % len(group_ids)
                    draw_group(group_ids[current_idx])
                    print(f"Viewing group {group_ids[current_idx]}")
            elif event.key == pygame.K_r:
                if group_ids:
                    deleted_id = group_ids[current_idx]
                    delete_group(group_ids[current_idx])
                    if len(group_ids) == 0:
                        print("No more groups!")
                        running = False
                    else:
                        draw_group(group_ids[current_idx])
                        print(f"Viewing group {group_ids[current_idx]}")
    
    clock.tick(30)

if len(df) > 0:
    new_filename = csv_file.replace('.csv', '_viewed.csv')
    df.to_csv(new_filename, index=False)
    print(f"Saved to: {new_filename}")
else:
    print("All groups deleted, no file saved")

pygame.quit()
