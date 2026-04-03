"""
Conway's Game of Life — Enhanced Edition
=========================================
Features:
  • Cell aging with 4-stage color gradient (New → Young → Mature → Old)
  • Pattern stamp library with ghost preview (Glider, LWSS, Pulsar, Gosper Gun…)
  • Live population graph (sparkline) in the HUD
  • Drag-to-draw / right-drag-to-erase (works while running too)
  • Adjustable speed, toggleable grid lines

Controls:
  SPACE        — Pause / Resume
  R            — New random grid
  C            — Clear grid
  + / -        — Speed up / slow down
  G            — Toggle grid lines
  Left-drag    — Draw cells
  Right-drag   — Erase cells
  Click pattern button → click grid to stamp
  ESC          — Deselect pattern / Quit
"""

import sys
import pygame
import numpy as np
from collections import deque

WINDOW_W  = 1200
WINDOW_H  = 800
SIDEBAR_W = 190
PANEL_H   = 115
GRID_W    = WINDOW_W - SIDEBAR_W  
GRID_H    = WINDOW_H - PANEL_H     

CELL_SIZE = 10
COLS      = GRID_W // CELL_SIZE    
ROWS      = GRID_H // CELL_SIZE   

INITIAL_DENSITY = 0.28
FPS_MIN, FPS_MAX, FPS_DEFAULT = 2, 60, 12
MAX_HISTORY = 400   
MAX_AGE     = 80   

C_BG          = (10,  10,  22)
C_PANEL       = (16,  16,  30)
C_SIDEBAR     = (20,  20,  36)
C_GRID        = (26,  26,  42)
C_ACCENT      = (60, 200, 120)
C_TEXT = (240, 240, 255)
C_DIM  = (160, 160, 200)
C_ACCENT = (80, 255, 160)   # optional: make headings pop more
C_SELECTED    = (255, 200,  50)
C_GRAPH_LINE  = (70, 175, 255)
C_GRAPH_FILL  = (25,  65, 130, 160)  
AGE_STOPS = [
    (80,  255, 160),   
    (250, 225,  60),   
    (255, 100,  35),  
    (170,  50, 220),   
]


def _lerp_color(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def age_to_color(age: int) -> tuple:
    if age <= 0:
        return C_BG
    t   = min(age / MAX_AGE, 1.0)
    n   = len(AGE_STOPS) - 1
    idx = min(int(t * n), n - 1)
    return _lerp_color(AGE_STOPS[idx], AGE_STOPS[idx + 1], t * n - idx)


COLOR_LUT = [age_to_color(a) for a in range(MAX_AGE + 2)]


PATTERNS: dict[str, list[tuple[int, int]]] = {
    "Glider": [
        (0,1),(1,2),(2,0),(2,1),(2,2),
    ],
    "LWSS": [
        (0,1),(0,2),(0,3),(0,4),
        (1,0),(1,4),
        (2,4),
        (3,0),(3,3),
    ],
    "Blinker": [(0,0),(0,1),(0,2)],
    "Toad": [
        (0,1),(0,2),(0,3),
        (1,0),(1,1),(1,2),
    ],
    "Beacon": [
        (0,0),(0,1),(1,0),
        (2,3),(3,2),(3,3),
    ],
    "Pulsar": [
        (0,2),(0,3),(0,4),(0,8),(0,9),(0,10),
        (2,0),(2,5),(2,7),(2,12),
        (3,0),(3,5),(3,7),(3,12),
        (4,0),(4,5),(4,7),(4,12),
        (5,2),(5,3),(5,4),(5,8),(5,9),(5,10),
        (7,2),(7,3),(7,4),(7,8),(7,9),(7,10),
        (8,0),(8,5),(8,7),(8,12),
        (9,0),(9,5),(9,7),(9,12),
        (10,0),(10,5),(10,7),(10,12),
        (12,2),(12,3),(12,4),(12,8),(12,9),(12,10),
    ],
    "R-pentomino": [(0,1),(0,2),(1,0),(1,1),(2,1)],
    "Diehard": [
        (0,6),
        (1,0),(1,1),
        (2,1),(2,5),(2,6),(2,7),
    ],
    "Acorn": [
        (0,1),
        (1,3),
        (2,0),(2,1),(2,4),(2,5),(2,6),
    ],
    "Gosper Gun": [
        (0,24),
        (1,22),(1,24),
        (2,12),(2,13),(2,20),(2,21),(2,34),(2,35),
        (3,11),(3,15),(3,20),(3,21),(3,34),(3,35),
        (4, 0),(4, 1),(4,10),(4,16),(4,20),(4,21),
        (5, 0),(5, 1),(5,10),(5,14),(5,16),(5,17),(5,22),(5,24),
        (6,10),(6,16),(6,24),
        (7,11),(7,15),
        (8,12),(8,13),
    ],
    "Block": [(0,0),(0,1),(1,0),(1,1)],
    "Beehive": [
        (0,1),(0,2),(1,0),(1,3),(2,1),(2,2),
    ],
}


def random_grid() -> np.ndarray:
    return (np.random.rand(ROWS, COLS) < INITIAL_DENSITY).astype(np.uint8)


def empty_grid() -> np.ndarray:
    return np.zeros((ROWS, COLS), dtype=np.uint8)


def step(grid: np.ndarray, age: np.ndarray):
    nbrs = sum(
        np.roll(np.roll(grid, dr, 0), dc, 1)
        for dr in (-1, 0, 1) for dc in (-1, 0, 1)
        if (dr, dc) != (0, 0)
    )
    birth    = (grid == 0) & (nbrs == 3)
    survival = (grid == 1) & ((nbrs == 2) | (nbrs == 3))
    new_grid = (birth | survival).astype(np.uint8)
    new_age  = np.zeros_like(age)
    new_age[survival] = age[survival] + 1
    new_age[birth]    = 1
    return new_grid, new_age


def stamp(grid, age, name, cy, cx):
    cells = PATTERNS.get(name, [])
    if not cells:
        return
    r_off = cy - max(r for r, _ in cells) // 2
    c_off = cx - max(c for _, c in cells) // 2
    for dr, dc in cells:
        r, c = r_off + dr, c_off + dc
        if 0 <= r < ROWS and 0 <= c < COLS:
            grid[r, c] = 1
            age[r, c]  = 1


def draw_grid(surface, grid, age, show_lines):
    surface.fill(C_BG)
    alive_ys, alive_xs = np.where(grid == 1)
    for gy, gx in zip(alive_ys.tolist(), alive_xs.tolist()):
        color = COLOR_LUT[min(int(age[gy, gx]), MAX_AGE + 1)]
        pygame.draw.rect(surface, color,
                         (gx * CELL_SIZE, gy * CELL_SIZE,
                          CELL_SIZE - 1, CELL_SIZE - 1))
    if show_lines:
        for cx in range(0, GRID_W, CELL_SIZE):
            pygame.draw.line(surface, C_GRID, (cx, 0), (cx, GRID_H))
        for cy in range(0, GRID_H, CELL_SIZE):
            pygame.draw.line(surface, C_GRID, (0, cy), (GRID_W, cy))


def draw_ghost(surface, name, mouse_pos):
    """Semi-transparent preview of a pattern under the cursor."""
    mx, my = mouse_pos
    if my >= GRID_H or mx >= GRID_W:
        return
    cells = PATTERNS.get(name, [])
    if not cells:
        return
    gcx = mx // CELL_SIZE
    gcy = my // CELL_SIZE
    r_off = gcy - max(r for r, _ in cells) // 2
    c_off = gcx - max(c for _, c in cells) // 2
    ghost = pygame.Surface((CELL_SIZE - 1, CELL_SIZE - 1), pygame.SRCALPHA)
    ghost.fill((255, 200, 50, 130))
    for dr, dc in cells:
        r, c = r_off + dr, c_off + dc
        if 0 <= r < ROWS and 0 <= c < COLS:
            surface.blit(ghost, (c * CELL_SIZE, r * CELL_SIZE))


def draw_population_graph(surface, history, rect, font):
    pygame.draw.rect(surface, (12, 12, 26), rect)
    pygame.draw.rect(surface, C_DIM, rect, 1)
    if len(history) < 2:
        return
    max_pop = max(history) or 1
    w, h = rect.width - 2, rect.height - 4

    def pt(i):
        x = rect.x + 1 + int(i / (len(history) - 1) * w)
        y = rect.y + 2 + h - int(history[i] / max_pop * h)
        return x, y

    pts = [pt(i) for i in range(len(history))]

    fill_surf = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    fill_pts  = ([(1, rect.height - 2)]
                 + [(p[0] - rect.x, p[1] - rect.y) for p in pts]
                 + [(rect.width - 1, rect.height - 2)])
    pygame.draw.polygon(fill_surf, (25, 70, 145, 155), fill_pts)
    surface.blit(fill_surf, (rect.x, rect.y))

    pygame.draw.lines(surface, C_GRAPH_LINE, False, pts, 2)

    surface.blit(font.render("Population", True, C_DIM), (rect.x + 4, rect.y + 3))
    surface.blit(font.render(str(max_pop), True, C_DIM), (rect.right - 45, rect.y + 3))


def draw_sidebar(surface, buttons, font, small_font):
    pygame.draw.rect(surface, C_SIDEBAR, (GRID_W, 0, SIDEBAR_W, WINDOW_H - PANEL_H))
    pygame.draw.line(surface, C_ACCENT, (GRID_W, 0), (GRID_W, WINDOW_H), 2)

    title = font.render("✦ PATTERNS", True, C_ACCENT)
    surface.blit(title, (GRID_W + 12, 14))

    for btn in buttons:
        col   = C_SELECTED if btn["sel"] else C_SIDEBAR
        bord  = C_SELECTED if btn["sel"] else C_DIM
        tcolor = (20, 20, 30) if btn["sel"] else C_TEXT
        pygame.draw.rect(surface, col,  btn["rect"], border_radius=4)
        pygame.draw.rect(surface, bord, btn["rect"], 1, border_radius=4)
        label = small_font.render(btn["name"], True, tcolor)
        lw, lh = label.get_size()
        surface.blit(label, (btn["rect"].x + (btn["rect"].w - lw) // 2,
                              btn["rect"].y + (btn["rect"].h - lh) // 2))

    hint_y = buttons[-1]["rect"].bottom + 14 if buttons else 60
    for line in ("Click to select,", "then click grid", "to place pattern."):
        surface.blit(small_font.render(line, True, C_DIM), (GRID_W + 10, hint_y))
        hint_y += 16


def draw_panel(surface, font, small_font, paused, fps, fps_target,
               generation, alive, show_lines, pop_history):
    py = GRID_H
    pygame.draw.rect(surface, C_PANEL, (0, py, WINDOW_W, PANEL_H))
    pygame.draw.line(surface, C_ACCENT, (0, py), (GRID_W, py), 1)

    sc = (255, 90, 90) if paused else C_ACCENT
    surface.blit(font.render("⏸ PAUSED" if paused else "▶ RUNNING", True, sc),
                 (12, py + 8))

    for i, (label, val) in enumerate([
        ("Gen",   f"{generation:>7}"),
        ("Alive", f"{alive:>7}"),
        ("Speed", f"{fps_target:>3} fps"),
    ]):
        y_off = py + 32 + i * 22
        surface.blit(small_font.render(label, True, C_DIM),   (12, y_off))
        surface.blit(small_font.render(val,   True, C_TEXT), (62, y_off))

    graph_rect = pygame.Rect(178, py + 8, 460, PANEL_H - 18)
    draw_population_graph(surface, list(pop_history), graph_rect, small_font)

    lx = 658
    surface.blit(small_font.render("Cell age:", True, C_DIM), (lx, py + 10))
    lx += 72
    for label, color in zip(["New", "Young", "Mature", "Old"], AGE_STOPS):
        pygame.draw.rect(surface, color, (lx, py + 12, 11, 11))
        surface.blit(small_font.render(label, True, C_TEXT), (lx + 14, py + 10))
        lx += 72

    hints = [
        "[SPACE] pause   [R] random   [C] clear   [+/-] speed   [G] grid",
        "[Left-drag] draw   [Right-drag] erase   [ESC] deselect / quit",
    ]
    for i, h in enumerate(hints):
        surface.blit(small_font.render(h, True, C_DIM), (658, py + 52 + i * 18))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Conway's Game of Life — Enhanced")

    font       = pygame.font.SysFont("monospace", 16, bold=True)
    small_font = pygame.font.SysFont("monospace", 14, bold=True)
    clock      = pygame.time.Clock()

    grid       = random_grid()
    age        = grid.copy().astype(np.int32)
    paused     = False
    show_lines = False
    fps_target = FPS_DEFAULT
    generation = 0
    sel_pattern: str | None = None
    pop_history = deque(maxlen=MAX_HISTORY)

    buttons = []
    bx, by = GRID_W + 8, 44
    bw, bh = SIDEBAR_W - 16, 27
    for name in PATTERNS:
        buttons.append({"name": name,
                        "rect": pygame.Rect(bx, by, bw, bh),
                        "sel":  False})
        by += bh + 5

    grid_surf = pygame.Surface((GRID_W, GRID_H))

    running = True
    while running:
        clock.tick(fps_target)

        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                k = event.key
                if   k == pygame.K_ESCAPE:
                    if sel_pattern:
                        sel_pattern = None
                        for b in buttons: b["sel"] = False
                    else:
                        running = False
                elif k == pygame.K_SPACE:
                    paused = not paused
                elif k == pygame.K_r:
                    grid = random_grid(); age = grid.copy().astype(np.int32)
                    generation = 0; pop_history.clear()
                elif k == pygame.K_c:
                    grid = empty_grid(); age = np.zeros_like(age)
                    generation = 0; pop_history.clear(); paused = True
                elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    fps_target = min(fps_target + 5, FPS_MAX)
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    fps_target = max(fps_target - 5, FPS_MIN)
                elif k == pygame.K_g:
                    show_lines = not show_lines

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos

                
                if mx >= GRID_W and my < WINDOW_H - PANEL_H:
                    for b in buttons:
                        if b["rect"].collidepoint(event.pos):
                            toggled = b["name"]
                            for ob in buttons: ob["sel"] = False
                            if sel_pattern != toggled:
                                b["sel"]    = True
                                sel_pattern = toggled
                            else:
                                sel_pattern = None

                
                elif my < GRID_H and mx < GRID_W:
                    cx, cy = mx // CELL_SIZE, my // CELL_SIZE
                    if sel_pattern:
                        stamp(grid, age, sel_pattern, cy, cx)
                    elif event.button == 1:
                        grid[cy, cx] = 1; age[cy, cx] = 1
                    elif event.button == 3:
                        grid[cy, cx] = 0; age[cy, cx] = 0

        
        if not sel_pattern:
            mb = pygame.mouse.get_pressed()
            if mb[0] or mb[2]:
                mx, my = pygame.mouse.get_pos()
                if my < GRID_H and mx < GRID_W:
                    cx, cy = mx // CELL_SIZE, my // CELL_SIZE
                    if 0 <= cx < COLS and 0 <= cy < ROWS:
                        if mb[0]:
                            grid[cy, cx] = 1
                            age[cy, cx]  = max(1, int(age[cy, cx]))
                        else:
                            grid[cy, cx] = 0
                            age[cy, cx]  = 0

       
        if not paused:
            grid, age = step(grid, age)
            generation += 1

        pop_history.append(int(grid.sum()))

        
        draw_grid(grid_surf, grid, age, show_lines)
        if sel_pattern:
            draw_ghost(grid_surf, sel_pattern, pygame.mouse.get_pos())
        screen.blit(grid_surf, (0, 0))

        draw_sidebar(screen, buttons, font, small_font)
        draw_panel(screen, font, small_font, paused,
                   int(clock.get_fps()), fps_target,
                   generation, pop_history[-1] if pop_history else 0,
                   show_lines, pop_history)

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()