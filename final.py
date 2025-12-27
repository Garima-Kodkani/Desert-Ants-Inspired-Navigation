import math
import pygame
import numpy as np

pygame.init()

W, H = 760, 620
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("Ant PI demo (ideal)")

BX, BY = 20, 40
BW, BH = 720, 470
BORDER = 3

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
GREEN = (0, 200, 0)
DGREEN = (0, 120, 0)
YELLOW = (240, 200, 0)
ORANGE = (255, 140, 0)
GRAY = (120, 120, 120)
LGRAY = (200, 200, 200)

F1 = pygame.font.SysFont("segoeuisemilight", 16)
F2 = pygame.font.SysFont("segoeuisemilight", 18)
clock = pygame.time.Clock()

rng = np.random.default_rng(7)

# compass scan (ideal: no noise)
N_SCAN = 180
A_SCAN = np.linspace(0.0, 2 * math.pi, N_SCAN, endpoint=False)
POL = 0.35
EPS = 1e-9

STEP = 2.8
TURN_EXPLORE = math.radians(14)  # random exploration turn range
WALL_MARGIN = 12

HOME_R = 11
FOOD_R = 12
SIGHT_R = 60  # big enough for this window

PANEL_Y = 525
PLOT_X, PLOT_Y = 360, PANEL_Y + 8
PLOT_W, PLOT_H = 380, 60


class Button:
    def __init__(self, x, y, w, h, label="NEXT", color=BLACK):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.label = label
        self.color = color

    def draw(self):
        pygame.draw.rect(screen, self.color, (self.x, self.y, self.w, self.h), border_radius=6)
        t = F2.render(self.label, True, WHITE)
        r = t.get_rect(center=(self.x + self.w / 2, self.y + self.h / 2))
        screen.blit(t, r)

    def hit(self, mx, my):
        return self.x <= mx <= self.x + self.w and self.y <= my <= self.y + self.h


def inside(x, y):
    return (BX + BORDER < x < BX + BW - BORDER) and (BY + BORDER < y < BY + BH - BORDER)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def unwrap_pi(a_mod_pi, prev):
    cands = [a_mod_pi, a_mod_pi + math.pi, a_mod_pi - math.pi]
    return min(cands, key=lambda c: abs(wrap(c - prev)))


def clamp(p):
    x, y = p
    x = max(BX + BORDER + 1, min(x, BX + BW - BORDER - 1))
    y = max(BY + BORDER + 1, min(y, BY + BH - BORDER - 1))
    return x, y


def d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def arrow(p, ang, color, L=55):
    x, y = p
    tx = x + L * math.cos(ang)
    ty = y + L * math.sin(ang)
    pygame.draw.line(screen, color, (x, y), (tx, ty), 2)
    a = math.atan2(ty - y, tx - x)
    for da in (math.radians(150), -math.radians(150)):
        ax = tx + 10 * math.cos(a + da)
        ay = ty + 10 * math.sin(a + da)
        pygame.draw.line(screen, color, (tx, ty), (ax, ay), 2)


def draw_ant(p, ang):
    x, y = int(p[0]), int(p[1])
    pygame.draw.circle(screen, BLACK, (x, y), 5)
    hx = x + int(14 * math.cos(ang))
    hy = y + int(14 * math.sin(ang))
    pygame.draw.line(screen, BLACK, (x, y), (hx, hy), 2)


def compass(theta_abs, sun_abs, prev_abs=None, want_scan=False):
    rel = wrap(theta_abs - sun_abs)

    m = POL * np.cos(2 * (rel - A_SCAN))
    i0 = np.clip(1.0 + m, EPS, None)
    i1 = np.clip(1.0 - m, EPS, None)
    p = np.log(i0 / i1)

    C = float(np.sum(p * np.cos(2 * A_SCAN)))
    S = float(np.sum(p * np.sin(2 * A_SCAN)))
    rel_hat_mod = 0.5 * math.atan2(S, C)

    if prev_abs is None:
        rel_hat = rel_hat_mod
    else:
        prev_rel = wrap(prev_abs - sun_abs)
        rel_hat = unwrap_pi(rel_hat_mod, prev_rel)

    abs_hat = wrap(rel_hat + sun_abs)
    return (abs_hat, rel_hat, p) if want_scan else (abs_hat, rel_hat, None)


def draw_scan(p_vals, rel_hat):
    pygame.draw.rect(screen, WHITE, (PLOT_X, PLOT_Y, PLOT_W, PLOT_H))
    pygame.draw.rect(screen, LGRAY, (PLOT_X, PLOT_Y, PLOT_W, PLOT_H), 1)

    if p_vals is None:
        screen.blit(F1.render("scan plot appears while running", True, GRAY), (PLOT_X + 8, PLOT_Y + 20))
        return

    p = np.asarray(p_vals, dtype=float)
    pmin, pmax = float(np.min(p)), float(np.max(p))
    pn = np.zeros_like(p) if abs(pmax - pmin) < 1e-12 else (2 * (p - pmin) / (pmax - pmin) - 1.0)

    pts = []
    for i in range(len(pn)):
        x = PLOT_X + int(i * (PLOT_W - 1) / (len(pn) - 1))
        mid = PLOT_Y + PLOT_H // 2
        y = mid - int(pn[i] * (PLOT_H // 2 - 4))
        pts.append((x, y))
    if len(pts) >= 2:
        pygame.draw.lines(screen, BLUE, False, pts, 2)

    a = rel_hat % (2 * math.pi)
    xm = PLOT_X + int((a / (2 * math.pi)) * (PLOT_W - 1))
    pygame.draw.line(screen, ORANGE, (xm, PLOT_Y), (xm, PLOT_Y + PLOT_H), 2)
    screen.blit(F1.render("p(a)=log(i0/i1), orange=rel_hat", True, GRAY), (PLOT_X + 8, PLOT_Y - 16))


# HOME -> SUN -> FOOD -> OUT -> HOME_RUN -> DONE
stage = "HOME"
home = None
sun_pt = None
foods = []
hit = None
target = None

pos = None
th = 0.0
th_hat_prev = None
sun_ang = 0.0

x_est, y_est = 0.0, 0.0
trail_out, trail_home = [], []

scan_p = None
rel_hat_last = 0.0
sun_est_last = None

btn = Button(20, PANEL_Y, 160, 55, label="NEXT")
hint = "R reset | U undo food | ESC quit"


def reset():
    global stage, home, sun_pt, foods, hit, target
    global pos, th, th_hat_prev, sun_ang
    global x_est, y_est, trail_out, trail_home
    global scan_p, rel_hat_last, sun_est_last

    stage = "HOME"
    home = None
    sun_pt = None
    foods = []
    hit = None
    target = None

    pos = None
    th = 0.0
    th_hat_prev = None
    sun_ang = 0.0

    x_est, y_est = 0.0, 0.0
    trail_out, trail_home = [], []

    scan_p = None
    rel_hat_last = 0.0
    sun_est_last = None

    btn.label = "NEXT"
    btn.color = BLACK


reset()

running = True
while running:
    clock.tick(60)

    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            running = False

        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                running = False
            elif e.key == pygame.K_r:
                reset()
            elif e.key == pygame.K_u and stage == "FOOD" and foods:
                foods.pop()

        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            mx, my = pygame.mouse.get_pos()

            if btn.hit(mx, my):
                if stage == "HOME" and home is not None:
                    stage = "SUN"
                elif stage == "SUN" and sun_pt is not None:
                    stage = "FOOD"
                elif stage == "FOOD" and foods:
                    stage = "OUT"
                    btn.label = "RUNNING"

                    pos = home
                    th = float(rng.uniform(-math.pi, math.pi))
                    th_hat_prev = None

                    x_est, y_est = 0.0, 0.0
                    trail_out, trail_home = [pos], []
                    hit = None
                    target = None

                    sun_ang = math.atan2(sun_pt[1] - home[1], sun_pt[0] - home[0])
                    scan_p = None
                    sun_est_last = None
                continue

            if inside(mx, my):
                if stage == "HOME":
                    home = (mx, my)
                elif stage == "SUN":
                    sun_pt = (mx, my)
                elif stage == "FOOD":
                    foods.append((mx, my))

    if stage in ("OUT", "HOME_RUN") and pos is not None:
        if stage == "OUT":
            if target is None and foods:
                nearest = min(range(len(foods)), key=lambda i: d(pos, foods[i]))
                if d(pos, foods[nearest]) <= SIGHT_R:
                    target = nearest

            if target is not None:
                fx, fy = foods[target]
                th = math.atan2(fy - pos[1], fx - pos[0])
            else:
                th = wrap(th + rng.uniform(-TURN_EXPLORE, TURN_EXPLORE))
        else:
            th = math.atan2(-y_est, -x_est)

        if pos[0] < BX + WALL_MARGIN:
            th = wrap(th + math.radians(25))
        if pos[0] > BX + BW - WALL_MARGIN:
            th = wrap(th - math.radians(25))
        if pos[1] < BY + WALL_MARGIN:
            th = wrap(th + math.radians(25))
        if pos[1] > BY + BH - WALL_MARGIN:
            th = wrap(th - math.radians(25))

        pos = clamp((pos[0] + STEP * math.cos(th), pos[1] + STEP * math.sin(th)))

        th_hat, rel_hat, scan = compass(th, sun_ang, th_hat_prev, want_scan=True)
        th_hat_prev = th_hat
        scan_p = scan
        rel_hat_last = rel_hat
        sun_est_last = wrap(th - rel_hat)

        x_est += STEP * math.cos(th_hat)
        y_est += STEP * math.sin(th_hat)

        if stage == "OUT":
            trail_out.append(pos)

            got = None
            if target is not None and d(pos, foods[target]) <= FOOD_R:
                got = target
            else:
                for i, f in enumerate(foods):
                    if d(pos, f) <= FOOD_R:
                        got = i
                        break

            if got is not None:
                hit = got
                stage = "HOME_RUN"
        else:
            trail_home.append(pos)
            if d(pos, home) <= HOME_R:
                stage = "DONE"
                btn.label = "DONE"

    screen.fill(WHITE)
    pygame.draw.rect(screen, BLACK, (BX, BY, BW, BH), BORDER)

    if len(trail_out) > 1:
        pygame.draw.lines(screen, BLUE, False, trail_out, 2)
    if len(trail_home) > 1:
        pygame.draw.lines(screen, ORANGE, False, trail_home, 3)

    if home is not None:
        pygame.draw.circle(screen, RED, home, 6)
        pygame.draw.circle(screen, RED, home, HOME_R, 1)

    if sun_pt is not None:
        pygame.draw.circle(screen, YELLOW, sun_pt, 8)
        if home is not None:
            arrow(home, math.atan2(sun_pt[1] - home[1], sun_pt[0] - home[0]), YELLOW, L=70)

    for i, f in enumerate(foods):
        col = DGREEN if (hit is not None and i == hit) else GREEN
        pygame.draw.circle(screen, col, f, 10)
        pygame.draw.circle(screen, col, f, FOOD_R, 1)

    if pos is not None and stage in ("OUT", "HOME_RUN", "DONE"):
        draw_ant(pos, th)

        vx, vy = -x_est, -y_est
        if abs(vx) + abs(vy) > 1e-9:
            arrow(pos, math.atan2(vy, vx), GRAY, L=55)

        if sun_est_last is not None:
            arrow(pos, sun_est_last, (255, 190, 40), L=40)

        if stage == "OUT":
            pygame.draw.circle(screen, LGRAY, (int(pos[0]), int(pos[1])), SIGHT_R, 1)

    pygame.draw.rect(screen, WHITE, (0, PANEL_Y, W, 85))
    pygame.draw.line(screen, LGRAY, (0, PANEL_Y), (W, PANEL_Y), 1)

    if stage == "HOME":
        msg = "Click HOME (red), then NEXT"
        btn.label = "NEXT"
        btn.color = BLUE if home else BLACK
    elif stage == "SUN":
        msg = "Click SUN point (yellow), then NEXT"
        btn.label = "NEXT"
        btn.color = YELLOW if sun_pt else BLACK
    elif stage == "FOOD":
        msg = "Click foods (green). U undo last. START to run."
        btn.label = "START"
        btn.color = GREEN if foods else BLACK
    elif stage == "OUT":
        msg = f"Exploring. Sees food within {SIGHT_R}px, then goes straight to it."
        btn.color = BLUE
    elif stage == "HOME_RUN":
        msg = "Food hit -> homing"
        btn.color = ORANGE
    else:
        msg = "Done. Press R to restart."
        btn.color = BLACK

    screen.blit(F1.render(msg, True, BLACK), (200, PANEL_Y + 6))
    screen.blit(F1.render(hint, True, GRAY), (200, PANEL_Y + 30))

    if stage in ("OUT", "HOME_RUN", "DONE") and home and pos:
        true_d = math.hypot(pos[0] - home[0], pos[1] - home[1])
        est_d = math.hypot(x_est, y_est)

        s_true = (sun_ang * 180 / math.pi) % 360
        s_est = (sun_est_last * 180 / math.pi) % 360 if sun_est_last is not None else float("nan")
        r_hat = (rel_hat_last * 180 / math.pi) % 360

        screen.blit(F1.render(f"True dist {true_d:6.1f}px | PI dist {est_d:6.1f}px", True, GRAY),
                    (200, PANEL_Y + 52))
        screen.blit(F1.render(f"Sun true {s_true:6.1f}° | Sun est {s_est:6.1f}° | rel_hat {r_hat:6.1f}°",
                              True, GRAY),
                    (200, PANEL_Y + 68))

    draw_scan(scan_p, rel_hat_last)
    btn.draw()
    pygame.display.flip()

pygame.quit()
