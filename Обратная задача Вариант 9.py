import numpy as np
import matplotlib.pyplot as plt

def initial(x, p, T, k, R_g):
    rho = p / (R_g * T) * np.ones_like(x)
    e = R_g * T / (k - 1) * np.ones_like(x)
    v = np.zeros_like(x)
    u = np.zeros_like(x)
    return rho, e, v, u

def initialize_q(rho, v, e):
    q = np.zeros((3, len(rho)))
    q[0] = rho
    q[1] = rho * v
    q[2] = rho * (e + 0.5 * v ** 2)
    return q

def f_q(q, p):
    f = np.zeros_like(q)
    f[0] = q[1]
    f[1] = q[1] ** 2 / q[0] + p
    f[2] = (q[1] / q[0]) * (q[2] + p)
    return f

def Rusanov_flux(q, c, p, u):
    N = q.shape[1]
    flux_left = np.zeros_like(q)
    flux_right = np.zeros_like(q)
    c_max = np.zeros(N)
    M = np.zeros(N)
    f = f_q(q, p)
    c_max[1:] = np.maximum(c[1:] + np.abs(q[1,1:] / q[0,1:]), c[:-1] + np.abs(q[1,:-1] / q[0,:-1]))
    denom = c_max[1:]
    denom[denom==0] = 1e-10
    M[1:] = u[1:] / denom
    flux_left[:, 1:] = 0.5 * (((1 + M[1:]) * f[:, 1:] + (1 - M[1:]) * f[:, :-1]) - c_max[1:] * ((1 + M[1:]) * q[:, 1:] - (1 - M[1:]) * q[:, :-1]))
    flux_right[:, :-1] = flux_left[:, 1:]
    q_left = np.array([q[0, 0], -q[1, 0], q[2, 0]])
    f_left = f_q(q_left, p[0])
    c_max[0] = c[0] + np.abs(q[1,0]/q[0,0])
    flux_left[:, 0] = 0.5 * ((f[:, 0] + f_left[:]) - 0.5 * c_max[0] * (q[:, 0] - q_left[:]))
    q_right = np.array([q[0, -1], -q[1, -1] + 2.0 * q[0, -1] * u[-1], q[2, -1]])
    f_right = f_q(q_right, p[-1])
    c_max[-1] = c[-1] + np.abs(q[1, -1] / q[0, -1])
    flux_right[:, -1] = 0.5 * (((1 + M[-1]) * f_right[:] + (1 - M[-1]) * f[:, -1]) - c_max[-1] * ((1 + M[-1]) * q_right[:] - (1 - M[-1]) * q[:, -1]))
    return flux_left, flux_right

def EoS(q, k):
    p = (k - 1) * (q[2] - 0.5 * q[1] ** 2 / q[0])
    c = np.sqrt(np.maximum(k * p / q[0], 1e-12))
    return p, c

def time_step(v, c, CFL, dx):
    c_max = np.max(np.abs(v) + c)
    dt = CFL * dx / c_max
    return dt

def step_up_euler(q, f_left, f_right, dt, dx, xi):
    return xi * (q - (dt / dx) * (f_right - f_left))

def simulate(L, x0, p0, N, CFL, k, R_g, T_0, m, d):
    Area = 0.25 * np.pi * d ** 2
    x_p = x0
    x, dx = np.linspace(0, x_p, N + 1, retstep=True)
    rho, e, v, u = initial(x, p0, T_0, k, R_g)
    q = initialize_q(rho, v, e)
    v_p = 0.0
    t = 0.0
    dx_hist = dx
    while x_p < L:
        p, c = EoS(q, k)
        v_arr = q[1]/q[0]
        dt = time_step(v_arr, c, CFL, dx_hist)
        v_p_new = v_p + dt * p[-1] * Area / m
        x_p = x_p + v_p * dt
        u = np.linspace(0, v_p, N + 1)
        x, dx_new = np.linspace(0, x_p, N + 1, retstep=True)
        f_left, f_right = Rusanov_flux(q, c, p, u)
        xi = dx_hist / dx_new
        q = step_up_euler(q, f_left, f_right, dt, dx_hist, xi)
        v_p = v_p_new
        t += dt
        dx_hist = dx_new
    return v_p

# Параметры задачи
vpm = 270
p0_max = 1e7
m = 0.081
T0 = 600
R_g = 287
k = 1.4
d = 0.03
N = 150
CFL = 0.9

x0_grid = np.linspace(0.03, 1.5, 300)   # увеличь шаг, если нужно больше точек
L_grid = np.linspace(0.03, 3.0, 300)

min_L_for_x0 = []
for x0 in x0_grid:
    found = False
    for L in L_grid:
        if x0 >= L / 2 or x0 <= 0 or L <= 0.03:
            continue
        v_res = simulate(L, x0, p0_max, N, CFL, k, R_g, T0, m, d)
        if v_res >= vpm:
            min_L_for_x0.append(L)
            found = True
            break
    if not found:
        min_L_for_x0.append(np.nan)

# Найти оптимальную точку среди всех (максималь x0, минималь L для достижения условия)
min_L_for_x0_np = np.array(min_L_for_x0)
x0_grid_np = np.array(x0_grid)
mask_valid = ~np.isnan(min_L_for_x0_np)

# Находим индекс минимума среди валидных L (не NaN)
if np.any(mask_valid):
    idx_min = np.argmin(min_L_for_x0_np[mask_valid])
    opt_x0 = x0_grid_np[mask_valid][idx_min]
    opt_L = min_L_for_x0_np[mask_valid][idx_min]
else:
    opt_x0 = np.nan
    opt_L = np.nan

plt.figure(figsize=(8,6))
plt.plot(x0_grid, min_L_for_x0, lw=2, color="crimson", label="Минимальная длина трубы")
if not np.isnan(opt_x0) and not np.isnan(opt_L):
    plt.scatter(opt_x0, opt_L, color='lime', s=120, edgecolors='black', zorder=5, label="Оптимум (минимум L)")
    plt.annotate(
        f'Оптимум\nx0={opt_x0:.3f}, L={opt_L:.3f}',
        xy=(opt_x0, opt_L),
        xytext=(opt_x0+0.05, opt_L+0.1),
        arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
        fontsize=10,
        color='black'
    )
plt.xlabel('Максимальная длина камеры x0 (м)')
plt.ylabel('Минимальная необходимая длина трубы L (м)')
plt.title('Минимальная длина трубы vs максимальная длина камеры\nпри максимальном давлении p0 = 10 МПа')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

if not np.isnan(opt_L) and not np.isnan(opt_x0):
    print(">> ТОЧКА ОПТИМУМА (минимальный L): x0 =", round(opt_x0, 3), "м; L =", round(opt_L, 3), "м")
else:
    print("Нет допустимых точек, соблюдающих условие скорости.")
print(">> Давление p0 зафиксировано:", 10, "МПа")