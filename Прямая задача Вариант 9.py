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

def f_q(q, p):  # Физические потоки через грань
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
    # Внутренние интерфейсы
    c_max[1:] = np.maximum(c[1:] + np.abs(q[1,1:] / q[0,1:]), c[:-1] + np.abs(q[1,:-1] / q[0,:-1]))
    denom = c_max[1:]
    denom[denom==0] = 1e-10  # предотвращение деления на ноль
    M[1:] = u[1:] / denom
    flux_left[:, 1:] = 0.5 * (((1 + M[1:]) * f[:, 1:] + (1 - M[1:]) * f[:, :-1]) - c_max[1:] * ((1 + M[1:]) * q[:, 1:] - (1 - M[1:]) * q[:, :-1]))
    flux_right[:, :-1] = flux_left[:, 1:]
    # Левая граница (жёсткая)
    q_left = np.array([q[0, 0], -q[1, 0], q[2, 0]])
    f_left = f_q(q_left, p[0])
    c_max[0] = c[0] + np.abs(q[1,0]/q[0,0])
    flux_left[:, 0] = 0.5 * ((f[:, 0] + f_left[:]) - 0.5 * c_max[0] * (q[:, 0] - q_left[:]))
    # Правая граница (поршень)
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

def test_1(N, CFL, k, R_g, p_0, T_0, m, x_p_init, x_max, d):
    Area = 0.25 * np.pi * d ** 2
    x_p = x_p_init
    x, dx = np.linspace(0, x_p, N + 1, retstep=True)
    rho, e, v, u = initial(x, p_0, T_0, k, R_g)
    q = initialize_q(rho, v, e)
    v_p = 0.0
    t = 0.0
    p_breech = [p_0]
    p_pist = [p_0]
    vel_pst = [v_p]
    time = [t]
    dx_hist = dx
    while x_p < x_max:
        p, c = EoS(q, k)
        v_arr = q[1]/q[0]
        dt = time_step(v_arr, c, CFL, dx_hist)
        v_p_new = v_p + dt * p[-1] * Area / m  # Новая скорость (n+1)
        x_p = x_p + v_p * dt                   # Обновление координаты по v_p^n
        u = np.linspace(0, v_p, N + 1)         # Интерфейсные скорости
        x, dx_new = np.linspace(0, x_p, N + 1, retstep=True)
        f_left, f_right = Rusanov_flux(q, c, p, u)
        xi = dx_hist / dx_new
        q = step_up_euler(q, f_left, f_right, dt, dx_hist, xi)
        v_p = v_p_new
        t += dt
        dx_hist = dx_new
        time.append(t)
        p_breech.append(p[0])
        p_pist.append(p[-1])
        vel_pst.append(v_p)
    return time, p_breech, p_pist, vel_pst

def test_2(N, CFL, k, R_g, p_0, T_0, x_p_init, t_target):
    """
    Решает задачу движения газа в камере с движущимся поршнем (Vp фиксирована)
    Сетка разбита от x=0 (дно) до x=L (поршень).
    Возвращает: (x_profile, v_profile, p_profile) на момент времени, ближайший к t_target
    """
    x_p = x_p_init
    x, dx = np.linspace(0, x_p, N + 1, retstep=True)      # x[0]=0 (поршень), x[-1]=L (дно)
    rho, e, v, u = initial(x, p_0, T_0, k, R_g)
    q = initialize_q(rho, v, e)
    v_p = -182      # скорость поршня (от поршня к дну)
    t = 0.0
    time = [t]
    v_profiles = [v.copy()]
    x_profiles = [x.copy()]
    p_profiles = [p_0]
    dx_hist = dx

    while t < t_target:
        # 1. Уравнения состояния
        p, c = EoS(q, k)
        v_arr = q[1] / q[0]
        dt = time_step(v_arr, c, CFL, dx_hist)

        # 2. Двигаем поршень: новая длина камеры
        x_p = x_p + v_p * dt  # положение поршня в данный момент

        # 3. Новая сетка (всё также от дна к поршню)
        x, dx_new = np.linspace(0, x_p, N + 1, retstep=True)

        # 4. Интерфейсные скорости: жёсткое граничное условие на поршне
        u = np.linspace(0, v_p, N + 1)
        u[0] = v_p # дно (x=0, левый конец)
        # Дно — отражающее/покоится (ничего ставить не требуется, по умолчанию 0)

        # 5. Численные потоки и шаг
        f_left, f_right = Rusanov_flux(q, c, p, u)
        xi = dx_hist / dx_new
        q = step_up_euler(q, f_left, f_right, dt, dx_hist, xi)
        t += dt
        dx_hist = dx_new
        # 6. Сохраняем профили
        v_arr = q[1] / q[0]
        v_profiles.append(v_arr.copy())
        x_profiles.append(x.copy())
        p_profiles.append(p.copy())
        time.append(t)
    # Ищем профиль для нужного времени
    idx_t = (np.abs(np.array(time) - t_target)).argmin()
    return x_profiles[idx_t], v_profiles[idx_t], p_profiles[idx_t]

def test_3 (N, CFL, k, R_g, p_0, T_0, x_p_init, t_target):
    """
    Решает задачу движения газа в камере с движущимся поршнем (Vp фиксирована)
    Сетка разбита от x=0 (дно) до x=L (поршень).
    Возвращает: (x_profile, v_profile, p_profile) на момент времени, ближайший к t_target
    """
    x_p = x_p_init
    x, dx = np.linspace(0, x_p, N + 1, retstep=True)      # x[0]=0 (поршень), x[-1]=L (дно)
    rho, e, v, u = initial(x, p_0, T_0, k, R_g)
    q = initialize_q(rho, v, e)
    v_p = 213      # скорость поршня (от поршня к срезу ствола)
    t = 0.0
    time = [t]
    v_profiles = [v.copy()]
    x_profiles = [x.copy()]
    p_profiles = [p_0]
    dx_hist = dx

    while t < t_target:
        # 1. Уравнения состояния
        p, c = EoS(q, k)
        v_arr = q[1] / q[0]
        dt = time_step(v_arr, c, CFL, dx_hist)

        # 2. Двигаем поршень: новая длина камеры
        x_p = x_p + v_p * dt  # положение поршня в данный момент

        # 3. Новая сетка (всё также от дна к поршню)
        x, dx_new = np.linspace(0, x_p, N + 1, retstep=True)

        # 4. Интерфейсные скорости: жёсткое граничное условие на поршне
        u = np.linspace(0, v_p, N + 1)
        u[0] = v_p # дно (x=0, левый конец)
        # Дно — отражающее/покоится (ничего ставить не требуется, по умолчанию 0)

        # 5. Численные потоки и шаг
        f_left, f_right = Rusanov_flux(q, c, p, u)
        xi = dx_hist / dx_new
        q = step_up_euler(q, f_left, f_right, dt, dx_hist, xi)
        t += dt
        dx_hist = dx_new
        # 6. Сохраняем профили
        v_arr = q[1] / q[0]
        v_profiles.append(v_arr.copy())
        x_profiles.append(x.copy())
        p_profiles.append(p.copy())
        time.append(t)
    # Ищем профиль для нужного времени
    idx_t = (np.abs(np.array(time) - t_target)).argmin()
    return x_profiles[idx_t], v_profiles[idx_t], p_profiles[idx_t]


# Код для загрузки данных

import pickle

with open('тестовые задачи.bin', 'rb') as f:
    res = pickle.load(f)

# Решение задачи 1 для скоростей

N = 300
time, p_breech, p_pist, vel_pst = test_1(N=N, CFL=0.9, k=1.4, R_g=287, p_0=5e6, T_0=300, m=0.1, x_p_init=0.5, x_max=2.0, d=0.03)

# Получаем конечную выходную скорость из модели и теста
v_model_final = vel_pst[-1]
v_test_final = res['v1'][-1]

# Вычисляем абсолютную и относительную погрешность
abs_error = abs(v_model_final - v_test_final)
rel_error = (abs_error / v_test_final) * 100  # в процентах

plt.figure(figsize=(8,5))
plt.plot(time, vel_pst, label='Скорость поршня (модель)', linewidth=2)
plt.plot(res['t1'], res['v1'], '--', label='Скорость поршня (тест)', linewidth=2)
plt.xlabel('$t$, с')
plt.ylabel('Скорость, м/с')
plt.title('Сравнение скоростей: модель / тест')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# Вывод результатов сравнения
print("=" * 60)
print("ТЕСТОВАЯ ЗАДАЧА 1: Сравнение выходных скоростей")
print("=" * 60)
print(f"Выходная скорость (модель):  {v_model_final:.3f} м/с")
print(f"Выходная скорость (тест):    {v_test_final:.3f} м/с")
print(f"Абсолютная погрешность:      {abs_error:.3f} м/с")
print(f"Относительная погрешность:   {rel_error:.2f}%")
print("=" * 60)


# Решение задачи 1 для давлений
plt.figure(figsize=(8,5))
plt.plot(time, p_breech, label='Давление на дно трубы (модель)', linewidth=2)
plt.plot(time, p_pist, ls='--', label='Давление на дно поршня (модель)', linewidth=2)
plt.plot(res['t1'], res['p1_dno'], ':', label='На дно трубы (тест)', linewidth=2)
plt.plot(res['t1'], res['p1_porsh'], '-.', label='На дно поршня (тест)', linewidth=2)
plt.xlabel('$t$, с')
plt.ylabel('Давление, Па')
plt.title('Сравнение давлений: модель / тест')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

N = 300
CFL = 0.9
k = 1.4
R_g = 287
p_0 = 5e6
T_0 = 300
x_p_init = 0.5
t_target = 0.0007  # момент времени
N_list = [300, 200, 100]
labels = [f'N={N}' for N in N_list]
colors = ['orange', 'green', 'black']

# Решение задачи 2 для распределения скоростей

x_1 = res['x2']
y_1 = res['v2']

plt.figure(figsize=(9,6))
for N, label, color in zip(N_list, labels, colors):
    x_prof, v_prof, p_prof = test_2(N, CFL, k, R_g, p_0, T_0, x_p_init, t_target)
    plt.plot(x_prof, v_prof, label=label, color=color, linewidth=2)
plt.plot(x_1, y_1, label='скорость в газе')
plt.xlabel('Координата вдоль камеры, м')
plt.ylabel('Скорость газа, м/с')
plt.title('Распределение скорости газа при скорости поршня -182 м/с ($t=0.0007с$)')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# Решение задачи 2 для распределения давлений

x_2 = res['x2']
y_2 = res['p2']

plt.figure(figsize=(9,6))
for N, label, color in zip(N_list, labels, colors):
    x_prof, v_prof, p_prof = test_2(N, CFL, k, R_g, p_0, T_0, x_p_init, t_target)
    plt.plot(x_prof, p_prof, label=label, color=color, linewidth=2)
plt.plot(x_2, y_2, label='давление в газе')
plt.xlabel('Координата вдоль камеры, м')
plt.ylabel('Давление газа, Па')
plt.title('Распределение давления газа при скорости поршня -182 м/с ($t=0.0007с$)')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# Решение задачи 3 для распределения скоростей

x_3 = res['x3']
y_3 = res['v3']

plt.figure(figsize=(9,6))
for N, label, color in zip(N_list, labels, colors):
    x_prof, v_prof, p_prof = test_3(N, CFL, k, R_g, p_0, T_0, x_p_init, t_target)
    plt.plot(x_prof, v_prof, label=label, color=color, linewidth=2)
plt.plot(x_3, y_3, label='скорость в газе')
plt.xlabel('Координата вдоль камеры, м')
plt.ylabel('Скорость газа, м/с')
plt.title('Распределение скорости газа при скорости поршня 213 м/с ($t=0.0007с$)')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# Решение задачи 3 для распределения давлений

x_4 = res['x3']
y_4 = res['p3']

plt.figure(figsize=(9,6))
for N, label, color in zip(N_list, labels, colors):
    x_prof, v_prof, p_prof = test_3(N, CFL, k, R_g, p_0, T_0, x_p_init, t_target)
    plt.plot(x_prof, p_prof, label=label, color=color, linewidth=2)
plt.plot(x_4, y_4, label='давление в газе')
plt.xlabel('Координата вдоль камеры, м')
plt.ylabel('Давление газа, Па')
plt.title('Распределение давления газа при скорости поршня 213 м/с ($t=0.0007с$)')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()