import numpy as np

def initial(x, p, T, k, R_g):
    rho, e, v, u = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    rho[:] = p/(R_g*T)
    e[:] = R_g*T/(k - 1)
    return rho, e, v, u

def initialize_q(rho, v, e):
    q = np.zeros((3, len(rho)))
    q[0] = rho
    q[1] = rho*v
    q[2] = rho*(e + 0.5*v**2)
    return q

def f_q(q, p):
    f = np.zeros_like(q)
    f[0] = q[1]
    f[1] = q[1]**2/q[0] + p
    f[2] = (q[1]/q[0])*(q[2] + p)
    return f

def Rusanov_flux(q, c, p, u):
    flux_left, flux_right = np.zeros_like(q), np.zeros_like(q)
    c_max, M = np.zeros_like(u), np.zeros_like(u)

    f = f_q(q, p)

    c_max[1:] = np.maximum(c[1:] + np.abs(q[1,1:]/q[0,1:]), c[:-1] + np.abs(q[1,:-1]/q[0,:-1]))
    M[1:] = u[1:]/c_max[1:]
    flux_left[:,1:] = 0.5*(((1 + M[1:])*f[:,1:] + (1 - M[1:])*f[:,:-1]) - c_max[1:]*((1 + M[1:])*q[:,1:] - (1 - M[1:])*q[:,:-1]))
    flux_right[:,:-1] = flux_left[:,1:]

 #Boundary conditions
    q_left = np.array([q[0,0], -q[1,0], q[2,0]])
    f_left = f_q(q_left, p[0])
    c_max[0] = c[0] + np.abs(q[1,0]/q[0,0])
    flux_left[:,0] = 0.5*((f[:,0] + f_left[:]) - 0.5*c_max[0]*(q[:,0] - q_left[:]))

    q_right = np.array([q[0, -1], -q[1,-1] + 2.0*q[0,-1]*u[-1], q[2,-1]])
    f_right = f_q(q_right, p[-1])
    c_max[-1] = c[-1] + np.abs(q[1,-1]/q[0,-1])
    flux_right[:,-1] = 0.5*(((1 + M[-1])*f_right[:] + (1 - M[-1])*f[:,-1]) - c_max[-1]*((1 + M[-1])*q_right[:] - (1 - M[-1])*q[:,-1]))
    return flux_left, flux_right

def EoS(q, k):
    p, c = np.zeros(len(q[0])), np.zeros(len(q[0]))
    p = (k-1)*(q[2] - 0.5*q[1]**2/q[0])
    c = np.sqrt(k*p/q[0])
    return p, c

def time_step(v, c, CFL, dx):
    c_max = max(c + np.abs(v))
    dt = CFL*dx / c_max
    return dt

def sv_z (t):
    x_p = 0.5
    d = 0.03
    m = 0.1
    k = 1.4
    T_0 = 300
    R_g = 287
    c_0=np.sqrt(k*R_g*T_0)
    M = (5e6/(R_g*T_0))*((np.pi*(d**2))/4)*x_p
    sv_z = (2*c_0/(k-1))*(1-((((k+1)*M*c_0*t)/(2*k*m*x_p))+1)**(-((k)/(k+1))))
    return sv_z

x_p = 0.5
d = 0.03
m = 0.1
k = 1.4
T_0 = 300
R_g = 287
c_0=np.sqrt(k*R_g*T_0)
M = (5e6/(R_g*T_0))*((np.pi*(d**2))/4)*x_p
t_c=(x_p/c_0)*(1-((k+1)*M)/(2*k*m))
print('Момент времени до которого можно пользоваться аналитическим методом:',"%.6f" % t_c)

def step_up_euler(q, f_left, f_right, dt, dx, xi):
    q_new = np.zeros_like(q)
    q_new = xi*(q - (dt/dx)*(f_right - f_left))
    return q_new

def testEuler(N, CFL, k, R_g, p_0, T_0, m, x_p, x_max, d):
    Area = 0.25*np.pi*d**2
    x, dx = np.linspace(0, x_p, N + 1, retstep = True)
    rho, e, v, u = initial(x, p_0, T_0, k, R_g)
    q = initialize_q(rho, v, e)
    v_p = 0.0;
    t = 0.0;
    p_breech = [p_0]; p_pist = [p_0]; vel_pst = [v_p]; time = [t]
    while x_p < x_max:
        p, c = EoS(q, k)
        dt = time_step(q[1]/q[0], c, CFL, dx)
        v_p = v_p + dt*p[-1]*Area / m
        x_p = x_p + dt*v_p
        u = np.linspace(0, v_p, N+1)
        x, dx_new = np.linspace(0, x_p, N + 1, retstep = True)
        f_left, f_right = Rusanov_flux(q, c, p, u)
        q = step_up_euler(q, f_left, f_right, dt, dx, dx/dx_new)
        dx = dx_new
        t += dt

        time.append(t)
        p_breech.append(p[0])
        p_pist.append(p[-1])
        vel_pst.append(v_p)
    return time, p_breech, p_pist, vel_pst
v_p_list = [];
N_list = [10, 50, 100]
for i in N_list:
 time, p_breech, p_pist, vel_pst = testEuler(N = i, CFL = 0.9, k = 1.4,
R_g = 287, p_0 = 5e6, T_0 = 300,
 m = 0.1, x_p = 0.5, x_max = 2.0,
d = 0.03)
 v_p_list.append(vel_pst[-1])

vv1 =[]
vv2 =[]
tt1 = []
tt2 = []
t1 = 0.0
t2 = t_c
while t1 <= t_c :
    vp = sv_z(t1)
    vv1.append(vp)
    tt1.append(t1)
    t1 += 0.000001
while t2 <= 0.012 :
    vs = sv_z(t2)
    vv2.append(vs)
    tt2.append(t2)
    t2 += 0.000001

import matplotlib as mpl
import matplotlib.pyplot as plt
#%matplotlib inline
#%config InlineBackend.figure_format = 'svg'
plt.plot(N_list, v_p_list)
plt.grid(True)
plt.xlabel('$Время$')
plt.ylabel("$Координата поршня$, м/с")
plt.show()
plt.show()
plt.plot(time, p_breech, label='Давление на дно трубы')
plt.plot(time, p_pist, ls='--', label='Давление на дно поршня')
plt.grid(True)
plt.legend()
plt.xlabel('$t$, c')
plt.ylabel("$p$, Па")
plt.show()
plt.plot(time, vel_pst)
plt.plot(tt1, vv1, ls='--', label='Аналитическое решение до t_а')
plt.plot(tt2, vv2, ls='--', label='Аналитическое решение после t_а')
plt.scatter(tt1[len(tt1)-1], vv1[len(vv1)-1], c='red', marker='o',label='Момент времени t_а')
plt.grid(True)
plt.legend()
plt.xlabel('$t$, c')
plt.ylabel("$v_p$, м/с")
plt.show()