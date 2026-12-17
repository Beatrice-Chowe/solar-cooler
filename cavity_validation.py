"""
Ghia et al. (1982) lid-driven cavity validation using the solver core of cfd_2d.py:
MAC staggered grid, upwind advection, explicit diffusion, pressure-Poisson projection
(sparse LU, reference cell). Only geometry/BC/parameters changed: unit cavity,
lid u=1, other walls no-slip (ghost values), no solid mask / fans / thermal part.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import time

N = 64
nx = ny = N
Lx = Ly = 1.0
dx = dy = 1.0 / N

# blocked faces = domain boundary faces (same masking idea as cfd_2d.py)
u_blocked = np.zeros((ny, nx + 1), dtype=bool); u_blocked[:, 0] = u_blocked[:, -1] = True
v_blocked = np.zeros((ny + 1, nx), dtype=bool); v_blocked[0, :] = v_blocked[-1, :] = True

def build_mac_poisson():
    n = nx * ny
    A = sp.lil_matrix((n, n))
    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i; diag = 0.0
            if not u_blocked[j, i]:
                A[idx, j*nx + (i-1)] = 1.0/(dx*dx); diag -= 1.0/(dx*dx)
            if not u_blocked[j, i+1]:
                A[idx, j*nx + (i+1)] = 1.0/(dx*dx); diag -= 1.0/(dx*dx)
            if not v_blocked[j, i]:
                A[idx, (j-1)*nx + i] = 1.0/(dy*dy); diag -= 1.0/(dy*dy)
            if not v_blocked[j+1, i]:
                A[idx, (j+1)*nx + i] = 1.0/(dy*dy); diag -= 1.0/(dy*dy)
            A[idx, idx] = diag if diag != 0.0 else 1.0
    ref = (ny - 2) * nx + (nx - 2)
    A[ref, :] = 0.0; A[ref, ref] = 1.0
    return spla.splu(A.tocsc()), ref

lu, ref_idx = build_mac_poisson()

def solve(Re, dt, t_max=60.0, tol=1e-7):
    nu = 1.0 / Re
    u = np.zeros((ny, nx + 1)); v = np.zeros((ny + 1, nx))
    steps = int(t_max / dt); done = steps; change = None
    for s in range(steps):
        uo, vo = u.copy(), v.copy()
        # ghost rows/cols for no-slip walls and moving lid (u=1 at y=1)
        u_pad = np.vstack((-uo[0:1, :], uo, 2.0 - uo[-1:, :]))       # (ny+2, nx+1)
        v_pad = np.hstack((-vo[:, 0:1], vo, -vo[:, -1:]))            # (ny+1, nx+2)
        uc = uo[:, 1:-1]
        v_at_u = 0.25 * (vo[:-1, :-1] + vo[:-1, 1:] + vo[1:, :-1] + vo[1:, 1:])
        dudx = np.where(uc > 0, (uc - uo[:, :-2])/dx, (uo[:, 2:] - uc)/dx)
        dudy = np.where(v_at_u > 0, (uc - u_pad[:-2, 1:-1])/dy, (u_pad[2:, 1:-1] - uc)/dy)
        lap_u = (uo[:, 2:] - 2*uc + uo[:, :-2])/(dx*dx) + (u_pad[2:, 1:-1] - 2*uc + u_pad[:-2, 1:-1])/(dy*dy)
        u[:, 1:-1] = uc + dt * (-uc*dudx - v_at_u*dudy + nu*lap_u)

        vc = vo[1:-1, :]
        u_at_v = 0.25 * (uo[:-1, :-1] + uo[1:, :-1] + uo[:-1, 1:] + uo[1:, 1:])
        dvdx = np.where(u_at_v > 0, (vc - v_pad[1:-1, :-2])/dx, (v_pad[1:-1, 2:] - vc)/dx)
        dvdy = np.where(vc > 0, (vc - vo[:-2, :])/dy, (vo[2:, :] - vc)/dy)
        lap_v = (v_pad[1:-1, 2:] - 2*vc + v_pad[1:-1, :-2])/(dx*dx) + (vo[2:, :] - 2*vc + vo[:-2, :])/(dy*dy)
        v[1:-1, :] = vc + dt * (-u_at_v*dvdx - vc*dvdy + nu*lap_v)

        u[u_blocked] = 0.0; v[v_blocked] = 0.0
        div = (u[:, 1:] - u[:, :-1])/dx + (v[1:, :] - v[:-1, :])/dy
        rhs = (div / dt).flatten(); rhs[ref_idx] = 0.0
        p = lu.solve(rhs).reshape((ny, nx))
        u[:, 1:-1] -= dt * (p[:, 1:] - p[:, :-1]) / dx
        v[1:-1, :] -= dt * (p[1:, :] - p[:-1, :]) / dy
        u[u_blocked] = 0.0; v[v_blocked] = 0.0
        if s % 200 == 199:
            change = max(np.abs(u - uo).max(), np.abs(v - vo).max()) / dt
            if change < tol:
                done = s + 1; break
    div = (u[:, 1:] - u[:, :-1])/dx + (v[1:, :] - v[:-1, :])/dy
    return u, v, done, change, np.abs(div).max()

GHIA_Y = [1.0,0.9766,0.9688,0.9609,0.9531,0.8516,0.7344,0.6172,0.5,0.4531,0.2813,0.1719,0.1016,0.0703,0.0625,0.0547,0.0]
GHIA_U = {100:[1.0,0.84123,0.78871,0.73722,0.68717,0.23151,0.00332,-0.13641,-0.20581,-0.21090,-0.15662,-0.10150,-0.06434,-0.04775,-0.04192,-0.03717,0.0],
          400:[1.0,0.75837,0.68439,0.61756,0.55892,0.29093,0.16256,0.02135,-0.11477,-0.17119,-0.32726,-0.24299,-0.14612,-0.10338,-0.09266,-0.08186,0.0]}
GHIA_X = [1.0,0.9688,0.9609,0.9531,0.9453,0.9063,0.8594,0.8047,0.5,0.2344,0.2266,0.1563,0.0938,0.0781,0.0703,0.0625,0.0]
GHIA_V = {100:[0.0,-0.05906,-0.07391,-0.08864,-0.10313,-0.16914,-0.22445,-0.24533,0.05454,0.17527,0.17507,0.16077,0.12317,0.10890,0.10091,0.09233,0.0],
          400:[0.0,-0.12146,-0.15663,-0.19254,-0.22847,-0.23827,-0.44993,-0.38598,0.05186,0.30174,0.30203,0.28124,0.22965,0.20920,0.19713,0.18360,0.0]}

if __name__ == "__main__":
    for Re, dt in [(100, 0.002), (400, 0.004)]:
        t0 = time.time()
        u, v, steps, change, divmax = solve(Re, dt)
        yc = (np.arange(ny) + 0.5) * dy; xc = (np.arange(nx) + 0.5) * dx
        u_cl = np.interp(GHIA_Y, np.r_[0, yc, 1], np.r_[0, u[:, N//2], 1.0])
        v_cl = np.interp(GHIA_X, np.r_[0, xc, 1], np.r_[0, v[N//2, :], 0])
        eu = u_cl - np.array(GHIA_U[Re]); ev = v_cl - np.array(GHIA_V[Re])
        print(f"Re={Re} steps={steps} t={steps*dt:.1f} change/dt={change:.2e} max|div|={divmax:.2e} wall={time.time()-t0:.1f}s")
        print(f"  u: max|err|={np.abs(eu).max():.5f} rms={np.sqrt((eu**2).mean()):.5f}")
        print(f"  v: max|err|={np.abs(ev).max():.5f} rms={np.sqrt((ev**2).mean()):.5f}")
        for y, g, c in zip(GHIA_Y, GHIA_U[Re], u_cl): print(f"  U y={y:.4f} ghia={g:+.5f} calc={c:+.5f} err={c-g:+.5f}")
        for x, g, c in zip(GHIA_X, GHIA_V[Re], v_cl): print(f"  V x={x:.4f} ghia={g:+.5f} calc={c:+.5f} err={c-g:+.5f}")
