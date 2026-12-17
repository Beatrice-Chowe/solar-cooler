import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# 1. 2D 網格與硬體幾何建模
#    實體箱:曼公舉 B04 保麗龍箱,內徑 41 x 29 x 17 cm(約 20.2 L)
#    取 29 cm 寬的正面剖面(29 x 17 cm,解析度 0.5 cm -> 58 x 34),深度 41 cm
# ==============================================================================
nx, ny = 58, 34
Lx, Ly = 0.29, 0.17
dx, dy = Lx / nx, Ly / ny
depth = 0.41  # 41cm 深度 -> 20.2L

x = np.linspace(dx/2, Lx - dx/2, nx)
y = np.linspace(dy/2, Ly - dy/2, ny)
X, Y = np.meshgrid(x, y)

solid = np.zeros((ny, nx), dtype=bool)
ice_mask = np.zeros((ny, nx), dtype=bool)
cans_mask = np.zeros((ny, nx), dtype=bool)

# 底部 3kg 凝膠保冷劑 (x: 4~25cm, y: 0~3.5cm,左右各留 4cm 氣流通道;21 x 41 x 3.5 cm 約 3 L)
GEL_X0, GEL_X1, GEL_TOP = 0.04, 0.25, 0.035
ice_cond = (X >= GEL_X0) & (X <= GEL_X1) & (Y <= GEL_TOP)
ice_mask[ice_cond] = True
solid[ice_cond] = True

# 中層 6 罐矮罐飲料剖面 (網架面 5.5cm,罐高 9.2cm -> y: 5.5~14.7cm,左右各留約 3cm 通道)
CAN_Y0, CAN_Y1 = 0.055, 0.147
can_x_starts = [0.030, 0.071, 0.112, 0.153, 0.194, 0.235]
can_width = 0.026
for cx in can_x_starts:
    c_cond = (X >= cx) & (X <= cx + can_width) & (Y >= CAN_Y0) & (Y <= CAN_Y1)
    cans_mask[c_cond] = True
    solid[c_cond] = True

fluid = ~solid

# 風扇位置
TOP_FAN_X = (0.115, 0.175)   # 頂部中央風扇 (箱寬中央 14.5cm 左右各 3cm),向下吹
TOP_FAN_Y = 0.155            # 箱蓋下方約 1.5cm
BR_FAN_X = 0.270             # 右下風扇 (離右壁 2cm),向左吹
BR_FAN_Y = (0.010, 0.050)    # 墊高約 1cm,出風口高於保冷劑表面

# 上下層取樣高度
UPPER_Y = 0.14   # 上層:高度 >= 14 cm 的空氣格點
LOWER_Y = 0.05   # 下層:高度 <= 5 cm 的空氣格點

# MAC 交錯網格面遮罩
u_blocked = np.ones((ny, nx + 1), dtype=bool)
u_blocked[:, 1:-1] = solid[:, :-1] | solid[:, 1:]

v_blocked = np.ones((ny + 1, nx), dtype=bool)
v_blocked[1:-1, :] = solid[:-1, :] | solid[1:, :]

# ==============================================================================
# 2. MAC 交錯網格 2D Navier-Stokes 不可壓縮流體求解器 (質量守恆 div(u)=0)
# ==============================================================================
def build_mac_poisson():
    N = nx * ny
    A = sp.lil_matrix((N, N))
    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            if solid[j, i]:
                A[idx, idx] = 1.0
                continue
            diag = 0.0
            if not u_blocked[j, i]:
                A[idx, j*nx + (i-1)] = 1.0/(dx*dx); diag -= 1.0/(dx*dx)
            if not u_blocked[j, i+1]:
                A[idx, j*nx + (i+1)] = 1.0/(dx*dx); diag -= 1.0/(dx*dx)
            if not v_blocked[j, i]:
                A[idx, (j-1)*nx + i] = 1.0/(dy*dy); diag -= 1.0/(dy*dy)
            if not v_blocked[j+1, i]:
                A[idx, (j+1)*nx + i] = 1.0/(dy*dy); diag -= 1.0/(dy*dy)
            A[idx, idx] = diag if diag != 0.0 else 1.0
    ref_idx = (ny - 2) * nx + (nx - 2)
    A[ref_idx, :] = 0.0
    A[ref_idx, ref_idx] = 1.0
    return spla.splu(A.tocsc()), ref_idx

lu_mac, ref_idx = build_mac_poisson()

def solve_mac_flow(mode='fans', n_steps=1600, nu_fan=3.5e-4, top_fan_x=TOP_FAN_X):
    u = np.zeros((ny, nx + 1))
    v = np.zeros((ny + 1, nx))

    nu = nu_fan if mode == 'fans' else 3.5e-5
    dt = 0.0015 if mode == 'fans' else 0.008

    x_v = x; y_v = np.linspace(0, Ly, ny + 1)
    Xv, Yv = np.meshgrid(x_v, y_v)
    fan_tl_v = (Xv >= top_fan_x[0]) & (Xv <= top_fan_x[1]) & (np.abs(Yv - TOP_FAN_Y) <= 0.008) & (~v_blocked)

    x_u = np.linspace(0, Lx, nx + 1); y_u = y
    Xu, Yu = np.meshgrid(x_u, y_u)
    fan_br_u = (np.abs(Xu - BR_FAN_X) <= 0.008) & (Yu >= BR_FAN_Y[0]) & (Yu <= BR_FAN_Y[1]) & (~u_blocked)

    for _ in range(n_steps):
        u_old, v_old = u.copy(), v.copy()

        uc = u_old[1:-1, 1:-1]
        v_at_u = 0.25 * (v_old[1:-2, :-1] + v_old[1:-2, 1:] + v_old[2:-1, :-1] + v_old[2:-1, 1:])
        dudx = np.where(uc > 0, (uc - u_old[1:-1, :-2])/dx, (u_old[1:-1, 2:] - uc)/dx)
        dudy = np.where(v_at_u > 0, (uc - u_old[:-2, 1:-1])/dy, (u_old[2:, 1:-1] - uc)/dy)
        lap_u = (u_old[1:-1, 2:] - 2*uc + u_old[1:-1, :-2])/(dx*dx) + \
                (u_old[2:, 1:-1] - 2*uc + u_old[:-2, 1:-1])/(dy*dy)
        u[1:-1, 1:-1] = uc + dt * (-uc*dudx - v_at_u*dudy + nu*lap_u)

        vc = v_old[1:-1, 1:-1]
        u_at_v = 0.25 * (u_old[:-1, 1:-2] + u_old[1:, 1:-2] + u_old[:-1, 2:-1] + u_old[1:, 2:-1])
        dvdx = np.where(u_at_v > 0, (vc - v_old[1:-1, :-2])/dx, (v_old[1:-1, 2:] - vc)/dx)
        dvdy = np.where(vc > 0, (vc - v_old[:-2, 1:-1])/dy, (v_old[2:, 1:-1] - vc)/dy)
        lap_v = (v_old[1:-1, 2:] - 2*vc + v_old[1:-1, :-2])/(dx*dx) + \
                (v_old[2:, 1:-1] - 2*vc + v_old[:-2, 1:-1])/(dy*dy)
        v[1:-1, 1:-1] = vc + dt * (-u_at_v*dvdx - vc*dvdy + nu*lap_v)

        if mode == 'fans':
            v[fan_tl_v] = -0.18  # 頂部中央風扇向下吹
            u[fan_br_u] = -0.22  # 右下風扇向左吹
        else:
            buoy = 0.003 * (((Xv - Lx/2)/(Lx/2))**4 - 0.30) * np.sin(np.pi * Yv / Ly)
            v += dt * buoy

        u[u_blocked] = 0.0
        v[v_blocked] = 0.0

        div = (u[:, 1:] - u[:, :-1])/dx + (v[1:, :] - v[:-1, :])/dy
        rhs = (div / dt).flatten()
        rhs[solid.flatten()] = 0.0
        rhs[ref_idx] = 0.0
        p = lu_mac.solve(rhs).reshape((ny, nx))

        u[:, 1:-1] -= dt * (p[:, 1:] - p[:, :-1]) / dx
        v[1:-1, :] -= dt * (p[1:, :] - p[:-1, :]) / dy
        u[u_blocked] = 0.0
        v[v_blocked] = 0.0

    uc_center = 0.5 * (u[:, :-1] + u[:, 1:])
    vc_center = 0.5 * (v[:-1, :] + v[1:, :])
    return uc_center, vc_center, u, v

# ==============================================================================
# 3. 2D 隱式有限體積共軛熱傳求解器 (Backward Euler, 0~6小時無條件穩定)
# ==============================================================================
# 箱壁熱傳:側壁厚 2 cm、底部與箱蓋約 3.5 cm(B04 外徑 45x33x24,內徑 41x29x17)
U_REF = 0.875                      # 原 3 cm 壁厚之 U 值 (W/m2K)
U_SIDE = U_REF * 0.03 / 0.02       # 2 cm 側壁 -> 1.3125
U_TB = U_REF * 0.03 / 0.035        # 3.5 cm 底部/箱蓋 -> 0.75
A_SIDE = 2 * (0.41 * 0.17 + 0.29 * 0.17)
A_TB = 2 * (0.41 * 0.29)
UA_WALL = U_SIDE * A_SIDE + U_TB * A_TB   # 約 0.491 W/K

C_CANS = 6 * 0.250 * 4186.0        # 6 罐 250 mL 矮罐 -> 6279 J/K

def solve_thermal_implicit_6h(uf, vf, mode='fans', P_fan_W=2.0, top_fan_x=TOP_FAN_X):
    T_amb, T_init, T_ice = 30.0, 25.0, 0.0
    vol_cell = dx * dy * depth
    rho_air, cp_air = 1.225, 1005.0
    C_air_cell = rho_air * cp_air * vol_cell * 3.5
    C_can_cell = C_CANS / np.sum(cans_mask)

    C_grid = np.full((ny, nx), C_air_cell)
    C_grid[cans_mask] = C_can_cell

    if mode == 'fans':
        k_air, h_ice, h_can, P_fan = 0.42, 22.0, 18.0, P_fan_W
    else:
        k_air, h_ice, h_can, P_fan = 0.045, 5.2, 4.2, 0.0
    k_can_internal = 2.5

    wall_mask = np.zeros((ny, nx), dtype=bool)
    wall_mask[0, :] = True; wall_mask[-1, :] = True
    wall_mask[:, 0] = True; wall_mask[:, -1] = True
    wall_mask &= fluid
    UA_wall_cell = UA_WALL / np.sum(wall_mask)

    Q_ice_total = 3.0 * 300.0 * 1000.0
    Q_ice_rem = Q_ice_total

    fan_heat_mask = ((X >= top_fan_x[0]) & (X <= top_fan_x[1]) & (Y >= TOP_FAN_Y)) | \
                    ((X >= BR_FAN_X - 0.005) & (X <= BR_FAN_X + 0.015) & (Y >= BR_FAN_Y[0]) & (Y <= BR_FAN_Y[1]))
    fan_heat_mask &= fluid
    q_fan_cell = P_fan / np.sum(fan_heat_mask) if P_fan > 0 else 0.0

    N = nx * ny
    L = sp.lil_matrix((N, N))
    s = np.zeros(N)
    flux_u = rho_air * cp_air * uf * (dy * depth)
    flux_v = rho_air * cp_air * vf * (dx * depth)

    def add_exchange(idx1, idx2, G_cond, adv_1to2):
        L[idx1, idx1] -= G_cond; L[idx1, idx2] += G_cond
        L[idx2, idx2] -= G_cond; L[idx2, idx1] += G_cond
        if adv_1to2 > 0:
            L[idx1, idx1] -= adv_1to2; L[idx2, idx1] += adv_1to2
        elif adv_1to2 < 0:
            w = -adv_1to2
            L[idx2, idx2] -= w; L[idx1, idx2] += w

    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            if ice_mask[j, i]: continue
            if i + 1 < nx and not ice_mask[j, i+1]:
                idx_r = j * nx + (i + 1)
                if fluid[j, i] and fluid[j, i+1]:
                    G, adv = k_air * (dy * depth) / dx, flux_u[j, i+1]
                elif cans_mask[j, i] and cans_mask[j, i+1]:
                    G, adv = k_can_internal * (dy * depth) / dx, 0.0
                else:
                    G, adv = h_can * (dy * depth), 0.0
                add_exchange(idx, idx_r, G, adv)
            if j + 1 < ny and not ice_mask[j+1, i]:
                idx_u = (j + 1) * nx + i
                if fluid[j, i] and fluid[j+1, i]:
                    G, adv = k_air * (dx * depth) / dy, flux_v[j+1, i]
                elif cans_mask[j, i] and cans_mask[j+1, i]:
                    G, adv = k_can_internal * (dx * depth) / dy, 0.0
                else:
                    G, adv = h_can * (dx * depth), 0.0
                add_exchange(idx, idx_u, G, adv)
            if j > 0 and ice_mask[j-1, i] and fluid[j, i]:
                G_ice = h_ice * (dx * depth)
                L[idx, idx] -= G_ice; s[idx] += G_ice * T_ice
            if i > 0 and ice_mask[j, i-1] and fluid[j, i]:
                G_ice = h_ice * (dy * depth)
                L[idx, idx] -= G_ice; s[idx] += G_ice * T_ice
            if i + 1 < nx and ice_mask[j, i+1] and fluid[j, i]:
                G_ice = h_ice * (dy * depth)
                L[idx, idx] -= G_ice; s[idx] += G_ice * T_ice
            if wall_mask[j, i]:
                L[idx, idx] -= UA_wall_cell; s[idx] += UA_wall_cell * T_amb
            if fan_heat_mask[j, i]:
                s[idx] += q_fan_cell

    inv_C = (1.0 / C_grid).flatten()
    inv_C[ice_mask.flatten()] = 0.0
    lu_t = spla.splu((sp.eye(N, format='csc') - 30.0 * (sp.diags(inv_C) @ L.tocsc())).tocsc())
    s_scaled = inv_C * s

    T_vec = np.full(N, T_init)
    T_vec[ice_mask.flatten()] = T_ice
    snapshots, stats = {}, {}
    ice_adj_up = (~solid[1:, :]) & ice_mask[:-1, :]
    ice_adj_l = (~solid[:, :-1]) & ice_mask[:, 1:]
    ice_adj_r = (~solid[:, 1:]) & ice_mask[:, :-1]

    for step in range(1, 721):
        T_vec = lu_t.solve(T_vec + 30.0 * s_scaled)
        T_grid = T_vec.reshape((ny, nx))
        q_ice_w = np.sum(h_ice * (dx * depth) * (T_grid[1:, :][ice_adj_up] - T_ice)) + \
                  np.sum(h_ice * (dy * depth) * (T_grid[:, :-1][ice_adj_l] - T_ice)) + \
                  np.sum(h_ice * (dy * depth) * (T_grid[:, 1:][ice_adj_r] - T_ice))
        Q_ice_rem -= q_ice_w * 30.0
        if step in [120, 360, 720]:
            hr = step // 120
            snapshots[hr] = T_grid.copy()
            stats[hr] = (np.mean(T_grid[cans_mask]),
                         np.mean(T_grid[(Y >= UPPER_Y) & fluid]),
                         np.mean(T_grid[(Y <= LOWER_Y) & fluid]),
                         max(0.0, (Q_ice_rem / Q_ice_total) * 100.0))
    return snapshots, stats

def print_stats(name, st):
    for hr in (1, 3, 6):
        c, u, l, ice = st[hr]
        print(f"{name} {hr} h  飲料 {c:.2f}  上層 {u:.2f}  下層 {l:.2f}  上下溫差 {abs(u - l):.2f}  蓄冷剩餘 {ice:.1f} %")

# ==============================================================================
# 4. 主程式:無風扇 vs 中央配置雙風扇,輸出數值與 2x3 溫度/流線圖
# ==============================================================================
if __name__ == '__main__':
    uc_no, vc_no, uf_no, vf_no = solve_mac_flow(mode='nofan', n_steps=1400)
    uc_fan, vc_fan, uf_fan, vf_fan = solve_mac_flow(mode='fans', n_steps=1800)

    snap_no, stats_no = solve_thermal_implicit_6h(uf_no, vf_no, mode='nofan')
    snap_fan, stats_fan = solve_thermal_implicit_6h(uf_fan, vf_fan, mode='fans')

    print_stats('無風扇', stats_no)
    print_stats('中央配置', stats_fan)
    print('局部最大流速 (cm/s):', round(float(np.max(np.hypot(uc_fan, vc_fan))) * 100, 2))

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), constrained_layout=True)
    hours = [1, 3, 6]

    def draw_parts(ax, fans):
        ax.add_patch(patches.Rectangle((GEL_X0*100, 0.0), (GEL_X1-GEL_X0)*100, GEL_TOP*100, facecolor='navy', edgecolor='white', lw=1))
        for cx in can_x_starts:
            ax.add_patch(patches.Rectangle((cx*100, CAN_Y0*100), can_width*100, (CAN_Y1-CAN_Y0)*100, facecolor='none', edgecolor='black', lw=1.2))
        if fans:
            ax.add_patch(patches.Rectangle((TOP_FAN_X[0]*100, TOP_FAN_Y*100), (TOP_FAN_X[1]-TOP_FAN_X[0])*100, 1.2, facecolor='black'))
            ax.add_patch(patches.Rectangle((BR_FAN_X*100 - 0.5, BR_FAN_Y[0]*100), 1.5, (BR_FAN_Y[1]-BR_FAN_Y[0])*100, facecolor='black'))
        ax.set_aspect('equal')

    for col, hr in enumerate(hours):
        ax0 = axes[0, col]
        im0 = ax0.contourf(X*100, Y*100, snap_no[hr], levels=np.linspace(0, 28, 29), cmap='coolwarm', extend='both')
        ax0.streamplot(X*100, Y*100, uc_no, vc_no, color='dimgray', density=0.9, linewidth=0.7, arrowsize=0.8)
        draw_parts(ax0, False)
        c0, u0, l0, i0 = stats_no[hr]
        ax0.set_title(f"No Fan - {hr}h | Cans: {c0:.2f}°C (ΔT: {abs(u0-l0):.1f}°C)", fontsize=10.5, fontweight='bold')
        ax0.set_ylabel("Height (cm)")

        ax1 = axes[1, col]
        im1 = ax1.contourf(X*100, Y*100, snap_fan[hr], levels=np.linspace(0, 28, 29), cmap='coolwarm', extend='both')
        ax1.streamplot(X*100, Y*100, uc_fan, vc_fan, color='black', density=1.35, linewidth=0.9, arrowsize=1.0)
        draw_parts(ax1, True)
        c1, u1, l1, i1 = stats_fan[hr]
        ax1.set_title(f"Central Scheme (2 Fans) - {hr}h | Cans: {c1:.2f}°C (ΔT: {abs(u1-l1):.1f}°C)", fontsize=10.5, fontweight='bold')
        ax1.set_xlabel("Width (cm)")
        ax1.set_ylabel("Height (cm)")

    cbar = fig.colorbar(im1, ax=axes, orientation='vertical', shrink=0.85, pad=0.02)
    cbar.set_label("Temperature (°C)", fontsize=11, fontweight='bold')
    fig.suptitle("2D Incompressible Navier-Stokes + Conjugate Heat Transfer Simulation (B04 EPS box 41x29x17 cm, 3kg Gel Pack)", fontsize=13, fontweight='bold')
    plt.savefig("CFD_2D_Comparison.png", dpi=200)
    plt.show()