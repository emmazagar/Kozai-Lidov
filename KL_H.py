#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan  3 15:18:00 2026

@author: emmazagar
"""


#%% Modules

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time

#%% Loading bar

class ProgressBar:
    def __init__(self, total, bar_length=40, moon_period=1.0, phases=None):
        self.total = total
        self.bar_length = bar_length
        self.moon_period = moon_period
        self.phases = phases or ["🌑","🌒","🌓","🌔","🌕","🌖","🌗","🌘"]

        self.start_time = time.time()
        self.last_percent = -1
        self.last_phase_index = 0

    def _current_phase_index(self):
        elapsed = time.time() - self.start_time
        return int(elapsed // self.moon_period) % len(self.phases)

    def _print(self, percent, phase_index):
        # barre ascii
        filled = int(percent / 100 * self.bar_length)
        bar = "=" * filled + " " * (self.bar_length - filled)
        
        percent_str = f"{percent:3d}"

        print(f"\r{self.phases[phase_index]} |{bar}| {percent_str}%    ", end="", flush=True)

    def update(self, i):
        
        percent = int(i * 100 / self.total)

        phase_index = self._current_phase_index()

        if percent != self.last_percent or phase_index != self.last_phase_index:
            self.last_percent = percent
            self.last_phase_index = phase_index
            self._print(percent, phase_index)

    def finish(self):
        print()  

#%% Initial conditions
G = 6.67428e-11
                     
N_perturb = 1            #number of perturbers
N_bodies=2  + N_perturb  #total number of bodies

m = np.array([ 1.989e30,  1.989e30, 0.1* 1.989e30])  #masse of stars           

# --- time units ---
DAY = 86400.0        # Seconds in a day
YEAR = 365.25 * DAY  # Seconds in a year

T_years = 4000    # Time of simulation in years
T = T_years * YEAR   # Time of simulation [seconds]

dt_days = 1       # time step in days
dt = dt_days * DAY   # time step [secondes]
Nstep = int(T / dt)  # Number of total step

SAVE_FREQ=1
N_hist=Nstep

# Initial x-axis coordinate for the binary system stars 
AU = 1.496e11
x0 = 0.5 * AU                                

# Semi-major axis for each star at each time-step 
a = np.zeros((Nstep, 2 + N_perturb))    

a[0, 0] = 1 * AU
a[0, 1] = 1 * AU
a[0, 2] = 5 * AU

                           
#pertuber eccentricity
e_out = 0.25 



# =============================================================================
# Initial position of the stars
# =============================================================================

# pos[:, 0], pos[:, 1] : binary system ; pos[:, 2] : perturbation ;
# pos[:, :, :] = [x, y, z] ; 1 : time step ; 2 : object number ;
# 3 : cartesian coordinate
pos = np.zeros((Nstep, 2 + N_perturb, 3))       
                                                
pos[0, 0, 0] = x0
pos[0, 1, 0] = -x0

pos[0, 2, 1] = a[0, 2] * (e_out + 1)

CM_pos = np.zeros((Nstep, 3))       # position of the center of mass of the binary system

# position vector of the center of mass in the initial frame of reference
r_cm = np.sum(m[:, None] * pos[0], axis = 0) / np.sum(m) 

# position of each star in the rest frame
pos[0] -= r_cm                                  

def update_dist_matrix(x):
    """matrix of distances between each bodies"""
    d = np.zeros((N_bodies, N_bodies))
    for i in range(N_bodies):
        for j in range(N_bodies):
            if i != j:                
                d[i, j] = np.linalg.norm(x[j] - x[i]) 
    return d


dist = np.zeros((Nstep, 2 + N_perturb, 2 + N_perturb))
dist[0] = update_dist_matrix(pos[0])



# Orbital elements
e = np.zeros(Nstep)           # binary eccentricity
r = np.zeros((Nstep, 3))      # relative position of binary
v = np.zeros((Nstep, 3))      # relative velocity of binary
L = np.zeros((Nstep, 3))      # intern angular momentum
psi_rad = np.zeros(Nstep)     # Kozai-Lidov inclinaison [rad]

# Diagnostics d'énergie 
E_kin_hist = np.zeros(Nstep)  # TOTAL kinetic energy [J]
E_pot_hist = np.zeros(Nstep)  # TOTAL potential energy [J]
E_tot_hist = np.zeros(Nstep)  # Total energy [J]
a_bin_hist = np.zeros(Nstep)
a_out_hist = np.zeros(Nstep)
E_bin_hist = np.zeros(Nstep) #energy binary



INITIAL_INCLINATION_DEG = 80.0 
psi_rad[0] = INITIAL_INCLINATION_DEG * np.pi / 180.



# =============================================================================
# Initial speed of the stars
# =============================================================================
a_init=np.abs(pos[0,0,0]-pos[0,1,0])
# vel[:, 0], vel[:, 1] : binary system ; vel[:, 2:] : perturber·s ;
# vel[:, :, :] = [vx, vy, vz]
vel = np.zeros((Nstep, 2 + N_perturb, 3))    

vel[0, 0, 1] = m[1] / (m[0] + m[1]) * np.sqrt(G * (m[0] + m[1]) /a_init ) #vy corps 0

vel[0, 1, 1] = - m[0] / (m[0] + m[1]) * np.sqrt(G * (m[0] + m[1]) /a_init ) #vy corpŝ 1

# --- Perturber velocity
# Distance from center of mass of binary
r_out_vector = pos[0, 2] - (m[0]*pos[0,0] + m[1]*pos[0,1])/(m[0]+m[1])
r_out_mag = np.linalg.norm(r_out_vector)

# velocity with a_out and e_out (vis-viva equation)
# v^2 = G * M_tot * (2/r - 1/a)
a_out = a[0, 2]
v_mag_out = np.sqrt(G * (m[0] + m[1] + m[2]) * (2/r_out_mag - 1/a_out))

vel[0, 2, 0] = v_mag_out * np.cos(psi_rad[0]) # perpendicular direction
vel[0, 2, 2] = v_mag_out * np.sin(psi_rad[0]) 

# Recalcul du centre de masse global pour annuler la dérive
v_cm = np.sum(m[:, None] * vel[0], axis=0) / np.sum(m)
vel[0] -= v_cm
CM_vel = np.zeros((Nstep, 3))       # velocity of the center of mass of the binary system

# =============================================================================
# Eccentricity of the binary stars
# =============================================================================


r[0] = pos[0, 1] - pos[0, 0] 
v[0] = vel[0, 1] - vel[0, 0] 
L[0] = np.cross(r[0], v[0]) 

M_bin = m[0] + m[1] # total mass of binary

# initial eccentricity 
e[0] = np.linalg.norm(np.cross(v[0], L[0]) / G / M_bin - r[0] / np.linalg.norm(r[0]))

# =============================================================================
# Initial energy
# =============================================================================


# 1. kinetic total energy (scalar)
E_kin_total = 0.5 * np.sum(m * np.sum(vel[0] * vel[0], axis=1))

# 2. potential total energy (scalar)
# E_pot = -G * [ (m0*m1/r01) + (m0*m2/r02) + (m1*m2/r12) ]
r01 = dist[0, 0, 1]
r02 = dist[0, 0, 2]
r12 = dist[0, 1, 2]

E_pot_total = -G * (
    (m[0] * m[1] / r01) + 
    (m[0] * m[2] / r02) + 
    (m[1] * m[2] / r12)
)

E_tot_initiale = E_kin_total + E_pot_total

E_kin_hist[0] = E_kin_total   
E_pot_hist[0] = E_pot_total   
E_tot_hist[0] = E_tot_initiale 

print(f"Initial kinetic energy : {E_kin_total:.2e} J")
print(f"Initial potential energy : {E_pot_total:.2e} J")
print(f"Initial total energy : {E_tot_initiale:.2e} J")


mu=m[0]*m[1]/M_bin
M_tot = np.sum(m)


#Orbital Periods
P_out = 2 * np.pi * np.sqrt(a[0, 2]**3 / (G * M_bin)) #perturber


P_in = 2 * np.pi * np.sqrt(a[0, 0]**3 / (G * M_bin)) # binary

YEAR_IN_SECONDS = 365.25 * 86400 
P_in_yrs = P_in / YEAR_IN_SECONDS
P_out_yrs = P_out / YEAR_IN_SECONDS
T_KL=P_out_yrs * (P_out_yrs / P_in_yrs) * (M_tot / m[2]) * (1 - e_out**2)**1.5

print("Kozai-Lidov timescale : {:.3e} yrs".format(T_KL))
print("P_out timescale of perturber : {:.2e} yrs".format(P_out_yrs))
print("P_in timescale of binary system : {:.2e} yrs".format(P_in_yrs))

# # %% 
# psi_deg=psi_rad*180/np.pi
# # --- Initialisation de psi au temps t=0 ---
# def compute_mutual_inclination(p, v, m):
#     # Barycentre binaire interne
#     M_b = m[0] + m[1]
#     cm_p = (m[0]*p[0] + m[1]*p[1]) / M_b
#     cm_v = (m[0]*v[0] + m[1]*v[1]) / M_b
    
#     # Moments angulaires Jacobi
#     L_i = np.cross(p[1] - p[0], v[1] - v[0])
#     L_o = np.cross(p[2] - cm_p, v[2] - cm_v)
    
#     n_i, n_o = np.linalg.norm(L_i), np.linalg.norm(L_o)
#     if n_i > 0 and n_o > 0:
#         cos_p = np.abs(np.dot(L_i, L_o) / (n_i * n_o))
#         return np.degrees(np.arccos(np.clip(cos_p, -1.0, 1.0)))
#     return 0

# psi_deg[0] = compute_mutual_inclination(pos[0], vel[0], m)
# print(psi_deg[0])

# %%Hermite integrator

def get_accel_H(x, v, m):
    A = np.zeros((N_bodies, 3))
    Adot = np.zeros((N_bodies, 3))
    for i in range(N_bodies):
        for j in range(N_bodies):
            if i != j:
                r_ij = x[j] - x[i]
                v_ij = v[j] - v[i]
                rmag=np.linalg.norm(r_ij)
                
                # Accélération
                A[i] += G * m[j] * r_ij / rmag**3
                
                # Jerk : G * m_j * [v_ij/d^3 - 3*(r_ij.v_ij)*r_ij/d^5]
                dot_rv = np.dot(r_ij, v_ij)
                Adot[i] += G * m[j] * (v_ij / rmag**3 - 3.0 * dot_rv * r_ij / rmag**5)
    return A, Adot

# Initialisation à t=0
A, Adot = get_accel_H(pos[0], vel[0], m)
a_bin_hist[0]=a_init
a_out_hist[0]=a_out


r_0 = pos[0, 1] - pos[0, 0]
v_0 = vel[0, 1] - vel[0, 0]
E_bin_hist[0] = 0.5 * np.dot(v_0, v_0) - G * (m[0] + m[1]) / np.linalg.norm(r_0) #binary

pb = ProgressBar(total=Nstep-1, bar_length=40)
for t in range(0, Nstep-1):
    # --- PREDICT (p) --- 
    pos_p = pos[t] + vel[t]*dt + (dt**2 / 2)*A + (dt**3 / 6)*Adot
    vel_p = vel[t] + A*dt + (dt**2 / 2)*Adot
    
    # Calcul des accélérations et jerks "primes" à la position prédite
    A_prime, Adot_prime = get_accel_H(pos_p, vel_p, m)
    
    # --- COMPUTE HIGHER DERIVATIVES --- 
    # a(2) = [-6(a - a') - dt(4adot + 2adot')] / dt^2
    A2 = (-6*(A - A_prime) - dt*(4*Adot + 2*Adot_prime)) / dt**2
    # a(3) = [12(a - a') + 6dt(adot + adot')] / dt^3
    A3 = (12*(A - A_prime) + 6*dt*(Adot + Adot_prime)) / dt**3
    
    # --- CORRECT --- 
    pos[t+1] = pos_p + (dt**4 / 24)*A2 + (dt**5 / 120)*A3
    vel[t+1] = vel_p + (dt**3 / 6)*A2 + (dt**4 / 24)*A3
    
    # Mise à jour pour le pas suivant
    A, Adot = get_accel_H(pos[t+1], vel[t+1], m)
    
    # --- 3. DIAGNOSTICS  ---
    
    # Énergie Cinétique
    E_kin_hist[t+1] = 0.5 * np.sum(m * np.sum(vel[t+1]**2, axis=1))

    # Énergie Potentielle (On recalcule les distances pour t+1)
    d_mat = update_dist_matrix(pos[t+1])
    r01, r02, r12 = d_mat[0,1], d_mat[0,2], d_mat[1,2]
    E_pot_hist[t+1] = -G * ((m[0]*m[1]/r01) + (m[0]*m[2]/r02) + (m[1]*m[2]/r12))
    E_tot_hist[t+1] = E_kin_hist[t+1] + E_pot_hist[t+1]

    # Éléments orbitaux de la binaire
    M_bin = m[0] + m[1]
    r_vec = pos[t+1, 1] - pos[t+1, 0]
    v_vec = vel[t+1, 1] - vel[t+1, 0]
    L_in_vec = np.cross(r_vec, v_vec)
    
    # Moment angulaire du perturbateur (Jacobi pour éviter les sauts)
    cm_p = (m[0]*pos[t+1,0] + m[1]*pos[t+1,1]) / M_bin
    cm_v = (m[0]*vel[t+1,0] + m[1]*vel[t+1,1]) / M_bin
    L_out_vec = np.cross(pos[t+1,2] - cm_p, vel[t+1,2] - cm_v)

    # Excentricité
    norm_r = np.linalg.norm(r_vec)
    e[t+1] = np.linalg.norm(np.cross(v_vec, L_in_vec) / (G * M_bin) - r_vec / norm_r)
    
    
    # 1. Énergies totales (système complet)
    E_kin_hist[t+1] = 0.5 * np.sum(m * np.sum(vel[t+1]**2, axis=1))
    d_mat = update_dist_matrix(pos[t+1])
    r01, r02, r12 = d_mat[0,1], d_mat[0,2], d_mat[1,2]
    E_pot_hist[t+1] = -G * ((m[0]*m[1]/r01) + (m[0]*m[2]/r02) + (m[1]*m[2]/r12))
    E_tot_hist[t+1] = E_kin_hist[t+1] + E_pot_hist[t+1]

    # 2. Éléments pour la binaire interne (a_in)
    r_in_vec = pos[t+1, 1] - pos[t+1, 0]
    v_in_vec = vel[t+1, 1] - vel[t+1, 0]
    r_in_mag = np.linalg.norm(r_in_vec)
    v_in_mag2 = np.dot(v_in_vec, v_in_vec)
    
    # Énergie spécifique de la binaire interne
    # epsilon = v^2/2 - G*M/r
    energy_in = 0.5 * v_in_mag2 - G * (m[0] + m[1]) / r_in_mag
    a_bin_hist[t+1] = -G * (m[0] + m[1]) / (2 * energy_in)
    E_bin_hist[t+1] = energy_in
    # 3. Éléments pour le perturbateur (a_out - Jacobi)
    M_bin = m[0] + m[1]
    cm_pos_bin = (m[0]*pos[t+1,0] + m[1]*pos[t+1,1]) / M_bin
    cm_vel_bin = (m[0]*vel[t+1,0] + m[1]*vel[t+1,1]) / M_bin
    
    r_out_vec = pos[t+1, 2] - cm_pos_bin
    v_out_vec = vel[t+1, 2] - cm_vel_bin
    r_out_mag = np.linalg.norm(r_out_vec)
    v_out_mag2 = np.dot(v_out_vec, v_out_vec)
    
    energy_out = 0.5 * v_out_mag2 - G * (M_bin + m[2]) / r_out_mag
    a_out_hist[t+1] = -G * (M_bin + m[2]) / (2 * energy_out)
    # Inclinaison
    n_in = np.linalg.norm(L_in_vec)
    n_out = np.linalg.norm(L_out_vec)
    if n_in > 0 and n_out > 0:
        cos_psi = np.abs(np.dot(L_in_vec, L_out_vec) / (n_in * n_out))
        psi_rad[t+1] = np.arccos(np.clip(cos_psi, -1.0, 1.0))
    
    pb.update(t)

pb.finish()

# %% 

# Relative variation of energy
E_rel_variation = (E_tot_hist - E_tot_hist[0]) / np.abs(E_tot_hist[0])


max_delta_E = np.max(np.abs(E_rel_variation))
print(f"Variation relative maximale d'énergie (ΔE/E₀): {max_delta_E:.2e}")
# %%

# Variation relative binaire: (E(t) - E_initial) / |E_initial|
delta_E_bin_rel = (E_bin_hist - E_bin_hist[0]) / np.abs(E_bin_hist[0])

# Plot
plt.figure(figsize=(10, 5))
plt.plot(np.arange(0, Nstep) * dt_days / 365.25, delta_E_bin_rel, color='magenta')
plt.title("Relative Energy Variation of the Inner Binary ($\Delta E_{bin} / E_{bin,0}$)")
plt.ylabel("Relative Error")
plt.xlabel("Time [years]")
plt.grid(True)
plt.show()
# %%
a_bin_hist[0]=a_init
a_out_hist[0]=a_out
# Plot a_in
plt.figure(figsize=(10, 5))
plt.plot(np.arange(0, Nstep) * dt_days / 365.25, a_bin_hist / AU)
plt.title("Semi-major axis $a_{in}$ (Hermite)")
plt.ylabel("a [AU]")
plt.xlabel("Time [years]")
plt.grid(True)
plt.show()

# Plot a_out
plt.figure(figsize=(10, 5))
plt.plot(np.arange(0, Nstep) * dt_days / 365.25, a_out_hist / AU)
plt.title("Semi-major axis $a_{out}$ (Hermite)")
plt.ylabel("a [AU]")
plt.xlabel("Time [years]")
plt.grid(True)
plt.show()


#%% Energies

plt.figure(figsize=(16,9))
plt.suptitle("Energies ")
plt.plot(np.arange(0, Nstep)*dt_days/365.25, E_kin_hist , label = "Kinetic energy")
plt.plot(np.arange(0, Nstep)*dt_days/365.25, E_pot_hist, label = "Potential energy")
plt.plot(np.arange(0, Nstep)*dt_days/365.25, E_kin_hist+E_pot_hist, label = "Total energy")
plt.xlabel("Time [years]")
plt.legend()

plt.show()
# %%

T_Nstep=np.arange(0, Nstep)*dt_days/365.25
# --- Graphique des énergies absolues ---
plt.figure(figsize=(12, 6))
plt.plot(T_Nstep, E_kin_hist, label="Kinetic Energy", color='orange')
plt.plot(T_Nstep, E_pot_hist, label="Potential Energy", color='blue')
plt.plot(T_Nstep, E_tot_hist, label="Total Energy", color='black', lw=2)
plt.xlabel("Time [years]")
plt.ylabel("Energy [Joules]")
plt.title("Evolution of Energies (Hermite)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# --- Graphique de la conservation de l'énergie (Delta E / E0) ---
# C'est le test ultime pour valider votre intégrateur d'ordre 4
delta_E_rel = (E_tot_hist - E_tot_hist[0]) / np.abs(E_tot_hist[0])

plt.figure(figsize=(12, 6))
plt.plot(T_Nstep, delta_E_rel, color='red')
plt.axhline(0, color='black', linestyle='--')
plt.xlabel("Time [years]")
plt.ylabel("Relative Variatione $\Delta E / E_0$")
plt.title("Conservation of total energie")
plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
plt.grid(True, alpha=0.3)
plt.show()
#%%
delta_E=(E_kin_hist+E_pot_hist-E_tot_initiale)/E_tot_initiale
plt.figure(figsize=(16,9))
plt.title("Energy variation of the total system")
plt.plot(np.arange(0, Nstep)*dt_days/365.25,delta_E)
plt.xlabel("Time [years]")
plt.legend()

plt.show()
# %%

temps_annees = np.linspace(0, T_years, len(e))
plt.figure(figsize=(16,9))
plt.title(f"Eccentricity of the 1st binary star with T_KL = {T_KL:.2f} yrs")
plt.xlabel("Time [years]")
plt.ylabel("a[AU] or e")
plt.plot(temps_annees,e)
plt.axvline(T_KL,color='red', linestyle='--',label='T_KL value')
#plt.axvline(2*T_KL,color='red', linestyle='--',label='2.T_KL value')
plt.xlim(0, T_years)
plt.legend()
plt.plot(np.arange(0, Nstep)/365, a_bin_hist/AU,color='green')

plt.show()

#%%Kozai-Lidov constant

KL_0=(1-e[0]**2)*(np.cos(psi_rad[0]))**2
KL=(1-e**2)*(np.cos(psi_rad))**2
delta_KL=KL-KL_0/KL_0
print(np.abs(np.max(delta_KL)))

plt.figure(figsize=(16,9))
plt.title("Kozai-Lidov constant")
plt.plot(np.arange(0, Nstep)/365, KL,color='red',label='Kozai-Lidov constant')
plt.plot(np.arange(0, Nstep)/365,e,color='blue',label='eccentricity e')
plt.xlabel("Time [years]")
plt.ylabel("e or constant KL")
plt.legend()
#plt.yticks(np.arange(0, 1.1*(1-e[0]**2)*(np.cos(psi_rad))**2)) 

plt.show()

#%%
psi_deg = psi_rad * 180. / np.pi

plt.figure(figsize=(16,9))
plt.plot(np.arange(0, Nstep)*dt_days/365.25, psi_deg, label = "Perturber")
plt.axhline(39.2,color='red', linestyle='--',label='psi limit =39.2°')
plt.legend()
plt.title('Evolution of inclination angle psi in degrees ')
plt.show()
# %% 3D animation



P_in_sec = P_in_yrs * YEAR 
P_out_sec = P_out_yrs * YEAR
persistence = 0.9 

# Longueur de queue en nombre d'étapes (basée sur une période typique)
tail_length_in = int(persistence * P_in_sec / dt)
tail_length_out = int(persistence * P_out_sec / dt)

# La binaire interne a deux corps (0 et 1), l'extérieur a un corps (2)
tail_lengths = [tail_length_in, tail_length_in, tail_length_out] 

fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='3d')

# CORRECTION DE L'ERREUR DE TYPAGE : Limites en (AU)
AXIS_LIMIT_AU = 10 
ax.set_xlim(-AXIS_LIMIT_AU, AXIS_LIMIT_AU) 
ax.set_ylim(-AXIS_LIMIT_AU, AXIS_LIMIT_AU)
ax.set_zlim(-AXIS_LIMIT_AU, AXIS_LIMIT_AU)

ax.set_xlabel("x [au]")
ax.set_ylabel("y [au]")
ax.set_zlabel("z [au]")
ax.set_title(f"{2 + N_perturb}-body system — Leapfrog ")

# orbit of each star
(line1,) = ax.plot([], [], [], 'orange', lw=2, label="Star 1")
(line2,) = ax.plot([], [], [], 'yellow', lw=2, label="Star 2")
(line3,) = ax.plot([], [], [], 'cyan', lw=2, label="Perturber")

# stars
(point0,) = ax.plot([], [], [], 'x', color='grey', label = "Binary system barycenter")
(point1,) = ax.plot([], [], [], 'o', color='red')
(point2,) = ax.plot([], [], [], 'o', color='blue')
(point3,) = ax.plot([], [], [], 'o', color='green')

# barycenter
(bary_point,) = ax.plot([], [], [], '+', color='black', markersize=8, label="Barycenter")

ax.legend(loc="upper right")

time_text = ax.text2D(0.05, 0.95, "", transform=ax.transAxes)
period_star_1_text = ax.text2D(0.05, 0.9, "", transform=ax.transAxes)

# La fonction de mise à jour 
def update3D(frame_index): 
    
    pos_AU = pos / AU
    
    # Indices de début pour les queues (tails)
    start1 = max(0, frame_index - tail_lengths[0])
    start2 = max(0, frame_index - tail_lengths[1])
    start3 = max(0, frame_index - tail_lengths[2])

    # 1. Mise à jour des queues 
    line1.set_data(pos_AU[start1:frame_index, 0, 0], pos_AU[start1:frame_index, 0, 1])
    line1.set_3d_properties(pos_AU[start1:frame_index, 0, 2])

    line2.set_data(pos_AU[start2:frame_index, 1, 0], pos_AU[start2:frame_index, 1, 1])
    line2.set_3d_properties(pos_AU[start2:frame_index, 1, 2])

    line3.set_data(pos_AU[start3:frame_index, 2, 0], pos_AU[start3:frame_index, 2, 1])
    line3.set_3d_properties(pos_AU[start3:frame_index, 2, 2])

    # 2. Mise à jour des points 
    for (p, i) in zip([point1, point2, point3], range(3)):
        p.set_data([pos_AU[frame_index, i, 0]], [pos_AU[frame_index, i, 1]])
        p.set_3d_properties([pos_AU[frame_index, i, 2]])
        
    # Barycentre de la binaire (utilise CM_pos/AU)
    CM_pos_AU = CM_pos / AU
    point0.set_data([CM_pos_AU[frame_index, 0]], [CM_pos_AU[frame_index, 1]])
    point0.set_3d_properties([CM_pos_AU[frame_index, 2]])
        
    # Barycentre total 
    R_bary = np.sum(m[:, None] * pos[frame_index], axis = 0) / np.sum(m) / AU
    bary_point.set_data([R_bary[0]], [R_bary[1]])
    bary_point.set_3d_properties([R_bary[2]])

    # 3. Mise à jour des textes
    # T_Nstep doit avoir été calculé précédemment
    time_text.set_text(f"Temps: {T_Nstep[frame_index]:.2f} ans")
   
    period_yrs = np.full(Nstep, P_in_yrs)

    period_star_1_text.set_text(f"Période binaire: {period_yrs[frame_index]:.2f} yr")

    return line1, line2, line3, point0, point1, point2, point3, bary_point, time_text

# animation 
speed = 150
ani = FuncAnimation(
    fig,
    update3D,
    frames=range(0, Nstep, speed),
    interval=10, 
    blit=False 
)

plt.show()