


# Inputs synchronized for comparison; reactions below act on the upright.
# Equilibrium: A*x + [external force; external moment] = 0.
# Intern geometri: x+ bakåt. Utskrift: x+ framåt, y+ utåt, z+ uppåt.
# =============================================================================

# %% Step 1: Set Coordinates (Inboard and Outboard) of the different Elements
import numpy as np
import pandas as pd
import math

Coord_TR_in           = np.array([-30.0, -200.0, 505.0])
Coord_TR_out          = np.array([-65, -310.0, 505.0])
Coord_LCAF_in         = np.array([-85.0, -200.0, 145.0])
Coord_LCAF_out        = np.array([-20, -380.8, 145.0])
Coord_LCAR_in         = np.array([85.0, -200.0, 145.0])
Coord_LCAR_out        = np.array([-20, -380.8, 145.0])
Coord_UCAF_in         = np.array([-115.0, -200.0, 475.0])
Coord_UCAF_out        = np.array([20.0, -310.0, 475.0])
Coord_UCAR_in         = np.array([115.0, -200.0, 475.0])
Coord_UCAR_out        = np.array([20.0, -310.0, 475.0])
Coord_top_mount       = np.array([-20, -275.03, 387.6])
Coord_lwr_strut_mount = np.array([-20, -333.83, 168.0])

# %% Step 2: Calculate Vectors, Vectors Magnitude and Unit Vector
Vector_TR   = Coord_TR_out - Coord_TR_in
Vector_LCAF = Coord_LCAF_out - Coord_LCAF_in
Vector_LCAR = Coord_LCAR_out - Coord_LCAR_in
Vector_UCAF = Coord_UCAF_out - Coord_UCAF_in
Vector_UCAR = Coord_UCAR_out - Coord_UCAR_in
Vector_S    = Coord_lwr_strut_mount - Coord_top_mount

u_TR    = Vector_TR / np.linalg.norm(Vector_TR)
u_LCAF  = Vector_LCAF / np.linalg.norm(Vector_LCAF)
u_LCAR  = Vector_LCAR / np.linalg.norm(Vector_LCAR)
u_UCAF  = Vector_UCAF / np.linalg.norm(Vector_UCAF)
u_UCAR  = Vector_UCAR / np.linalg.norm(Vector_UCAR)
u_S     = Vector_S / np.linalg.norm(Vector_S)

u = np.vstack([u_TR, u_LCAF, u_LCAR, u_UCAF, u_UCAR, u_S])

# %% Step #3: Wheel Center Coordinates
Coord_WC = np.array([0.0, -413.5, 279.0])

# %% Step #4: Momentum Arm Vector with respect to Wheel Center for each Element
r_TR    = Coord_TR_out - Coord_WC
r_LCAF  = Coord_LCAF_out - Coord_WC
r_LCAR  = Coord_LCAR_out - Coord_WC
r_UCAF  = Coord_UCAF_out - Coord_WC
r_UCAR  = Coord_UCAR_out - Coord_WC
r_S     = Coord_lwr_strut_mount - Coord_WC

# %% Step #5: Load Case Definition
Rz = Coord_WC[2]
R_M = np.array([0, 0, -Rz])  # From wheel centre to ground contact

Load_Distribution = np.array([0.8, 0.2])
m_veh = 280  # 200 bil + 80 förare
gravity = 9.81
Wheelbase = 2900.0  # mm
Front_Track = 827.0  # mm
COG_Height = 320.0  # mm
Bump_Factor = 3.0  # Total vertikallast inklusive tyngden.
Braking_G = 1.0
Cornering_G = 1.0  # +Y: detta vänsterhjul är ytterhjul. -Y: innerhjul.
Vehicle_Weight = m_veh * gravity
Front_Wheel_Load = Vehicle_Weight * Load_Distribution[0] / 2

# Hela bromskraften delas lika fram. Hela framaxelns sidkraft tas av ytterhjulet.
# Lastöverföring: bromsning till framaxeln, kurvtagning från inner- till ytterhjul.
Pitch_Transfer = Vehicle_Weight * Braking_G * COG_Height / Wheelbase
Roll_Transfer = Vehicle_Weight * Cornering_G * COG_Height / Front_Track
Wheel_Y_Sign = np.sign(Coord_WC[1])
Outside_Wheel = Wheel_Y_Sign * Cornering_G < 0
F = np.array([
    Braking_G * Vehicle_Weight / 2,  # Bakåt: intern +X, utskrift -x.
    Cornering_G * Vehicle_Weight * Load_Distribution[0] if Outside_Wheel else 0.0,
    Bump_Factor * Front_Wheel_Load + Pitch_Transfer / 2 - Wheel_Y_Sign * Roll_Transfer,
])
Other_Front_Fz = Bump_Factor * Front_Wheel_Load + Pitch_Transfer / 2 + Wheel_Y_Sign * Roll_Transfer
Rear_Fz = Bump_Factor * Vehicle_Weight * Load_Distribution[1] - Pitch_Transfer
if min(F[2], Other_Front_Fz, Rear_Fz) < 0:
    raise ValueError('Hjullyft: lastfallet saknar jämvikt med tre hjul i marken.')
# Ekvivalent statiskt dimensioneringsfall. Däckgrepp och lokal stöt ingår inte.

# Moments (M_x, M_y, M_z) based on MATLAB explicit code
M = np.array([
    F[2]*R_M[1] - F[1]*R_M[2],
    F[0]*R_M[2] - F[2]*R_M[0],
    F[1]*R_M[0] - F[0]*R_M[1]
])

# %% Step 6: Force and Momentum Summation Equations
# Korrigerad matris A med korrekta tecken för r x u (moment)
A = np.array([
    [u_TR[0], u_LCAF[0], u_LCAR[0], u_UCAF[0], u_UCAR[0], u_S[0]],
    [u_TR[1], u_LCAF[1], u_LCAR[1], u_UCAF[1], u_UCAR[1], u_S[1]],
    [u_TR[2], u_LCAF[2], u_LCAR[2], u_UCAF[2], u_UCAR[2], u_S[2]],
    # Mx
    [r_TR[1]*u_TR[2] - r_TR[2]*u_TR[1], r_LCAF[1]*u_LCAF[2] - r_LCAF[2]*u_LCAF[1], r_LCAR[1]*u_LCAR[2] - r_LCAR[2]*u_LCAR[1], r_UCAF[1]*u_UCAF[2] - r_UCAF[2]*u_UCAF[1], r_UCAR[1]*u_UCAR[2] - r_UCAR[2]*u_UCAR[1], r_S[1]*u_S[2] - r_S[2]*u_S[1]],
    # My
    [r_TR[2]*u_TR[0] - r_TR[0]*u_TR[2], r_LCAF[2]*u_LCAF[0] - r_LCAF[0]*u_LCAF[2], r_LCAR[2]*u_LCAR[0] - r_LCAR[0]*u_LCAR[2], r_UCAF[2]*u_UCAF[0] - r_UCAF[0]*u_UCAF[2], r_UCAR[2]*u_UCAR[0] - r_UCAR[0]*u_UCAR[2], r_S[2]*u_S[0] - r_S[0]*u_S[2]],
    # Mz
    [r_TR[0]*u_TR[1] - r_TR[1]*u_TR[0], r_LCAF[0]*u_LCAF[1] - r_LCAF[1]*u_LCAF[0], r_LCAR[0]*u_LCAR[1] - r_LCAR[1]*u_LCAR[0], r_UCAF[0]*u_UCAF[1] - r_UCAF[1]*u_UCAF[0], r_UCAR[0]*u_UCAR[1] - r_UCAR[1]*u_UCAR[0], r_S[0]*u_S[1] - r_S[1]*u_S[0]]
])

B = -np.array([F[0], F[1], F[2], M[0], M[1], M[2]])

# Löser det linjära ekvationssystemet (Motsvarar x = A\B i MATLAB)
x = np.linalg.solve(A, B)

F_sol = x

# Förbered data för tabeller
nodes = ['Inner Tierod', 'Lower Control Arm - Front', 'Lower Control Arm - Rear', 
         'Upper Control Arm - Front', 'Upper Control Arm - Rear', 'Upper Mount Strut']

Results = pd.DataFrame({
    'Node': nodes,
    'Axial Force [N]': F_sol
})

# Hjälpfunktion för att runda till gällande siffror
def round_sig(val, sig=3):
    if val == 0:
        return 0.0
    return round(val, sig - int(math.floor(math.log10(abs(val)))) - 1)
v_round_sig = np.vectorize(round_sig)

# Beräkna och avrunda F_sol_xyz
Output_Axes = np.array([-1.0, np.sign(Coord_WC[1]), 1.0])
F_sol_xyz = v_round_sig(F_sol[:, np.newaxis] * u * Output_Axes, 3)

Results_xyz = pd.DataFrame({
    'Node': nodes,
    'Force (x,y,z) [N]': [list(row) for row in F_sol_xyz]
})


# %% Step 7: Calculate Forces on Outboard Hardpoints (Upright)
# Länkarmarna delar yttre fästpunkt, så vi vektorsummerar deras krafter (x,y,z)
Force_TieRod_Out = F_sol_xyz[0]
Force_LCA_Out    = F_sol_xyz[1] + F_sol_xyz[2]
Force_UCA_Out    = F_sol_xyz[3] + F_sol_xyz[4]

# Förbered data för tabell
outboard_nodes = [
    'Tie Rod Outer (Styrarm)', 
    'LCA Outer (Undre bärarm)', 
    'UCA Outer (Övre bärarm)', 
]

outboard_forces = [
    list(Force_TieRod_Out), 
    list(Force_LCA_Out), 
    list(Force_UCA_Out), 
]

Results_Outboard = pd.DataFrame({
    'Upright Hardpoint': outboard_nodes,
    'Net Force (x,y,z) [N]': outboard_forces
})

# Skriv ut resultaten i konsolen
print('Utskrift: x+ framåt från framaxeln, y+ utåt från bilens mitt, z+ uppåt från marken.')
print(Results.to_string(index=False))
print("\n" + "-"*50)
print(" KRAFTER PÅ ARMAR (INRE INFÄSTNINGAR)")
print(Results_xyz.to_string(index=False))
print("\n" + "-"*50)
print(" KRAFTER PÅ UPRIGHT / SPINDEL (YTTRE INFÄSTNINGAR)")
print(Results_Outboard.to_string(index=False))