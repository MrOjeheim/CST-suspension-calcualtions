# =============================================================================
# Jämviktsmodell för bakhjulets swing (trehjulig solbil)
# Samma upplägg som Krafter_i_hjulupphängning_orginal.py:
#   Equilibrium: A*x + [extern kraft; externt moment] = 0, moment kring hjulcentrum.
#
# Koordinatsystem (mm):  X+ = vänster/utåt från bilen, Y+ = bakåt, Z+ = uppåt.
# Origo i hjulcentrum.
#
# Fri kropp: swing + hjul som EN stel kropp. Däckkrafterna verkar i kontaktytan.
# Reaktioner på kroppen kommer från:
#   - Dämpare/fjäder: tvåkraftsstag (leder i båda ändar) -> 1 okänd, axialkraft.
#   - Höger och vänster swinglager (glidlager) på OC-väggen: kraft i x, y, z vardera.
#     Lagren antas inte ta moment var för sig; böj-/vridmoment kring Y och Z tas
#     som kraftpar mellan de två lagren. Kring swingaxeln (X) är lagren fria,
#     så det momentet tas helt av dämparen.
#
# STATISKT OBESTÄMT: lagren sitter på samma axel (samma y och z), så hur den
# axiella kraften (X) fördelas mellan höger och vänster lager går inte att få ur
# jämvikten. Bara summan bestäms. Fördelningen sätts med Axial_Share nedan
# (0.5 = lika, 1.0 = högerlagret tar allt, 0.0 = vänsterlagret tar allt).
# Radiella krafterna (y, z) i varje lager är däremot statiskt bestämda.
# =============================================================================


# 3g bump = 3 * 280 (vikt) * 9.81 * 0.3 (viktfördelning bak) + momentbidraget från pitch vid braking (-303 N) = 2169N
# 1g braking = 280 (vikt) * 9.81 * 0.3 * 0.9 (friktionskoefficient) = 742N
# 1g cornering = 280 (vikt) * 9.81 * 0.3 (viktfördelning bak) * 0.9 (friktionskoefficient) = 742N
 
# %% Step 1: Koordinater
import numpy as np
import pandas as pd
import math
 
Coord_CP          = np.array([0.0,    0.0, -279.0])   # Kontaktyta
Coord_WC          = np.array([0.0,    0.0,    0.0])   # Hjulcentrum
Coord_D_swing     = np.array([88.0, -145.0,  58.0])   # Dämpare, fäste på swing
Coord_D_oc        = np.array([88.0, -396.0, 251.0])   # Dämpare, fäste på OC
Coord_Bearing_R   = np.array([-89.5, -400.0,  0.0])   # Höger swinglager
Coord_Bearing_L   = np.array([89.5,  -400.0,  0.0])   # Vänster swinglager
 
Axial_Share = 0.5   # Andel av axialkraften (X) som höger lager tar.
 
# %% Step 2: Vektorer och enhetsvektorer
# Dämparens enhetsvektor från OC-fästet mot swingfästet: positiv kraft = tryck
# (dämparen trycker swingen bort från OC-fästet).
Vector_D = Coord_D_swing - Coord_D_oc
u_D = Vector_D / np.linalg.norm(Vector_D)
L_D = np.linalg.norm(Vector_D)
 
e_x = np.array([1.0, 0.0, 0.0])
e_y = np.array([0.0, 1.0, 0.0])
e_z = np.array([0.0, 0.0, 1.0])
 
# %% Step 3/4: Momentarmar från hjulcentrum
r_D  = Coord_D_swing - Coord_WC
r_BR = Coord_Bearing_R - Coord_WC
r_BL = Coord_Bearing_L - Coord_WC
R_M  = Coord_CP - Coord_WC
 
# %% Step 5: Lastfall
Load_Distribution = np.array([0.7, 0.3])   # fram, bak (30 % bak)
m_veh = 280         # kg bil+förare
gravity = 9.81
Wheelbase = 2900.0   # mm
COG_Height = 320.0   # mm
Bump_Factor = 3.0    # Total vertikallast inklusive tyngden.
Cornering_G = 1.0
Mu = 0.9             # Friktionskoefficient däck-väg.
Braking_G = 1.0      # Dimensionerande retardation (styr lastöverföringen).
Vehicle_Weight = m_veh * gravity
 
Rear_Static = Vehicle_Weight * Load_Distribution[1]
Pitch_Transfer = Vehicle_Weight * Braking_G * COG_Height / Wheelbase   # Lastöverföring bak -> fram vid bromsning
Rear_Fz_Brake = Bump_Factor * Rear_Static - Pitch_Transfer            # Normalkraft bak vid bump + bromsning
# Horisontella däckkrafter = hjulets statiska viktandel * MU (påverkas inte av bump/lastöverföring).
Rear_Lateral = Cornering_G * Vehicle_Weight * Load_Distribution[1] * Mu   # m*g*0.3*MU
Rear_Brake   = Braking_G   * Vehicle_Weight * Load_Distribution[1] * Mu   # m*g*0.3*MU
# Vertikalkraft: bump; pitch-överföringen dras av bara i bromsfallen.
# Bakhjulet sitter i mitten -> ingen rollöverföring till det.
 
# Däckkraft från marken på hjulet, (X vänster, Y bakåt, Z upp).
# Bromskraft på hjulet pekar bakåt (+Y) när bilen kör framåt (-Y).
Load_Cases = {
    'Statisk (1 g)':                              np.array([0.0, 0.0, Rear_Static]),
    'Bump (3 g)':                                 np.array([0.0, 0.0, Bump_Factor * Rear_Static]),
    'Bump + kurva, sidkraft åt vänster':          np.array([+Rear_Lateral, 0.0, Bump_Factor * Rear_Static]),
    'Bump + kurva, sidkraft åt höger':            np.array([-Rear_Lateral, 0.0, Bump_Factor * Rear_Static]),
    'Bump + bromsning':                           np.array([0.0, Rear_Brake, Rear_Fz_Brake]),
    'Bump + bromsning + kurva, sidkraft vänster': np.array([+Rear_Lateral, Rear_Brake, Rear_Fz_Brake]),
    'Bump + bromsning + kurva, sidkraft höger':   np.array([-Rear_Lateral, Rear_Brake, Rear_Fz_Brake]),
}
for name, F in Load_Cases.items():
    if F[2] < 0:
        raise ValueError(f'Hjullyft i lastfall "{name}".')
 
# %% Step 6: Kraft- och momentjämvikt
def col(force_dir, r):
    """Kolumn i A: [kraftriktning; r x kraftriktning]."""
    return np.concatenate([force_dir, np.cross(r, force_dir)])
 
# Okända: [F_D, F_axial_tot, R_y, R_z, L_y, L_z]
# Axialkraften läggs som Axial_Share i höger och resten i vänster lager.
A = np.column_stack([
    col(u_D, r_D),
    Axial_Share * col(e_x, r_BR) + (1 - Axial_Share) * col(e_x, r_BL),
    col(e_y, r_BR),
    col(e_z, r_BR),
    col(e_y, r_BL),
    col(e_z, r_BL),
])
 
def round_sig(val, sig=3):
    if abs(val) < 1e-6:
        return 0.0
    return float(round(val, sig - int(math.floor(math.log10(abs(val)))) - 1))
v_round_sig = np.vectorize(round_sig)
 
print('Koordinater: X+ vänster/utåt, Y+ bakåt, Z+ uppåt. Krafter i N.')
print(f'Axialkraftsfördelning: höger lager {Axial_Share:.0%}, vänster lager {1-Axial_Share:.0%} (antagande).')
print(f'Mu = {Mu}, retardation {Braking_G} g, lastöverföring {Pitch_Transfer:.0f} N.')
print(f'Fz bak vid bump + broms = {Bump_Factor:.0f}*{Rear_Static:.0f} - {Pitch_Transfer:.0f} = {Rear_Fz_Brake:.0f} N')
print(f'Bromskraft = m*g*{Load_Distribution[1]}*Mu = {Vehicle_Weight:.0f}*{Load_Distribution[1]}*{Mu} = {Rear_Brake:.0f} N')
print(f'Sidkraft   = m*g*{Load_Distribution[1]}*Mu = {Rear_Lateral:.0f} N')
print(f'Dämparlängd i läget: {L_D:.1f} mm, enhetsvektor (OC->swing): {np.round(u_D, 4)}')
 
summary_rows = []
for name, F in Load_Cases.items():
    M = np.cross(R_M, F)
    B = -np.concatenate([F, M])
    x = np.linalg.solve(A, B)
    F_D, F_ax, R_y, R_z, L_y, L_z = x
 
    # Krafter som verkar PÅ swingen
    Force_D  = F_D * u_D
    Force_BR = np.array([Axial_Share * F_ax, R_y, R_z])
    Force_BL = np.array([(1 - Axial_Share) * F_ax, L_y, L_z])
 
    # Kontroll: residual av jämvikten
    sumF = F + Force_D + Force_BR + Force_BL
    sumM = (np.cross(R_M, F) + np.cross(r_D, Force_D)
            + np.cross(r_BR, Force_BR) + np.cross(r_BL, Force_BL))
    resid = max(np.abs(sumF).max(), np.abs(sumM).max() / 1000)
 
    nodes = ['Dämpare / fjäder', 'Höger swinglager', 'Vänster swinglager']
    forces_on_swing = np.vstack([Force_D, Force_BR, Force_BL])
 
    print("\n" + "=" * 70)
    print(f" LASTFALL: {name}")
    print(f" Däckkraft (x,y,z) [N]: {[float(v) for v in v_round_sig(F, 3)]}")
    print(f" Greppnyttjande sqrt(Fx^2+Fy^2)/(Mu*Fz): {math.hypot(F[0], F[1]) / (Mu * F[2]):.0%}")
    print("=" * 70)
    print(pd.DataFrame({
        'Node': ['Dämpare / fjäder'],
        'Axial Force [N]': [round_sig(F_D, 3)],
        'Typ': ['tryck' if F_D > 0 else 'drag'],
    }).to_string(index=False))
    print("\n" + "-" * 50)
    print(" KRAFTER PÅ SWINGEN (från OC / dämpare)")
    print(pd.DataFrame({
        'Node': nodes,
        'Force (x,y,z) [N]': [[float(v) for v in v_round_sig(f, 3)] for f in forces_on_swing],
        '|F| [N]': v_round_sig(np.linalg.norm(forces_on_swing, axis=1), 3),
    }).to_string(index=False))
    print("\n" + "-" * 50)
    print(" KRAFTER PÅ OC-VÄGGEN (motsatt riktning)")
    print(pd.DataFrame({
        'OC Hardpoint': ['Dämpare OC-fäste', 'Höger swinglager', 'Vänster swinglager'],
        'Force (x,y,z) [N]': [[float(v) for v in v_round_sig(-f, 3)] for f in forces_on_swing],
    }).to_string(index=False))
    print(f" Jämviktskontroll, max residual: {resid:.2e}")
 
    summary_rows.append([name, round_sig(F_D, 3),
                         round_sig(np.linalg.norm(Force_BR), 3),
                         round_sig(np.linalg.norm(Force_BL), 3)])
 
print("\n" + "=" * 70)
print(" SAMMANFATTNING")
print(pd.DataFrame(summary_rows, columns=['Lastfall', 'Dämpare [N] (+tryck)',
                                          '|Höger lager| [N]', '|Vänster lager| [N]']).to_string(index=False))
 