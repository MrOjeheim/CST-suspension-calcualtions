"""Kopplad 3D-styrgeometri vid konstant hjulcentrumhöjd.

Bärarmar, spindel och styrstag löses tillsammans med kinematiken i
Vinklar i delarna.py (måste ligga i samma mapp; NumPy och SciPy krävs).
Denna fils hardpoints och rackriktning används för båda speglade sidorna.
Ackermann jämförs med nominell hjulbas/spårvidd. Separat radiekontroll
använder de flyttade hjulcentrens positioner. Bussningsflex och däckslip
saknas. ADAMS testvillkor och feldefinition måste matchas vid validering.
Positiv styrvinkel = sväng mot negativ y.
"""
import importlib.util
from functools import lru_cache
from pathlib import Path
import math
import numpy as np


# ============================================================
#                    HARDPOINTS
# ============================================================

hpl_hardpoints = {
    "hpl_lca_front": [-85.0, -200, 145.0],
    "hpl_lca_outer": [-20, -380.8, 145.0],
    "hpl_lca_rear": [85.0, -200, 145.0],

    "hpl_tierod_inner": [-30.0, -200.0, 505.0],  
    "hpl_tierod_outer": [-65, -310.0, 505.0],  

    "hpl_uca_front": [-115.0, -200, 475.0],
    "hpl_uca_outer": [20.0, -310.0, 475.0],
    "hpl_uca_rear": [115.0, -200, 475.0],

    "hpl_wheel_center": [0.0, -413.5, 279.0],
}

# ============================================================
#                    INSTÄLLNINGAR
# ============================================================
wheelbase_mm = 2900.0
max_rack_displacement_from_center_mm = 40
required_outer_wheel_path_radius_m = 7.5

# Detta är maximalt rackutslag FRÅN mittläget, inte rackens totala slaglängd.
# Om specifikationen anger 40 mm totalt rackslag ska värdet här vara 20 mm.
# Kravet jämförs med ytterfram-hjulets geometriska spårradie.


# Racken antas röra sig i global y-riktning
rack_direction = np.array([0.0, 1.0, 0.0])

# Maximal kingpinrotation som sökaren får testa
max_steer_search_deg = 89.0

# Symmetrisk grundinställning: positiv toe-in; positiv camber = toppen utåt.
initial_toe_in_deg = 0.0
initial_camber_deg = 0.0
# Ändpunkter och mitt ingår (0,45 mm steg vid 36 mm).
sweep_steps_per_direction = 80


# ============================================================
#                    VEKTORMATTE
# ============================================================

def arr(p):
    return np.array(p, dtype=float)


def hp(name):
    return arr(hpl_hardpoints[name])


def unit(v):
    v = arr(v)
    n = np.linalg.norm(v)

    if n == 0:
        raise ValueError("Kan inte normalisera nollvektor.")

    return v / n


def rotate_vector_about_axis(v, axis_dir, angle_rad):
    """
    Roterar en fri vektor runt en 3D-axel genom origo.
    """
    v = arr(v)
    k = unit(axis_dir)

    return (
        v * math.cos(angle_rad)
        + np.cross(k, v) * math.sin(angle_rad)
        + k * np.dot(k, v) * (1.0 - math.cos(angle_rad))
    )


def rotate_point_about_axis(point, axis_point, axis_dir, angle_rad):
    """
    Roterar en punkt runt en godtycklig 3D-axel.
    """
    point = arr(point)
    axis_point = arr(axis_point)

    r = point - axis_point
    r_rot = rotate_vector_about_axis(r, axis_dir, angle_rad)

    return axis_point + r_rot


def signed_angle_2d_from_forward(v_xy):
    """
    Styrvinkel i xy-planet relativt bilens framåtriktning.

    Koordinatsystem:
    - negativ x = framåt
    - positiv x = bakåt
    - negativ y = ena sidan
    - positiv y = andra sidan

    Rakt framåt är alltså [-1, 0].
    """
    v_xy = arr(v_xy)

    forward = np.array([-1.0, 0.0])

    cross_z = forward[0] * v_xy[1] - forward[1] * v_xy[0]
    dot = np.dot(forward, v_xy)

    return math.degrees(math.atan2(cross_z, dot))


def mirror_y(p):
    """
    Speglar en punkt till andra sidan bilen.
    """
    p = arr(p)
    return np.array([p[0], -p[1], p[2]], dtype=float)


# ============================================================
#                    GEOMETRI FÖR HÖGER/VÄNSTER SIDA
# ============================================================

def get_side_points(side):
    """
    side = -1: originalpunkterna, alltså sidan med negativ y.
    side = +1: speglad sida, alltså positiv y.
    """
    lca_outer = hp("hpl_lca_outer")
    uca_outer = hp("hpl_uca_outer")
    tierod_inner = hp("hpl_tierod_inner")
    tierod_outer = hp("hpl_tierod_outer")
    wheel_center = hp("hpl_wheel_center")

    if side == -1:
        return lca_outer, uca_outer, tierod_inner, tierod_outer, wheel_center

    if side == +1:
        return (
            mirror_y(lca_outer),
            mirror_y(uca_outer),
            mirror_y(tierod_inner),
            mirror_y(tierod_outer),
            mirror_y(wheel_center),
        )

    raise ValueError("side måste vara -1 eller +1.")


# ============================================================
#                    STYRNING FRÅN RACK TRAVEL
# ============================================================

def tie_rod_length_error(theta_rad, side, rack_displacement_mm):
    """
    Fel i tie-rod-längd för en given kingpinrotation.

    Koden roterar tie-rod outer runt kingpinaxeln och flyttar tie-rod inner
    med racken. Rätt theta är när tie-rod-längden blir samma som från början.
    """
    lca_outer, uca_outer, tierod_inner_0, tierod_outer_0, _ = get_side_points(side)

    kingpin_axis = uca_outer - lca_outer

    tierod_inner_new = tierod_inner_0 + rack_displacement_mm * unit(rack_direction)

    tierod_outer_new = rotate_point_about_axis(
        point=tierod_outer_0,
        axis_point=lca_outer,
        axis_dir=kingpin_axis,
        angle_rad=theta_rad,
    )

    original_length = np.linalg.norm(tierod_outer_0 - tierod_inner_0)
    new_length = np.linalg.norm(tierod_outer_new - tierod_inner_new)

    return new_length - original_length


def solve_theta_for_side(side, rack_displacement_mm, previous_theta_rad=0.0):
    """Exakt längdvillkor A*cos(theta)+B*sin(theta)=C.

    Välj lösningen närmast föregående läge för att följa samma monteringsgren.
    Nära ett dödläge sammanfaller rötterna; utanför nåbart område avbryts analysen.
    """
    lo, up, inner, outer, _ = get_side_points(side)
    k = unit(up - lo)
    r = outer - lo
    u = r - k * np.dot(k, r)
    v = np.cross(k, u)
    d = lo + k * np.dot(k, r) - (inner + rack_displacement_mm * unit(rack_direction))
    length = np.linalg.norm(outer - inner)
    A, B = 2.0 * np.dot(d, u), 2.0 * np.dot(d, v)
    C = length**2 - np.dot(d, d) - np.dot(u, u)
    amplitude = math.hypot(A, B)
    if amplitude < 1e-12:
        raise ValueError("Singulär styrgeometri: styrvinkeln kan inte bestämmas.")
    ratio = C / amplitude
    if abs(ratio) > 1.0 + 1e-12:
        raise ValueError(f"Rackutslag {rack_displacement_mm:g} mm är inte nåbart, sida {side}.")
    offset = math.acos(max(-1.0, min(1.0, ratio)))
    phase = math.atan2(B, A)
    limit = math.radians(max_steer_search_deg)
    roots = [phase + sign * offset + j * 2 * math.pi
             for sign in (-1, 1) for j in (-1, 0, 1)]
    roots = [r for r in roots if abs(r) <= limit + 1e-12]
    if not roots:
        raise ValueError("Ingen lösning inom tillåten kingpinrotation.")
    return min(roots, key=lambda r: abs(r - previous_theta_rad))


@lru_cache(maxsize=1)
def _kinematics_module():
    path = Path(__file__).resolve().with_name("Vinklar i delarna.py")
    spec = importlib.util.spec_from_file_location("steering_suspension_kinematics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=8)
def _coupled_model(points, direction):
    # Ny modell/cache när hardpoints eller rackriktning ändras.
    module = _kinematics_module()
    model = module.Suspension(module.convert_hpl_hardpoints(dict(points)))
    model.rack_axis = unit(direction)
    model.bounds[2] = math.radians(max_steer_search_deg)
    return model


def coupled_state_for_side(side, rack_displacement_mm):
    """Båda sidornas hjulhöjd hålls vid neutral; armarna får röra sig.

    Spegla hardpoints men behåll global rackriktning: racken är gemensam.
    """
    if side not in (-1, +1):
        raise ValueError("side måste vara -1 eller +1.")
    points = tuple((name, tuple(mirror_y(p) if side == +1 else arr(p)))
                   for name, p in sorted(hpl_hardpoints.items()))
    model = _coupled_model(points, tuple(unit(rack_direction)))
    model.bounds[2] = math.radians(max_steer_search_deg)
    return model.solve(0.0, rack_displacement_mm)


def steering_angle_for_side(side, rack_displacement_mm, previous_theta_rad=0.0):
    """Hjulplanets riktning efter den kopplade upphängningens rörelse.

    previous_theta_rad behålls för anropskompatibilitet. Den kopplade
    lösaren följer själv neutralens monteringsgren genom små steg.
    """
    state = coupled_state_for_side(side, rack_displacement_mm)
    geometry = state["geometry"]
    if abs(initial_camber_deg) >= 90 or abs(initial_toe_in_deg) >= 90:
        raise ValueError("Initial toe och camber måste ligga mellan −90 och +90 grader.")
    camber = math.radians(initial_camber_deg)
    normal = np.array([0.0, 1.0, -side * math.tan(camber)])
    normal = rotate_vector_about_axis(normal, [0, 0, 1],
                                     side * math.radians(initial_toe_in_deg))
    normal = unit(geometry["frames"]["upright"] @ normal)
    forward = np.cross([0.0, 0.0, 1.0], normal)
    if np.linalg.norm(forward) < 1e-10 or forward[0] >= 0.0:
        raise ValueError("Hjulplanets framåtriktning är singulär eller utanför modellområdet.")
    angle = signed_angle_2d_from_forward(forward[:2])
    return {
        "side": side,
        # Spindelns vridning kring den transporterade styraxeln, inte hjulstyrvinkeln.
        "kingpin_rotation_deg": math.degrees(state["q"][2]),
        "steering_angle_deg": angle,
        "abs_steering_angle_deg": abs(angle),
        "wheel_center_mm": geometry["wheel_center"].copy(),
        "wheel_normal": normal,
    }


# ============================================================
#                    ACKERMANN OCH SVÄNGRADIE
# ============================================================

def ideal_ackermann_from_outer_angle(outer_angle_deg, wheelbase_mm, trackwidth_mm):
    """
    Räknar ideal innerhjulsvinkel från faktisk ytterhjulsvinkel.

    Ideal Ackermann:
        tan(delta_outer) = L / (R + T/2)
        tan(delta_inner) = L / (R - T/2)

    Där:
        L = hjulbas
        T = spårvidd
        R = radie till fordonets centrumlinje
    """
    outer_rad = math.radians(abs(outer_angle_deg))

    if abs(outer_rad) < 1e-12:
        return 0.0, float("inf")

    R_center_mm = wheelbase_mm / math.tan(outer_rad) - trackwidth_mm / 2.0

    ideal_inner_rad = math.atan2(wheelbase_mm, R_center_mm - trackwidth_mm / 2.0)

    ideal_inner_deg = math.degrees(ideal_inner_rad)

    return ideal_inner_deg, R_center_mm


def ackermann_percent_geometric(
    inner_angle_deg,
    outer_angle_deg,
    wheelbase_mm,
    trackwidth_mm,
):
    """
    Ackermann enligt den geometriska cotangentdefinitionen:

        cot(delta_outer) - cot(delta_inner) = T / L

    Detta ger 100 % vid ideal Ackermann, över 100 % vid över-Ackermann
    och negativa värden vid anti-Ackermann. Till skillnad från att jämföra
    vinkelskillnader direkt behåller måttet sin geometriska innebörd även
    vid större styrvinklar.
    """
    inner_rad = math.radians(abs(inner_angle_deg))
    outer_rad = math.radians(abs(outer_angle_deg))

    if min(abs(inner_rad), abs(outer_rad)) < 1e-12:
        return float("nan")

    actual_cot_difference = 1.0 / math.tan(outer_rad) - 1.0 / math.tan(inner_rad)
    ideal_cot_difference = trackwidth_mm / wheelbase_mm

    return 100.0 * actual_cot_difference / ideal_cot_difference


def inner_and_outer_wheels_from_turn_direction(left, right):
    """
    Bestämmer inner- och ytterhjul från svängriktningen, inte från vilken
    vinkel som råkar vara störst. Det gör att anti-Ackermann kan upptäckas.

    Med detta koordinatsystem betyder positiv styrvinkel ett svängcentrum på
    negativ y-sida och därmed är hjulet på negativ y-sida innerhjul.
    """
    left_angle = left["steering_angle_deg"]
    right_angle = right["steering_angle_deg"]

    if abs(left_angle) < 1e-12 and abs(right_angle) < 1e-12:
        raise ValueError("Kan inte bestämma inner- och ytterhjul vid rakt-fram-läge.")

    if left_angle * right_angle < 0.0:
        raise ValueError(
            "Framhjulen styr åt olika håll; ett gemensamt svängcentrum kan inte "
            "bestämmas från denna geometri."
        )

    turn_sign = 1.0 if (left_angle + right_angle) > 0.0 else -1.0
    inner_side = -1 if turn_sign > 0.0 else +1

    if inner_side == left["side"]:
        return left, right

    return right, left


def analyze_rack_displacement(rack_displacement_mm, previous_thetas=None):
    """
    Analyserar ett rackutslag, exempelvis +40 mm eller -40 mm.
    """
    left_side = +1
    right_side = -1

    previous_thetas = previous_thetas or {}
    left = steering_angle_for_side(left_side, rack_displacement_mm, previous_thetas.get(left_side, 0.0))
    right = steering_angle_for_side(right_side, rack_displacement_mm, previous_thetas.get(right_side, 0.0))

    _, _, _, _, wheel_center_left = get_side_points(left_side)
    _, _, _, _, wheel_center_right = get_side_points(right_side)

    trackwidth_mm = abs(wheel_center_left[1] - wheel_center_right[1])

    # Rakt fram har oändlig radie och odefinierad Ackermann-procent.
    if max(left["abs_steering_angle_deg"], right["abs_steering_angle_deg"]) < 1e-10:
        return {"rack_displacement_mm": rack_displacement_mm, "left": left, "right": right,
                "straight_ahead": True, "difference_from_ideal_deg": 0.0,
                "outer_error_deg": 0.0, "ackermann_percent_geometric": float("nan")}
    inner, outer = inner_and_outer_wheels_from_turn_direction(left, right)

    actual_inner_deg = inner["abs_steering_angle_deg"]
    actual_outer_deg = outer["abs_steering_angle_deg"]

    actual_difference_deg = actual_inner_deg - actual_outer_deg

    ideal_inner_deg, R_center_mm = ideal_ackermann_from_outer_angle(
        outer_angle_deg=actual_outer_deg,
        wheelbase_mm=wheelbase_mm,
        trackwidth_mm=trackwidth_mm,
    )

    ideal_outer_deg = actual_outer_deg
    ideal_difference_deg = ideal_inner_deg - ideal_outer_deg

    if abs(ideal_difference_deg) < 1e-12:
        ackermann_percent_angle_based = float("nan")
    else:
        ackermann_percent_angle_based = (
            100.0 * actual_difference_deg / ideal_difference_deg
        )

    ackermann_percent_geometric_value = ackermann_percent_geometric(
        inner_angle_deg=actual_inner_deg,
        outer_angle_deg=actual_outer_deg,
        wheelbase_mm=wheelbase_mm,
        trackwidth_mm=trackwidth_mm,
    )

    difference_from_ideal_deg = actual_inner_deg - ideal_inner_deg
    ideal_outer_from_inner_deg = math.degrees(math.atan2(
        wheelbase_mm,
        wheelbase_mm / math.tan(math.radians(actual_inner_deg)) + trackwidth_mm
    ))
    outer_error_deg = actual_outer_deg - ideal_outer_from_inner_deg

    # Separat geometrikontroll: hjulcentra följer den kopplade upphängningen.
    # Bakaxeln antas ligga i x = ursprungligt framhjulscentrum + hjulbas.
    rear_axle_x = wheel_center_left[0] + wheelbase_mm
    intercepts = {}
    for wheel in (left, right):
        x, y, _ = wheel["wheel_center_mm"]
        delta = math.radians(wheel["steering_angle_deg"])
        intercepts[wheel["side"]] = y - (rear_axle_x - x) / math.tan(delta)
    # Varje hjul förutsäger sitt eget svängcentrum på bakaxellinjen.
    # Detta är ingen gemensam faktisk svängradie när centra skiljer sig.
    outer_center_y = intercepts[outer["side"]]
    ox, oy, _ = outer["wheel_center_mm"]
    moving_center_outer_path_mm = math.hypot(rear_axle_x - ox, oy - outer_center_y)

    # Båda värdena ska vara lika vid perfekt Ackermann. Vid avvikelse finns
    # inget enda kinematiskt svängcentrum för båda framhjulen och bakhjulet.
    R_center_from_outer_mm = R_center_mm
    R_center_from_inner_mm = (
        wheelbase_mm / math.tan(math.radians(actual_inner_deg))
        + trackwidth_mm / 2.0
    )
    R_center_mismatch_mm = R_center_from_outer_mm - R_center_from_inner_mm

    outer_wheel_lateral_radius_mm = R_center_from_outer_mm + trackwidth_mm / 2.0

    outer_wheel_path_radius_from_outer_angle_mm = math.sqrt(
        wheelbase_mm ** 2 + outer_wheel_lateral_radius_mm ** 2
    )

    passes_outer_wheel_path_radius_requirement = (
        outer_wheel_path_radius_from_outer_angle_mm / 1000.0
        <= required_outer_wheel_path_radius_m
    )

    return {
        "rack_displacement_mm": rack_displacement_mm,
        "straight_ahead": False,
        "ideal_outer_from_inner_deg": ideal_outer_from_inner_deg,
        "outer_error_deg": outer_error_deg,
        "moving_center_icr_mismatch_mm": intercepts[left_side] - intercepts[right_side],
        "moving_center_outer_path_mm": moving_center_outer_path_mm,
        "trackwidth_mm": trackwidth_mm,

        "left": left,
        "right": right,
        "inner": inner,
        "outer": outer,

        "actual_inner_deg": actual_inner_deg,
        "actual_outer_deg": actual_outer_deg,
        "actual_difference_deg": actual_difference_deg,

        "ideal_inner_deg": ideal_inner_deg,
        "ideal_outer_deg": ideal_outer_deg,
        "ideal_difference_deg": ideal_difference_deg,

        "difference_from_ideal_deg": difference_from_ideal_deg,
        "ackermann_percent_angle_based": ackermann_percent_angle_based,
        "ackermann_percent_geometric": ackermann_percent_geometric_value,

        "R_center_from_outer_mm": R_center_from_outer_mm,
        "R_center_from_inner_mm": R_center_from_inner_mm,
        "R_center_mismatch_mm": R_center_mismatch_mm,
        "outer_wheel_path_radius_from_outer_angle_mm": (
            outer_wheel_path_radius_from_outer_angle_mm
        ),
        "passes_outer_wheel_path_radius_requirement": (
            passes_outer_wheel_path_radius_requirement
        ),
    }


# ============================================================
#                    UTSKRIFT
# ============================================================

def print_result(result):
    if result.get("straight_ahead", False):
        print("Rakt fram: styrvinklar 0°, radie oändlig, Ackermann-procent odefinierad.")
        return
    print("\n\n\n")
    print("="*60)
    print("             STYRNING, ACKERMANN OCH SVÄNGRADIE")
    print(f"Rackförflyttning: {result['rack_displacement_mm']:.1f} mm")
    print(f"Hjulbas:                 {wheelbase_mm:.1f} mm")
    print(f"Spårvidd:                {result['trackwidth_mm']:.1f} mm")
    print()
    print("Kopplad upphängning, konstant hjulcentrumhöjd (0 mm fjädring).")
    print("Hjulvinklar:")
    print(f"  Vänster styrvinkel:    {result['left']['steering_angle_deg']:.3f}°")
    print(f"  Höger styrvinkel:      {result['right']['steering_angle_deg']:.3f}°")
    print()
    print("Bilens svängradie:")
    print(
        "  Ytterhjulets spårradie (nominell hjulbas): "
        f"{result['outer_wheel_path_radius_from_outer_angle_mm'] / 1000.0:.3f} m"
    )
    print(f"  Ackermann, geometrisk: {result['ackermann_percent_geometric']:.1f} %")
    print(f"  Innerhjulsfel (faktisk − ideal från ytterhjul): {result['difference_from_ideal_deg']:+.3f}°")
    print(f"  Ytterhjulsfel (faktisk − ideal från innerhjul): {result['outer_error_deg']:+.3f}°")
    print("  Felen använder vinkelbelopp och nominell hjulbas/spårvidd.")
    print(f"  Spårradie med flyttat hjulcentrum: {result['moving_center_outer_path_mm'] / 1000:.3f} m")
    print("="*60)
    print("\n\n\n")


def steering_sweep():
    """Följ vardera monteringsgrenen från mittläge till respektive ändläge."""
    if initial_toe_in_deg != 0.0:
        raise ValueError(
            "Ackermann-svepet kräver noll initial toe: vid toe-in styr hjulen åt olika "
            "håll nära mitten. Enskilda hjulvinklar kan beräknas med steering_angle_for_side()."
        )
    if wheelbase_mm <= 0 or max_rack_displacement_from_center_mm <= 0:
        raise ValueError("Hjulbas och maxutslag måste vara positiva.")
    if sweep_steps_per_direction < 1:
        raise ValueError("Svepet måste ha minst ett steg per riktning.")
    results = [analyze_rack_displacement(0.0)]
    for sign in (-1, 1):
        previous = {-1: 0.0, 1: 0.0}
        for travel in np.linspace(0, sign * max_rack_displacement_from_center_mm,
                                  sweep_steps_per_direction + 1)[1:]:
            result = analyze_rack_displacement(float(travel), previous)
            for name in ("left", "right"):
                wheel = result[name]
                previous[wheel["side"]] = math.radians(wheel["kingpin_rotation_deg"])
            results.append(result)
    return sorted(results, key=lambda r: r["rack_displacement_mm"])


def main():
    results = steering_sweep()
    # Visa endast det positiva maxutslaget; hela svepet beräknas som tidigare.
    print_result(results[-1])


if __name__ == "__main__":
    main()
