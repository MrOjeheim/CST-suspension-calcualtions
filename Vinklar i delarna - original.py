import math
import numpy as np
from scipy.optimize import least_squares


# ============================================================
#                    INSTÄLLNINGAR
# ============================================================

wheel_travel = 25.0   # mm, positivt = bump uppåt
limit_deg = 18.0      # max tillåten ledvinkel / arbetsvinkel


# ============================================================
#                    HARDPOINTS
# ============================================================
# ÄNDRA ENDAST HÄR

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
#                    GRUNDLÄGGANDE VEKTORMATTE
# ============================================================

def vec(p):
    return np.array(p, dtype=float)


def unit(v):
    v = vec(v)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("Kan inte normalisera nollvektor.")
    return v / n


def rotate_vector_about_axis(v, axis_dir, angle_rad):
    """
    Roterar en fri vektor runt en axel genom origo.
    """
    v = vec(v)
    k = unit(axis_dir)

    return (
        v * math.cos(angle_rad)
        + np.cross(k, v) * math.sin(angle_rad)
        + k * np.dot(k, v) * (1 - math.cos(angle_rad))
    )


def rotate_point_about_axis(point, axis_point, axis_dir, angle_rad):
    """
    Roterar en punkt runt en godtycklig 3D-axel.
    """
    p = vec(point)
    a = vec(axis_point)
    k = unit(axis_dir)

    r = p - a
    r_rot = rotate_vector_about_axis(r, k, angle_rad)

    return a + r_rot


def closest_point_on_line(point, line_point, line_dir):
    """
    Närmaste punkt på en oändlig linje.
    """
    p = vec(point)
    a = vec(line_point)
    d = unit(line_dir)

    t = np.dot(p - a, d)
    return a + t * d


def signed_angle_to_horizontal(v):
    """
    Vinkel relativt horisontalplanet XY.
    Positiv om vektorn går uppåt i Z.
    """
    v = vec(v)
    horizontal = math.sqrt(v[0] ** 2 + v[1] ** 2)
    return math.degrees(math.atan2(v[2], horizontal))


def link_angle_to_horizontal(p1, p2):
    """
    Lutning för en länk mellan två punkter relativt horisontalplanet.
    """
    return signed_angle_to_horizontal(vec(p2) - vec(p1))


def radial_vector_from_axis(point, axis_point, axis_dir):
    """
    Vektor från rotationsaxeln till punkten.
    Används för att mäta armens faktiska rörelse kring sin inneraxel.
    """
    cp = closest_point_on_line(point, axis_point, axis_dir)
    return vec(point) - cp


def minimal_rotation_between_vectors(a, b, v):
    """
    Roterar v med minsta rotationen som för a till b.
    Används för att flytta tie-rodens och wheel centers relativa position
    när kingpin-axeln ändras.
    """
    a = unit(a)
    b = unit(b)
    v = vec(v)

    cross = np.cross(a, b)
    norm_cross = np.linalg.norm(cross)
    dot = np.clip(np.dot(a, b), -1.0, 1.0)

    if norm_cross < 1e-12:
        if dot > 0:
            return v
        else:
            temp = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(temp, a)) > 0.9:
                temp = np.array([0.0, 1.0, 0.0])
            axis = unit(np.cross(a, temp))
            return rotate_vector_about_axis(v, axis, math.pi)

    axis = cross / norm_cross
    angle = math.atan2(norm_cross, dot)

    return rotate_vector_about_axis(v, axis, angle)


def angle_in_xy(v):
    """
    Vinkel för en vektor projicerad i XY-planet.
    """
    v = vec(v)
    return math.degrees(math.atan2(v[1], v[0]))


# ============================================================
#                    HJÄLPFUNKTION FÖR HPL-NAMN
# ============================================================

def convert_hpl_hardpoints(hpl):
    """
    Gör om dina hpl-namn till interna standardnamn för bump-lösaren.
    """

    required = [
        "hpl_lca_front",
        "hpl_lca_rear",
        "hpl_lca_outer",
        "hpl_uca_front",
        "hpl_uca_rear",
        "hpl_uca_outer",
        "hpl_tierod_inner",
        "hpl_tierod_outer",
        "hpl_wheel_center",
    ]

    missing = [key for key in required if key not in hpl]
    if missing:
        raise ValueError(f"Saknade hardpoints: {missing}")

    return {
        "lca_front": hpl["hpl_lca_front"],
        "lca_rear": hpl["hpl_lca_rear"],
        "lca_outer": hpl["hpl_lca_outer"],

        "uca_front": hpl["hpl_uca_front"],
        "uca_rear": hpl["hpl_uca_rear"],
        "uca_outer": hpl["hpl_uca_outer"],

        "tierod_inner": hpl["hpl_tierod_inner"],
        "tierod_outer": hpl["hpl_tierod_outer"],

        "wheel_center": hpl["hpl_wheel_center"],
    }


# ============================================================
#                    BUMP-KINEMATIKLÖSARE
# ============================================================

def solve_bump_kinematics(hardpoints, travel_mm):
    """
    Löser 3D bump-kinematik för dubbel A-arm med tie-rod.

    Positiv travel_mm betyder att wheel_center rör sig uppåt i Z.

    q[0] = LCA rotation runt sin inre axel
    q[1] = UCA rotation runt sin inre axel
    q[2] = upright twist runt kingpin, alltså toe/bump steer
    """

    lca_front = vec(hardpoints["lca_front"])
    lca_rear = vec(hardpoints["lca_rear"])
    lca_outer_0 = vec(hardpoints["lca_outer"])

    uca_front = vec(hardpoints["uca_front"])
    uca_rear = vec(hardpoints["uca_rear"])
    uca_outer_0 = vec(hardpoints["uca_outer"])

    tierod_inner = vec(hardpoints["tierod_inner"])
    tierod_outer_0 = vec(hardpoints["tierod_outer"])

    wheel_center_0 = vec(hardpoints["wheel_center"])

    lca_axis_point = lca_front
    lca_axis_dir = unit(lca_rear - lca_front)

    uca_axis_point = uca_front
    uca_axis_dir = unit(uca_rear - uca_front)

    upright_length_0 = np.linalg.norm(uca_outer_0 - lca_outer_0)
    tierod_length_0 = np.linalg.norm(tierod_outer_0 - tierod_inner)

    kingpin_axis_0 = unit(uca_outer_0 - lca_outer_0)

    tierod_rel_0 = tierod_outer_0 - lca_outer_0
    wheel_center_rel_0 = wheel_center_0 - lca_outer_0

    def geometry_from_q(q):
        theta_lca = q[0]
        theta_uca = q[1]
        steer_twist = q[2]

        lca_outer_1 = rotate_point_about_axis(
            lca_outer_0,
            lca_axis_point,
            lca_axis_dir,
            theta_lca
        )

        uca_outer_1 = rotate_point_about_axis(
            uca_outer_0,
            uca_axis_point,
            uca_axis_dir,
            theta_uca
        )

        kingpin_axis_1 = unit(uca_outer_1 - lca_outer_1)

        tierod_rel_base = minimal_rotation_between_vectors(
            kingpin_axis_0,
            kingpin_axis_1,
            tierod_rel_0
        )

        wheel_center_rel_base = minimal_rotation_between_vectors(
            kingpin_axis_0,
            kingpin_axis_1,
            wheel_center_rel_0
        )

        tierod_rel_1 = rotate_vector_about_axis(
            tierod_rel_base,
            kingpin_axis_1,
            steer_twist
        )

        wheel_center_rel_1 = rotate_vector_about_axis(
            wheel_center_rel_base,
            kingpin_axis_1,
            steer_twist
        )

        tierod_outer_1 = lca_outer_1 + tierod_rel_1
        wheel_center_1 = lca_outer_1 + wheel_center_rel_1

        return {
            "lca_outer": lca_outer_1,
            "uca_outer": uca_outer_1,
            "tierod_outer": tierod_outer_1,
            "wheel_center": wheel_center_1,
            "kingpin_axis": kingpin_axis_1,
        }

    def residuals(q):
        g = geometry_from_q(q)

        upright_length_error = (
            np.linalg.norm(g["uca_outer"] - g["lca_outer"]) - upright_length_0
        )

        tierod_length_error = (
            np.linalg.norm(g["tierod_outer"] - tierod_inner) - tierod_length_0
        )

        travel_error = (
            g["wheel_center"][2] - wheel_center_0[2]
        ) - travel_mm

        return np.array([
            upright_length_error,
            tierod_length_error,
            travel_error
        ])

    lca_radius = np.linalg.norm(
        radial_vector_from_axis(lca_outer_0, lca_axis_point, lca_axis_dir)
    )

    uca_radius = np.linalg.norm(
        radial_vector_from_axis(uca_outer_0, uca_axis_point, uca_axis_dir)
    )

    avg_radius = max(1e-6, 0.5 * (lca_radius + uca_radius))
    theta_guess = math.asin(np.clip(travel_mm / avg_radius, -0.9, 0.9))

    guesses = [
        np.array([theta_guess, theta_guess, 0.0]),
        np.array([-theta_guess, -theta_guess, 0.0]),
        np.array([theta_guess, -theta_guess, 0.0]),
        np.array([-theta_guess, theta_guess, 0.0]),
        np.array([0.0, 0.0, 0.0]),
    ]

    best_solution = None
    best_cost = float("inf")

    for guess in guesses:
        sol = least_squares(
            residuals,
            guess,
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=5000
        )

        if sol.cost < best_cost:
            best_cost = sol.cost
            best_solution = sol

    if best_solution is None:
        raise ValueError("Ingen bump-lösning hittades.")

    q = best_solution.x
    g1 = geometry_from_q(q)
    res = residuals(q)

    lca_radial_0 = radial_vector_from_axis(
        lca_outer_0,
        lca_axis_point,
        lca_axis_dir
    )

    lca_radial_1 = radial_vector_from_axis(
        g1["lca_outer"],
        lca_axis_point,
        lca_axis_dir
    )

    uca_radial_0 = radial_vector_from_axis(
        uca_outer_0,
        uca_axis_point,
        uca_axis_dir
    )

    uca_radial_1 = radial_vector_from_axis(
        g1["uca_outer"],
        uca_axis_point,
        uca_axis_dir
    )

    lca_angle_horizontal_0 = signed_angle_to_horizontal(lca_radial_0)
    lca_angle_horizontal_1 = signed_angle_to_horizontal(lca_radial_1)

    uca_angle_horizontal_0 = signed_angle_to_horizontal(uca_radial_0)
    uca_angle_horizontal_1 = signed_angle_to_horizontal(uca_radial_1)

    tierod_angle_horizontal_0 = link_angle_to_horizontal(
        tierod_inner,
        tierod_outer_0
    )

    tierod_angle_horizontal_1 = link_angle_to_horizontal(
        tierod_inner,
        g1["tierod_outer"]
    )

    tie_rel_0_xy = tierod_outer_0[:2] - lca_outer_0[:2]
    tie_rel_1_xy = g1["tierod_outer"][:2] - g1["lca_outer"][:2]

    bump_steer_deg = angle_in_xy(tie_rel_1_xy) - angle_in_xy(tie_rel_0_xy)

    while bump_steer_deg > 180:
        bump_steer_deg -= 360

    while bump_steer_deg < -180:
        bump_steer_deg += 360

    wheel_center_delta = g1["wheel_center"] - wheel_center_0

    return {
        "success": best_solution.success,
        "cost": best_cost,

        "residuals_mm": {
            "upright_length_error": res[0],
            "tierod_length_error": res[1],
            "wheel_center_travel_error": res[2],
        },

        "wheel_center_delta_mm": {
            "dx": wheel_center_delta[0],
            "dy": wheel_center_delta[1],
            "dz": wheel_center_delta[2],
        },

        "rotations_deg": {
            "lca_rotation_about_inner_axis": math.degrees(q[0]),
            "uca_rotation_about_inner_axis": math.degrees(q[1]),
            "upright_twist_bump_steer": math.degrees(q[2]),
        },

        "angles_to_horizontal_deg": {
            "lca_initial": lca_angle_horizontal_0,
            "lca_final": lca_angle_horizontal_1,
            "lca_change": lca_angle_horizontal_1 - lca_angle_horizontal_0,

            "uca_initial": uca_angle_horizontal_0,
            "uca_final": uca_angle_horizontal_1,
            "uca_change": uca_angle_horizontal_1 - uca_angle_horizontal_0,

            "tierod_initial": tierod_angle_horizontal_0,
            "tierod_final": tierod_angle_horizontal_1,
            "tierod_change": tierod_angle_horizontal_1 - tierod_angle_horizontal_0,
        },

        "bump_steer_deg": bump_steer_deg,
    }


# ============================================================
#                    UTSKRIFT
# ============================================================

def print_angle_results(result, travel_mm=None, limit_deg=15.0):
    angles = result["angles_to_horizontal_deg"]
    rotations = result["rotations_deg"]
    residuals = result["residuals_mm"]
    wheel_delta = result["wheel_center_delta_mm"]

    print()
    print()
    print()
    print("="*75)
    print("                 VINKLAR VID FJÄDRING")

    if travel_mm is not None:
        print(f"Wheel travel: {travel_mm:.1f} mm")
    
    if limit_deg is not None:
        print(f"Max balljoint vinkel: {limit_deg:.1f}")


    print("Länkarnas vinklar relativt horisontalplanet:")
    print("-" * 75)
    print(f"{'Komponent':10} | {'Initial':>10} | {'Slut':>10} | {'Förändring':>12} | Status")
    print("-" * 75)

    components = {
        "LCA": {
            "initial": angles["lca_initial"],
            "final": angles["lca_final"],
            "change": angles["lca_change"],
        },
        "UCA": {
            "initial": angles["uca_initial"],
            "final": angles["uca_final"],
            "change": angles["uca_change"],
        },
        "Tie-rod": {
            "initial": angles["tierod_initial"],
            "final": angles["tierod_final"],
            "change": angles["tierod_change"],
        },
    }

    for name, data in components.items():
        final_abs = abs(data["final"])
        margin = limit_deg - final_abs

        if margin > 2:
            status = "OK"
        elif margin > 0:
            status = "VARNING"
        else:
            status = "STOPP"

        print(
            f"{name:10} | "
            f"{data['initial']:9.3f}° | "
            f"{data['final']:9.3f}° | "
            f"{data['change']:11.3f}° | "
            f"{status}"
        )

    print("=" * 75)
    print("\n\n\n")


# ============================================================
#                    MAIN
# ============================================================

def main():
    converted_hardpoints = convert_hpl_hardpoints(hpl_hardpoints)

    result = solve_bump_kinematics(
        hardpoints=converted_hardpoints,
        travel_mm=wheel_travel
    )

    print_angle_results(
        result=result,
        travel_mm=wheel_travel,
        limit_deg=limit_deg
    )


if __name__ == "__main__":
    main()
