"""
INDEPENDENT INCLINED SPRING AND FOUR AXIAL SUSPENSION RODS
 
LCAF, LCAR, UCAF, UCAR and tie rod are massless two-force members.
Strut mount transmits an independent spring force along its YZ-projected axis.
Fx is constrained to zero; mount X offsets do not define the spring direction.
Its lower mount is an equivalent load point on the upright, NOT on the LCA.
Every arm force has Fz = 0. The spring's Z component balances the complete
tire Fz. Its horizontal components enter the same equilibrium equations.
 
This is the requested decoupled idealization for separate FEM input loads.
The mounts' YZ coordinates define its axis; the lower mount defines its moment arm.
This still assumes an independent upright connection, not the actual inboard
attachment on a bending LCA. No LCA motion ratio or spring stiffness is modeled.
 
All six upright equilibrium equations are retained internally. Shared outer
joint contributions are summed as vectors on each arm WITHIN each load case.
Resultant maxima and signed component extrema are reported separately.
Each component-extreme case retains its complete force vector. Independent
component maxima must not be combined into a simultaneous FEM load.
 
Global coordinates: mm; forces: N. All arm/tie points must be horizontal;
incompatible geometry is rejected rather than removing Z components afterward.
"""
 
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
 
import numpy as np
 
 
# 3g bump (z) = 3 * 280 (vikt) * 9.81 * 0.8 (viktfördelning fram) * 0.5 (viktfördelning per hjul) + momentbidraget från pitch (+303/2 = 152 N) + momentbidrag från roll (+1063N) = 4511N (ytterhjul)
# 1g braking (x) = 280 (vikt) * 9.81 * 0.8 (viktfördelning fram) * 0.5 (viktfördelning per hjul) * 0.9 (friktionskoefficient) = 989N 
# 1g cornering (y) = 280 (vikt) * 9.81 * 1 (viktfördelning per hjul) 0.8 * (viktfördelning fram) * 0.9 (friktionskoefficient) = 1978 (ytterhjul)
 
# Use the supplied left-side coordinates unchanged.  The right side mirrors
# Y only; X is never mirrored.
SIDE = "LEFT"
 
# Vehicle / design-load assumptions.
M_VEHICLE_KG = 280           # bil + förare
GRAVITY_MPS2 = 9.81
FRONT_LOAD_DISTRIBUTION = 0.80  # Static: 35% per front wheel, 30% rear.
WHEELBASE_MM = 2900.0
FRONT_TRACK_MM = 827
COG_HEIGHT_MM = 320.0
 
G_BUMP = 3.0  # TOTAL vertical load factor, including gravity.
MU = 0.9               # Friktionskoefficient däck-väg.
OUTER_WHEEL_SHARE = 1.0  # Andel av framaxelns sidkraft som ytterhjulet tar.
# Dimensionerande lastfall: 3 g bump, 1 g broms, 1 g kurva (styr lastöverföringen).
G_BRAKE = 1.0
G_CORNER = 1.0
 
# Internal +X points rearwards, so rearward braking is positive internally and
# is reported as negative Fx after the output-axis conversion.
BRAKING_FORCE_SIGN = 1.0
# Both signs of lateral vehicle acceleration are evaluated below.
 
# Wheel/contact patch data.  Geometry is mm, force is N, moment is Nmm.
TIRE_RADIUS_MM = 279.0
CP_OFFSET_MM = np.array([0.0, 0.0, -TIRE_RADIUS_MM])
 
# Tire self-aligning / steering moment about the global Z axis.  Keep zero
# only when no credible tire-moment value is available.
M_STEER_Z_NMM = 0.0
 
# Numerical acceptance limits for each solved load case.
MAX_CONDITION_NUMBER = 1.0e5
MAX_FORCE_RESIDUAL_N = 1.0e-7
MAX_MOMENT_RESIDUAL_NMM = 1.0e-5
 
 
# ====================================================================
# HARDPOINTS
# ====================================================================
 
if SIDE.upper() == "LEFT":
    flip_vec = np.array([1.0, 1.0, 1.0])
elif SIDE.upper() == "RIGHT":
    flip_vec = np.array([1.0, -1.0, 1.0])
else:
    raise ValueError("SIDE must be 'LEFT' or 'RIGHT'.")
 
 
def hp(xyz_mm):
    """Return a hardpoint on the selected side of the vehicle."""
    return np.array(xyz_mm, dtype=float) * flip_vec
 
 
Coord_TR_in = hp([-30.0, -200.0, 505.0])
Coord_TR_out = hp([-65, -310.0, 505.0])
 
Coord_LCAF_in = hp([-85.0, -200, 145.0])
Coord_LCAF_out = hp([-20, -380.8, 145.0])
Coord_LCAR_in = hp([85.0, -200, 145.0])
Coord_LCAR_out = hp([-20, -380.8, 145.0])
 
Coord_UCAF_in = hp([-115.0, -200, 475.0])
Coord_UCAF_out = hp([20.0, -310.0, 475.0])
Coord_UCAR_in = hp([115.0, -200, 475.0])
Coord_UCAR_out = hp([20.0, -310.0, 475.0])
 
# Independent YZ spring model; equivalent lower load point ON UPRIGHT.
# Physical attachment is on LCA, whose bending/motion ratio are outside this model.
Coord_top_mount = hp([-20, -275.03, 387.6])
Coord_lwr_strut_mount = hp([-20, -333.83, 168.0])
 
Coord_WC = hp([0.0, -413.5, 279.0])
Coord_CP = Coord_WC + CP_OFFSET_MM
 
 
MAX_MEMBER_VERTICAL_COMPONENT = 1e-10
 
def spring_geometry():
    """Equivalent load point and spring direction projected onto the YZ plane."""
    point = finite_vector(Coord_lwr_strut_mount, "spring lower mount")
    upper = finite_vector(Coord_top_mount, "spring upper mount").copy()
    upper[0] = point[0]  # Requested planar idealization: spring Fx = 0.
    direction = unit_vector(upper, point)
    if direction[2] >= -1e-8:
        raise ValueError("Spring upper mount must lie above the lower mount.")
    return point, direction
 
def finite_vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite XYZ vector.")
    return result
 
def magnitude(vector):
    return float(np.linalg.norm(vector))
 
def report_force(vector):
    """Force components: x forward, y outward on selected side, z upward."""
    y_sign = -1.0 if SIDE.upper() == "LEFT" else 1.0
    return finite_vector(vector, "reported force") * np.array([-1., y_sign, 1.])
 
def report_case_name(name):
    """Turn sign is vehicle acceleration in the report's outward-positive y."""
    plus = "-y" if SIDE.upper() == "LEFT" else "+y"
    minus = "+y" if SIDE.upper() == "LEFT" else "-y"
    return (name.replace("cornering +Y", "kurva " + plus)
            .replace("cornering -Y", "kurva " + minus)
            .replace("braking", "broms").replace("bump", "gupp"))
 
def unit_vector(a, b):
    vector = finite_vector(b, "endpoint") - finite_vector(a, "endpoint")
    length = magnitude(vector)
    if length < 1.0e-12:
        raise ValueError("Two hardpoints are identical.")
    return vector / length
 
def member_geometry():
    """Inner/outer endpoints; positive tension pulls upright towards chassis."""
    return {
        "LCAF": (Coord_LCAF_in, Coord_LCAF_out),
        "LCAR": (Coord_LCAR_in, Coord_LCAR_out),
        "UCAF": (Coord_UCAF_in, Coord_UCAF_out),
        "UCAR": (Coord_UCAR_in, Coord_UCAR_out),
        "Tie rod": (Coord_TR_in, Coord_TR_out),
    }
 
def validate_geometry():
    for front, rear, name in (
        (Coord_LCAF_out, Coord_LCAR_out, "LCA"),
        (Coord_UCAF_out, Coord_UCAR_out, "UCA"),
    ):
        if not np.allclose(front, rear, atol=1e-9, rtol=0):
            raise ValueError(f"{name} outer points must coincide.")
    for name, (inner, outer) in member_geometry().items():
        direction = unit_vector(outer, inner)
        if abs(direction[2]) > MAX_MEMBER_VERTICAL_COMPONENT:
            raise ValueError(
                f"{name} is not horizontal. An axial force would have a Z component, "
                "contradicting the assumption that the spring takes all Z load. "
                "Use horizontal geometry or a different model; Z is not projected away."
            )
    finite_vector(Coord_WC, "wheel centre")
    finite_vector(Coord_CP, "contact patch")
    if not np.isfinite(M_STEER_Z_NMM):
        raise ValueError("Steering moment must be finite.")
    spring_geometry()
 
def static_front_wheel_load():
    values = (M_VEHICLE_KG, GRAVITY_MPS2, FRONT_LOAD_DISTRIBUTION)
    if (not np.all(np.isfinite(values)) or M_VEHICLE_KG <= 0
            or GRAVITY_MPS2 <= 0 or not 0 <= FRONT_LOAD_DISTRIBUTION <= 1):
        raise ValueError("Mass/gravity must be positive and front fraction between 0 and 1.")
    return M_VEHICLE_KG * GRAVITY_MPS2 * FRONT_LOAD_DISTRIBUTION / 2.0
 
def vehicle_tire_loads(vertical_factor, brake_g, corner_g):
    """Equivalent-static tadpole loads at all three contact patches (N).
 
    Positive corner_g means acceleration toward global +Y. The wheel on -Y
    is then outside. All braking is split equally between the front wheels;
    all front-axle lateral force goes to the outside wheel, none to the inside.
    No aero or roll/pitch angular acceleration. A local one-wheel impact is
    not modeled. These are structural load cases, not a tire-grip simulation.
    Negative normal reactions are returned for detecting loss of contact;
    they must never be passed to the suspension solver as supported cases.
    """
    values = [WHEELBASE_MM, FRONT_TRACK_MM, COG_HEIGHT_MM,
              vertical_factor, brake_g, corner_g]
    if (not np.all(np.isfinite(values)) or WHEELBASE_MM <= 0
            or FRONT_TRACK_MM <= 0 or COG_HEIGHT_MM < 0
            or vertical_factor <= 0 or brake_g < 0):
        raise ValueError("Invalid vehicle geometry or load factors.")
    weight = M_VEHICLE_KG * GRAVITY_MPS2
    pitch_transfer = weight * brake_g * COG_HEIGHT_MM / WHEELBASE_MM
    roll_transfer = weight * corner_g * COG_HEIGHT_MM / FRONT_TRACK_MM
    front_base = vertical_factor * static_front_wheel_load()
    loads = {}
    for side, y_sign in (("LEFT", -1), ("RIGHT", 1)):
        outside = y_sign * corner_g < 0
        # Sidkraft ytterhjul = m*g * fram-andel * ytterhjulsandel * MU
        fz = front_base + pitch_transfer / 2 - y_sign * roll_transfer
        lateral = (corner_g * weight * FRONT_LOAD_DISTRIBUTION
                   * OUTER_WHEEL_SHARE * MU) if outside else 0.
        # Bromskraft per hjul = m*g * fram-andel * 0.5 * MU (statisk viktandel).
        # Horisontella krafter skalas inte med bump; pitch/roll påverkar bara Fz.
        brake = BRAKING_FORCE_SIGN * brake_g * weight * FRONT_LOAD_DISTRIBUTION * 0.5 * MU
        loads[side] = np.array([brake, lateral, fz])
    loads["REAR"] = np.array([
        0., weight * (1 - FRONT_LOAD_DISTRIBUTION) * MU * corner_g,
        vertical_factor * weight * (1 - FRONT_LOAD_DISTRIBUTION) - pitch_transfer,
    ])
    return loads
 
 
def load_case_catalog():
    """All combinations of normal/bump load, no/braking and both turn signs.
 
    Cases requiring a negative contact reaction are retained as diagnostics,
    but excluded from FEM maxima: a three-contact equilibrium does not exist.
    """
    if (not np.all(np.isfinite([G_BUMP, G_BRAKE, G_CORNER]))
            or G_BUMP < 1 or G_BRAKE < 0 or G_CORNER < 0):
        raise ValueError("Use bump factor >= 1 and nonnegative maneuver g values.")
    if SIDE.upper() not in ("LEFT", "RIGHT"):
        raise ValueError("SIDE must be LEFT or RIGHT.")
    catalog = {}
    for nz in dict.fromkeys((1., G_BUMP)):
        for brake in dict.fromkeys((0., G_BRAKE)):
            for corner in dict.fromkeys((0., G_CORNER, -G_CORNER)):
                labels = ["1g z" if nz == 1 else f"{nz:g}g bump"]
                if brake:
                    labels.append(f"{brake:g}g braking")
                if corner:
                    y_sign = -1 if SIDE.upper() == "LEFT" else 1
                    role = "ytterhjul" if y_sign * corner < 0 else "innerhjul"
                    direction = "+Y" if corner > 0 else "-Y"
                    labels.append(f"{abs(corner):g}g cornering {direction} ({role})")
                name = " + ".join(labels)
                loads = vehicle_tire_loads(nz, brake, corner)
                lifted = [wheel for wheel, force in loads.items() if force[2] < 0]
                catalog[name] = {
                    "external_force": loads[SIDE.upper()],
                    "supported": not lifted,
                    "reason": "Hjullyft: " + ", ".join(lifted) if lifted else "",
                }
    return catalog
 
 
def create_load_cases():
    return {name: case["external_force"] for name, case in load_case_catalog().items()
            if case["supported"]}
 
def external_moment_about_wheel_centre(force_on_upright):
    """Tire force moment arm plus tire self-aligning couple, all in Nmm."""
    return np.cross(Coord_CP - Coord_WC, force_on_upright) + np.array([0., 0., M_STEER_Z_NMM])
 
def build_equilibrium_matrix():
    """Full 6x6 upright equilibrium; each column is one axial force wrench."""
    validate_geometry()
    matrix = np.zeros((6, 6))
    for index, (inner, outer) in enumerate(member_geometry().values()):
        direction = unit_vector(outer, inner)
        matrix[:3, index] = direction
        matrix[3:, index] = np.cross(outer - Coord_WC, direction)
    point, direction = spring_geometry()
    matrix[:3, 5] = direction
    matrix[3:, 5] = np.cross(point - Coord_WC, direction)
    return matrix
 
def solve_load_case(matrix, external_force):
    """Use length-scaled equations for a unit-consistent condition estimate."""
    matrix = np.asarray(matrix, dtype=float)
    external_force = finite_vector(external_force, "tire force")
    if matrix.shape != (6, 6) or not np.all(np.isfinite(matrix)):
        raise ValueError("Equilibrium matrix must be finite and 6x6.")
    external_moment = external_moment_about_wheel_centre(external_force)
    length_scale = max(magnitude(outer - Coord_WC)
                       for _, outer in member_geometry().values())
    if length_scale < 1e-12:
        raise ValueError("Moment reference length is zero.")
    scales = np.array([1., 1., 1., 1/length_scale, 1/length_scale, 1/length_scale])
    scaled = matrix * scales[:, None]
    rhs = -np.r_[external_force, external_moment] * scales
    rank = int(np.linalg.matrix_rank(scaled))
    condition = float(np.linalg.cond(scaled))
    if rank != 6 or not np.isfinite(condition) or condition > MAX_CONDITION_NUMBER:
        raise np.linalg.LinAlgError(f"Invalid member geometry: rank={rank}/6, scaled condition={condition:.3e}.")
    solution = np.linalg.solve(scaled, rhs)
    if not np.all(np.isfinite(solution)):
        raise RuntimeError("Nonfinite member forces.")
    return solution, external_moment, condition
 
def decode_solution(solution):
    """Endpoint action/reaction for all rods; no rigid-arm pivot reactions."""
    solution = np.asarray(solution, dtype=float)
    if solution.shape != (6,) or not np.all(np.isfinite(solution)):
        raise ValueError("Solution must have six finite axial forces.")
    members = {}
    for index, (name, (inner, outer)) in enumerate(member_geometry().items()):
        force = float(solution[index]) * unit_vector(outer, inner)
        members[name] = {
            "on_upright_n": force,
            "on_member_outer_n": -force,
            "on_member_inner_n": force,
            "inner_mm": inner.copy(), "outer_mm": outer.copy(),
        }
    point, direction = spring_geometry()
    return {
        "members": members,
        "LCA balljoint on upright": members["LCAF"]["on_upright_n"] + members["LCAR"]["on_upright_n"],
        "UCA balljoint on upright": members["UCAF"]["on_upright_n"] + members["UCAR"]["on_upright_n"],
        "Tie rod on upright": members["Tie rod"]["on_upright_n"],
        "Spring on upright": float(solution[5]) * direction,
        "Spring axis": direction.copy(),
        "Spring point mm": point.copy(),
    }
 
def calculate_residuals(forces, external_force, external_moment):
    """Independently reconstruct equilibrium, member end loads and Z sharing."""
    upright_force = external_force + forces["Spring on upright"]
    upright_moment = external_moment + np.cross(
        forces["Spring point mm"] - Coord_WC, forces["Spring on upright"])
    force_errors, moment_errors = [], []
    for member in forces["members"].values():
        upright_force = upright_force + member["on_upright_n"]
        upright_moment = upright_moment + np.cross(
            member["outer_mm"] - Coord_WC, member["on_upright_n"])
        force_errors.append(magnitude(member["on_member_outer_n"] + member["on_member_inner_n"]))
        moment_errors.append(magnitude(np.cross(member["outer_mm"] - member["inner_mm"], member["on_member_outer_n"])))
        force_errors.append(abs(member["on_upright_n"][2]))
    force_errors += [magnitude(upright_force), abs(forces["Spring on upright"][2] + external_force[2])]
    # Check that the spring carries only axial force.
    force_errors.append(magnitude(np.cross(forces["Spring on upright"], forces["Spring axis"])))
    moment_errors += [magnitude(upright_moment)]
    residuals = np.r_[force_errors, moment_errors]
    if not np.all(np.isfinite(residuals)):
        raise RuntimeError("Nonfinite equilibrium residual.")
    return max(force_errors), max(moment_errors)
 
def run_analysis():
    """Compute internally, export only governing force vectors."""
    matrix = build_equilibrium_matrix()
    results = {}
    for case, external in create_load_cases().items():
        x, moment, _ = solve_load_case(matrix, external)
        forces = decode_solution(x)
        force_error, moment_error = calculate_residuals(forces, external, moment)
        if force_error > MAX_FORCE_RESIDUAL_N or moment_error > MAX_MOMENT_RESIDUAL_NMM:
            raise RuntimeError(case + ": equilibrium/zero-Z check failed")
        results[case] = {"forces": forces}
    return results
 
 
def fem_load_rows(case_name, item):
    """Arm end forces plus the independent spring on the upright.
 
    Emit both rod contributions at each shared balljoint. The reporting layer
    sums these two vectors into one physical joint load before picking maxima.
    """
    forces = item["forces"]
    rows = []
    for arm in ("LCA", "UCA"):
        for suffix, end in (("F", "front"), ("R", "rear")):
            member = forces["members"][arm + suffix]
            rows.append((case_name, arm, end + "_inner", member["inner_mm"], member["on_member_inner_n"]))
            rows.append((case_name, arm, "outer_balljoint", member["outer_mm"], member["on_member_outer_n"]))
    rows.append((case_name, "Upright", "spring_lower_mount", forces["Spring point mm"], forces["Spring on upright"]))
    return rows
 
def sum_point_loads(rows):
    """Sum XYZ at coincident physical points ON THE SAME BODY, before maxima.
 
    Never add vector magnitudes, opposite sides of a joint, or different cases.
    fem_load_rows contains front and rear rod contributions at each balljoint.
    They are grouped before comparing resultants between load cases.
    """
    grouped = {}
    for case, body, interface, point, force in rows:
        point, force = np.asarray(point, dtype=float), np.asarray(force, dtype=float)
        if point.shape != (3,) or force.shape != (3,) or not np.all(np.isfinite(np.r_[point, force])):
            raise ValueError("Point loads must have finite XYZ coordinates and forces.")
        match = next((v for v in grouped.values()
                      if v["case"] == case and v["body"] == body
                      and np.allclose(v["point"], point, rtol=0, atol=1e-9)), None)
        if match is None:
            grouped[len(grouped)] = {"case": case, "body": body,
                                    "interfaces": [interface], "point": point.copy(),
                                    "force": force.copy()}
        else:
            match["force"] += force
            match["interfaces"].append(interface)
    return list(grouped.values())
 
def governing_force_rows(results):
    """Select max resultant per point, preserving its complete single-case XYZ.
 
    Joint contributions are summed within each case BEFORE selection. Different
    points may have different governing cases, but no row mixes cases.
    """
    definitions = [
        ("LCA", "front_inner", "LCA främre stag – inre fäste", "LCA"),
        ("LCA", "rear_inner", "LCA bakre stag – inre fäste", "LCA"),
        ("LCA", "outer_balljoint", "LCA kulled – summerad", "LCA"),
        ("Upright", "spring_lower_mount", "Fjäder – separat axialkraft", "Spindel"),
        ("UCA", "front_inner", "UCA främre stag – inre fäste", "UCA"),
        ("UCA", "rear_inner", "UCA bakre stag – inre fäste", "UCA"),
        ("UCA", "outer_balljoint", "UCA kulled – summerad", "UCA"),
        ("Upright", "tie_outer", "Styrstag – yttre led", "Spindel"),
    ]
    if not results:
        raise ValueError("No load cases to select from.")
    candidates = {key: [] for key in [(a, b) for a, b, _, _ in definitions]}
    for case, item in results.items():
        rows = fem_load_rows(case, item)
        rows.append((case, "Upright", "tie_outer", Coord_TR_out, item["forces"]["Tie rod on upright"]))
        for point_load in sum_point_loads(rows):
            for body, interface, _, _ in definitions:
                if point_load["body"] == body and interface in point_load["interfaces"]:
                    candidates[body, interface].append(point_load)
    output = []
    for body, interface, label, on_body in definitions:
        options = candidates[body, interface]
        if not options:
            raise ValueError("Missing force point: " + label)
        worst = max(options, key=lambda v: magnitude(v["force"]))
        case_sv = report_case_name(worst["case"])
        output.append({"id": body + ":" + interface,
                       "label": label, "on_body": on_body, "force_n": report_force(worst["force"]).tolist(),
                       "resultant_n": magnitude(worst["force"]), "case": case_sv,
                       })
    by_id = {row["id"]: row for row in output}
    by_id["LCA:outer_balljoint"]["label"] = "LCA spindelled – summerad"
    by_id["UCA:outer_balljoint"]["label"] = "UCA spindelled – summerad"
    by_id["Upright:spring_lower_mount"]["label"] = "Strut mount – lutad fjäder"
    return output
 
def component_extreme_rows(results):
    """Min/max of each SUMMED point component, with full same-case vectors.
 
    Reuse the single-case reporting path so body, signs and balljoint summation
    match governing_force_rows. Never sum front/rear maxima across cases.
    """
    if not results:
        raise ValueError("No load cases to select from.")
    candidates = {}
    for case, item in results.items():
        for row in governing_force_rows({case: item}):
            candidates.setdefault(row["id"], []).append(row)
    output = []
    for rows in candidates.values():
        for axis, name in enumerate(("Fx", "Fy", "Fz")):
            for selector, pick in (("Min", min), ("Max", max)):
                selected = pick(rows, key=lambda row: row["force_n"][axis])
                output.append({**selected, "axis": name, "extreme": selector,
                               "component_n": selected["force_n"][axis]})
    return output
 
def export_worst_excel(results, path=None):
    """Build the force-only Excel overview next to this script by default."""
    folder = Path(__file__).resolve().parent
    path = folder / "Krafter_varsta_fall.xlsx" if path is None else Path(path).resolve()
    builder = folder / ".kraft_excel" / "build.mjs"
    bundled_node = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node"
    node = os.environ.get("KRAFT_EXCEL_NODE") or (str(bundled_node) if bundled_node.is_file() else shutil.which("node"))
    if not node or not builder.is_file():
        print("OBS: Excel hoppas över (Node.js eller .kraft_excel saknas här).")
        return None
    payload = {"rows": governing_force_rows(results),
               "component_extremes": component_extreme_rows(results), "side": SIDE.upper(),
               "mass_kg": M_VEHICLE_KG, "front_fraction": FRONT_LOAD_DISTRIBUTION,
               "bump_g": G_BUMP, "brake_g": G_BRAKE, "corner_g": G_CORNER,
               "source": Path(__file__).name,
               "strut_model": "AXIAL_YZ",
               "spring_lower_mm": spring_geometry()[0].tolist(),
               "spring_upper_mm": Coord_top_mount.tolist(),
               "wheelbase_mm": WHEELBASE_MM, "track_mm": FRONT_TRACK_MM,
               "cog_height_mm": COG_HEIGHT_MM,
               "case_count": len(results),
               "excluded_cases": [report_case_name(name)
                                  for name, case in load_case_catalog().items() if not case["supported"]]}
    with tempfile.TemporaryDirectory(prefix="kraft_excel_") as temp:
        input_file = Path(temp) / "forces.json"
        input_file.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        subprocess.run([node, str(builder), str(input_file), str(path)], check=True)
    return path
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kraftkomponenter vid största resultant per del. Excel sparas i SOLAR.")
    parser.add_argument("--xlsx", type=Path, help="Valfri annan sökväg för Excel-filen.")
    args = parser.parse_args()
    results = run_analysis()
    path = export_worst_excel(results, args.xlsx)
    print("\n\n\n")
    print("-"*85)
    print("DIMENSIONERINGSKRAFTER, N — största resultant per punkt, varje XYZ-vektor från ett lastfall")
    print("Utskrift: x+ framåt från framaxeln, y+ utåt från bilens mitt, z+ uppåt från marken.")
    W = M_VEHICLE_KG * GRAVITY_MPS2
    pt = W * G_BRAKE * COG_HEIGHT_MM / WHEELBASE_MM
    rt = W * G_CORNER * COG_HEIGHT_MM / FRONT_TRACK_MM
    print(f"m={M_VEHICLE_KG} kg, MU={MU}, pitch-överföring={pt:.0f} N, roll-överföring={rt:.0f} N")
    fb = G_BUMP * W * FRONT_LOAD_DISTRIBUTION / 2
    lat = W * FRONT_LOAD_DISTRIBUTION * OUTER_WHEEL_SHARE * MU * G_CORNER
    print(f"Sidkraft ytterhjul = {W:.0f}*{FRONT_LOAD_DISTRIBUTION}*{OUTER_WHEEL_SHARE}*{MU}*{G_CORNER:g} = {lat:.0f} N")
    print(f"Broms per hjul = {W:.0f}*{FRONT_LOAD_DISTRIBUTION}*0.5*{MU}*{G_BRAKE:g} = {W*FRONT_LOAD_DISTRIBUTION*0.5*MU*G_BRAKE:.0f} N (båda hjulen, även i kurva)")
    print(f"Fz = bump*statisk + pitch/2 -/+ roll (lastöverföring bara på Fz). Statisk fram per hjul {W*FRONT_LOAD_DISTRIBUTION/2:.0f} N")
    print(f"Indata: {FRONT_LOAD_DISTRIBUTION:.0%} fram, "
          f"L={WHEELBASE_MM:g}, spårvidd={FRONT_TRACK_MM:g}, COGz={COG_HEIGHT_MM:g} mm")
    print(f"{len(results)} fall beräknade. Kurva +Y/-Y omfattar både ytter- och innerhjul.")
    for name, case in load_case_catalog().items():
        if not case["supported"]:
            print(f"EJ FEM-UNDERLAG — {report_case_name(name)}: {case['reason']} (negativ markreaktion).")
    for row in governing_force_rows(results):
        fx, fy, fz = row["force_n"]
        print(f"{row['label']:<33} Fx={fx:9.1f} Fy={fy:9.1f} Fz={fz:9.1f} |F|={row['resultant_n']:9.1f}")
    print("\nStrut mount: fjäderkraft i yz-planet, Fx = 0; Fz balanserar hela däckets vertikallast.")
    print("Spindelledernas komponentextremer (separata lastfall, inte en gemensam vektor):")
    for row in component_extreme_rows(results):
        if row["id"] in ("LCA:outer_balljoint", "UCA:outer_balljoint"):
            print(f"{row['label']}: {row['extreme']} {row['axis']} = "
                  f"{row['component_n']:.1f} N — {row['case']}")
    if path:
        print(f"\nExcel sparad: {path}")
    print("-"*85)
    print("\n\n\n")
 