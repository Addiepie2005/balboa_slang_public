import numpy as np
from scenes.hw4.geometry import make_cloth_grid, make_cloth_constraints


def rounded_box(center, half, r, k=6):
    """Box with outer half-extents `half` and edges rounded with radius r.
    Returns (vertices, vertex_normals, triangles)."""
    center = np.asarray(center, np.float64)
    half = np.asarray(half, np.float64)
    inner = half - r

    def coords(i):
        # k samples across each rounded band, one big span across the flat middle
        return np.unique(np.concatenate([
            np.linspace(-half[i], -inner[i], k),
            np.linspace(inner[i], half[i], k)]))

    verts, norms, tris = [], [], []
    for ax in range(3):
        u, v = [a for a in range(3) if a != ax]
        for s in (-1.0, 1.0):
            us, vs = coords(u), coords(v)
            base = len(verts)
            for a in us:
                for b in vs:
                    c = np.zeros(3)
                    c[ax] = s * half[ax]
                    c[u] = a
                    c[v] = b
                    q = np.clip(c, -inner, inner)
                    n = (c - q) / np.linalg.norm(c - q)
                    verts.append(center + q + r * n)
                    norms.append(n)
            nv = len(vs)
            for i in range(len(us) - 1):
                for j in range(nv - 1):
                    a0 = base + i * nv + j
                    tris += [[a0, a0 + nv, a0 + nv + 1],
                             [a0, a0 + nv + 1, a0 + 1]]
    return np.array(verts), np.array(norms), np.array(tris)


def vase(base_y, height=0.55, segments=48, rings=48, cap_rings=8):
    """Closed, smooth surface of revolution around the y axis.
    The bottom is left open because it sits flush on the table.
    The top is closed with a rounded cap so there is no sharp rim."""
    # Radius along the height as a cosine series: smooth everywhere and
    # vertical (zero slope) at both ends, so the cap joins it without a crease.
    # Shape: narrow foot, round belly, thin neck, small flared lip.
    coeffs = [0.1537, 0.0653, -0.0336, -0.0329, -0.0018, -0.0141]
    u = np.linspace(0.0, 1.0, rings)
    r = sum(c * np.cos(k * np.pi * u) for k, c in enumerate(coeffs))
    y = u * height

    # Rounded cap: quarter ellipse from the lip toward the axis.
    # The apex itself is a single vertex (added below) to avoid zero-area triangles.
    r_top = r[-1]
    cap_h = 0.6 * r_top
    phi = np.linspace(0.0, np.pi / 2, cap_rings + 1)[1:-1]
    r = np.concatenate([r, r_top * np.cos(phi)])
    y = np.concatenate([y, height + cap_h * np.sin(phi)])

    # Outward normal of the profile curve (r(t), y(t)) is (y', -r')
    dr = np.gradient(r)
    dy = np.gradient(y)
    nr, ny = dy, -dr
    length = np.hypot(nr, ny)
    nr, ny = nr / length, ny / length

    theta = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    verts, norms, tris = [], [], []
    for i in range(len(r)):
        for j in range(segments):
            verts.append([r[i] * cos_t[j], base_y + y[i], r[i] * sin_t[j]])
            norms.append([nr[i] * cos_t[j], ny[i], nr[i] * sin_t[j]])
    for i in range(len(r) - 1):
        for j in range(segments):
            a = i * segments + j
            b = i * segments + (j + 1) % segments
            tris += [[a, a + segments, b + segments], [a, b + segments, b]]

    # Apex fan
    apex = len(verts)
    verts.append([0.0, base_y + height + cap_h, 0.0])
    norms.append([0.0, 1.0, 0.0])
    last = (len(r) - 1) * segments
    for j in range(segments):
        tris.append([last + j, apex, last + (j + 1) % segments])

    return np.array(verts), np.array(norms), np.array(tris)


def merge(parts):
    vertices, normals, triangles = [], [], []
    offset = 0
    for v, n, t in parts:
        vertices.append(v)
        normals.append(n)
        triangles.append(t + offset)
        offset += len(v)
    return (np.concatenate(vertices), np.concatenate(normals),
            np.concatenate(triangles))


def make_table(scale=1.0):
    top_y = 0.8
    parts = [
        # table top: 1.6 x 0.12 x 1.0 (before scaling)
        rounded_box([0, top_y - 0.06, 0], [0.8, 0.06, 0.5], 0.05),
    ]
    # four legs: 0.1 x 0.68 x 0.1 (before scaling)
    for x in (-0.7, 0.7):
        for z in (-0.4, 0.4):
            parts.append(rounded_box([x, 0.34, z], [0.05, 0.34, 0.05], 0.03))

    # Uniform scale about the origin: legs stay on the floor (y = 0),
    # vertex normals are unchanged
    v, n, t = merge(parts)
    return (v * scale, n, t), top_y * scale, (0.8 * scale, 0.5 * scale)


def make_scene():
    (tv, tn, tt), table_top, _ = make_table(1.5)
    # Sink the vase base slightly into the table so there is no gap
    vv, vn, vt = vase(table_top - 0.01)
    v, n, t = merge([(tv, tn, tt), (vv, vn, vt)])
    collision_mesh = {
        'vertices': np.ascontiguousarray(v, dtype=np.float32),
        'vertex_normals': np.ascontiguousarray(n, dtype=np.float32),
        'triangles': np.ascontiguousarray(t, dtype=np.uint32),
    }
    vase_top = vv[:, 1].max()

    nx, ny = 80, 80
    sx, sy = 3.0, 3.0
    positions, cloth_triangles, dx, dy = make_cloth_grid(nx, ny, sx, sy)
    # Start the cloth above the vase
    positions[:, 1] = vase_top + 0.3
    edges, rest_lengths = make_cloth_constraints(nx, ny, dx, dy)

    # Rigid spin about the vertical axis through the cloth's center:
    # v = omega x r with omega = (0, SPIN, 0), which gives (SPIN * z, 0, -SPIN * x)
    r = positions - positions.mean(axis=0)
    velocities = np.zeros_like(positions, dtype=np.float32)
    velocities[:, 0] = 15.0 * r[:, 2]
    velocities[:, 2] = -15.0 * r[:, 0]

    return {
        'positions': positions.astype(np.float32),
        'velocities': velocities,
        'inv_masses': np.ones(len(positions), dtype=np.float32),

        'constraint_edges': edges,
        'rest_lengths': rest_lengths,
        'triangles': cloth_triangles,
        'cloth_grid_size': (nx, ny),
        'spacing': (dx, dy),

        'collision_mesh': collision_mesh,

        # Floor at the table's feet
        'planes': np.array([[0, 1, 0, 0]], dtype=np.float32),
        'spheres': np.zeros((0, 4), dtype=np.float32),

        'collision_distance': 0.025,
        'contact_margin': 0.05,
        'static_friction': 0.55,
        'kinetic_friction': 0.35,

        'substeps': 6,
        'iterations': 20,

        'cam_pos': (2.5, 2.5, -2.5),
        'cam_target': (0.0, 0.75 * table_top, 0.0),
        'cam_up': (0.0, 1.0, 0.0),
    }
