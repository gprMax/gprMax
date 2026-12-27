"""Physical terrain construction and element labelling inside the Gmsh worker."""

import numpy as np


def _noise(shape, params, weights):
    """Real spectral synthesis with power-law amplitude and the DC term removed."""
    rng = np.random.default_rng(params["seed"])
    spectrum = np.fft.rfftn(rng.standard_normal(shape))
    axes = [np.fft.fftfreq(n) for n in shape[:-1]] + [np.fft.rfftfreq(shape[-1])]
    freq = np.meshgrid(*axes, indexing="ij", sparse=True)
    radius2 = sum((f * w) ** 2 for w, f in zip(weights, freq))
    radius2.flat[0] = 1
    spectrum.flat[0] = 0
    spectrum *= radius2 ** (-0.5 * params["frac_dim"])
    values = np.fft.irfftn(spectrum, s=tuple(shape), axes=tuple(range(len(shape))))
    if not np.isfinite(values).all() or np.ptp(values) == 0:
        raise ValueError("Degenerate DGTD terrain spectrum")
    return (values - values.min()) / np.ptp(values)


def _surface(p, invariant):
    axis = p["axis"]
    uv = [i for i in range(3) if i not in (axis, invariant)]
    a, b = np.asarray([p["p1"], p["p2"]], float)
    count = p["intervals"]
    shape = (count + 1,) * len(uv)
    face = np.zeros((*shape, 3))
    values = [np.linspace(a[i], b[i], count + 1) for i in uv]
    face[..., uv] = np.stack(np.meshgrid(*values, indexing="ij"), axis=-1)
    rough = p["rough"]
    weights = np.asarray(rough["weighting"])
    if invariant is not None:
        weights = weights[[[i for i in range(3) if i != axis].index(uv[0])]]
    heights = _noise(shape, rough, weights / (b - a)[uv])
    low, high = p["limits"]
    face[..., axis] = low + heights * (high - low)
    return face


def _polyhedron(occ, grid, axis, bottom):
    """Use shared edges for a watertight piecewise-linear height field."""
    edges = {}
    faces = []

    def face(vertices):
        oriented = []
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            key = min(a, b), max(a, b)
            if key not in edges:
                edges[key] = occ.addLine(*key)
            oriented.append(edges[key] if a < b else -edges[key])
        faces.append(occ.addPlaneSurface([occ.addCurveLoop(oriented)]))

    n = len(grid)
    nodes = [[occ.addPoint(*v) for v in row] for row in grid]
    for i in range(n - 1):
        for j in range(n - 1):
            a, b = nodes[i][j : j + 2]
            c, d = nodes[i + 1][j : j + 2]
            face([a, c, d])
            face([a, d, b])
    corners = [(0, 0), (n - 1, 0), (n - 1, n - 1), (0, n - 1)]
    base = []
    for ij in corners:
        xyz = grid[ij].copy()
        xyz[axis] = bottom
        base.append(occ.addPoint(*xyz))
    face(base[::-1])
    columns = list(zip(*nodes))
    sides = [list(columns[0]), nodes[-1], list(columns[-1])[::-1], nodes[0][::-1]]
    for k, side in enumerate(sides):
        face(side[::-1] + [base[k], base[(k + 1) % 4]])
    return occ.addVolume([occ.addSurfaceLoop(faces)])


def build(occ, p, polygon, *, invariant=None, plane=None):
    """Return the soil domain bounded by one graph over the selected box face."""
    if "rough" not in p:
        a, b = np.array([p["p1"], p["p2"]], float)
        if invariant is None:
            return 3, occ.addBox(*a, *(b - a))
        a[invariant] = b[invariant] = plane
        edge = np.eye(3)[(invariant + 1) % 3] * (b - a)[(invariant + 1) % 3]
        return 2, polygon(occ, [a, a + edge, b, b - edge])
    surface = _surface(p, invariant)
    axis = p["axis"]
    bottom = p["p1" if p["high"] else "p2"][axis]
    if invariant is None:
        return 3, _polyhedron(occ, surface, axis, bottom)
    surface[:, invariant] = plane
    ends = surface[[-1, 0]].copy()
    ends[:, axis] = bottom
    return 2, polygon(occ, np.vstack((surface, ends)))


def _height(grid, fraction):
    """Interpolate on the same two triangles as the fitted surface."""
    position = fraction * (len(grid) - 1)
    cell = np.floor(position).astype(int)
    if len(cell) == 1:
        i = cell[0]
        return grid[i] + (position[0] - i) * (grid[i + 1] - grid[i])
    i, j = cell
    u, v = position - cell
    mid = grid[i + 1, j] if u >= v else grid[i, j + 1]
    return (1 - max(u, v)) * grid[i, j] + abs(u - v) * mid + min(u, v) * grid[i + 1, j + 1]


def grass(occ, p, polygon, *, invariant=None, plane=None):
    """Resolve short tapered blades and buried roots at seeded candidate sites."""
    axis = p["axis"]
    uv = [i for i in range(3) if i not in (axis, invariant)]
    a, b = np.asarray([p["p1"], p["p2"]], float)
    span = (b - a)[uv]
    count = p["n_blades"]
    n = max(p["intervals"], int(np.ceil(count ** (1 / len(uv)))))
    density = _noise((n,) * len(uv), p, 1 / span).ravel() + 1.0e-6
    # Avoid centring a blade on a triangle splitting edge.
    offset = np.array([0.4, 0.6]) if invariant is None else 0.5
    fractions = (np.indices((n,) * len(uv)).reshape(len(uv), -1).T + offset) / n
    floor = np.full(len(density), b[axis])
    if p["rough"] is not None:
        heights = _surface(dict(p, limits=p["rough"]["limits"]), invariant)[..., axis]
        floor = np.array([_height(heights, xy) for xy in fractions])
    # As in the Yee builder, the limits specify absolute tip coordinates.
    # Restrict placements and the sampled range to tips above local ground.
    low, high = p["limits"]
    density[floor >= high] = 0
    if np.count_nonzero(density) < count:
        raise ValueError("Not enough exposed sites below the maximum AddGrass tip coordinate")
    rng = np.random.default_rng(p["seed"])
    sites = rng.choice(len(density), count, replace=False, p=density / density.sum())
    tips = rng.uniform(np.maximum(low, floor[sites]), high)
    normal = np.eye(3)[axis]
    for site, top in zip(sites, tips):
        center = b.copy()
        center[uv] = a[uv] + fractions[site] * span
        length = top - floor[site]
        radius = min(0.04 * length, 0.22 * min(span) / n)
        center[axis] = floor[site] - min(0.25 * length, 0.5 * (floor[site] - a[axis]))
        height = top - center[axis]
        if invariant is None:
            angle = rng.uniform(0, np.pi)
            side = np.zeros(3)
            side[uv] = radius * np.array([np.cos(angle), np.sin(angle)])
            thickness = 0.5 * np.cross(normal, side)
            center -= 0.5 * thickness
        else:
            center[invariant] = plane
            side = radius * np.eye(3)[uv[0]]
        tip = center + height * normal
        blade = polygon(occ, [center - side, center + side, tip + 0.25 * side, tip - 0.25 * side])
        if invariant is None:
            # Flat facets keep the blade thin without forcing a ring of tiny
            # curved elements around each tip.
            yield next(entity for entity in occ.extrude([(2, blade)], *thickness) if entity[0] == 3)
        else:
            yield 2, blade


def _sample(p, points, invariant):
    """Trilinearly sample a fixed realization at cell centroids, independent of mesh size."""
    count = len(p["bins"])
    if count == 1:
        return np.zeros(len(points), int)
    axes = [i for i in range(3) if i != invariant]
    a, b = np.asarray([p["p1"], p["p2"]], float)[:, axes]
    n = 2 * p["intervals"]
    field = _noise((n + 1,) * len(axes), p, np.asarray(p["weighting"])[axes] / (b - a))
    x = np.clip((points[:, axes] - a) / (b - a), 0, 1) * n
    first = np.minimum(x.astype(int), n - 1)
    t = x - first
    values = np.zeros(len(points))
    for shift in np.ndindex(*([2] * len(axes))):
        weight = np.prod(np.where(shift, t, 1 - t), axis=1)
        values += weight * field[tuple((first + shift).T)]
    return np.clip((count * values).astype(int), 0, count - 1)


def label_cells(model, solids, dim, kind, invariant=None):
    """Partition the generated cells into physical groups before MSH and DG export."""
    boxes = {p["material_id"]: p for key, p in solids if key == "FractalBox"}
    if not boxes:
        return
    by_material = {}
    for _, group in model.getPhysicalGroups(dim):
        name = model.getPhysicalName(dim, group)
        if name not in boxes:
            continue
        params = boxes[name]
        entities = model.getEntitiesForPhysicalGroup(dim, group)
        model.removePhysicalGroups([(dim, group)])
        for entity in entities:
            tags, nodes = model.mesh.getElementsByType(kind, entity)
            if not len(tags):
                continue
            points = model.mesh.getBarycenters(kind, entity, False, True).reshape(-1, 3)
            selected = _sample(params, points, invariant)
            block = nodes.reshape(len(tags), -1)
            for i in np.unique(selected):
                label = params["bins"][i]
                mask = selected == i
                by_material.setdefault(label, []).append((tags[mask], block[mask]))
            model.mesh.removeElements(dim, entity, tags)
    existing = {model.getPhysicalName(d, g): g for d, g in model.getPhysicalGroups(dim)}
    for label, blocks in by_material.items():
        entity = model.addDiscreteEntity(dim)
        group = existing.get(label)
        entities = []
        if group is not None:
            entities = list(model.getEntitiesForPhysicalGroup(dim, group))
            model.removePhysicalGroups([(dim, group)])
        model.addPhysicalGroup(dim, [*entities, entity], name=label)
        tags, nodes = zip(*blocks)
        model.mesh.addElementsByType(entity, kind, np.concatenate(tags), np.vstack(nodes).ravel())
    model.mesh.reclassifyNodes()
