"""Deferred X5 studio materials on the same Ascend stream as the T2 depth pass."""
import math
import re

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from fineline import ground_lighting, rear_aperture
from npu_normals import LinkNormals
from physx_light import normalized
from physx_surface import TableFinish


def _room_table(folder, texture, rough, metal):
    """Apply literal base-layer MDL inputs while packing the table atlas."""
    path = next(iter(sorted(folder.glob("*.mdl"))), None)
    if path is None:
        return texture, rough, metal
    text = path.read_text(encoding="utf8")
    numbers = dict(re.findall(
        r"(?m)^\s*(?:float\s+)?(metalness|metallic_constant|roughness|reflection_roughness_constant"
        r"|base_color_scale|base_color_offset)\s*[:=]\s*([0-9.]+)", text))
    rough = float(numbers.get("reflection_roughness_constant", numbers.get("roughness", rough)))
    metal = float(numbers.get("metallic_constant", numbers.get("metalness", metal)))
    match = re.search(
        r"(?m)^\s*(?:color\s+)?(diffuse_reflection_color|diffuse_tint|stone_color|normal_reflectivity"
        r"|metal_color)\s*[:=]\s*color\(([0-9.,f\s]+)\)", text)
    if match:
        tint = np.fromstring(match[2].replace("f", ""), dtype=np.float32, sep=",")
        if match[1] in {"metal_color", "normal_reflectivity"}:
            # A procedural metal has no base-color map. Replace the placeholder.
            metal, base = 1., np.ones_like(texture, dtype=np.float32)
        else:
            base = (texture.astype(np.float32) / 255.)**2.2
            base = base * float(numbers.get("base_color_scale", 1.)) + float(numbers.get("base_color_offset", 0.))
        texture = np.rint(255 * (base * tint).clip(0., 1.)**(1 / 2.2)).astype(np.uint8)
    return texture, rough, metal


def rectangle(world, width, height, color, normalize, diffuse=1., specular=1.):
    """Pack a USD -Z emitter in world metres, in the same units as the dome."""
    center = world[:3, 3]
    x, y = world[:3, 0] * width, world[:3, 1] * height
    cross = np.cross(x, y)
    area = np.linalg.norm(cross)
    if not np.isfinite(area) or area <= 0.:
        raise ValueError("Expected a finite nonzero room light area")
    normal = cross / area
    if normal @ world[:3, 2] < 0:
        normal = -normal
    radiance = np.asarray(color) / (1000. * (area if normalize else 1.))
    # Uniform midpoints avoid undersampling the near-field lobe at the centre.
    nodes, weights = (np.arange(4) + .5) / 2 - 1., np.full(4, .5)
    u, v = np.meshgrid(nodes, nodes)
    samples = center + .5 * (u.ravel()[:, None] * x + v.ravel()[:, None] * y)
    weights = np.outer(weights, weights).ravel() * area / (4 * math.pi)
    return dict(center=center, normal=normal, u=normalized(x), v=normalized(y),
                half=.5 * np.linalg.norm([x, y], axis=1), samples=samples, weights=weights,
                diffuse=diffuse * radiance, specular=specular * radiance)


def _room_exposure(lamps, table):
    """Meter a neutral horizontal surface once per scene, independent of the camera."""
    point = np.array(table["default_pos"], dtype=float)
    point[2] += .5 * table["scale"][2]
    energy = 1.  # unit white dome
    for lamp in lamps:
        delta = lamp["samples"] - point
        d2 = np.maximum((delta * delta).sum(-1), 1.e-6)
        angular = (delta @ lamp["normal"]).clip(0.) * delta[:, 2].clip(0.) / d2**2
        coverage = min(1., angular @ lamp["weights"])
        energy += coverage * (lamp["diffuse"] @ [.2126, .7152, .0722])
    return 1. / energy


def _rectangle_light(lamp, xyz, normal, reflection, rough):
    """Integrate diffuse radiance and approximate a projected GGX specular lobe."""
    delta = lamp["samples"] - xyz[..., None, :]
    d2 = delta.square().sum(-1).clamp_min(1.e-6)
    emitted = (delta * lamp["normal"]).sum(-1).clamp_min(0.)
    received = (delta * normal[..., None, :]).sum(-1).clamp_min(0.)
    coverage = ((emitted * received / d2.square()) * lamp["weights"]).sum(-1, keepdim=True).clamp_max(1.)
    center = lamp["center"] - xyz
    height = (center * lamp["normal"]).sum(-1, keepdim=True)
    cosine = (reflection * lamp["normal"]).sum(-1, keepdim=True)
    offset = reflection * height - center * cosine
    spread2 = (2 * rough.square() * height).square()

    def span(axis, half):
        lateral = (offset * axis).sum(-1, keepdim=True)

        def edge(t):
            return t * torch.rsqrt((t.square() + spread2).clamp_min(1.e-10))

        return .5 * (edge(half * cosine + lateral) + edge(half * cosine - lateral))

    gloss = span(lamp["u"], lamp["half"][0]) * span(lamp["v"], lamp["half"][1])
    gloss = torch.where((height > 0.) & (cosine > 0.), gloss, 0.)
    return coverage * lamp["diffuse"], gloss * lamp["specular"]


def _fabric_atlas(texture, edge):
    """Average fine threads in linear light before packing the colour atlas."""
    linear = (texture.astype(np.float32) / 255)**2.2
    filtered = cv2.resize(linear, (edge, edge), interpolation=cv2.INTER_AREA)
    return np.rint(255*filtered**(1/2.2)).astype(np.uint8)


_FABRIC_EDGE = 512


def _fabric_mips(texture, upload):
    """Pack linear-light reductions below the colour atlas's native level."""
    image = (texture.astype(np.float32) / 255) ** 2.2
    pixels, levels = [], []
    edge, start = _FABRIC_EDGE // 2, 0
    while edge:
        image = cv2.resize(image, (edge, edge), interpolation=cv2.INTER_AREA)
        pixels.append(image.reshape(-1, 3))
        levels.append((edge, start))
        start += edge * edge
        edge //= 2
    # At LOD 0 the fine sample comes from the main atlas. Duplicate the
    # last level so a saturated footprint has two valid sample addresses.
    rows = [(*a, *b) for a, b in zip(levels[:1] + levels, levels + levels[-1:])]
    return upload(np.concatenate(pixels)), upload(rows)


def _fabric_lod(attr, rays, depth, grid, camera, pose):
    """Differentiate the winning triangle's UV plane, never across seams or silhouettes."""
    h, w = depth.shape
    step_x = grid[0, min(1, w-1)] - grid[0, 0]
    step_y = grid[0, w+1+min(1, h-1)] - grid[0, w+1]
    ray = _rotate(rays, pose.T)
    normal = attr[..., :3]
    planes = attr[..., 3:9].reshape(h, w, 2, 3)
    cosine = (ray * normal).sum(-1, keepdim=True)
    normal = torch.where(cosine < 0, -normal, normal)
    cosine = cosine.abs().clamp_min(1.e-6)

    def gradients(axis, step):
        # Differentiate p = eye + depth * ray subject to n.dp = 0.
        dr = _rotate(axis, pose.T) * step
        tangent = dr - ray * ((dr * normal).sum(-1, keepdim=True) / cosine)
        return (planes * tangent.unsqueeze(-2)).sum(-1)

    dx = gradients(camera[:3, 0], step_x)
    dy = gradients(camera[:3, 1], step_y)
    xx, yy = dx.square().sum(-1), dy.square().sum(-1)
    xy = (dx * dy).sum(-1)
    major2 = .5 * (xx + yy + ((xx - yy).square() + 4 * xy.square()).sqrt())
    det = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    # Choose the shorter footprint axis to avoid blurring transverse threads.
    # Keep three texels across it before bilinear and final image filtering.
    minor2 = det.square() / major2.clamp_min(1.e-16)
    texels2 = minor2 * (depth * (_FABRIC_EDGE / 3)).square()
    return texels2.clamp(1., float(_FABRIC_EDGE ** 2)).log() * (.5 / math.log(2.))


def _minify_fabric(mips, uv, lod, base, mask):
    """Trilinear filtering in linear RGB with wrapped, half-texel-centred coordinates."""
    pixels, levels = mips
    lod = lod.clamp(0., float(len(levels)-1))
    level = lod.floor()
    w0, s0, w1, s1 = _gather(levels, level.int()).unbind(-1)

    def read(w, start):
        return _sample(pixels, uv[..., 0] * w - .5, (1 - uv[..., 1]) * w - .5, w, w, start)

    fine = torch.where((level < 1)[..., None], base, read(w0, s0))
    filtered = fine + (lod - level)[..., None] * (read(w1, s1) - fine)
    return torch.where(mask[..., None], filtered, base)


def _fibre(base, shadow, nv):
    """Scale diffuse fibre scatter by peak dye reflectance. Keep the grazing sheen separate."""
    return .205 * base.amax(-1, keepdim=True) * (1 - .62 * shadow) + .05 * (1 - nv).square()


_STUDIO_AMBIENT = .40
_METAL_DIFFUSE = .18
_METAL_RETURN = .295


def _studio_diffuse(top, occlusion, facing, shadow):
    """Occlude the table's ambient term once. The shadow map attenuates direct light."""
    ambient = torch.where(top, _STUDIO_AMBIENT * occlusion, _STUDIO_AMBIENT)
    return ambient + .82 * facing * (1 - .58 * shadow)


def _overhead_light(normal, view, nv, rough, f0):
    """Unit vertical irradiance, with Lambert diffuse and direct GGX in linear RGB."""
    nl = normal[..., 2:].clamp(0., 1.)
    # V.H and N.H for H = normalize(V + world_up). The opposite ray
    # cannot see both the surface and the source at a positive cosine.
    vh = (.5 * (1 + view[..., 2:])).clamp(1.e-8, 1.).sqrt()
    nh = ((nv + nl) / (2 * vh)).clamp(0., 1.)
    alpha2 = rough.square().square().clamp_min(1.e-6)
    ndf = alpha2 / (math.pi * ((1 - nh.square()) + alpha2 * nh.square()).square())
    fresnel = f0 + (1 - f0) * (1 - vh).pow(5)
    g_view = (alpha2 + (1 - alpha2) * nv.square()).sqrt()
    g_light = (alpha2 + (1 - alpha2) * nl.square()).sqrt()
    visibility = .5 / (nl * g_view + nv * g_light).clamp_min(1.e-6)
    return nl / math.pi, nl * ndf * visibility * fresnel


def _panel_return(height, reflection, rough, span):
    """Blend the dim floor and bright opposite wall across a rough reflection lobe."""
    # In a symmetric room, the reflected ray just touches the far floor
    # when its vertical component cancels the drop over one room span.
    horizon = reflection[..., 2:] + height * reflection[..., 1:2].abs() / span
    width = rough.square().clamp_min(.001)
    return horizon * torch.rsqrt(horizon.square() + width.square())


def _dome_filter(sky):
    """Build the projected GGX prefilter for an equirectangular HDR dome."""
    h, w = sky.shape[:2]
    # Equirectangular texels represent less solid angle near either pole.
    area = np.sin((np.arange(h, dtype=np.float32) + .5) * (math.pi / h))[:, None, None]
    source = np.concatenate((sky * area, np.broadcast_to(area, (h, w, 1))), axis=2)
    source = np.pad(source, ((0, 0), (w // 2, w // 2), (0, 0)), mode="wrap")
    theta = (np.arange(h) + .5) * (math.pi / (2 * h))

    def lobe(roughness):
        # Match the projected variance of the cosine-weighted GGX reflection
        # at normal incidence. The half-vector has angle theta / 2.
        denom = np.sin(theta / 2)**2 + roughness**4 * np.cos(theta / 2)**2
        weight = np.cos(theta) * np.sin(theta) / denom**2
        sigma = h / math.pi * math.sqrt(.5 * np.average(np.sin(theta)**2, weights=weight))
        blur = cv2.GaussianBlur(source, (0, 0), sigma)[:, w // 2:w // 2 + w]
        return blur[..., :3] / blur[..., 3:]

    return lobe


def _room_gloss(sky):
    """Spherical GGX prefilter on the directions sampled by _sky, including both poles."""
    h, w = sky.shape[:2]
    # The panorama is cell-centred. The output uses _sky's equiangular grid.
    src = (np.arange(h) + .5) * math.pi / h
    dst = np.linspace(0., math.pi, h)
    azimuth = (np.arange(w) - .5) * (2 * math.pi / w)
    cosine = np.outer(np.cos(dst), np.cos(src))[..., None]
    cosine = cosine + np.outer(np.sin(dst), np.sin(src))[..., None] * np.cos(azimuth)
    cosine = cosine.clip(0., 1.).astype(np.float32)
    # Convolve longitudinal rings in Fourier space once per dome, weighting
    # incoming radiance by solid angle and the projected normal-incidence NDF.
    radiance = np.fft.rfft(sky, axis=1)
    area = np.sin(src).astype(np.float32)[None, :, None]

    def lobe(rough):
        denom = (1 - cosine) + rough**4 * (1 + cosine)
        weight = cosine * area / denom**2
        weight /= weight.sum(axis=(1, 2), keepdims=True)
        rings = np.einsum("ijk,jkc->ikc", np.fft.rfft(weight, axis=2), radiance)
        return np.fft.irfft(rings, n=w, axis=1)

    return np.concatenate([lobe(r) for r in (.2, .5, .8)], axis=2).astype(np.float32)


def _overhead_axis(sky, exponent):
    """Return the luminance centroid within the overhead lobe's half-power cone."""
    h, w = sky.shape[:2]
    theta = (np.arange(h) + .5) * (math.pi / h)
    theta = theta[theta <= math.acos(.5 ** (1 / exponent))]
    phi = ((np.arange(w) + .5) / w - .5) * (2 * math.pi)
    # The panorama is in _sky's +Y convention. Solid angle per row
    # decreases towards the pole, even for an equally bright HDR texel.
    radius = np.sin(theta)
    power = (sky[:len(theta)] @ np.array([.2126, .7152, .0722])) * radius[:, None]
    xy = radius @ power
    axis = np.array([xy @ np.sin(phi), xy @ np.cos(phi), np.cos(theta) @ power.sum(axis=1)])
    return normalized(axis) if axis[2] > 0 else np.array([0., 0., 1.])


def _arm_lobe(sky, roughness):
    """Resolve the narrow studio lights separately from indirect metal return."""
    # Convert the source dome's longitude origin to the +Y azimuth used by _sky.
    lobe = _dome_filter(np.roll(sky, -(sky.shape[1] // 4), axis=1))
    housing = lobe(roughness)
    # The reflected room is attenuated by _metal. Keep direct light above
    # the broad satin return at full strength after that attenuation.
    direct = np.maximum(housing - lobe(.5), 0.)
    return housing + (1 / _METAL_RETURN - 1) * direct


def _table_lobes(sky, orm):
    """Prefilter the dome at both ends of the tabletop roughness range."""
    lobe = _dome_filter(sky)
    rough = orm[..., 1]
    low, high = float(rough.min()) / 255, float(rough.max()) / 255
    return np.concatenate((lobe(low), lobe(high)), axis=2), low, 1 / max(high - low, 1 / 255)


def _room_bounds(meshes):
    """Return the lateral limits and roof height of the static USD room."""
    walls = [m.vertices for k, m in meshes.items() if k.startswith("room_") and k != "room_ground"]
    vertices = np.concatenate(walls)
    return [vertices[:, 0].min(), vertices[:, 0].max(), vertices[:, 2].max()]


def _table_wall_visibility(xyz, reflection, rough, bounds):
    """Attenuate the studio reflection where the side walls intercept its rough lobe."""
    left, right, roof = bounds.unbind()
    width = .5 * (right - left)
    height = roof - xyz[..., 2:]
    offset = xyz[..., :1] - .5 * (left + right)
    x = reflection[..., :1]
    lateral = height * torch.cat((x, -x), dim=-1)
    spread2 = 4 * rough.square().square()

    def visible(distance):
        # Project each upper edge onto the reflection cone. A GGX slope
        # distribution of width alpha gives reflected slopes of width 2 alpha.
        p = distance * reflection[..., 2:] + lateral
        v = (distance.square() + height.square()) * spread2
        cdf = 1 + p * torch.rsqrt((p.square() + v).clamp_min(1.e-12))
        return cdf[..., :1] * cdf[..., 1:]

    # The existing dome's reference return is at the room centre.
    local = visible(width + torch.cat((offset, -offset), dim=-1))
    return local / visible(width).clamp_min(1.e-4)


def _table_masking(nv, rough):
    """Height-correlated Smith visibility for the mirror pair with equal zenith angles."""
    cosine2 = nv.square()
    return nv * torch.rsqrt((cosine2 + rough.square().square() * (1 - cosine2)).clamp_min(1.e-12))


def _table_transmission(diffuse, grazing):
    """Normalize transmission through the coating to unit cosine-weighted mean."""
    # For a Schlick term (1 - cos(theta))^5 the mean reflected fraction is 1/21.
    return diffuse * (21 / 20) * (1 - grazing)


def _attributes(mesh):
    """Bake a local position-to-UV affine map per triangle, preserving face-varying seams."""
    a, b, c = np.asarray(mesh.vertices, np.float64)[mesh.faces].transpose(1, 0, 2)
    x, y = b - a, c - a
    n = np.cross(x, y)
    attr = np.zeros((len(a), 11), np.float32)
    attr[:, :3] = normalized(n)
    if mesh.texture is not None:
        s, t, u = np.asarray(mesh.uv).transpose(1, 0, 2)
        inv = 1. / np.maximum((n * n).sum(axis=1), 1.e-30)
        planes = ((t - s)[:, :, None] * np.cross(y, n)[:, None, :]
                  + (u - s)[:, :, None] * np.cross(n, x)[:, None, :]) * inv[:, None, None]
        attr[:, 3:9] = planes.reshape(-1, 6)
        attr[:, 9:] = s - (planes * a[:, None, :]).sum(axis=2)
    return attr


def _gather(rows, ids):
    return rows.index_select(0, ids.reshape(-1)).reshape(*ids.shape, -1)


def _sample(pixels, x, y, w, h, start=0):
    """Bilinear lookup in a packed atlas, with wrapping local to each material."""
    u, v = x.floor(), y.floor()
    dx, dy = (x - u).unsqueeze(-1), (y - v).unsqueeze(-1)
    u = u - (u / w).floor() * w
    v = v - (v / h).floor() * h
    u1 = torch.where(u + 1 < w, u + 1, 0.)
    v1 = torch.where(v + 1 < h, v + 1, 0.)

    def read(i, j):
        return _gather(pixels, (start + j * w + i).int())

    top = read(u, v) * (1 - dx) + read(u1, v) * dx
    bottom = read(u, v1) * (1 - dx) + read(u1, v1) * dx
    return top * (1 - dy) + bottom * dy


def _sky(image, direction, start=0):
    x, y, z = direction.unbind(-1)
    u = torch.atan2(x, y) * (128 / math.pi) + 128
    v = 63.5 - torch.asin(z.clamp(-1, 1)) * (127 / math.pi)
    return _sample(image, u, v, 256, 128, start)


def _local(xyz, pose):
    """World points to object space, with one rigid matrix per pixel or per image."""
    delta = xyz - pose[..., :3, 3]
    return (delta.unsqueeze(-1) * pose[..., :3, :3]).sum(-2)


def _rotate(vectors, pose):
    return (vectors.unsqueeze(-2) * pose[..., :3, :3]).sum(-1)


class HandOcclusion:
    """Use a projected disk for each palm and a shorter-range term under either finger."""

    def __init__(self, meshes, device):
        names = list(meshes)
        ids, centers, areas = [], [], []
        for side in "LR":
            for i in (6, 7, 8):
                key = f"{side}_link{i}"
                ids.append(names.index(key))
                vertices = meshes[key].vertices
                if i == 6:
                    # Equal-area disk for the YZ projection of the motor housing.
                    areas.append(np.ptp(vertices, axis=0)[1:].prod())
                else:
                    # Isolate the same distal 15 mm as the X5 pad collider.
                    vertices = vertices[vertices[:, 0] > vertices[:, 0].max() - .015]
                    areas.append(np.ptp(vertices, axis=0)[[0, 2]].prod())
                if areas[-1] <= 0:
                    raise ValueError(f"Missing X5 occlusion area for {key}")
                centers.append(.5 * (vertices.min(0) + vertices.max(0)))
        self.radius2 = torch.as_tensor(np.array(areas) / np.pi, device=device, dtype=torch.float32)
        self.ids = torch.as_tensor(ids, device=device, dtype=torch.int32)
        self.offsets = torch.as_tensor(np.array(centers), device=device, dtype=torch.float32)

    def visibility(self, poses, xyz):
        hand = poses.index_select(0, self.ids)
        centers = hand[:, :3, 3] + (hand[:, :3, :3] * self.offsets[:, None, :]).sum(-1)
        delta = xyz[..., None, :] - centers
        # Use the nearest of each type to avoid double-darkening overlapping fingers.
        d = (delta * delta).sum(-1) / self.radius2
        left, tip1, tip2, right, tip3, tip4 = d.unbind(-1)
        palm = torch.minimum(left, right)
        finger = torch.minimum(torch.minimum(tip1, tip2), torch.minimum(tip3, tip4))
        return ((palm / (palm + 1)) * (finger / (finger + 1)))[..., None]


class GarmentReflection:
    """Build a field in world space once per deformation and probe along reflected rays."""

    def __init__(self, meshes, device):
        mesh = meshes["target"]
        self.is_pad = torch.tensor([k in {'L_link7', 'L_link8', 'R_link7', 'R_link8'} for k in meshes],
                                   device=device, dtype=torch.float32)
        arm = {"base_link", *(f"link{i}" for i in range(1, 7))}
        dark = [k[:2] in ("L_", "R_") and k[2:] in arm and max(m.color) < .5 for k, m in meshes.items()]
        self.dark_arm = torch.tensor(dark, dtype=torch.float32, device=device)
        # Rough interreflection uses the average albedo of the two-sided material.
        color = np.mean((mesh.texture.astype(np.float32) / 255.) ** 2.2, axis=(0, 1), dtype=np.float64)
        self.bounce = torch.as_tensor(color**2, dtype=torch.float32, device=device)
        # Estimate the broad two-sided return from the remaining dye
        # response and a neutral 4% dielectric reflection at the fibres.
        peak = color.max()
        fill = 2 * color * (1 - peak) + .04 * peak * (1 - color)
        self.fill = torch.as_tensor(fill, dtype=torch.float32, device=device)
        self.absorbed = torch.as_tensor(1 - color, dtype=torch.float32, device=device)
        self.probes = torch.tensor([.014, .034, .066, .12, .21, .34], device=device, dtype=torch.float32)
        self.scale2 = (.008 + .18 * self.probes).square()
        self.envelope = .18**2 / (.18**2 + self.probes.square())
        self.size = (96, 96, 48)
        nx, ny, nz = self.size
        self.upper = torch.tensor([nx-1, ny-1, nz-1], dtype=torch.float32, device=device)
        self.strides = torch.tensor([ny*nz, nz, 1], dtype=torch.float32, device=device)
        self.corners = torch.tensor([i*ny*nz + j*nz + k for i in (0, 1) for j in (0, 1) for k in (0, 1)],
                                    dtype=torch.int32, device=device)
        self.update(torch.as_tensor(mesh.vertices, dtype=torch.float32, device=device))

    @staticmethod
    def _dilate(mask):
        # One Chebyshev cell in 3D, using two separable device pooling passes.
        yz = F.max_pool2d(mask, 3, 1, 1)
        xz = F.max_pool2d(yz.transpose(1, 2).contiguous(), (3, 1), 1, (1, 0))
        return xz.transpose(1, 2)

    @torch.no_grad()
    def update(self, vertices):
        """Use the device-side world positions already uploaded for T2 rasterization."""
        if vertices.device != self.probes.device or vertices.dtype != torch.float32:
            raise ValueError("Expected FP32 garment vertices on the rendering device")
        lo, hi = vertices.amin(0), vertices.amax(0)
        self.pitch = ((hi - lo + .060) / self.upper).amax().clamp_min(.008)
        self.origin = lo - .030
        pos = ((vertices - self.origin) / self.pitch).round()
        index = (torch.minimum(pos.clamp_min(0.), self.upper) * self.strides).sum(-1).long()
        filled = vertices.new_zeros((1, *self.size))
        filled.view(-1).scatter_(0, index, 1.)
        # Distant links see the garment on the work surface. Retain the
        # projected silhouette between the sparse finger probes.
        cells = F.max_pool2d(filled.amax(-1)[:, None], 3, 1, 1)
        self.cover = F.avg_pool2d(cells, 3, 1, 1).reshape(-1, 1)
        first = self._dilate(filled)
        # A separable box filter estimates solid coverage in a small cone.
        yz = F.avg_pool2d(first, 3, 1, 1)
        xyz = F.avg_pool2d(yz.transpose(1, 2).contiguous(), (3, 1), 1, (1, 0))
        self.fold_cover = xyz.transpose(1, 2).reshape(-1)
        second = self._dilate(first)
        # Squared distances are 0, 1 or 4 grid units. Unreached cells never reflect.
        steps2 = (1 - filled) + 3 * (1 - first)
        self.distance2 = (steps2 * self.pitch.square() + (1 - second)).reshape(-1)

    def fold_occlusion(self, xyz, normal):
        """Probe nearby cloth 3.5 cells along the visible normal, beyond the filtered sheet."""
        # Allow half a cell for rounding the source vertex to its voxel.
        point = (xyz - self.origin) / self.pitch + 3.5 * normal
        point = torch.minimum(point.clamp_min(0.), self.upper)
        corner = torch.minimum(point.floor(), self.upper - 1)
        index = (corner * self.strides).sum(-1, keepdim=True).int() + self.corners
        samples = self.fold_cover.index_select(0, index.flatten()).reshape(index.shape)
        # Trilinear interpolation avoids popping as the particle bounds move.
        x, y, z = (point - corner).unbind(-1)
        for fraction in (z, y, x):
            lower, upper = samples.reshape(*samples.shape[:-1], -1, 2).unbind(-1)
            samples = lower + (upper - lower) * fraction[..., None]
        return samples

    def shade_arms(self, owner, xyz, reflection, linear, f0, metal, table, half, return_color, ambient):
        """Resolve the sky or tabletop return on the X5 dark link housings."""
        local = _local(xyz, table)
        direction = (reflection.unsqueeze(-1) * table[:3, :3]).sum(-2)
        travel = (local[..., 2:] - half[2]) / (-direction[..., 2:]).clamp_min(.001)
        xy = local[..., :2] + travel * direction[..., :2]
        within = (xy.abs() < half[:2]).all(-1, keepdim=True)
        on_table = within & (travel > 0) & (direction[..., 2:] < -.001)
        # Particle rows use X-major indexing. Never wrap an off-grid reflection.
        cell = (xyz[..., :2] + travel * reflection[..., :2] - self.origin[:2]) / self.pitch
        covered = ((cell >= 0) & (cell <= self.upper[:2])).all(-1, keepdim=True)
        cell = torch.minimum(cell.clamp_min(0.), self.upper[:2])
        cloth = _sample(self.cover, cell[..., 1], cell[..., 0], self.size[1], self.size[0])
        # Only the table-facing return takes on the wood colour. Preserve
        # the housing's diffuse ambient term from the open hemisphere.
        open_light = 2 * linear
        work = ambient + (open_light - ambient) * return_color
        work = work + .5 * cloth * covered * self.bounce * f0 * metal
        surface = torch.where(on_table, work, open_light)
        active = self.dark_arm.index_select(0, owner.flatten()).reshape(owner.shape)
        return torch.where(active[..., None] > 0, surface, linear)

    def shade(self, owner, xyz, reflection, linear, f0, metal, fresnel):
        # A broad metal lobe needs only a half-resolution visibility estimate.
        start = xyz[::2, ::2, None, :]
        points = start + reflection[::2, ::2, None, :] * self.probes[:, None]
        pos = ((points - self.origin) / self.pitch).round()
        clamped = torch.minimum(pos.clamp_min(0.), self.upper)
        index = (clamped * self.strides).sum(-1).int()
        d2 = self.distance2.index_select(0, index.flatten()).reshape(index.shape)
        outside = ((pos - clamped) * self.pitch).square().sum(-1)
        probes = torch.exp(-(d2 + outside) / self.scale2) * self.envelope
        hit = probes.amax(-1)
        # Distant probes readily see through the opposing finger. Only a
        # near, narrower lobe can support a direct grazing highlight.
        near = probes[..., 0].square()
        # Only finger samples contribute to the filtered reflection.
        pads = self.is_pad.index_select(0, owner.flatten()).reshape(owner.shape)
        mask = pads[::2, ::2]
        sample = torch.stack((hit * mask, near * mask, mask), dim=0)[None]
        for _ in range(2):
            sample = F.avg_pool2d(sample, 15, stride=1, padding=7)
        hit = sample[:, :2] / sample[:, 2:].clamp_min(.01)
        hit = F.interpolate(hit, size=xyz.shape[:2], mode="bilinear", align_corners=False)
        weight = hit[0, 0, ..., None]
        # Opposed pads each shield roughly half of the environment.
        # The direct return uses the near-field visibility on both paths.
        visibility = hit[0, 1, ..., None]
        f0 = f0 + .5 * visibility.square() * (fresnel - f0)
        inner = linear * (.5 * (1 - weight)) + self.bounce * f0 * metal * weight
        return torch.where(pads[..., None] > 0, inner, linear)


def _rounded_box(vertices):
    """Estimate the local box and fillet from axial and diagonal mesh supports."""
    lo, hi = vertices.min(0), vertices.max(0)
    center, half = (lo + hi) * .5, (hi - lo) * .5
    diagonal = np.abs(vertices - center).sum(-1).max()
    radius = (half.sum() - diagonal) / (3 - math.sqrt(3))
    return center, half, np.clip(radius, 0., half.min())


def _pad_return(boxes, center, half, bevel, paint, sun, xyz, direction, normal, rough):
    """Trace the reflected lobe into moving rounded boxes in their local frames."""
    rotation = boxes[:, :3, :3]
    p = _local(xyz[..., None, :], boxes) - center
    ray = (direction[..., None, :, None] * rotation).sum(-2)
    rate = ray.abs()
    along = -(p * ray).sum(-1)
    # A parallel slab cannot provide a forward entry. Its lateral distance
    # is still tested by the projected silhouette, including the soft rim.
    entry = (-p * ray.sign() - half) / rate.clamp_min(1.e-6)
    entry = torch.where(rate > 1.e-6, entry, -1.e6).amax(-1)
    travel = entry.clamp_min(0.)

    # The projected box has three pairs of parallel edges. Measure the
    # signed distance to each pair in the plane perpendicular to the ray.
    core = half - bevel[..., None]

    def margin(i, j):
        width = rate[..., i] * core[:, j] + rate[..., j] * core[:, i]
        cross = (ray[..., i] * p[..., j] - ray[..., j] * p[..., i]).abs()
        length2 = rate[..., i].square() + rate[..., j].square()
        gap = (width - cross) * torch.rsqrt(length2.clamp_min(1.e-12))
        return torch.where(length2 > 1.e-12, gap, 1.e6)

    distance = torch.minimum(torch.minimum(margin(0, 1), margin(1, 2)), margin(2, 0)) + bevel
    cone = (rough.square() * travel).clamp_min(1.e-5)
    coverage = (.5 + distance / (2 * cone)).clamp(0., 1.) * ((entry >= 0) & (along > 0))
    # A partial front silhouette only removes its own fraction of the
    # reflected lobe. Resolve exact depth ties in mesh order.
    index = torch.arange(boxes.shape[0], dtype=torch.int32, device=boxes.device)
    a, b = travel[..., None, :], travel[..., :, None]
    front = (a < b) | ((a == b) & (index < index[:, None]))
    transmission = 1 - coverage[..., None, :] * front
    coverage = coverage * transmission.prod(-1)

    # An opposing finger blocks more of the hemisphere as the gap closes.
    point = p + travel[..., None] * ray
    inset = half - bevel.clamp_min(1.e-6)[..., None]
    face = F.normalize(point.sign() * (point.abs() - inset).clamp_min(0.), dim=-1)
    world = _rotate(face, boxes)
    facing = (world * sun).sum(-1).clamp_min(0.)
    opposed = -(world * normal[..., None, :]).sum(-1).clamp_max(0.)
    radius = half.amax(-1)
    visibility = 1 - opposed.clamp_max(1.) * radius / (radius + travel)
    # Keep the original finite-source attenuation for distant blocks.
    falloff = radius.square() / (radius.square() + (.25 * along).square())
    light = (_STUDIO_AMBIENT + .82 * facing) * visibility * falloff
    return ((coverage * light)[..., None] * paint).sum(-2)


def _atlas_edge(meshes):
    """Keep even cluttered scenes inside the exact float32 texel index range."""
    textures = {id(mesh.texture) for name, mesh in meshes.items()
                if mesh.texture is not None and name not in {"table", "room_ground"}}
    available = 2**24 - 1 - 768**2 - len(meshes)
    edge = 512
    while edge**2 * len(textures) > available:
        edge //= 2
        if not edge:
            raise ValueError("Too many materials for the X5 texture atlas")
    return edge


class StudioShader:
    """Device texture atlas and material constants from the same USD/MDL inputs as StudioView."""

    def __init__(self, meshes, assets, layout, light, device, *, studio=True):
        def upload(values):
            return torch.as_tensor(np.ascontiguousarray(values, np.float32), device=device)

        self.studio = studio
        lamps = () if studio else getattr(light, "rectangles", ())
        edge = _atlas_edge(meshes)
        atlas, attrs, owners, records = [], [], [], []
        slots = {}
        offset = 0
        ground = meshes.get("room_ground")
        floor_finish = "Fineline" if ground else "ParquetFloor"
        for i, (name, mesh) in enumerate(meshes.items()):
            attrs.append(_attributes(mesh))
            owners.append(np.full(len(mesh.faces), i, dtype=np.int32))
            if name == "table":
                self.table_id = i
            if studio and not ground and mesh.finish == "ParquetFloor":
                # The white underlay is coplanar with the parquet. Project the
                # largest plank face's UV basis across both winners of a depth tie.
                a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
                face = np.linalg.norm(np.cross(b - a, c - a), axis=1).argmax()
                self.floor_uv = upload(attrs[-1][face, 3:])
                self.floor_z = float(a[face, 2])
            texture = None if mesh is ground else mesh.texture
            rough, metal = mesh.roughness, mesh.metallic
            key = id(texture) if texture is not None else mesh.color
            if key not in slots:
                if texture is None:
                    texture = np.rint(np.array(mesh.color) * 255).reshape(1, 1, 3)
                elif name == "target":
                    texture = _fabric_atlas(texture, _FABRIC_EDGE)
                elif not name.startswith("room_") or max(texture.shape[:2]) > edge:
                    side = 768 if name == "table" else edge
                    if lamps and name == "table":
                        texture = _fabric_atlas(texture, side)
                    else:
                        texture = cv2.resize(texture, (side, side), interpolation=cv2.INTER_AREA)
                if lamps and name == "table":
                    folder = assets / "Material" / layout["Table"]["default"]
                    texture, rough, metal = _room_table(folder, texture, rough, metal)
                h, w = texture.shape[:2]
                slots[key] = (offset, w, h)
                atlas.append(texture.reshape(-1, 3))
                offset += w * h
            records.append((*slots[key], rough, metal, name.startswith("block_"),
                            mesh.finish == "WoodWall", mesh.finish == floor_finish))
        if studio and not ground and not hasattr(self, "floor_uv"):
            raise ValueError("Expected Simple_Room_nolight with a ParquetFloor material")
        if offset >= 2**24:
            raise ValueError("X5 texture atlas exceeds exact FP32 addressing")
        self.link_normals = LinkNormals(meshes, assets, device)
        self.fabric = None
        self.block_ids = None
        if "target" in meshes:
            if next(iter(meshes)) != "target":
                raise ValueError("The deforming garment must be first in the T2 geometry pack")
            self.fabric_mips = _fabric_mips(meshes["target"].texture, upload)
            roughness = meshes["target"].roughness_map
            self.fabric = upload(roughness.reshape(-1, 1)) / 255
            self.fabric_height, self.fabric_width = roughness.shape
            self.hand = HandOcclusion(meshes, device)
            self.fabric_light = GarmentReflection(meshes, device)
            self.cloth_fill = self.fabric_light.fill * (1 - meshes["target"].roughness**2)
        elif all(f"block_{i}" in meshes for i in range(3)):
            blocks = [meshes[f"block_{i}"] for i in range(3)]
            self.block_ids = torch.as_tensor([list(meshes).index(f"block_{i}") for i in range(3)],
                                             dtype=torch.int32, device=device)
            centers, extents, bevels = zip(*(_rounded_box(m.vertices) for m in blocks), strict=True)
            self.centers = upload(centers)
            self.extents = upload(extents)
            self.bevels = upload(bevels)
            self.radii = self.extents.amax(-1)
            self.pads = upload([key in {"L_link7", "L_link8", "R_link7", "R_link8"} for key in meshes])
            self.paint = upload([np.mean((m.texture / 255.) ** 2.2, (0, 1)) for m in blocks])
        self.materials = upload(records)
        self.colors = upload(np.concatenate(atlas))
        self.attrs = upload(np.concatenate(attrs))
        self.owners = torch.as_tensor(np.concatenate(owners), device=device)
        self.sun = upload(light.sun)
        self.overhead_irradiance = 0.
        self.filters = {}
        for sigma, stride in ((1.92, 1), (6.144, 2), (20.736, 8), (3.2, 1), (11., 4), (22., 8), (.74, 1)):
            radius = 1 if sigma == .74 else round(3 * sigma / stride)
            self.filters[sigma] = (upload(cv2.getGaussianKernel(2 * radius + 1, sigma / stride)), stride)

        if not studio:
            self.rectangles = [{k: upload(v) for k, v in lamp.items()} for lamp in lamps]
            self.has_table = "table" in meshes
            if lamps:
                # Log-average the unlit and illuminated white probes.
                self.exposure = math.sqrt(_room_exposure(lamps, layout["Table"])) if self.has_table else 1.
            if "table" not in meshes:
                self.table_id = sum(not key.startswith("room_") for key in meshes) - 1
            self.sky = upload(light.sky.reshape(-1, 3))
            if lamps:
                self.glossy = upload(_room_gloss(light.sky).reshape(-1, 9))
                self.luma = upload([.299, .587, .114])
            else:
                self.glossy = upload(light.glossy.reshape(-1, 3))
            self.ambient = upload(light.diffuse.reshape(-1, 3))
            self.gloss = upload([[.08 if key.startswith(("L_", "R_")) else .022] for key in meshes])
            return

        table = layout["Table"]
        finish = TableFinish(assets / "Material" / table["default"], table["scale"])
        self.maps = upload(np.concatenate((finish.normal, finish.orm), axis=2).reshape(-1, 6)) / 255
        self.scale = upload([1., -1.] / finish.scale)
        self.micro = upload([.39, .39, 1.])
        self.tint = upload(finish.tint * [1., .71, .69])
        if self.fabric is not None:
            self.half = upload(np.asarray(table["scale"]) * .5)
            wood = meshes["table"].texture.astype(np.float32) / 255
            mean = np.mean(wood ** 2.2, axis=(0, 1), dtype=np.float64)
            self.table_return = (2.72 * self.tint * upload(mean)).clamp(0., 1.)
        self.polish = upload([1., .95, .87])
        sky = light.sky[:, ::-1].copy()
        self.sky = upload(sky.reshape(-1, 3))
        sharp = cv2.GaussianBlur(sky, (0, 0), 1.1)
        broad = cv2.GaussianBlur(sky, (0, 0), 13.)
        coating, self.rough_low, self.rough_scale = _table_lobes(sky, finish.orm)
        dome = np.concatenate((sharp, broad), axis=2)
        maps = [dome, coating]
        if self.fabric is not None:
            # All dark X5 housings share the same USD finish.
            arm = _arm_lobe(light.sky, meshes["L_link2"].roughness)
            maps.append(np.concatenate((arm, arm), axis=2))
        self.environment = upload(np.concatenate(maps, axis=0).reshape(-1, 6))
        self.overhead = upload(sky[:12].mean(axis=(0, 1)) * [1., 1., .79])
        self.overhead_axis = upload(_overhead_axis(sky, 6))
        self.room_bounds = upload(_room_bounds(meshes))
        bias = [0., .5, .12] if ground else [.10, .52, .14]
        self.floor_key = upload(normalized(.5 * light.sun + np.array(bias)))
        if ground:
            self.window = rear_aperture(meshes)
            self.floor_z = float(ground.vertices[:, 2].max())
            self.room_span = 2 * abs(float(self.window[0]) - layout["Room"]["default_pos"][1])
            if not math.isfinite(self.room_span) or self.room_span <= 0:
                raise ValueError("Expected a positive finite room span for the wood panel reflection")
            surface = ground.texture
            self.floor_uv = None
        else:
            maps = assets / "Room" / layout["Room"]["default"] / "SubUSDs/textures"
            floor = [TableFinish.read(maps / f"Parquet_{name}.png") for name in ("Color", "Normal", "Rough", "AO")]
            surface = np.concatenate((floor[0], floor[1], floor[2][..., :1], floor[3][..., :1]), axis=2)
        self.floor_maps = upload(surface.reshape(-1, 8)) / 255
        self.luma = upload([.299, .587, .114])

    def update_garment(self, mesh):
        """Rebuild UV and smooth normal interpolation planes after deformation."""
        self.attrs[:len(mesh.faces)].copy_(torch.as_tensor(_attributes(mesh), device=self.attrs.device))
        self.link_normals.update_fabric(mesh)

    def _blur(self, image, sigma):
        # Broad soft shadows need far fewer samples at a coarser scale.
        kernel, stride = self.filters[sigma]
        data = image.reshape(-1, 1, *image.shape[-2:])
        if stride != 1:
            data = F.avg_pool2d(data, stride)
        radius = len(kernel) // 2
        data = F.pad(data, (radius,) * 4, mode="reflect")
        data = F.conv2d(data, kernel.reshape(1, 1, 1, -1))
        data = F.conv2d(data, kernel.reshape(1, 1, -1, 1))
        if stride != 1:
            data = F.interpolate(data, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return data.reshape(image.shape)

    def set_shadows(self, underside, depth, light):
        """Cache contact occlusion and directional light depth once per distinct set of poses."""
        self.depth, self.light = depth, light
        if underside is None:
            return
        strength = 0.
        for height, sigma, opacity in ((.009, 1.92, 1.6), (.055, 6.144, 1.), (.23, 20.736, .82)):
            footprint = ((underside > 0) & (underside < 4. + height)).float()
            strength += opacity * self._blur(footprint, sigma)
        self.contact = (-strength).exp().reshape(-1, 1)

    def _shadow(self, xyz, ids):
        points = _local(xyz, self.light)
        x, y = (points[..., :2] * 2400 / points[..., 2:].clamp_min(.01) + 383.5).round().unbind(-1)
        index = (768 * y.clamp(0, 767) + x.clamp(0, 767)).int()
        z = _gather(self.depth.reshape(-1, 1), index)[..., 0]
        gap = points[..., 2] - z
        valid = ((x >= 0) & (x < 768) & (y >= 0) & (y < 768)
                 & (z > 0) & (ids <= self.table_id) & (gap > .002))
        shadow = 0.
        for limit, sigma, opacity in ((.08, 3.2, .84), (.29, 11., .62), (float("inf"), 22., .29)):
            shadow += self._blur((valid & (gap < limit)).float(), sigma) * opacity
            valid = valid & (gap >= limit)
        return shadow.clamp_max(1.)[..., None]

    def mirror(self, depth):
        """Blur reflected coverage and the depth of the occluding surfaces."""
        mask = (depth > 0).float()
        return self._blur(mask, 3.2), self._blur(mask, 22.), self._blur(depth, 22.)

    def _table_visibility(self, mirrored, depth):
        # A longer reflected path yields a broader, fainter silhouette.
        sharp, broad, distance = mirrored
        hit_depth = distance / broad.clamp_min(1.e-5)
        gap = (hit_depth - depth).clamp_min(0.)
        blend = (gap / hit_depth.clamp_min(.001) * 8).clamp_max(1.)
        mask = sharp * (1 - blend) + broad * blend
        return (1 - .91 * mask * (.004 / (.004 + gap.square())))[..., None]

    def _metal(self, poses, xyz, reflection, spec, owner, normal, rough, fresnel):
        """Approximate nearby blocks as glossy reflectors with their mean linear albedo."""
        bounce = .004 * self.tint * (-reflection[..., 2:]).clamp_min(0.)
        if self.fabric is not None or self.block_ids is None:
            return spec * _METAL_RETURN + bounce
        boxes = poses.index_select(0, self.block_ids)
        centers = boxes[:, :3, 3]
        delta = centers - xyz[..., None, :]
        distance2 = (delta * delta).sum(-1)
        along = (delta * reflection[..., None, :]).sum(-1)
        radius2 = self.radii.square()
        spread = (.25 * along).square()
        cover = ((radius2 - (distance2 - along.square())) / (spread + 1.e-6) + .5).clamp(0, 1)
        cover = cover * (radius2 / (radius2 + spread)) * (along > 0).float()
        near = (.08**2 / (.08**2 + distance2)).amax(-1, keepdim=True)
        ambient = (spec * _METAL_RETURN + bounce) * (1 - .94 * near)
        broad = (cover[..., None] * self.paint).sum(-2) * .018
        pads = self.pads.index_select(0, owner.flatten()).reshape(owner.shape)
        sample = _pad_return(boxes, self.centers, self.extents, self.bevels, self.paint, self.sun,
                             xyz[::2, ::2], reflection[::2, ::2], normal[::2, ::2], rough[::2, ::2])
        # Filter premultiplied radiance, excluding pixels outside the metal pads.
        weight = pads[::2, ::2, None]
        data = torch.cat((sample * weight, weight), dim=-1).permute(2, 0, 1)[None]
        data = F.interpolate(data, size=owner.shape, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        reflected = fresnel * data[..., :3] / data[..., 3:].clamp_min(.01)
        return ambient + torch.where(pads[..., None] > 0, reflected, broad)

    def _shade_usd(self, base, normals, rays, xyz, owner, miss, rough, metal, points):
        """Shade the dome and any visible room lights on the T2 device."""
        view = -F.normalize(rays, dim=-1)
        nv = (normals * view).sum(-1, keepdim=True)
        normals = torch.where(nv < 0, -normals, normals)
        nv = nv.abs().clamp_max(1.)
        reflection = 2 * nv * normals - view
        spec = _sky(self.glossy, reflection)
        if self.rectangles:
            sharp, mid, broad = spec.chunk(3, dim=-1)
            blend = ((rough - .5) / .3).clamp(-1., 1.)
            spec = mid + (sharp - mid) * (-blend).clamp_min(0.) + (broad - mid) * blend.clamp_min(0.)
        ambient = _sky(self.ambient, normals)
        shadow = self._shadow(xyz, owner)
        facing = (normals * self.sun).sum(-1, keepdim=True).clamp_min(0.)
        light = .29 + .26 * ambient.clamp(0., 4.).sqrt() + .57 * facing * (1 - .88 * shadow)
        if self.rectangles:
            visibility = 1.
            if self.has_table:
                x, y = ((points[..., :2] + 1) * 384 - .5).unbind(-1)
                contact = _sample(self.contact, x, y, 768, 768)
                visibility = torch.where((owner == self.table_id)[..., None], contact, 1.)
            f0 = .04 * (1 - metal) + base * metal
            fresnel = f0 + (torch.maximum(1 - rough, f0) - f0) * (1 - nv).pow(5)
            albedo = base * (1 - metal)
            linear = albedo * light + fresnel * spec * (1 - .6 * shadow)
            for lamp in self.rectangles:
                diffuse, gloss = _rectangle_light(lamp, xyz, normals, reflection, rough)
                linear = linear + visibility * (albedo * diffuse + fresnel * gloss)
            linear = linear * self.exposure
        else:
            linear = base * light + _gather(self.gloss, owner) * spec * (1 - .6 * shadow)
        if self.overhead_irradiance:
            lambert, direct = _overhead_light(normals, view, nv, rough, torch.full_like(base, .04))
            linear = linear + (base * lambert + direct) * self.overhead_irradiance
        linear = torch.where(miss[..., None], _sky(self.sky, -view), linear)
        if self.rectangles:
            excess = (linear - .46).clamp_min(0.)
            linear = linear - excess + excess / (1 + excess / .54)
            image = (255 * linear.clamp(0., 1.).pow(1 / 2.2)).round()
            return torch.where(miss[..., None], image.byte(), self._camera_response(image))
        return (255 * linear.clamp(0., 1.).pow(1 / 2.2)).round().byte()

    def shade(self, depth, triangles, batch, mirrored):
        """Reconstruct positions on the winning triangles and shade in linear RGB."""
        h, w = depth.shape
        camera = batch.world_from_camera.reshape(4, 4)
        poses = batch.poses.reshape(-1, 4, 4)
        rx = batch.rays[0, :w].expand(h, w)
        ry = batch.rays[0, w + 1:w + 1 + h, None].expand(h, w)
        rays = _rotate(torch.stack((rx, ry, torch.ones_like(rx)), -1), camera)
        xyz = rays * depth[..., None] + camera[:3, 3]

        miss = triangles == 2147483647
        ids = torch.where(miss, 0, triangles)
        owner = self.owners.index_select(0, ids.reshape(-1)).reshape(h, w)
        local = _gather(batch.poses, owner).reshape(h, w, 4, 4)
        attr = _gather(self.attrs, ids)
        points = _local(xyz, local)
        normals = _rotate(self.link_normals.sample(ids, points, attr[..., :3]), local)
        uv = (points.unsqueeze(-2) * attr[..., 3:9].reshape(h, w, 2, 3)).sum(-1) + attr[..., 9:]
        slot, tw, th, rough, metal, block, wood, floor = _gather(self.materials, owner).unbind(-1)
        rgb = _sample(self.colors, uv[..., 0] * tw - .5, (1 - uv[..., 1]) * th - .5, tw, th, slot)
        base = (rgb.round() / 255).pow(2.2)
        if not self.studio:
            return self._shade_usd(base, normals, rays, xyz, owner, miss, rough[..., None], metal[..., None], points)
        table = poses[self.table_id]
        top = ((owner == self.table_id) & ((normals * table[:3, 2]).sum(-1) > .99))[..., None]
        x, y = ((points[..., :2] * self.scale + .5) * 1024 - .5).unbind(-1)
        maps = _sample(self.maps, x, y, 1024, 1024)
        micro = F.normalize((maps[..., :3] * 2 - 1) * self.micro, dim=-1)
        normals = torch.where(top, _rotate(micro, table), normals)
        base = torch.where(top, base * self.tint, base)
        rough = torch.where(top, maps[..., 4:5], rough[..., None])
        if self.fabric is not None:
            cloth_pixel = (owner == 0) & ~miss
            lod = _fabric_lod(attr, rays, depth, batch.rays, camera, poses[0])
            base = _minify_fabric(self.fabric_mips, uv, lod, base, cloth_pixel)
            fw, fh = self.fabric_width, self.fabric_height
            texture = _sample(self.fabric, uv[..., 0] * fw - .5, (1 - uv[..., 1]) * fh - .5, fw, fh)
            rough = torch.where((owner == 0)[..., None], texture, rough)
        metal = torch.where(top, maps[..., 5:6], metal[..., None])

        view = -F.normalize(rays, dim=-1)
        nv = (normals * view).sum(-1, keepdim=True)
        normals = torch.where(nv < 0, -normals, normals)
        nv = nv.abs().clamp_max(1.)
        reflection = 2 * nv * normals - view
        # Approximate the finite studio light's parallax over the work surface.
        probe = F.normalize(reflection + .15 * (xyz - table[:3, 3]) + .16 * self.sun, dim=-1)
        start = top[..., 0].float() * (256 * 128)
        if self.fabric is not None:
            housing = self.fabric_light.dark_arm.index_select(0, owner.flatten()).reshape(owner.shape)
            start = start + housing * (2 * 256 * 128)
        fine, broad = _sky(self.environment, torch.where(top, probe, reflection), start).chunk(2, dim=-1)
        coat = (rough - self.rough_low) * self.rough_scale
        blend = torch.where(top, coat, (rough - .18) / .17).clamp(0., 1.)
        env = fine * (1 - blend) + broad * blend
        shadow = self._shadow(xyz, owner)
        facing = (normals * self.sun).sum(-1, keepdim=True).clamp_min(0.)
        x, y = ((points[..., :2] + 1) * 384 - .5).unbind(-1)
        occlusion = _sample(self.contact, x, y, 768, 768)
        diffuse = _studio_diffuse(top, occlusion, facing, shadow)
        grazing = (1 - nv).pow(5)
        diffuse = torch.where(top, _table_transmission(diffuse * 2.72, grazing), diffuse)
        block, wood, floor = (x[..., None] > 0 for x in (block, wood, floor))
        room = (owner > self.table_id)[..., None]
        diffuse = torch.where(block, .66 + .62 * facing * (1 - .4 * shadow), diffuse)
        side = normals[..., :1].abs()
        diffuse = torch.where(room, .45 + .4 * side * facing, diffuse)
        panel = .18 + .055 * reflection[..., :1] + side * (.20 + 1.2 * facing)
        if self.floor_uv is None:
            horizon = _panel_return(xyz[..., 2:] - self.floor_z, reflection, rough, self.room_span)
            panel = panel + .09 * (1 - side) * horizon
        diffuse = torch.where(wood, panel, diffuse)
        if self.floor_uv is not None:
            floor = floor | (room & (xyz[..., 2:] < self.floor_z + .012))
            uv = (xyz[..., None, :] * self.floor_uv[:6].reshape(2, 3)).sum(-1) + self.floor_uv[6:]
        grain = _sample(self.floor_maps, uv[..., 0] * 1024 - .5, (1 - uv[..., 1]) * 1024 - .5, 1024, 1024)
        base = torch.where(floor, grain[..., :3].pow(2.2), base)
        f0 = .04 * (1 - metal) + base * metal
        fresnel = f0 + (torch.maximum(1 - rough, f0) - f0) * grazing
        spec = fresnel * env * (1 - .47 * shadow) * .30
        cosine = (reflection * self.overhead_axis).sum(-1, keepdim=True).clamp(0., 1.)
        pole = .06 * self.overhead * cosine.pow(6) * (1 - .5 * shadow)
        masking = _table_masking(nv, rough) * _table_wall_visibility(xyz, reflection, rough, self.room_bounds)
        table_spec = (spec * self.polish * masking + pole) * self._table_visibility(mirrored, depth)
        spec = torch.where(top, table_spec, spec)
        spec = torch.where(room, spec * .45, spec)
        spec = torch.where(block, spec * .42, spec)
        normal = F.normalize(grain[..., 3:6] * 2 - 1, dim=-1)
        reflected = 2 * (normal * view).sum(-1, keepdim=True) * normal - view
        if self.floor_uv is None:
            ambient, highlight = ground_lighting(xyz, reflected, normal, view, grain, self.window, self.floor_key)
        else:
            ambient = (.11 + .08 * xyz[..., :1]).clamp(.03, .14) * .70 * grain[..., 7:8]
            cosine = (reflected * self.floor_key).sum(-1, keepdim=True).clamp(0, 1)
            exponent = 2 / grain[..., 6:7].clamp(.15, .8).square() - 2
            falloff = (1 - cosine) * exponent
            highlight = (.34 * torch.exp(-falloff.square()) + .025 * cosine.pow(3.)) * grain[..., 7:8]
        diffuse = torch.where(floor, ambient, diffuse)
        spec = torch.where(floor, highlight, spec)
        reflected_metal = self._metal(poses, xyz, reflection, spec, owner, normals, rough, fresnel)
        spec = torch.where(metal > .7, reflected_metal, spec)
        diffuse = torch.where(metal > .7, diffuse * _METAL_DIFFUSE, diffuse)
        albedo = base * (1 - metal)
        linear = albedo * diffuse + spec
        if self.fabric is not None:
            ambient = albedo * torch.where(metal > .7, _STUDIO_AMBIENT * _METAL_DIFFUSE, _STUDIO_AMBIENT)
            linear = self.fabric_light.shade_arms(
                owner, xyz, reflection, linear, f0, metal, table, self.half, self.table_return, ambient)
            linear = self.fabric_light.shade(owner, xyz, reflection, linear, f0, metal, fresnel)
        if self.overhead_irradiance:
            lambert, direct = _overhead_light(normals, view, nv, rough, f0)
            lambert = torch.where(top, _table_transmission(lambert * 2.72, grazing), lambert)
            flux = self.overhead_irradiance * torch.where(top, occlusion, 1.)
            extra = (albedo * lambert + direct) * flux
            linear = linear + extra
        bright = (linear - .46).clamp_min(0.)
        linear = linear + bright / (1 + bright / .54) - bright
        if self.fabric is not None:
            # Nearby folds occlude the diffuse hemisphere. Keep the direct
            # term on the light-space shadow map to avoid counting it twice.
            visible = self.hand.visibility(poses, xyz)
            upward = normals[..., 2:].clamp(0., 1.).square()
            key = 1 - .57 * shadow
            fill = self.cloth_fill * upward * visible.square() * key
            ambient = .85 * base + _fibre(base, shadow, nv) + fill
            cover = self.fabric_light.fold_occlusion(xyz, normals)
            ambient = ambient * (1 - .5 * cover * self.fabric_light.absorbed)
            cloth = ambient + .69 * base * facing * key + spec
            if self.overhead_irradiance:
                cloth = cloth + extra
            excess = (cloth - .74).clamp_min(0.)
            cloth = cloth - excess + excess / (1 + excess / .26)
            # A tilted fold receives more of its indirect light through
            # neighbouring fabric. Retain the dye colour under the hands.
            tilt = 1 - upward
            cloth = cloth * visible * (1 - (1 - base) * (1 - visible) * tilt)
            linear = torch.where((owner == 0)[..., None], cloth, linear)
        linear = torch.where(miss[..., None], _sky(self.sky, -view), linear)
        image = (255 * linear.clamp(0, 1).pow(1 / 2.2)).round()
        if self.fabric is None:
            return self._camera_response(image)
        return self._camera_response(image, cloth_pixel, lod)

    def _camera_response(self, image, cloth_pixel=None, lod=None):
        # Suppress isolated subpixel glints on the faceted black X5 housings.
        padded = F.pad(image.permute(2, 0, 1)[None], (1,) * 4, mode="replicate")[0].permute(1, 2, 0)
        across = torch.maximum(padded[1:-1, :-2], padded[1:-1, 2:])
        along = torch.maximum(padded[:-2, 1:-1], padded[2:, 1:-1])
        unclipped = image
        image = torch.minimum(image, torch.maximum(across, along) + 12)
        gray = (image * self.luma).sum(-1).round()[None, None]
        contrast = F.max_pool2d(gray, 3, 1, 1) + F.max_pool2d(-gray, 3, 1, 1)
        weight = ((contrast[0, 0] - 22) / 100).clamp(.58, .85)[..., None]
        soft = self._blur(image.permute(2, 0, 1), .74).permute(1, 2, 0).round()
        mixed = image * (1 - weight) + soft * weight
        if cloth_pixel is not None:
            # The black-metal glint limiter suppresses bright stitches.
            # Minified cloth already has a filtered footprint. Retain only
            # the minimum camera blur there, with a continuous LOD transition.
            weave = self._blur(unclipped.permute(2, 0, 1), .74).permute(1, 2, 0)
            thread = unclipped * .42 + weave * .58
            amount = torch.where(cloth_pixel, lod.clamp(0., 1.), 0.)
            mixed = mixed + amount[..., None] * (thread - mixed)
        return mixed.round().byte()
