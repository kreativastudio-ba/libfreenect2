"""Kinect v2 time-of-flight sensor model, applied in post to the clean renders (numpy only, runs anywhere).

Physics-lite: the Kinect lights the scene with its own 850 nm emitter next to the lens, so the returned amplitude is
    A = gain * albedo * cos(incidence) * falloff(off-axis angle) / r^2            (r = ray length in metres)
and both the IR image and the depth quality follow from A:
  * IR image      = A + shot/read noise, saturating at 65535 (libfreenect2 Frame::Ir scale)
  * depth noise   = sigma0 + k_sigma * (A / A_ref)^-sigma_pow  (fitted to a real take), spatially
                    correlated like libfreenect2's bilateral-filtered output (Gaussian-blurred field, lag-1 r~0.8)
  * invalid (0)   = low amplitude (dark materials, far, grazing, image corners; jittered -> speckled borders),
                    grazing incidence (cos < cos_min), z outside [z_min, z_max], outside the undistortDepth footprint
  * depth edges   = mixed ("flying") pixels between foreground and background, or dropped by the edge filter
All knobs are in DEFAULTS; pass overrides as a dict. Values below were tuned against a real take (see README).
"""
import numpy as np

DEFAULTS = dict(
    gain=30000.0,      # IR units for albedo 1, frontal, on-axis, at 1 m (real take: walls give IR*r^2 ~ 1e4)
    falloff_pow=4.0,   # emitter/lens fall-off: cos(off-axis)^pow (darker, speckled corners)
    a_ref=1000.0,      # amplitude at which depth sigma = sigma0 + k_sigma
    sigma_pow=0.75,    # sigma ~ A^-pow (real take: 9 mm at IR 500, 6 at 800, 4 at 1400, 2.3 at 2800)
    sigma0=0.5e-3,     # m
    k_sigma=4.6e-3,    # m
    corr_px=1.05,       # blur of the depth noise field (pixels); real lag-1 correlation 0.81
    amp_min=380.0,     # below this the depth is invalid (real: valid 20% at IR<400, 65% at 400-600, 90% >600)
    amp_jitter=0.45,   # log-normal jitter of the validity test (smooth + white) -> speckled hole borders
    cos_min=0.12,      # grazing surfaces drop out
    z_min=0.5, z_max=4.5,
    edge_jump=0.05,    # m: neighbour depth difference that makes a pixel an edge pixel
    edge_band=1,       # px: dilation of the edge set where pixels may be dropped
    p_drop=0.55,       # pixel in the edge band removed (libfreenect2 edge-aware filter: ~2 px dark outlines)
    p_fly=0.15,        # remaining edge pixel becomes a mixed depth between its nearest and farthest neighbour
    ir_shot=0.8,       # IR noise: sigma = sqrt(ir_read^2 + ir_shot * A)   (real: ~45 at IR 800, ~80 at IR 6000)
    ir_read=40.0,
)


def blur(x, s):
    if s <= 0:
        return x
    r = int(np.ceil(3 * s))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    x = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='edge'), k, 'valid'), 1, x)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='edge'), k, 'valid'), 0, x)


def unit_field(shape, s, rng):
    f = blur(rng.standard_normal(shape), s)
    return f / f.std()


def amplitude(z, albedo, cos_inc, ray_norm, offaxis_cos, P=None):
    """Clean IR amplitude from the render passes. z: planar depth (m, 0 = no hit); ray_norm = |(x, y, 1)| per pixel."""
    P = {**DEFAULTS, **(P or {})}
    r = np.maximum(z * ray_norm, 1e-3)
    a = P['gain'] * albedo * np.clip(cos_inc, 0, 1) * offaxis_cos ** P['falloff_pow'] / r ** 2
    return np.where(z > 0, a, 0.0)


def apply(z, amp, cos_inc, footprint, rng, P=None):
    """z: clean planar depth (m, 0 = nothing); amp: clean amplitude; -> (depth uint16 mm, ir uint16)."""
    P = {**DEFAULTS, **(P or {})}
    shape = z.shape
    hit = z > 0
    # validity
    jit = np.exp(P['amp_jitter'] * (0.7 * unit_field(shape, 2.5, rng) + 0.7 * rng.standard_normal(shape)))
    ok = hit & (amp * jit >= P['amp_min']) & (cos_inc >= P['cos_min']) & footprint
    # depth noise
    sigma = P['sigma0'] + P['k_sigma'] * (np.maximum(amp, 1.0) / P['a_ref']) ** -P['sigma_pow']
    d = z + sigma * unit_field(shape, P['corr_px'], rng)
    # edges (on the clean depth; background "nothing" counts as far)
    zz = np.where(hit, z, 10.0)
    pad = np.pad(zz, 1, mode='edge')
    nb = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
    lo, hi = np.minimum(nb.min(0), zz), np.maximum(nb.max(0), zz)
    edge = hit & (hi - lo > P['edge_jump'])
    band = edge.copy()
    for _ in range(P['edge_band']):
        b = np.pad(band, 1)
        band = band | b[:-2, 1:-1] | b[2:, 1:-1] | b[1:-1, :-2] | b[1:-1, 2:]
    # spatially coherent decisions: outlines get bitten in short runs, not salt-and-pepper
    u = 0.5 * (1 + np.tanh(0.8 * unit_field(shape, 1.0, rng) + 0.6 * rng.standard_normal(shape)))
    drop = band & hit & (u < P['p_drop'])
    fly = edge & ~drop & (rng.random(shape) < P['p_fly'])
    mix = lo + rng.random(shape) * (np.minimum(hi, P['z_max']) - lo)
    d = np.where(fly, mix, d)
    ok &= ~drop & (d >= P['z_min']) & (d <= P['z_max'])
    depth = np.where(ok, np.round(d * 1000), 0).astype(np.uint16)
    # IR
    ir = amp + np.sqrt(P['ir_read'] ** 2 + P['ir_shot'] * amp) * rng.standard_normal(shape)
    ir = np.where(footprint, np.clip(np.round(ir), 0, 65535), 0).astype(np.uint16)
    return depth, ir


if __name__ == '__main__':  # self-check: frontal grey wall -> sigma grows ~linearly, 1-5 mm over 1-4 m
    rng = np.random.default_rng(0)
    for zm in (1.0, 2.0, 3.0, 4.0):
        z = np.full((120, 160), zm)
        a = amplitude(z, 0.6, np.ones_like(z), 1.0, 1.0)
        dep, ir = apply(z, a, np.ones_like(z), np.ones_like(z, bool), rng)
        v = dep[dep > 0] / 1000.0
        print(f'z={zm} m  amp={a[0, 0]:.0f}  sigma={1000 * v.std():.2f} mm  valid={np.mean(dep > 0):.3f}')
        assert 0.5e-3 < v.std() < 7e-3 and abs(v.mean() - zm) < 2e-3
