"""The pictures on the fitting slide, from the numbers compute.py takes off the reference solve.

  python docs/framing/summary/slide/panels.py fitting_numbers.npz out_dir
"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../..'))
sys.path.insert(0, os.path.join(ROOT, 'viz'))
import _path  # noqa: F401,E402
import numpy as np                                                                # noqa: E402
import matplotlib; matplotlib.use('Agg')                                          # noqa: E402,E702
import matplotlib.pyplot as plt                                                   # noqa: E402
from matplotlib.collections import PolyCollection                                 # noqa: E402
from scipy.cluster.hierarchy import linkage, leaves_list                          # noqa: E402
from mesh_cache import load_cortex                                                # noqa: E402
import render_steering as rs                                                      # noqa: E402

z = np.load(sys.argv[1], allow_pickle=True); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans']})
NAVY, INK, MUTE = '#1F3864', '#222222', '#666666'
c = load_cortex('fsaverage5', verbose=False)
right, up, eye = rs.view_basis()
xy = np.c_[c.V @ right, c.V @ up]
front = ((np.asarray(c.m.vertex_normal) @ eye) > -0.1)[c.F].all(1)
Fk = c.F[front]; polys = xy[Fk]
lab = np.asarray(z['labels']); tags = [str(t) for t in z['tags']]


def brain(ax, v, lim, piece=None):
    col = plt.cm.RdBu_r(0.5 + 0.5 * np.clip(v / lim, -1, 1))[:, :3]
    f = col[Fk].mean(1)
    ax.add_collection(PolyCollection(polys, facecolors=f, edgecolors=f, linewidths=0.3, rasterized=True))
    if piece is not None:
        ax.tricontour(xy[:, 0], xy[:, 1], Fk, (lab == piece).astype(float), levels=[0.5], colors='k', linewidths=1.3)
    ax.set_xlim(xy[front_v, 0].min() - 2, xy[front_v, 0].max() + 2)
    ax.set_ylim(xy[front_v, 1].min() - 2, xy[front_v, 1].max() + 2)
    ax.set_aspect('equal'); ax.axis('off')


front_v = np.unique(Fk)
fs = float(z['frame_s']); F = z['F']; show = list(z['show'])
# 1. one input's wave: the hand-area-like piece nearest the middle of the visible strip
k = next(i for i in show if tags[i] == ([t for t in tags if t.startswith('3b')] or [tags[show[0]]])[0]) \
    if len(sys.argv) < 4 else tags.index(sys.argv[3])
W = F[:, :, show.index(k)]
fig, axs = plt.subplots(2, 2, figsize=(5.5, 4.5))
for ax, t in zip(axs.flat, (0.3, 1.5, 3.0, 5.0)):
    v = W[int(round(t / fs))]
    brain(ax, v, np.percentile(np.abs(v[front_v]), 99.5), k)
    ax.set_title(f'{t:g} s', fontsize=23, color=MUTE, pad=1)
fig.subplots_adjust(0, 0, 1, .92, .02, .16); fig.savefig(f'{OUT}/1_record.png', dpi=300, transparent=True); plt.close(fig)

# 2. the mix: six inputs as the fitted input's strongest pattern has them, at 0.25 Hz. Each is the
#    largest piece of its region, so the strengths and delays are not chosen
idx, S = z['idx'], z['S']; hz = idx / float(z['ref']) / fs
f = int(np.argmin(np.abs(hz - 0.25))); val, vec = np.linalg.eigh(S[f]); q = vec[:, -1]
names = [('V1', 'visual'), ('A1', 'auditory'), ('3b', 'touch'), ('PoI', 'insula'), ('RSC', 'retrosplenial'), ('OFC', 'orbitofrontal')]
pick = []
for s, n in names:
    m = [i for i, t in enumerate(tags) if s in t]
    if m: pick.append((n, m[int(np.argmax([(lab == i).sum() for i in m]))]))
fig, ax = plt.subplots(figsize=(5.5, 4.5)); T = np.linspace(0, 2.2 / hz[f], 500); u = 20 / T[-1]; cols = ['#338CED', '#F4732F', '#00B894', '#8E5BD0', '#C79A00', '#D6457A']
amp = np.array([abs(q[i]) for _, i in pick]); amp = 0.44 * amp / amp.max()
for r, ((n, i), a, co) in enumerate(zip(pick, amp, cols)):
    y = len(pick) - r; lag = (-np.angle(q[i]) / (2 * np.pi * hz[f])) % (1 / hz[f])
    ax.plot(T * u, y + a * np.cos(2 * np.pi * hz[f] * (T - lag)), color=co, lw=3.4, solid_capstyle='round')
    pk = lag + (1 / hz[f] if lag * u < 1 else 0)
    ax.plot([pk * u], [y + a], 'o', ms=9, color=co)
    ax.text(-.8, y, n, ha='right', va='center', fontsize=23, color=INK)
ax.text(5, .18, '… and the other 94', ha='center', va='center', fontsize=21, color=MUTE)
ax.set_xlim(-12.6, 20.3); ax.set_ylim(0, len(pick) + .6); ax.axis('off')
fig.subplots_adjust(0, 0, 1, 1); fig.savefig(f'{OUT}/2_mix.png', dpi=300, transparent=True); plt.close(fig)

# 3. FC of the mix at the start and after fitting, and the real FC; parcels in one order
real, C0, C1, sim = (z[n] for n in ('real', 'C0', 'C1', 'sim')); m0, m1, m2 = z['m']
D = 1 - np.corrcoef(real); o = leaves_list(linkage(D[np.triu_indices(len(D), 1)], 'average', optimal_ordering=True))


def mat(ax, C, title, sub=None, colour=INK):
    v = C[np.ix_(o, o)].copy(); np.fill_diagonal(v, np.nan)
    ax.imshow(v, cmap='RdBu_r', vmin=-np.nanpercentile(np.abs(v), 97), vmax=np.nanpercentile(np.abs(v), 97), interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(colour); s.set_linewidth(1.6 if colour != INK else .8)
    ax.set_title(title, fontsize=22, color=colour, pad=9, fontweight='bold' if colour != INK else None)
    if sub: ax.set_xlabel(sub, fontsize=15, color=MUTE, labelpad=5)


fig = plt.figure(figsize=(5.5, 4.5))
mat(fig.add_axes([.01, .515, .47, .39]), C0, 'at the start', None)
mat(fig.add_axes([.52, .515, .47, .39]), C1, 'after fitting', None)
mat(fig.add_axes([.265, .005, .47, .385]), real, 'real FC', None, NAVY)
fig.savefig(f'{OUT}/3_compare.png', dpi=300, transparent=True); plt.close(fig)

# 4. a moment of the full simulation
fr = z['frames'][40]; fig, ax = plt.subplots(figsize=(5.5, 4.1)); brain(ax, fr, np.percentile(np.abs(fr[front_v]), 99))
fig.subplots_adjust(0, 0, 1, 1); fig.savefig(f'{OUT}/4_run.png', dpi=300, transparent=True); plt.close(fig)
print('strengths', np.round(amp / amp.max(), 2), 'delays s', [round(float((-np.angle(q[i]) / (2 * np.pi * hz[f])) % (1 / hz[f])), 2) for _, i in pick])
print('input shown:', tags[k], '| mix:', [(n, tags[i]) for n, i in pick], 'at %.3f Hz' % hz[f], '| match start %.3f fitted %.3f simulated %.3f' % (m0, m1, m2))
