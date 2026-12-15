"""Apply the v3 review fixes to the hand-edited v2 poster (python-pptx, edits in place).

Usage: python revise_poster_v3.py --source "Poster Block Stacking revised v2.pptx" --output out.pptx
Charts are redrawn from numbers already recorded in the repository; no experiment is run.
Requires python-pptx, matplotlib and Pillow.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'results/poster-revision-20261215/assets'
INK, CYAN, TEAL, GOLD, GREY = '#233F50', '#48B4DF', '#1489A1', '#EAB52F', '#9FB3C0'


def dots(ax, x, ys):
    n = len(ys)
    for i, y in enumerate(ys):
        ax.scatter(x + (i - (n - 1) / 2) * 0.17, y, s=95, facecolor='white', edgecolor=INK, linewidth=2, zorder=5)


def bar(ax, x, v, color, label_y, hatch=None, dev=False):
    ax.bar(x, v, width=0.62, color='white' if dev else color, edgecolor=INK, linewidth=2 if dev else 1.4,
           linestyle='--' if dev else '-', hatch=hatch, zorder=3)
    txt = f'{v:.1f}% (dev)' if dev else f'{v:.1f}%'
    ax.text(x, max(v, label_y) + 14, txt, ha='center', va='bottom', fontsize=17 if dev else 22, fontweight='bold', color=INK)


def style(ax, title):
    ax.set_ylim(0, 142); ax.set_yticks([0, 50, 100])
    ax.set_title(title, fontsize=18, fontweight='bold', color=INK, pad=6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_color('#5A7686'); ax.spines['bottom'].set_color('#5A7686')
    ax.grid(axis='y', color='#DCE6EC', zorder=0)
    ax.tick_params(colors=INK, labelsize=18)


def make_learning_chart(path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.9, 3.3), dpi=250, gridspec_kw={'width_ratios': [3.1, 1.9], 'wspace': .22})
    plt.rcParams['hatch.color'] = '#5A7686'
    style(a, 'Fixed target: ±4 cm')
    bar(a, 0, 76.0, CYAN, 0); dots(a, 0, [69, 83])
    bar(a, 1, 8.7, GREY, 0, '//', dev=True); dots(a, 1, [2, 12, 12])
    bar(a, 2, 87.8, TEAL, 0); dots(a, 2, [72.5, 95, 96])
    a.set_xticks([0, 1, 2]); a.set_xticklabels(['Pure PPO\n2 seeds', 'BC only*\n(dev poses)', 'PPO from BC\n3 seeds'], fontsize=17, color=INK)
    a.set_ylabel('Success (%)', fontsize=18, color=INK); a.set_xlim(-.55, 2.55)
    style(b, 'Random positions\n+ yaw')
    bar(b, 0, 0.0, CYAN, 0); dots(b, 0, [0, 0, 0])
    bar(b, 1, 94.3, GOLD, 0); dots(b, 1, [99, 96, 88])
    b.set_xticks([0, 1]); b.set_xticklabels(['PPO +\ndecaying\nloss', 'PPO +\nsustained\nloss'], fontsize=17, color=INK)
    b.set_xlim(-.55, 1.55)
    fig.subplots_adjust(left=.115, right=.99, top=.79, bottom=.33)
    fig.savefig(path, facecolor='white'); plt.close(fig)


def crop(src, box, dst, bg=(255, 255, 255)):
    im = Image.open(src).convert('RGB').crop(box)
    if bg is not None:
        px = im.load()
        for yy in range(im.height):
            for xx in range(im.width):
                if min(px[xx, yy]) >= 238:
                    px[xx, yy] = bg
    im.save(dst)


def set_text(shape, text):
    """Replace text, keeping the first run's formatting for every paragraph."""
    tf = shape.text_frame
    first = tf.paragraphs[0]
    proto = copy.deepcopy(first._p)
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    lines = text.split('\n')
    for i, line in enumerate(lines):
        if i == 0:
            p = first
        else:
            new = copy.deepcopy(proto)
            tf._txBody.append(new)
            p = tf.paragraphs[-1]
        runs = p.runs
        runs[0].text = line
        for r in runs[1:]:
            r._r.getparent().remove(r._r)


def place(shape, x, y, w=None, h=None):
    shape.left, shape.top = Inches(x), Inches(y)
    if w is not None: shape.width = Inches(w)
    if h is not None: shape.height = Inches(h)


def swap_picture(slide, old, path, x, y, w, h):
    """Insert a picture fitted inside the box, at the old picture's z-order position."""
    with Image.open(path) as im:
        r = min(w / im.width, h / im.height)
        iw, ih = im.width * r, im.height * r
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - iw) / 2), Inches(y + (h - ih) / 2), Inches(iw), Inches(ih))
    pic.name, pic._element.nvPicPr.cNvPr.set('descr', Path(path).name)
    old._element.addprevious(pic._element)
    old._element.getparent().remove(old._element)
    return pic


def main(source, output):
    tmp = ROOT / 'results/poster-revision-20261215/assets_v3'
    tmp.mkdir(exist_ok=True)
    make_learning_chart(tmp / 'learning_results_v3.png')
    for name, step in (('pick', 16), ('carry', 32), ('stack', 54)):
        crop(tmp / 'frames' / f'f{step:03d}.png', (150, 60, 1450, 800), tmp / f'intro_{name}.png', bg=None)
    crop(ASSETS / 'three_block_example.png', (330, 250, 850, 770), tmp / 'three_block_tower.png', bg=(255, 247, 229))

    prs = Presentation(str(source))
    s = prs.slides[0]
    by = {}
    for sh in s.shapes:
        by.setdefault(sh.name, []).append(sh)
    g = lambda n, i=0: by[n][i]

    # 1. course/date line in the header band (copy of the faculty line)
    fac = g('faculty')
    clone = copy.deepcopy(fac._element)
    fac._element.addnext(clone)
    new = [sh for sh in s.shapes if sh._element is clone][0]
    new.name = 'course line'
    set_text(new, 'Deep Learning course  •  December 2026')
    place(new, 10.1, 3.45)

    # 2. larger, same-episode intro frames
    names = ['1  Grasp and lift', '2  Carry toward the target', '3  Stack and release']
    set_text(g(names[0] + ' caption'), '1  Grasp the red cube')
    set_text(g(names[1] + ' caption'), '2  Lift and carry over the target')
    for cx, n, f in zip([4.33, 11.7, 19.06], names, ['pick', 'carry', 'stack']):
        swap_picture(s, g(n), tmp / f'intro_{f}.png', cx - 2.2, 9.25, 4.4, 2.5)
    set_text(g('task provenance'), 'Actual frames from one successful learned PPO-from-BC rollout (steps 16, 32, 54 of 54; same episode and camera); example only.')

    # 3. methods: drop hyperparameter detail
    set_text(g('method settings'),
             'Expert data: 200–600 episodes/condition; 80/20 split by whole episode.\n'
             'Imitation loss: sustained (constant weight) or decaying.\n'
             'Actor ramp: learning-rate warm-up over 100 or 400 rollouts.\n'
             'BC 40 epochs; PPO lr 3 × 10⁻⁴, batch 256, 4 envs × 512 steps.')

    # 4. learning results: BC-only bar and clearer caption
    swap_picture(s, g('two learning comparisons'), tmp / 'learning_results_v3.png', 12.24, 15.55, 10.09, 3.35)
    cap = g('learning result caption')
    set_text(cap, '±4 cm test: 304/400 vs 527/600. Sustained loss: 566/600 vs 0/600.\n'
                  '*BC alone: 13/150 on 50 development poses/seed, not the test set.\n'
                  'Separate studies; dots = seeds. Early collapse still occurred.')
    place(cap, 12.24, 18.95, 10.09, 0.85)
    for p in cap.text_frame.paragraphs:
        for r in p.runs: r.font.size = Inches(18 / 72)

    # 5. generalization: explain 98.2% vs 98.0%
    sc = g('generalization scope')
    set_text(sc, 'Reference: random positions, yaw ±45°. Positions ×1.5. 200 matched contexts; dots = seeds.')
    for p in sc.text_frame.paragraphs:
        for r in p.runs: r.font.size = Inches(20 / 72)

    # 6. three-block box: tighter, larger tower crop
    swap_picture(s, g('three block example'), tmp / 'three_block_tower.png', 12.25, 27.5, 1.95, 1.85)
    set_text(g('extension text'),
             '91/100 stable towers (held-out test) vs 74/100 at 40 epochs; one seed; 95% CI 83.8–95.2%.\n'
             'Network: grasp, move, place, release. Controller: pair selection, memory reset, withdrawal.\n'
             'DAgger-style correction pilot [4]: 0/100 (negative result).')
    place(g('extension text'), 14.45, 27.55, 8.0)

    # 7. conclusion mentions BC-only and three-block results; limits move under Next steps
    set_text(g('conclusion body'),
             'Demonstrations enabled reliable two-block stacking; BC alone was not enough (8.7% dev vs 87.8% with PPO). '
             'Sustained imitation improved final success, but position and orientation shifts limit generalization. '
             'Exploratory extension: 91% three-block towers with controller assistance (one seed).')
    cb = g('conclusion body')
    place(cb, 1.05, 30.38, 13.0, 1.3)
    for p in cb.text_frame.paragraphs:
        for r in p.runs: r.font.size = Inches(20.5 / 72)
    place(g('panel conclusion'), .75, 29.65, 21.89, 2.25)
    place(g('references'), .75, 32.1)
    place(g('repository label'), 17.0, 32.12); place(g('repository QR'), 21.4, 32.02)
    lim = g('limits')
    set_text(lim, 'Simulation • privileged state • fixed robot start • three-block: one assisted seed.')
    place(lim, 14.4, 31.32, 7.9, 0.5)
    for p in lim.text_frame.paragraphs:
        for r in p.runs: r.font.size = Inches(15 / 72)
    place(g('future heading'), 14.4, 29.82); place(g('future text'), 14.4, 30.38)

    # 8. speaker notes: provenance that was removed from the captions
    nf = s.notes_slide.notes_text_frame
    nf.add_paragraph().text = ('If asked: 98.2% is the reference condition re-evaluated on the OOD study contexts (200 per condition); '
                               'the earlier actor-ramp test gave 98.0% (588/600). The longer 400-rollout ramp missed the joint adoption rule. '
                               'BC-only 8.7% = 13/150 on 50 development poses per seed (1/50, 6/50, 6/50), not the 200-pose test.')

    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output))
    print('saved', output)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, default=ROOT / 'last_files/Poster_Block_Stacking_revised_v3.pptx')
    a = ap.parse_args()
    main(a.source, a.output)
