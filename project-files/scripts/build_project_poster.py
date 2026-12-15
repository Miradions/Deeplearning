"""Build the revised editable A1 poster from a supplied KU Leuven poster package.

Native PowerPoint text/shapes are retained; simulation/chart assets are embedded.
The original source file is never overwritten. Rendering/export is done by Office.
"""
from __future__ import annotations

import argparse
import json
import posixpath
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'results/poster-revision-20261215/assets'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
REL = 'http://schemas.openxmlformats.org/package/2006/relationships'
for prefix, uri in [('p', P), ('a', A), ('r', R)]:
    ET.register_namespace(prefix, uri)

NAVY, TEAL, CYAN, GOLD = '19384B', '1489A1', '48B4DF', 'EAB52F'
INK, MUTED, PALE, WHITE = '233F50', '557081', 'E9F1F6', 'FFFFFF'
EMU = 914400


def el(parent, ns, name, attrs=None, value=None):
    node = ET.SubElement(parent, f'{{{ns}}}{name}', attrs or {})
    node.text = value
    return node


class Poster:
    def __init__(self, tree, rels):
        self.tree, self.rels, self.next_id = tree, rels, 100
        self.images, self.bounds = {}, []
        self.sp = tree.find(f'{{{P}}}cSld/{{{P}}}spTree')
        for node in list(self.sp):
            if node.tag.rsplit('}', 1)[-1] not in ('nvGrpSpPr', 'grpSpPr'):
                self.sp.remove(node)

    def ident(self, name):
        self.next_id += 1
        return {'id': str(self.next_id), 'name': name}

    def xfrm(self, parent, x, y, w, h):
        xf = el(parent, A, 'xfrm')
        el(xf, A, 'off', {'x': str(round(x * EMU)), 'y': str(round(y * EMU))})
        el(xf, A, 'ext', {'cx': str(round(w * EMU)), 'cy': str(round(h * EMU))})

    def shape(self, name, x, y, w, h, color=WHITE, geometry='roundRect'):
        s = el(self.sp, P, 'sp')
        nv = el(s, P, 'nvSpPr')
        el(nv, P, 'cNvPr', self.ident(name)); el(nv, P, 'cNvSpPr'); el(nv, P, 'nvPr')
        pr = el(s, P, 'spPr'); self.xfrm(pr, x, y, w, h)
        geom = el(pr, A, 'prstGeom', {'prst': geometry})
        av = el(geom, A, 'avLst')
        if geometry == 'roundRect':
            el(av, A, 'gd', {'name': 'adj', 'fmla': 'val 4000'})
        el(el(pr, A, 'solidFill'), A, 'srgbClr', {'val': color})
        el(el(pr, A, 'ln'), A, 'noFill')
        return s

    def text(self, name, x, y, w, h, content, size=24, color=INK, bold=False, align='l', spacing=108):
        if '\n' not in content:
            h = max(h, size * 1.25 / 72)
        s = self.shape(name, x, y, w, h, geometry='rect')
        nv = s.find(f'{{{P}}}nvSpPr/{{{P}}}cNvSpPr'); nv.set('txBox', '1')
        pr = s.find(f'{{{P}}}spPr')
        fill = pr.find(f'{{{A}}}solidFill'); pr.remove(fill); el(pr, A, 'noFill')
        body = el(s, P, 'txBody')
        bp = el(body, A, 'bodyPr', {'wrap': 'square', 'lIns': '0', 'tIns': '0',
                                   'rIns': '0', 'bIns': '0', 'anchor': 't'})
        el(bp, A, 'noAutofit'); el(body, A, 'lstStyle')
        for line in content.split('\n'):
            p = el(body, A, 'p'); pp = el(p, A, 'pPr', {'algn': align})
            el(el(pp, A, 'lnSpc'), A, 'spcPct', {'val': str(spacing * 1000)})
            el(el(pp, A, 'spcAft'), A, 'spcPts', {'val': '0'})
            run = el(p, A, 'r'); rp = el(run, A, 'rPr', {'lang': 'en-US', 'sz': str(round(size * 100)),
                                                       'b': '1' if bold else '0'})
            el(el(rp, A, 'solidFill'), A, 'srgbClr', {'val': color})
            el(rp, A, 'latin', {'typeface': 'Arial'})
            el(run, A, 't', value=line)
            el(p, A, 'endParaRPr', {'lang': 'en-US', 'sz': str(round(size * 100))})
        self.bounds.append({'name': name, 'x': x, 'y': y, 'w': w, 'h': h,
                            'font_pt': size, 'text': content})
        return s

    def image(self, name, path, x, y, w, h):
        path = Path(path)
        with Image.open(path) as im:
            ratio = min(w / im.width, h / im.height)
            iw, ih = im.width * ratio, im.height * ratio
        x, y = x + (w - iw) / 2, y + (h - ih) / 2
        media_name = f'poster_revised_{len(self.images) + 1}.png'
        target = 'media/' + media_name
        rid = f'rIdPoster{len(self.images) + 1}'
        self.images['ppt/' + target] = path.read_bytes()
        ET.SubElement(self.rels, f'{{{REL}}}Relationship', {'Id': rid, 'Type': R + '/image', 'Target': '../' + target})
        pic = el(self.sp, P, 'pic'); nv = el(pic, P, 'nvPicPr')
        meta = self.ident(name); meta['descr'] = path.name
        el(nv, P, 'cNvPr', meta); el(el(nv, P, 'cNvPicPr'), A, 'picLocks', {'noChangeAspect': '1'}); el(nv, P, 'nvPr')
        fill = el(pic, P, 'blipFill'); el(fill, A, 'blip', {f'{{{R}}}embed': rid})
        el(el(fill, A, 'stretch'), A, 'fillRect')
        pr = el(pic, P, 'spPr'); self.xfrm(pr, x, y, iw, ih)
        el(el(pr, A, 'prstGeom', {'prst': 'rect'}), A, 'avLst')


def build(source, output):
    with zipfile.ZipFile(source) as z:
        files = {i.filename: (i, z.read(i.filename)) for i in z.infolist()}
    slide = ET.fromstring(files['ppt/slides/slide1.xml'][1])
    rels = ET.fromstring(files['ppt/slides/_rels/slide1.xml.rels'][1])
    # Keep the original QR code from the user's poster; it links the repository.
    qr = None
    for pic in slide.findall(f'.//{{{P}}}pic'):
        desc = pic.find(f'{{{P}}}nvPicPr/{{{P}}}cNvPr').get('descr', '')
        if desc == 'qr.png':
            rid = pic.find(f'{{{P}}}blipFill/{{{A}}}blip').get(f'{{{R}}}embed')
            rel = next(r for r in rels if r.get('Id') == rid)
            qr = ASSETS / 'repository_qr.png'
            qr.write_bytes(files[posixpath.normpath('ppt/slides/' + rel.get('Target'))][1])
    poster = Poster(slide, rels)
    W = 21383625 / EMU
    margin, gap = .75, .5
    cw = (W - 2 * margin - gap) / 2
    lx, rx, inner = margin, margin + cw + gap, cw - .6
    T, S, I = poster.text, poster.shape, poster.image
    # KU Leuven logo/header is inherited unchanged from the supplied master.
    T('faculty', 10.1, 2.85, 12.5, .5, 'Faculty of Engineering Technology, Campus Group T', 24, WHITE, align='r')
    T('title', .75, 4.75, W - 1.5, .87, 'Learning reliable two-block stacking', 50, NAVY, True, 'ctr')
    T('subtitle', .75, 5.66, W - 1.5, .50, 'Demonstrations, PPO and generalization in a simulated ALOHA arm', 28, MUTED, align='ctr')
    T('authors', .75, 6.20, W - 1.5, .46, 'Carlos Gourine  •  Valentino Yang', 26, NAVY, True, 'ctr')
    S('takeaway', .8, 6.78, W - 1.6, .55, GOLD)
    T('takeaway text', 1.0, 6.82, W - 2, .44, 'Reliable two-block stacking from demonstrations; generalization remains challenging.', 25, NAVY, True, 'ctr')

    S('panel introduction', lx, 7.55, W - 1.5, 5.1)
    T('introduction heading', lx + .3, 7.78, W - 2.1, .55, 'Introduction | Pick up, transfer, stack and release', 33, NAVY, True)
    T('research question', lx + .3, 8.39, W - 2.1, .45,
      'Can a state-based policy learn a stable stack and handle randomized cube positions and orientations?', 24)
    start = [1.05, 8.42, 15.79]
    for x, name, label in zip(start, ['task_pick_framed.png', 'detail_carry.png', 'detail_stack.png'],
                               ['1  Grasp and lift', '2  Carry toward the target', '3  Stack and release']):
        I(label, ASSETS / name, x, 8.93, 6.55, 2.75)
        T(label + ' caption', x, 11.80, 6.55, .44, label, 25, TEAL, True, 'ctr')
    for x in [7.77, 15.14]: S('task arrow', x, 10.02, .38, .28, TEAL, 'rightArrow')
    T('task provenance', lx + .3, 12.30, W - 2.1, .30,
      'Actual frames from one successful learned PPO-from-BC rollout. Carry/stack panels show closer views; example only.', 17, MUTED)

    S('panel environment', lx, 12.85, cw, 7.5)
    T('environment heading', lx + .3, 13.10, inner, .55, 'Dataset / Environment', 33, NAVY, True)
    T('environment key facts', lx + .3, 13.82, inner, .88,
      '4 cm cubes  •  51 state inputs (no images)  •  4 actions\nΔX / ΔY / ΔZ + gripper; simulator IK; 50 Hz; 6 s limit', 24)
    T('range heading', lx + .3, 14.86, inner, .4, 'Tested starting-position ranges', 26, TEAL, True)
    I('spawn region diagram', ASSETS / 'spawn_regions_compact.png', lx + .2, 15.35, 5.35, 4.15)
    T('explicit spawn ranges', lx + 5.8, 15.48, cw - 6.1, 3.85,
      'Red: X ±5 cm; Y ±10 cm\nBlue: X ±4 cm; Y ±10 cm\n\nBlue is randomized between episodes, but fixed during each episode.\n\n≥10 cm centre separation.\nLater movable yaw: ±45°.', 23, spacing=104)
    T('range caveats', lx + .3, 19.50, inner, .70,
      'Wide fixed-target study: red 10 × 20 cm region; blue fixed. Initial comparison: ±4 cm.\nShaded regions are cube-centre spawn ranges, not maximum arm reach.', 19, MUTED)

    S('panel methods', lx, 20.65, cw, 4.5)
    T('methods heading', lx + .3, 20.90, inner, .55, 'Methods | Three original approaches', 32, NAVY, True)
    bw = (inner - .3) / 3
    for j, (title, desc) in enumerate([
        ('1  Pure PPO', 'Learn by interaction\nLift-to-stack curriculum'),
        ('2  BC (imitation)', 'Imitate expert actions\nOffline supervised fit'),
        ('3  PPO from BC', 'Start from cloned actor\nRetain imitation loss')]):
        x = lx + .3 + j * (bw + .15)
        S('method card ' + title, x, 21.64, bw, 1.35, 'E8F2F7' if j != 2 else 'D7EEF5')
        T('method title ' + title, x + .12, 21.77, bw - .24, .38, title, 23, NAVY, True, 'ctr')
        T('method body ' + title, x + .10, 22.20, bw - .20, .68, desc, 20, INK, align='ctr')
    T('demonstration pipeline', lx + .3, 23.17, inner, .4, 'Scripted expert  →  demonstrations  →  BC  →  PPO fine-tuning', 23, TEAL, True, 'ctr')
    T('method settings', lx + .3, 23.76, inner, 1.10,
      'Expert data: 200–600 episodes/condition; 80/20 split by whole episode.\nMLPs 64 × 64; BC 40 epochs; PPO lr 3 × 10⁻⁴; batch 256.\nPPO: 4 envs × 512 steps; compare loss retention and 100/400-rollout ramps.', 20.5, spacing=104)

    S('panel evaluation', lx, 25.45, cw, 3.9)
    T('evaluation heading', lx + .3, 25.70, inner, .55, 'Evaluation | A released, stable stack', 32, NAVY, True)
    T('evaluation rules', lx + .3, 26.46, inner, 2.68,
      'Support + release + no robot contact; holding does not count.\nXY ≤1.5 cm; Z ≤0.9 cm; tilt ≤5°; low speed.\nAll success conditions hold for 10 steps (0.2 s).\nFinal checkpoints • deterministic actions • frozen normalization.\nSeparate development/test poses; no test-based tuning.\nWilson 95% intervals + paired exact McNemar tests.\nOriginal locked tests: 200 poses/policy; most use three seeds.', 21.5, spacing=105)

    S('panel learning results', rx, 12.85, cw, 7.0)
    T('learning heading', rx + .3, 13.10, inner, .55, 'Results | Learning two-block stacking', 32, NAVY, True)
    S('wide success badge', rx + .3, 13.87, inner, 1.24, 'E0F2EF')
    T('wide success number', rx + .48, 13.96, 3.24, 1.08, '99.2%', 62, '087D73', True)
    T('wide success scope', rx + 3.72, 13.96, inner - 3.65, 1.13,
      '595/600 outcomes across three seeds\nWide fixed target; zero yaw\nRed cube starts in a 10 × 20 cm region', 22, NAVY, spacing=104)
    I('two learning comparisons', ASSETS / 'learning_results.png', rx + .30, 15.25, inner, 3.65)
    T('learning result caption', rx + .3, 19.00, inner, .65,
      '±4 cm: 304/400 vs 527/600. Sustained loss: 566/600 vs 0/600.\nSeparate studies; dots show seeds. Early collapse still occurred.', 19.5, MUTED, spacing=104)

    S('panel generalization', rx, 20.15, cw, 6.3)
    T('generalization heading', rx + .3, 20.40, inner, .55, 'Results | Where does it generalize?', 32, NAVY, True)
    I('generalization comparison', ASSETS / 'generalization.png', rx + .3, 21.05, inner, 3.70)
    T('generalization scope', rx + .3, 24.94, inner, 1.30,
      'Reference: both positions randomized + canonical yaw (±45°).\n200 matched contexts/condition; three-seed pooling is descriptive.\nPosition ranges ×1.5; quarter-turns preserve cube geometry.\nLonger ramp missed joint adoption rule; encoding cause unproven.', 18.5, MUTED, spacing=104)

    S('panel extension', rx, 26.75, cw, 2.6, 'FFF7E5')
    T('extension heading', rx + .3, 26.97, inner, .45, 'Extra | Three-block exploratory extension', 27, NAVY, True)
    I('three block example', ASSETS / 'three_block_example.png', rx + .22, 27.56, 2.7, 1.55)
    T('extension text', rx + 3.03, 27.52, cw - 3.33, 1.72,
      '91/100 stable towers; one new GRU128 imitation seed.\n40 epochs: 74%; 80 epochs: 91% (CI 83.8–95.2%).\nController: pair selection, memory reset, withdrawal.\nNetwork: grasp, move, place and release.\nExpert corpus: 363/400 scenes. Correction pilot: 0/100.', 19.5, spacing=104)

    S('panel conclusion', lx, 29.65, W - 1.5, 1.9)
    T('conclusion heading', lx + .3, 29.85, 12.7, .5, 'Conclusion / Future Work', 32, NAVY, True)
    T('conclusion body', lx + .3, 30.48, 12.7, .8,
      'Demonstrations enabled reliable two-block stacking. Sustained imitation improved final success, but position and orientation shifts still limit generalization.', 23, spacing=104)
    T('limits', lx + .3, 31.24, 12.7, .23,
      'Simulation • privileged state • fixed robot start. Three-block result: one assisted seed.', 17, MUTED)
    T('future heading', 14.4, 29.94, 7.6, .42, 'Next steps', 27, TEAL, True)
    T('future text', 14.4, 30.50, 7.6, .84,
      'Symmetry-aware inputs; varied starts and physics;\nreplicate seeds; learn autonomous block selection.', 22, spacing=104)
    T('references', lx, 31.88, 16.4, .75,
      'References: Todorov et al., MuJoCo (2012); Zhao et al., ALOHA (2023); Schulman et al., PPO (2017);\nRoss et al., DAgger (2011); Rajeswaran et al., DAPG (2018); Raffin et al., Stable-Baselines3 (2021).', 14.5, MUTED, spacing=105)
    T('repository label', 17.0, 31.90, 4.0, .9,
      'Code, results and videos\ngithub.com/Miradions/Deeplearning\nLatest extension: branch lito', 16, NAVY, spacing=105)
    if qr:
        I('repository QR', qr, 21.40, 31.80, 1.0, 1.0)

    # Replace speaker notes, including the original incorrect cross-placement memory claim.
    notes_key = 'ppt/notesSlides/notesSlide1.xml'
    if notes_key in files:
        notes = ET.fromstring(files[notes_key][1])
        for shape in notes.findall(f'.//{{{P}}}sp'):
            ph = shape.find(f'{{{P}}}nvSpPr/{{{P}}}nvPr/{{{P}}}ph')
            if ph is None or ph.get('type') != 'body':
                continue
            tx = shape.find(f'{{{P}}}txBody')
            for old in list(tx):
                if old.tag == f'{{{A}}}p':tx.remove(old)
            note_text = [
                'MAIN STORY: Stable two-block stacking with randomized starts is the main project. Three blocks is a later exploratory extension.',
                '99.2% = 595/600, wide fixed target, zero yaw. Red X±5/Y±10cm. Blue fixed at nominal (8,50)cm. Later both-random training: blue X±4/Y±10cm; red same; >=10cm separation; movable yaw±45deg. Blue randomized between episodes but static within each episode. These are tested spawn ranges, not maximum reach.',
                '98.2% is the different OOD reference study, both positions randomized and canonical yaw. OOD positions scale ranges by1.5 within shared feasible contexts; quarter-turn yaw changes quaternion representation, not cube geometry. No sole encoding cause proven. Longer actor ramp did not pass its full adoption rule.',
                'Main paired comparisons: pure PPO76% vsPPO-from-BC87.8% on±4cm; sustained PPO imitation94.3% vs0% decay controls. Pooled counts descriptive, seed counts differ for original±4cm comparison.',
                'THREE BLOCKS: One new recurrent-BC seed91/100 vs74/100 at40epochs; paired p0.000221. Controller selects active pair, switches tasks, resets GRU memory PER PLACEMENT and performs final50-step withdrawal. GRU memory is WITHIN each placement, not across placements. Neural actions control grasp/lift/carry/place/release. Not autonomous sequencing. Negative correction pilot0/100 retained. Different test contexts and recipe from historical PPO transfer0/90.',
                'Original multi-seed PPO study ran on VSC; recurrent extension was trained locally. No claim that every model trained on VSC or that the 91% is controller-free.',
            ]
            for line in note_text:
                p = el(tx, A, 'p'); el(el(p, A, 'r'), A, 't', value=line)
        files[notes_key] = (files[notes_key][0], ET.tostring(notes, encoding='utf-8', xml_declaration=True))
    changes = {'ppt/slides/slide1.xml': ET.tostring(slide, encoding='utf-8', xml_declaration=True),
               'ppt/slides/_rels/slide1.xml.rels': ET.tostring(rels, encoding='utf-8', xml_declaration=True)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w') as z:
        for name, (info, data) in files.items():z.writestr(info, changes.get(name, data))
        for name, data in poster.images.items():z.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)
    (ASSETS.parent / 'text-layout.json').write_text(json.dumps(poster.bounds, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Created {output}; {len(poster.bounds)} editable text boxes, {len(poster.images)} images.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'last_files/Poster_Block_Stacking_revised.pptx')
    args = parser.parse_args()
    build(args.source, args.output)
