"""Version 1 contact-sweep figure following Panda's scientific-visualization skill.

Uses T01 (font coordination), M01 (GridSpec), L01 (physical label offsets),
and E01/E02 (physical export and selective rasterization). No upstream writes.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.patheffects as pe
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.gridspec import GridSpec
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import NullLocator
import numpy as np
import scienceplots
from pypdf import PdfReader

WIDTH, HEIGHT = 90.682146638194, 73.5
PALETTE = ['#e3eefc', '#86b6ef', '#2b79d7', '#114383', '#0a2447']
STEM = 'contact_param_sweep_v1'
MARKER_SIZE = (.90, .80)
MARKER_INK_PT = .34
MARKER_WHITE_PT = .70
MARKER_COLOR = '#000000'


def compact(v):
    if v == 0:
        return '0'
    if abs(v) < .001:
        mant, exponent = f'{v:.1e}'.split('e')
        return f'{mant.rstrip("0").rstrip(".")}e{int(exponent)}'
    return f'{v:.3g}'


def render(repo_root, output_dir):
    ROOT=Path(repo_root)
    OUT=Path(output_dir)
    OUT.mkdir(parents=True,exist_ok=True)
    DATA=json.loads((ROOT/'paper_res/figure_sources_v1/contact_param_sweep_v1.json').read_text())
    values = np.array([float(r[2]) for p in DATA['panels'] for r in p['rows']])
    assert values.size == 900 and np.isfinite(values).all()
    norm = colors.Normalize(values.min(), values.max())
    cmap = colors.LinearSegmentedColormap.from_list('upstream_blue', PALETTE)
    settings = {
        'font.family': 'serif', 'font.serif': ['Liberation Serif'],
        'font.size': 7, 'mathtext.fontset': 'stix',
        'axes.titlesize': 7.4, 'axes.labelsize': 6.8,
        'axes.linewidth': .4, 'xtick.labelsize': 6.2, 'ytick.labelsize': 6.2,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.major.size': 1.7, 'ytick.major.size': 1.7,
        'xtick.major.width': .4, 'ytick.major.width': .4,
        'xtick.top': False, 'ytick.right': False,
        'xtick.minor.visible': False, 'ytick.minor.visible': False,
        'axes.labelpad': 2, 'axes.titlepad': 3.0,
        'pdf.fonttype': 42, 'text.usetex': False,
        'figure.dpi': 160, 'savefig.bbox': None,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    }
    axes, meshes, marks, panel_records, marker_regions = [], [], [], [], []
    with plt.style.context(['science', 'ieee', 'no-latex']), plt.rc_context(settings):
        fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
        grid = GridSpec(2, 2, figure=fig, left=.12, right=.915,
                        bottom=.105, top=.93, wspace=.42, hspace=.42)
        for i, panel in enumerate(DATA['panels']):
            ax = fig.add_subplot(grid[i // 2, i % 2])
            axes.append(ax)
            rows = panel['rows']
            xs = sorted({float(r[0]) for r in rows})
            ys = sorted({float(r[1]) for r in rows})
            xi, yi = {x:i for i,x in enumerate(xs)}, {y:i for i,y in enumerate(ys)}
            z = np.full((len(ys), len(xs)), np.nan)
            assert len(rows) == len(xs) * len(ys) == 225
            for r in rows:
                assert np.isnan(z[yi[float(r[1])], xi[float(r[0])]])
                z[yi[float(r[1])], xi[float(r[0])]] = float(r[2])
            assert np.isfinite(z).all()
            mesh = ax.pcolormesh(np.arange(16)-.5, np.arange(16)-.5, z,
                                 cmap=cmap, norm=norm, shading='flat',
                                 edgecolors='none', antialiased=False, rasterized=True)
            meshes.append(mesh)
            assert np.array_equal(mesh.get_array().reshape(z.shape), z)
            nominal = [r for r in rows if r[3]]
            assert len(nominal) == 1
            n = nominal[0]
            nx, ny = xi[float(n[0])], yi[float(n[1])]
            marker_origin = (nx-MARKER_SIZE[0]/2, ny-MARKER_SIZE[1]/2)
            # User reference: a thin continuous pure-white frame with fine black
            # dashes on the same centreline. Interior remains the unmodified data.
            ink=MARKER_COLOR
            x0,y0=marker_origin; mw,mh=MARKER_SIZE
            backing=Rectangle(marker_origin,mw,mh,fill=False,edgecolor='white',
                              linewidth=MARKER_WHITE_PT,joinstyle='miter',
                              antialiased=True,zorder=5.9)
            ax.add_patch(backing)
            vertices=[]; codes=[]
            # Balanced short dashes; each side starts/ends with equal white gaps.
            for count,horizontal in [(5,True),(4,False)]:
                for j in range(count):
                    a=(j+.25)/count; b=(j+.75)/count
                    if horizontal:
                        pairs=[((x0+a*mw,y0),(x0+b*mw,y0)),
                               ((x0+a*mw,y0+mh),(x0+b*mw,y0+mh))]
                    else:
                        pairs=[((x0,y0+a*mh),(x0,y0+b*mh)),
                               ((x0+mw,y0+a*mh),(x0+mw,y0+b*mh))]
                    for v0,v1 in pairs:
                        vertices.extend([v0,v1]);codes.extend([MplPath.MOVETO,MplPath.LINETO])
            dashes=PathPatch(MplPath(vertices,codes),fill=False,
                             linewidth=MARKER_INK_PT,edgecolor=ink,
                             capstyle='butt',antialiased=True,zorder=6)
            ax.add_patch(dashes)
            marker=backing
            marks.append(marker)
            ax.set(xlim=(-.5,14.5),ylim=(-.5,14.5))
            xt = {'M2':[0,5,9,14], 'M6':[0,5,9,14],
                  'M3':[0,7,10,14], 'M4':[0,5,10,14]}[panel['source_model']]
            yt = {'M2':[0,3,7,10,14], 'M6':[0,3,7,10,14],
                  'M3':[0,4,7,10,14], 'M4':[0,3,8,14]}[panel['source_model']]
            ax.set_xticks(xt, [compact(xs[t]) for t in xt])
            ax.set_yticks(yt, [compact(ys[t]) for t in yt])
            if panel['source_model'] == 'M6':
                ax.set_xlabel(r'$\alpha$')
                ax.set_ylabel(r'$\gamma$')
            else:
                ax.set_xlabel(panel['xlabel'])
                ax.set_ylabel(panel['ylabel'])
            if panel['source_model'] == 'M3':
                # Display factor is explicit; cell geometry and values are unchanged.
                ax.set_yticks([0,4,7,10,14],
                             [f'{ys[t]/1e-3:.3g}' for t in [0,4,7,10,14]])
                ax.set_ylabel(r'Damping ($\times 10^{-3}$)')
            if panel['source_model'] == 'M4':
                ax.set_yticks(yt, ['0',r'$10^{-7}$',r'$10^{-5}$',r'$10^{-3}$'])
            ax.set_title(f"{panel['paper_model']} {panel['title']}", fontweight='normal')
            ax.tick_params(pad=1.7)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.spines[['top','right']].set_visible(False)
            for spine in ax.spines.values():
                spine.set_color('black')
            bounds=ax.get_position().bounds
            panel_records.append({'model':f"{panel['paper_model']} {panel['title']}",
                                  'source_model':panel['source_model'],'cells':int(z.size),
                                  'nominal_marker_color':ink,'nominal_marker_backing':'#ffffff',
                                  'nominal':{'x':float(n[0]),'y':float(n[1]),'regret':float(n[2]),'source_csv_row':n[4]},
                                  'panel_mm':[bounds[2]*WIDTH,bounds[3]*HEIGHT],
                                  'display_only_scaling':1e3 if panel['source_model']=='M3' else 1})
        cax = fig.add_axes([.946,.142,.012,.754])
        cb = fig.colorbar(meshes[0],cax=cax,ticks=[2,4,6,8])
        cb.ax.tick_params(labelsize=6.2, length=1.3,width=.4,pad=1.4)
        cb.outline.set_visible(False)
        cb.ax.set_title('Regret', fontsize=6.5, pad=6)
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        wp,hp=fig.canvas.get_width_height()
        text_boxes=[]
        for t in fig.findobj(matplotlib.text.Text):
            if not t.get_visible() or not t.get_text():
                continue
            b=t.get_window_extent(renderer)
            if b.width and b.height:
                text_boxes.append((t.get_text(), b))
        clipping=[s for s,b in text_boxes if b.x0<-.5 or b.y0<-.5 or b.x1>wp+.5 or b.y1>hp+.5]
        assert not clipping, clipping
        collisions=[]
        for i,(sa,a) in enumerate(text_boxes):
            for sb,b in text_boxes[i+1:]:
                if a.overlaps(b):
                    collisions.append([sa,sb])
        assert not collisions, collisions
        for ax,marker in zip(axes,marks):
            b=ax.get_window_extent(renderer);m=marker.get_window_extent(renderer)
            half_stroke=MARKER_WHITE_PT*fig.dpi/72/2
            assert m.x0-half_stroke>=b.x0 and m.x1+half_stroke<=b.x1
            assert m.y0-half_stroke>=b.y0 and m.y1+half_stroke<=b.y1
            marker_regions.append([m.x0/fig.bbox.width, m.y0/fig.bbox.height,
                                   m.x1/fig.bbox.width, m.y1/fig.bbox.height])
        for suffix,dpi in [('pdf',600),('png',360)]:
            fig.savefig(OUT/f'{STEM}.{suffix}',dpi=dpi,bbox_inches=None,
                        metadata={'Title':'Contact parameter sweep - fine white frames with black dashes'} if suffix=='pdf' else None)
        plt.close(fig)
    page=PdfReader(OUT/f'{STEM}.pdf').pages[0]
    actual_mm=[float(page.mediabox.width)*25.4/72,float(page.mediabox.height)*25.4/72]
    assert np.allclose(actual_mm,[WIDTH,HEIGHT],atol=.001)
    fonts=[]
    for f in page['/Resources']['/Font'].get_object().values():
        f=f.get_object()
        assert f['/Subtype']=='/Type0'
        desc=f['/DescendantFonts'][0].get_object()['/FontDescriptor'].get_object()
        assert '/FontFile2' in desc
        fonts.append(str(f['/BaseFont']))
    provenance={'status':'user_approved_v1',
                'user_selected_base':'figure01_contact_param_sweep_v8_panda',
                'change_scope':'nominal box appearance only; all other visual elements retained',
                'nominal_marker':{'size_in_cells':MARKER_SIZE,'linewidth_pt':MARKER_INK_PT,
                                  'underlay':{'color':'#ffffff','linestyle':'solid','linewidth_pt':MARKER_WHITE_PT},'line_color':MARKER_COLOR,'uniform_across_panels':True,
                                  'dash_layout':'five short dashes per horizontal edge, four per vertical edge; symmetric gaps', 'centres_unchanged':True,
                                  'path_bounds_in_figure_fraction':marker_regions},
                'repository':DATA['repository'],'commit':DATA['commit'],
                'source_csv_path':DATA['source_path'],'source_csv_blob_sha':DATA['source_blob_sha'],
                'values_unchanged':True,'source_values':900,'missing_cells':0,
                'palette':PALETTE,'normalization':{'type':'linear','minimum':float(norm.vmin),'maximum':float(norm.vmax)},
                'axis_geometry':'unchanged equal-width sampled-parameter cells',
                'figure_mm':actual_mm,'panels':panel_records,
                'font':{'family':'Liberation Serif','resolved':findfont(FontProperties(family='Liberation Serif'),fallback_to_default=False),'math':'STIX','pdf_embedded_fonts':fonts},
                'style':{'library':'SciencePlots','version':importlib.metadata.version('SciencePlots'),'base':['science','ieee','no-latex'],'overrides':settings},
                'skill':{'repository':'https://github.com/Panda-dda/Scientific-Visualization','techniques':['T01','M01','L01','E01','E02']},
                'checks':{'numeric_mesh_equality':'passed','text_clipping':'passed','text_overlap':'passed','nominal_outline_inside_axes':'passed','physical_pdf_size':'passed','pdf_font_embedding':'passed'},
                'versions':{'matplotlib':matplotlib.__version__,'numpy':np.__version__}}
    (OUT/f'{STEM}_manifest.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    (OUT/f'{STEM}_caption.txt').write_text('Contact-parameter sensitivity for cube reorientation. All panels share the original linear mean-regret scale. Fine pure-white rectangular outlines overlaid with black short dashes mark nominal parameter pairs consistently in all four panels. The outlined interiors retain their original data colors. Axes retain equal-width sampled-parameter cells. The ComFree damping tick labels are multiplied by 10^-3; all other labels retain source units. Lower regret is better.\n')
    print(json.dumps({'output':str(OUT),'size_mm':actual_mm,'panels':panel_records,'fonts':fonts},ensure_ascii=False))
