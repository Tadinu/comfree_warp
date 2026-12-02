"""User-approved version 1 period-sweep heatmaps."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from pypdf import PdfReader
import scienceplots

WIDTH_MM, HEIGHT_MM = 90.67693701, 106.5
MODELS = [("M1", "M1 Stiff MuJoCo"), ("M2", "M2 MuJoCo"),
          ("M6", "M3 ComFreeV2"), ("M3", "M4 ComFree"), ("M4", "M5 XPBD")]
COLORS = ["#e3eefc", "#86b6ef", "#2b79d7", "#114383", "#0a2447"]


def read_table(name, root):
    with (root / "paper_res" / name).open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ["control_dt_ms", "horizon_s", "running_mean", "terminal_mean",
                    "plan_ms", "solo_plan_ms"]:
            row[key] = float(row[key]) if row[key] else float("nan")
        row["cost"] = row["running_mean"] * 15 / 16 + row["terminal_mean"] / 16
    return rows


def cell_edges(horizons, top=None):
    lh = np.log(horizons)
    mid = (lh[1:] + lh[:-1]) / 2
    edges = np.exp(np.r_[2 * lh[0] - mid[0], mid, 2 * lh[-1] - mid[-1]])
    if top is not None:
        edges[-1] = top
    return edges


def runs(rows, model, periods):
    return [sorted((r for r in rows if r["model"] == model and r["control_dt_ms"] == p),
                   key=lambda r: r["horizon_s"]) for p in periods]


def render(repo_root, output_dir):
    ROOT=Path(repo_root)
    OUT=Path(output_dir)
    OUT.mkdir(parents=True,exist_ok=True)
    PDF=OUT/'period_sweep_heatmaps_v1.pdf'
    PNG=OUT/'period_sweep_heatmaps_v1.png'
    SOURCES=ROOT/'paper_res/figure_sources_v1'
    source_manifest=json.loads((SOURCES/'period_sweep_heatmaps_sources_v1.json').read_text())
    for name, digest in source_manifest['normalized_csv_sha256'].items():
        actual=hashlib.sha256((ROOT/'paper_res'/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
        if actual!=digest:
            raise ValueError(f'{name} differs from the approved v1 inputs; review before regenerating.')
    sync=read_table('Sync_period_sweep_summary.csv',ROOT)
    async_=read_table('Async_period_sweep_summary.csv',ROOT)
    expected=json.loads((SOURCES/'period_sweep_heatmaps_audit_v1.json').read_text())
    overleaf_errors=json.loads((SOURCES/'period_sweep_heatmaps_uncertainties_v1.json').read_text())
    assert overleaf_errors['user_authorized_reuse_of_displayed_errors']
    error_by_model = {r["source_model"]: r for r in overleaf_errors["entries"]}
    periods = sorted({r["control_dt_ms"] for r in sync + async_}, reverse=True)
    assert len(periods) == 15
    values = np.array([r["cost"] for r in sync + async_])
    assert np.isfinite(values).all()
    norm = colors.Normalize(float(values.min()), float(np.percentile(values, 95)), clip=True)
    cmap = colors.LinearSegmentedColormap.from_list("upstream_cost", COLORS)
    top = max(cell_edges(np.array([r["horizon_s"] for r in group]))[-1]
              for table in [sync, async_] for model in {r["model"] for r in table}
              for group in runs(table, model, periods) if group)
    x_ticks = [0, 4, 8, 11, 14]
    y_ticks = [.02, .1, .5]
    panel_records, annotations, meshes, frontier_lines, plot_axes = [], [], [], [], []
    row_labels, shared_auc_labels = [], []
    style = {"font.family": "serif", "font.serif": ["Liberation Serif"],
             "font.size": 6.2, "mathtext.fontset": "stix", "text.usetex": False,
             "axes.linewidth": .4, "axes.labelsize": 6.7,
             "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
             "xtick.major.width": .4, "ytick.major.width": .4,
             "xtick.top": False, "ytick.right": False,
             "xtick.direction": "in", "ytick.direction": "in",
             "xtick.minor.visible": False, "ytick.minor.visible": False,
             "figure.dpi": 160, "savefig.bbox": None,
             "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white"}
    with plt.style.context(["science", "ieee", "no-latex"]), plt.rc_context(style):
        fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))

        def rectangle(x, y, w, h):
            return [x / WIDTH_MM, y / HEIGHT_MM, w / WIDTH_MM, h / HEIGHT_MM]

        left, right, gap = 9.0, 89.7, 3.0
        panel_width = (right - left - gap) / 2
        grid = GridSpec(5, 2, figure=fig, left=left / WIDTH_MM, right=right / WIDTH_MM,
                        bottom=7.8 / HEIGHT_MM, top=91.5 / HEIGHT_MM,
                        wspace=gap / panel_width, hspace=.24)
        for row_index, (source_model, display_model) in enumerate(MODELS):
            sy = runs(sync, source_model, periods)
            ay = runs(async_, source_model, periods)
            assert all(sy) and all(ay)
            assert sum(map(len, sy)) == sum(map(len, ay)) == 199
            limit, edge_limit, all_feasible = [], [], []
            for period, s, a in zip(periods, sy, ay):
                assert [r["horizon_s"] for r in s] == [r["horizon_s"] for r in a]
                ok = np.array([r["solo_plan_ms"] <= period for r in s])
                first_failure = next((i for i, value in enumerate(ok) if not value), len(ok))
                assert not ok[first_failure:].any(), "Nonmonotone real-time feasibility requires review"
                limit.append(s[first_failure - 1]["horizon_s"] if first_failure else 0.)
                all_feasible.append(first_failure == len(s))
                horizons = np.array([r["horizon_s"] for r in s])
                edge_limit.append(float(cell_edges(horizons, top)[first_failure]))
                assert (horizons[ok] < edge_limit[-1]).all()
                assert (horizons[~ok] > edge_limit[-1]).all()
            assert min(limit) > 0, "Zero feasible limit needs explicit log-axis handling"
            audited_edges = {b["period_ms"]: b["drawn_boundary_edge_s"]
                             for b in expected["sync"]["per_model"][source_model]["boundary"]}
            # The source renderer replaces the last cell edge with the shared panel top.
            # The earlier audit stored natural edges, so account for fully feasible columns.
            assert np.allclose(edge_limit, [top if full else audited_edges[p]
                                           for p, full in zip(periods, all_feasible)], rtol=1e-12)
            assert np.allclose(limit, [b["last_feasible_horizon_s"]
                                      for b in expected["sync"]["per_model"][source_model]["boundary"]])
            step_x = np.repeat(np.arange(len(periods)), 2) + np.tile([-.5, .5], len(periods))
            step_y = np.repeat(edge_limit, 2)
            assert ((np.diff(step_x) == 0) | (np.diff(step_y) == 0)).all()
            assert (step_x[0], step_x[-1]) == (-.5, len(periods) - .5)
            frequency = 1000 / np.array(periods)
            auc = float(np.sum(np.diff(frequency) * (np.array(limit[:-1]) + limit[1:]) / 2))
            assert np.isclose(auc, expected["sync"]["per_model"][source_model]["auc_hz_s"])
            grid_box = grid[row_index, 0].get_position(fig)
            panel_top = grid_box.y1 * HEIGHT_MM
            paper_id, model_name = display_model.split(" ", 1)
            row_labels.append(fig.text(left / WIDTH_MM, (panel_top + .85) / HEIGHT_MM,
                                       display_model, fontsize=6.6, color="black", ha="left", va="baseline"))
            for column, (mode, groups) in enumerate([("sync", sy), ("async", ay)]):
                ax = fig.add_subplot(grid[row_index, column])
                plot_axes.append(ax)
                for j, group in enumerate(groups):
                    h = np.array([r["horizon_s"] for r in group])
                    z = np.array([r["cost"] for r in group])
                    mesh = ax.pcolormesh([j - .5, j + .5], cell_edges(h, top), z[:, None],
                                        cmap=cmap, norm=norm, shading="flat", edgecolors="face",
                                        linewidth=.12, antialiased=False, rasterized=True)
                    assert np.array_equal(mesh.get_array().reshape(-1), z)
                    meshes.append(mesh)
                line, = ax.plot(step_x, step_y, color="#bd3f42", lw=.55,
                                solid_joinstyle="miter", solid_capstyle="butt", zorder=5)
                line.set_path_effects([effects.Stroke(linewidth=.7, foreground="white"), effects.Normal()])
                frontier_lines.append(line)
                rows = [r for group in groups for r in group]
                minimum = min(rows, key=lambda r: r["cost"])
                assert np.isclose(minimum["cost"], expected[mode]["per_model"][source_model]["min"]["whole_cost"])
                mx, my = periods.index(minimum["control_dt_ms"]), minimum["horizon_s"]
                mark, = ax.plot(mx, my, marker="o", ms=2.3, mew=.5, mec="#171717",
                                mfc="white", linestyle="none", zorder=8)
                mark.set_path_effects([effects.Stroke(linewidth=.95, foreground="white"), effects.Normal()])
                existing = error_by_model[source_model][mode]
                assert f"{minimum['cost']:.2f}" == existing["minimum_cost_display"]
                text = f"Min. cost: {minimum['cost']:.2f} ± {existing['uncertainty_display']}"
                annotation = ax.text(.035, .20, text, transform=ax.transAxes, ha="left", va="bottom",
                                     fontsize=5.4, color="black", linespacing=1.1, zorder=10)
                annotations.append((ax, annotation, groups))
                if column == 0:
                    assert f"{auc:.1f}" == error_by_model[source_model]["sync_auc_display_hz_s"]
                    auc_label = ax.text(.035, .04, f"Sync AUC: {auc:.1f} Hz·s",
                                        transform=ax.transAxes, ha="left", va="bottom",
                                        fontsize=5.0, color="black", zorder=10)
                    shared_auc_labels.append(auc_label)
                    annotations.append((ax, auc_label, groups))
                ax.set_yscale("log")
                ax.set_ylim(.0075, top)
                ax.set_xlim(-.5, len(periods) - .5)
                ax.set_yticks(y_ticks)
                ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
                ax.yaxis.set_minor_locator(ticker.NullLocator())
                ax.set_xticks(x_ticks, labels=[f"{1000 / periods[j]:.3g}" for j in x_ticks])
                ax.tick_params(length=0, pad=1.2, labelleft=(column == 0), labelbottom=(row_index == 4))
                ax.spines[["top", "right"]].set_visible(False)
                ax.spines["left"].set_visible(column == 0)
                ax.spines["bottom"].set_visible(row_index == 4)
                for spine in ax.spines.values():
                    spine.set_color("black")
                ax.tick_params(axis="y", length=1.2 if column == 0 else 0, colors="black")
                ax.tick_params(axis="x", length=1.4 if row_index == 4 else 0, colors="black")
                panel_records.append({"source_model": source_model, "display_model": display_model,
                                      "mode": mode, "cells": len(rows),
                                      "minimum": {"cost": minimum["cost"], "period_ms": minimum["control_dt_ms"],
                                                  "frequency_hz": 1000 / minimum["control_dt_ms"],
                                                  "horizon_s": my, "source_file": minimum["file"]},
                                      "sync_auc_hz_s": auc, "sync_limit_s": limit,
                                      "sync_boundary_edge_s": edge_limit,
                                      "sync_boundary_step_x": step_x.tolist(),
                                      "sync_boundary_step_y": step_y.tolist()})
            assert np.array_equal(frontier_lines[-2].get_xdata(), frontier_lines[-1].get_xdata())
            assert np.array_equal(frontier_lines[-2].get_ydata(), frontier_lines[-1].get_ydata())

        fig.text(.5 / WIDTH_MM, 49.65 / HEIGHT_MM, "Planning horizon [s]", fontsize=6.7,
                 ha="left", va="center", rotation=90)
        fig.text((left + (right - left) / 2) / WIDTH_MM, .7 / HEIGHT_MM,
                 "Control frequency [Hz]", fontsize=6.7, ha="center", va="bottom")
        column_headers = []
        for col, name in enumerate(["Sync", "Async"]):
            column_headers.append(fig.text(
                (left + col * (panel_width + gap) + panel_width / 2) / WIDTH_MM,
                96.2 / HEIGHT_MM, name, fontsize=7.4, fontweight="normal", ha="center", va="bottom"))
        fig.text(47.1 / WIDTH_MM, 104.0 / HEIGHT_MM, "Cost", fontsize=6.0, ha="right", va="center")
        cax = fig.add_axes(rectangle(49.2, 103.5, 37.5, 1.1))
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
        cb.set_ticks([56, 58, 60, 62, norm.vmax], labels=["56", "58", "60", "62", "≥63.9"])
        cb.ax.tick_params(labelsize=5.6, length=.8, width=.4, pad=.8)
        cb.outline.set_visible(False)
        handles = [Line2D([], [], color="#bd3f42", lw=.55,
                          label="Sync real-time limit"),
                   Line2D([], [], marker="o", ms=2.3, mec="#171717", mfc="white",
                          mew=.5, linestyle="none", label="Minimum cost")]
        legend = fig.legend(handles=handles, loc="upper left",
                            bbox_to_anchor=(left / WIDTH_MM, 105.5 / HEIGHT_MM), ncol=1, frameon=False,
                            fontsize=5.8, handlelength=1.8, columnspacing=2.5, labelspacing=.2,
                            handletextpad=.5, borderaxespad=0, borderpad=0)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for i, label in enumerate(row_labels):
            label_box = label.get_window_extent(renderer)
            auc_box = shared_auc_labels[i].get_window_extent(renderer)
            min_box = annotations[3*i][1].get_window_extent(renderer)
            assert min_box.y0 > auc_box.y1 + .2, "Minimum and AUC overlap"
            panel_box = plot_axes[2*i].get_window_extent(renderer)
            assert label_box.y0 > panel_box.y1 + .5, "Row heading touches data"
            if i > 0:
                previous_panel = plot_axes[2*(i-1)].get_window_extent(renderer)
                assert label_box.y1 < previous_panel.y0 - .5, "Row heading touches preceding panel"
        assert legend.get_window_extent(renderer).y0 > max(
            t.get_window_extent(renderer).y1 for t in column_headers) + 1, "Legend overlaps column headings"
        width_px, height_px = fig.canvas.get_width_height()
        clipped = []
        for text_artist in fig.findobj(matplotlib.text.Text):
            if not text_artist.get_visible() or not text_artist.get_text():
                continue
            box = text_artist.get_window_extent(renderer)
            if box.width and box.height and (box.x0 < -.5 or box.y0 < -.5 or
                                            box.x1 > width_px + .5 or box.y1 > height_px + .5):
                clipped.append(text_artist.get_text())
        assert not clipped, f"Text outside bounds: {clipped}"
        for ax in plot_axes:
            for labels, axis in [(ax.get_xticklabels(), "x"), (ax.get_yticklabels(), "y")]:
                boxes = [t.get_window_extent(renderer) for t in labels if t.get_visible()]
                boxes.sort(key=lambda b: b.x0 if axis == "x" else b.y0)
                assert all((a.x1 + .7 < b.x0 if axis == "x" else a.y1 + .5 < b.y0)
                           for a, b in zip(boxes, boxes[1:])), f"Overlapping {axis} ticks"
        for ax, text_artist, groups in annotations:
            box = text_artist.get_window_extent(renderer)
            (x0, _), (x1, h1) = ax.transData.inverted().transform([[box.x0, box.y0], [box.x1, box.y1]])
            relevant = [j for j in range(len(groups)) if x1 > j - .5 and x0 < j + .5]
            floor = min(cell_edges(np.array([r["horizon_s"] for r in groups[j]]), top)[0] for j in relevant)
            assert h1 < floor, f"Annotation covers data: {text_artist.get_text()}, {h1=} {floor=}"
        assert sum(int(m.get_array().size) for m in meshes) == 1990
        fig.savefig(PDF, bbox_inches=None, dpi=600, metadata={"Title": "Period sweep - Overleaf errors and in-panel Sync AUC",
                    "Subject": "1990 original sampled cells; sync real-time limit shared by both columns"})
        fig.savefig(PNG, dpi=360, bbox_inches=None)
        plt.close(fig)

    pdf = PdfReader(PDF)
    assert len(pdf.pages) == 1
    page = pdf.pages[0]
    page_mm = [float(page.mediabox.width) * 25.4 / 72, float(page.mediabox.height) * 25.4 / 72]
    assert np.allclose(page_mm, [WIDTH_MM, HEIGHT_MM], atol=.001)
    font_resources = page["/Resources"]["/Font"].get_object()
    fonts = []
    for font in font_resources.values():
        obj = font.get_object()
        assert obj["/Subtype"] == "/Type0"
        descendant = obj["/DescendantFonts"][0].get_object()
        descriptor = descendant["/FontDescriptor"].get_object()
        assert "/FontFile2" in descriptor
        fonts.append({"base_font": str(obj["/BaseFont"]), "type": str(obj["/Subtype"]), "embedded": True})
    caption = (
        "Trajectory-cost heatmaps for synchronous (left) and asynchronous (right) planning. "
        "Rows show M1 Stiff MuJoCo, M2 MuJoCo, M3 ComFreeV2, M4 ComFree, and M5 XPBD. "
        "Colour represents C = 15 running_mean / 16 + terminal_mean / 16; lower is better. "
        "Horizon is logarithmic; columns retain the original equal-width discrete period layout. "
        "Uncoloured regions were not sampled. Open circles mark the lowest sampled mean cost in each panel. "
        "Fine red staircases in both columns follow the upper grid-cell edges of the contiguous feasible "
        "region where solo_plan_ms <= period in the synchronous sweep. In-panel Sync AUC labels, in Hz*s, "
        "summarize this shared synchronous reference, not the asynchronous timing capacity. "
        "Sync AUC is the trapezoidal integral of the longest feasible sampled horizons over physical "
        "control frequency, in Hz*s; it is not the geometric area under the displayed grid-edge staircase. "
        "The shared original colour normalization includes all source table rows "
        "and saturates above their 95th percentile. Each sampled cell summarizes 10 initial states; "
        "Displayed plus/minus values are copied unchanged from the existing Overleaf figure, as authorized; "
        "they have not been reclassified as SE, SD or confidence intervals.\n")
    (OUT / "period_sweep_heatmaps_v1_caption.txt").write_text(caption.replace("Shared row-header", "Shared plain row-header"))
    manifest = {"status": "user_approved_v1", "source": source_manifest,
                "rendered_cells": 1990, "source_values_modified": False,
                "metric": "15/16 running_mean + 1/16 terminal_mean",
                "uncertainty": "copied unchanged from existing Overleaf display with user authorization; no SE/SD/CI reclassification",
                "uncertainty_source": overleaf_errors,
                "colour_scale": {"type": "linear", "vmin": norm.vmin, "vmax": norm.vmax,
                                 "clip": True, "normalization_rows": len(values), "palette": COLORS},
                "axis_geometry": "upstream equal-width period columns and logarithmic horizon cell edges retained",
                "boundary_change": "restored upstream grid-edge staircase computed from Sync; identical in both columns",
                "auc": "unchanged trapezoid over physical frequency Hz and longest feasible sampled horizons s; distinct from drawn cell-edge staircase area",
                "figure_mm": page_mm, "fonts": fonts, "panels": panel_records,
                "skill": {"repository": "https://github.com/Panda-dda/Scientific-Visualization", "techniques": ["T01", "M01", "S01", "E01", "E02"],
                          "reference": "https://github.com/Panda-dda/Scientific-Visualization"},
                "style_library": {"name": "SciencePlots", "version": importlib.metadata.version("SciencePlots"), "base": ["science", "ieee", "no-latex"], "overrides": style},
                "layout": {"style": "single-column serif manuscript layout, horizontal colourbar, shared plain row headings, 5x2 GridSpec", "model_labels": "regular serif model names and IDs, no grey background bands",
                           "shared_auc": "only inside Sync panel lower-left unsampled whitespace, below minimum cost, 5.0pt, no box",
                           "minimum_annotations": "Min. cost plus/minus existing Overleaf error, same position in both columns at axes(.035,.20), 5.4pt",
                           "x_ticks": "frequency only; discrete source periods and column widths unchanged",
                           "y_ticks_s": y_ticks,
                           "frontier_linewidth_pt": .55, "frontier_style": "solid staircase with thin white under-stroke",
                           "minimum_markersize_pt": 2.3},
                "qa": {"original_values_in_all_meshes": "passed", "minimum_and_auc_against_audit": "passed",
                       "identical_sync_async_boundaries": "passed",
                       "all_boundary_segments_horizontal_or_vertical": "passed",
                       "sync_cell_edges_against_audit_with_upstream_shared_top_rule": "passed", "text_clipping": "passed",
                       "tick_overlap": "passed", "legend_header_overlap": "passed",
                       "model_auc_and_adjacent_panel_overlap": "passed",
                       "annotations_do_not_cover_data": "passed",
                       "pdf_font_embedding_and_dimensions": "passed"},
                "versions": {"matplotlib": matplotlib.__version__, "numpy": np.__version__},
                "files": {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                          for p in [PDF, PNG, ROOT / "paper_res/Sync_period_sweep_summary.csv",
                                    ROOT / "paper_res/Async_period_sweep_summary.csv", Path(__file__)]}}
    (OUT / "period_sweep_heatmaps_v1_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"png": str(PNG), "pdf": str(PDF), "size_mm": page_mm,
                      "cells": 1990, "fonts": fonts}, ensure_ascii=False))
