import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

from pathlib import Path
import hashlib
import importlib.util
import inspect
import io
import json
import shutil
import sys
import fitz
import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(sys.argv[1]).resolve()
STYLE = Path(__file__).resolve().parent
MAP_SOURCE = STYLE
sys.path.insert(0, str(MAP_SOURCE))
import malacca_disruption_figures as maps
import hormuz_scenario_analysis as hormuz
maps.plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
hormuz.plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})


def offline_basemap():
    def draw(ax, **kwargs):
        from mpl_toolkits.basemap import Basemap
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Polygon
        from pyproj import Transformer
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        geo = Basemap(projection='cyl', resolution='c')
        trans = Transformer.from_crs('EPSG:4326', 'ESRI:54030', always_xy=True)
        ax.set_facecolor('#e6eff1')
        for (lon, lat), kind in zip(geo.coastpolygons, geo.coastpolygontypes):
            x, y = trans.transform(lon, lat)
            ax.add_patch(Polygon(np.column_stack([x, y]), closed=True,
                                 facecolor='#f1eee8' if kind not in (2, 4) else '#e6eff1',
                                 edgecolor='none', linewidth=0, zorder=-1, clip_on=True))
        def transformed_segments(segments):
            output = []
            for segment in segments:
                points = np.asarray(segment, dtype=float)
                if len(points) < 2: continue
                x, y = trans.transform(points[:, 0], points[:, 1])
                xy = np.column_stack([x, y])
                cuts = np.flatnonzero(np.hypot(np.diff(x), np.diff(y)) > 12_000_000) + 1
                output.extend(part for part in np.split(xy, cuts) if len(part) > 1)
            return output
        ax.add_collection(LineCollection(transformed_segments(geo.coastsegs),
                                         colors='#b6bfbb', linewidths=.28, zorder=0, clip_on=True))
        geo.cntrysegs, _ = geo._readboundarydata('countries')
        ax.add_collection(LineCollection(transformed_segments(geo.cntrysegs),
                                         colors='#cbd1ce', linewidths=.20, zorder=0, clip_on=True))
        ax.set_xlim(xlim); ax.set_ylim(ylim)
    return draw


def save_to_paper(source, relative):
    destination = PAPER / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def colour_ticks(low, high):
    return [low, low / 2, 0, high / 2, high]


def configure_single_map_style(single_closure_size_max, common_legend_values):
    original_spec = maps.MapSpec(stem='dynamic_net_loss_20d', title='Missed Shipping Arrivals for a 20-Day Panama Disruption',
                                 color_col='map_loss_display_days', size_col='map_missing_calls_display',
                                 color_label='Net Shipping Days Lost', size_label='Absolute change in calls')
    maps.cx.add_basemap = offline_basemap()


    limits = (-10.0, 10.0)
    original_size_config = maps.map_size_config(original_spec, 'raw')
    maps.map_size_config = lambda *args: maps.MapSizeConfig('raw', single_closure_size_max, original_size_config.min_area,
                                                             original_size_config.max_area, common_legend_values)
    original_size_key = maps.add_size_legend
    def single_closure_size_key(ax, values, mode, label, **kwargs):
        kwargs.update(max_area=original_size_config.max_area,
                      box=[0.02, 0.12, 0.19, 0.20], label_x=0.85)
        ax.figure.axes[-1].set_yticks(colour_ticks(*limits))
        return original_size_key(ax, values, mode, label, **kwargs)
    maps.add_size_legend = single_closure_size_key
    map_source = inspect.getsource(maps.plot_map)
    old_colorbar = 'fig.colorbar(scatter, ax=ax, shrink=0.62, pad=0.015, location="right")'
    if old_colorbar not in map_source:
        raise ValueError('Original Panama map colorbar construction changed')
    map_source = map_source.replace(old_colorbar, old_colorbar[:-1] + ', extend="both")', 1)
    exec(compile(map_source, str(MAP_SOURCE / 'malacca_disruption_figures.py'), 'exec'), maps.__dict__)
    map_source = map_source.replace(
        'str(scenario).upper().replace("-", "_") == "PANAMA"\n        and spec.stem.startswith("dynamic_net_loss_")',
        'str(scenario).upper().replace("-", "_") in {"PANAMA", "SUEZ", "MALACCA"}\n        and spec.stem.endswith("_net_loss_20d")')
    exec(compile(map_source, str(MAP_SOURCE / 'malacca_disruption_figures.py'), 'exec'), maps.__dict__)
    return original_size_key, limits


def main():
    out = PAPER / 'analysis/figures/port_maps'
    out.mkdir(parents=True, exist_ok=True)
    subset = []
    for chunk in pd.read_csv(ROOT / 'data/port_loss.csv.gz', chunksize=50000):
        subset.append(chunk[chunk.speed_variant.eq('speedtype') & (
            chunk.scenario.eq('hormuz') |
            (chunk.scenario.eq('panama') & chunk.duration.isin([20, 30])) |
            (chunk.scenario.isin(['suez', 'malacca']) & chunk.duration.eq(20))
        )])
    counts = pd.concat(subset, ignore_index=True)
    metadata = pd.read_csv(ROOT / 'data/port_metadata.csv')
    selected = counts[
        counts.ship_class.eq('Total') & counts.speed_variant.eq('speedtype') &
        ((counts.scenario.isin(['suez', 'panama', 'malacca']) & counts.duration.eq(20) & counts.knowledge.eq('none')) |
         (counts.scenario.eq('hormuz') & counts.knowledge.eq('predictable-end')))
    ].copy()
    selected = selected.merge(metadata[['port_id', 'longitude', 'latitude']], on='port_id', how='left', validate='many_to_one')
    available = np.isfinite(selected.CI99_low_days) & np.isfinite(selected.CI99_high_days)
    includes_zero = available & selected.CI99_low_days.le(0) & selected.CI99_high_days.ge(0)
    selected['map_loss_display_days'] = selected.L_days.where(~includes_zero, 0).where(available)
    selected['map_missing_calls_display'] = selected.missing_calls_per_run.where(~includes_zero, 0).where(available)
    selected['map_zeroed_by_ci'] = includes_zero
    selected['map_available'] = available & selected.longitude.notna() & selected.latitude.notna()


    single_closures = {}
    selected['map_selected_top500_raw_abs_calls'] = False
    for scenario in ('suez', 'panama', 'malacca'):
        frame = selected[selected.scenario.eq(scenario) & selected.map_available].copy()

        frame = frame.assign(_selection_size=frame.missing_calls_per_run.abs()).nlargest(500, '_selection_size')
        single_closures[scenario] = frame
        selected.loc[frame.index, 'map_selected_top500_raw_abs_calls'] = True
    selected['drawn_on_paper_map'] = ((selected.scenario.eq('hormuz') & selected.map_available) |
                                      selected.map_selected_top500_raw_abs_calls)
    selected.to_csv(out / 'map_values_with_original_estimates.csv', index=False)


    common_display_calls = pd.concat([frame.map_missing_calls_display for frame in single_closures.values()], ignore_index=True)
    single_closure_size_max = float(common_display_calls.abs().max())
    common_legend_values = maps._legend_values(common_display_calls)
    original_size_key, limits = configure_single_map_style(single_closure_size_max, common_legend_values)
    for scenario, display_name in [('suez', 'SUEZ'), ('panama', 'PANAMA'), ('malacca', 'MALACCA')]:
        frame = single_closures[scenario]
        geo = gpd.GeoDataFrame(frame, geometry=gpd.points_from_xy(frame.longitude, frame.latitude), crs='EPSG:4326')
        spec = maps.MapSpec(stem=f'{scenario}_net_loss_20d', title=f'Missed Shipping Arrivals for a 20-Day {display_name.title()} Disruption',
                            color_col='map_loss_display_days', size_col='map_missing_calls_display',
                            color_label='Net Shipping Days Lost', size_label='Absolute change in calls')
        maps.plot_map(geo, spec, out, 'raw', 220, 2, True, TwoSlopeNorm(vmin=limits[0], vcenter=0, vmax=limits[1]),
                      single_closure_size_max, maps.signed_loss_cmap(), scenario=display_name, projection='robinson')
        canonical_stem = f'{scenario}_net_loss_20d_raw_size_robinson'
        paper_stem = f'{scenario}_net_loss_20d_map_robinson'
        save_to_paper(out / f'{canonical_stem}.pdf', f'figures/figure_2/{paper_stem}.pdf')
        save_to_paper(out / f'{canonical_stem}.png', f'figures/figure_2/{paper_stem}.png')
        if scenario == 'panama':

            save_to_paper(out / f'{canonical_stem}.pdf', 'figures/figure_2/dynamic_net_loss_20d_raw_size.pdf')
            shutil.copy2(out / f'{canonical_stem}.pdf', out / 'dynamic_net_loss_20d_raw_size_robinson.pdf')
            shutil.copy2(out / f'{canonical_stem}.png', out / 'dynamic_net_loss_20d_raw_size_robinson.png')


    h = selected[selected.scenario.eq('hormuz') & selected.map_available].copy()
    hormuz_size_max = float(h.map_missing_calls_display.abs().max())
    def shared_size_key(ax):
        original_size_key(ax, h.map_missing_calls_display, 'raw', 'Absolute change in calls',
                          scale_max=hormuz_size_max, min_area=8, max_area=528,
                          box=[0.02, 0.12, 0.19, 0.20], label_x=0.85, separate_bubbles=True,
                          title_font_size=4.4, label_font_size=4.2)
    hormuz.SHARED_SIZE_KEY = shared_size_key
    hormuz_limits = (-20.0, 20.0)
    hormuz.COLOUR_TICKS = colour_ticks(*hormuz_limits)
    source = inspect.getsource(hormuz.plot_maps)
    edits = [
        ('scale_max = float(port_metrics["missed_arrivals"].max())', 'scale_max = max(float(port_metrics["missed_arrivals"].abs().max()), 1.0)'),
        ('vmax = max(float(port_metrics["net_shipping_days_lost"].quantile(0.98)), 1.0)', 'vmin, vmax = SIGNED_NORM.vmin, SIGNED_NORM.vmax'),
        ('plot = plot[plot["missed_arrivals"] > 0].sort_values("missed_arrivals")', 'plot = plot.sort_values("missed_arrivals", key=lambda x: x.abs())'),
        ('c=geo["net_shipping_days_lost"].clip(upper=vmax),', 'c=geo["net_shipping_days_lost"].clip(lower=vmin, upper=vmax),'),
        ('s=_marker_sizes(geo["missed_arrivals"], scale_max),', 's=_marker_sizes(geo["missed_arrivals"].abs(), scale_max),'),
        ('cbar = fig.colorbar(scatter, ax=ax, shrink=0.62, pad=0.015, location="right")',
         'cbar = fig.colorbar(scatter, ax=ax, shrink=0.62, pad=0.015, location="right", extend="both")'),
        ('cbar.set_label("Normalized net shipping-days lost")', 'cbar.set_label("Net shipping-days lost")\n            cbar.set_ticks(COLOUR_TICKS)\n            SHARED_SIZE_KEY(ax)'),
    ]
    for before, after in edits:
        if before not in source:
            raise ValueError('Original map function changed: ' + before)
        source = source.replace(before, after, 1)
    hormuz.SIGNED_CMAP = maps.signed_loss_cmap()
    hormuz.SIGNED_NORM = TwoSlopeNorm(vmin=hormuz_limits[0], vcenter=0, vmax=hormuz_limits[1])
    hormuz.cx.add_basemap = offline_basemap()
    hormuz.plt.rcParams.update({'font.size': 36})
    exec(compile(source, str(MAP_SOURCE / 'hormuz_scenario_analysis.py'), 'exec'), hormuz.__dict__)
    h['net_shipping_days_lost'] = h.map_loss_display_days
    h['missed_arrivals'] = h.map_missing_calls_display
    h = h.rename(columns={'longitude': 'lon', 'latitude': 'lat'})
    hormuz.plot_maps(out, h, projections='robinson', basemap=True)
    for duration in (14, 28, 56):
        for suffix in ('pdf', 'png'):
            name = f'hormuz_net_loss_{duration}d_map_robinson.{suffix}'
            save_to_paper(out / name, 'si/hormuz/' + name)
    hormuz.plt.rcdefaults()

    style_path = STYLE / 'generate_selected_plots.py'
    if '--maps-only' not in sys.argv:
        render_scatter(counts, style_path)

    summary = []
    for (scenario, duration), frame in selected.groupby(['scenario', 'duration']):
        valid = frame.map_available
        plotted = frame[frame.drawn_on_paper_map & valid]
        summary.append({
            'scenario': scenario,
            'duration': float(duration),
            'ports': len(frame),
            'available': int(valid.sum()),
            'zeroed_by_CI': int(frame.map_zeroed_by_ci.sum()),
            'selected_top500': int(frame.map_selected_top500_raw_abs_calls.sum()),
            'all_estimable_deficits': int((valid & frame.map_loss_display_days.gt(0)).sum()),
            'all_estimable_surpluses': int((valid & frame.map_loss_display_days.lt(0)).sum()),
            'plotted_counts': int(len(plotted)),
            'plotted_deficits': int(plotted.map_loss_display_days.gt(0).sum()),
            'plotted_surpluses': int(plotted.map_loss_display_days.lt(0).sum()),
            'plotted_neutral': int(plotted.map_loss_display_days.eq(0).sum()),
        })
    provenance = {'method': 'B400, 100 post-reopening days; total observation window T = disruption duration + 100 days (two-sided 99% Wald interval)',
                  'map_rule': 'CI contains zero: display both signed loss and missing-call marker amount as zero. Original estimates unchanged.',
                  'confidence_level': 0.99, 'size_key_uses_data_area': True,
                  'colourbar_extend': 'both',
                  'colour_limits_days': {'panama': limits, 'suez': limits, 'malacca': limits,
                                         'single_closures_20d': limits, 'hormuz_all_durations': hormuz_limits},
                  'area_scale_max_calls': {'panama': single_closure_size_max, 'suez': single_closure_size_max,
                                           'malacca': single_closure_size_max,
                                           'single_closures_20d': single_closure_size_max,
                                           'hormuz_all_durations': hormuz_size_max},
                  'size_legend_values_calls': common_legend_values,
                  'single_closures_20d': {'scenarios': ['suez', 'panama', 'malacca'],
                                          'selection': 'Top 500 per scenario by raw absolute missing_calls_per_run, after valid-CI and coordinates filtering.',
                                          'selected_ports_per_scenario': {s: len(f) for s, f in single_closures.items()},
                                          'common_peak_absolute_displayed_calls': single_closure_size_max,
                                          'legend_values_calls': common_legend_values},
                  'zero_count_CI': 'Unavailable, omitted from maps',
                  'panama_map_ports': len(single_closures['panama']), 'map_summary': summary,
                  'scatter': 'Existing positive-loss comparison with capped 0–100 linear axes and logarithmic inset. All signed values saved in CSV. Vertical range shows static exposure bounds.',
                  'style_sources': {name: hashlib.sha256((MAP_SOURCE / source).read_bytes()).hexdigest() for name, source in [('malacca_disruption_figures.py', 'malacca_disruption_figures.py'), ('hormuz_scenario_analysis.py', 'hormuz_scenario_analysis.py'), ('generate_selected_plots.py', 'generate_selected_plots.py')]}}
    (PAPER / 'analysis/figures').mkdir(parents=True, exist_ok=True)
    (PAPER / 'analysis/figures/maps_scatter_provenance.json').write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2))


def render_scatter(counts, style_path):

    physical = ['GeneralCargo', 'Container', 'RoRo', 'DryBulk', 'Tanker']
    d = counts[counts.scenario.eq('panama') & counts.duration.eq(30) & counts.knowledge.eq('none') & counts.speed_variant.eq('speedtype')]
    types = d[d.ship_class.isin(physical)].copy()
    static = pd.read_csv(ROOT / 'data/static_ports.csv')
    static = static[static['order'].eq('second') & static.vessel_class.isin(physical)]
    types = types.merge(static[['port_id', 'vessel_class', 'panama_percentage']], left_on=['port_id', 'ship_class'],
                        right_on=['port_id', 'vessel_class'], how='left', validate='one_to_one')
    rate = types.K_calls / (types.S * types.B_days)
    types['static_lower'] = 30 * rate * types.panama_percentage.fillna(0) / 100
    types['static_upper'] = types.static_lower + 30 * rate.where(types.panama_percentage.isna(), 0)
    exposure = types.groupby('port_id', as_index=False)[['static_lower', 'static_upper']].sum()
    scatter = d[d.ship_class.eq('Total')].merge(exposure, on='port_id', validate='one_to_one')
    scatter['PORT_ID'] = scatter.port_name.str.extract(r'_port(\d+)$', expand=False).astype('Int64')
    scatter['portname'] = scatter.port_name.str.replace(r'_[A-Z]{3}_port\d+$', '', regex=True).str.replace('_', ' ', regex=False)
    maps.PANAMA_ARRIVAL_LABEL_OFFSETS.update({'New Orleans': (14, 14, 'left', 'bottom'), 'Chiba': (-16, 45, 'right', 'bottom'), 'Nagoya Aichi': (-18, 28, 'right', 'bottom'), 'Tokyo': (-15, 10, 'right', 'bottom')})
    scatter['dynamic_net_loss_missed_arrivals'] = scatter.missing_calls_per_run
    scatter['static_loss_missed_arrivals'] = scatter.static_lower
    scatter['static_loss_missed_arrivals_upper'] = scatter.static_upper
    scatter_out = PAPER / 'analysis/figures/static_port_comparison'
    scatter_out.mkdir(parents=True, exist_ok=True)
    scatter.to_csv(scatter_out / 'panama30_all_port_values.csv', index=False)
    sys.path.insert(0, str(style_path.parent))
    spec_import = importlib.util.spec_from_file_location('existing_paper_style', style_path)
    style = importlib.util.module_from_spec(spec_import)
    sys.modules[spec_import.name] = style
    spec_import.loader.exec_module(style)
    style.setup_style()
    source = inspect.getsource(maps.plot_all_arrival_scatter)

    source = source.replace('plot_df = gdf[(gdf[x_col] > 0) & (gdf[y_col] > 0)].copy()',
                            'plot_df = gdf[(gdf[x_col] > 0) & ((gdf[y_col] > 0) if loglog else (gdf["static_upper"] > 0))].copy()')
    insertion = """    if not loglog:
        ax.vlines(plot_df[x_plot_col], plot_df[y_plot_col], plot_df["static_upper"].clip(upper=100.0), color="#555555", alpha=0.32, lw=0.55, zorder=2)
        ax.plot([], [], color="#555555", lw=1, label="Static exposure bound")
"""
    source = source.replace('    if loglog:\n        ax.set_xscale', insertion + '    if loglog:\n        ax.set_xscale', 1)
    source = source.replace('loc="upper left",', 'loc="upper center", bbox_to_anchor=(0.47, 1.0),')
    exec(compile(source, str(MAP_SOURCE / 'malacca_disruption_figures.py'), 'exec'), maps.__dict__)
    maps.plot_all_arrival_scatter(scatter, scatter_out, 220, 'PANAMA')
    maps.plot_all_arrival_scatter(scatter, scatter_out, 220, 'PANAMA', loglog=True)
    save_to_paper(scatter_out / 'dynamic_vs_static_arrivals_all.pdf', 'figures/figure_5/dynamic_vs_static_arrivals_all.pdf')


if __name__ == '__main__':
    main()
