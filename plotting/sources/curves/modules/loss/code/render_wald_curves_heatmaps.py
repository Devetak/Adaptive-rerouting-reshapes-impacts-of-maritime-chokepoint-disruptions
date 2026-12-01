#!/usr/bin/env python3

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import sys

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(sys.argv[1]).resolve()

STYLE = Path(__file__).resolve().parent
STATIC = ROOT / "data/static_ports.csv"
OUT = PAPER
REGIONS = ["Americas", "Europe", "Africa", "West Central and South Asia", "East and Southeast Asia",
           "Oceania and Pacific", "EU27 and United Kingdom", "USA", "Mainland China (+HK/Macau)", "World"]
PORTS = {37330: "Singapore", 36217: "Rotterdam", 37079: "Houston"}
INFO = ["predictability_none", "predictability_predictable-beginning", "predictability_predictable-end", "predictability_both"]
SCENARIOS = ["SUEZ", "PANAMA", "MALACCA", "SUEZ_PANAMA", "SUEZ_MALACCA", "PANAMA_MALACCA", "SUEZ_PANAMA_MALACCA"]
RAW_SCENARIO = {x.lower(): x for x in SCENARIOS}
SCENARIO_RAW = {value: key for key, value in RAW_SCENARIO.items()}
SCENARIO_LABELS = {k: v for k, v in zip(SCENARIOS, ["Suez", "Panama", "Malacca", "Suez and Panama", "Suez and Malacca", "Panama and Malacca", "Suez, Panama, and Malacca"])}
SCENARIO_COLORS = {"SUEZ":"#1769AA", "PANAMA":"#183A5A", "MALACCA":"#3B86A8",
                   "SUEZ_PANAMA":"#854000", "SUEZ_MALACCA":"#C15404",
                   "PANAMA_MALACCA":"#A76116", "SUEZ_PANAMA_MALACCA":"#DF8317"}
SCENARIO_LINESTYLES = {"SUEZ":"-", "PANAMA":"--", "MALACCA":":", "SUEZ_PANAMA":"-.",
                       "SUEZ_MALACCA":(0,(5,2)), "PANAMA_MALACCA":(0,(3,1,1,1)), "SUEZ_PANAMA_MALACCA":(0,(1,1))}
SCENARIO_MARKERS = dict(zip(SCENARIOS,["o","s","^","D","v","P","*"]))
INFO_COLORS = {"predictability_none":"#1769AA", "predictability_predictable-beginning":"#183A5A",
               "predictability_predictable-end":"#C15404", "predictability_both":"#DF8317"}
INFO_LINESTYLES = {"predictability_none":"-", "predictability_predictable-beginning":"--",
                   "predictability_predictable-end":"-.", "predictability_both":":"}
INFO_MARKERS = dict(zip(INFO,["o","s","D","^"]))

def curve_style(group):
    if group in SCENARIO_COLORS:
        return SCENARIO_LINESTYLES[group], SCENARIO_MARKERS[group]
    return INFO_LINESTYLES.get(group,"-"), INFO_MARKERS.get(group,"o")
INFO_RAW = dict(zip(INFO, ["none", "predictable-beginning", "predictable-end", "both"]))
INFO_LABELS = {"predictability_none": "No warning", "predictability_predictable-beginning": "Warning only", "predictability_predictable-end": "Reopening forecast only", "predictability_both": "Full-window information"}
REGION_TO_LEGACY = {"Americas": "AMERICAS_ATLANTIC", "Europe": "EUROPE_MEDITERRANEAN", "Africa": "AFRICA_RED_SEA",
                    "West Central and South Asia": "WEST_CENTRAL_SOUTH_ASIA", "East and Southeast Asia": "EAST_SOUTHEAST_ASIA",
                    "Oceania and Pacific": "OCEANIA_PACIFIC", "EU27 and United Kingdom": "EU_UK",
                    "USA": "USA", "Mainland China (+HK/Macau)": "CHN_HK_MAC", "World": "Total"}
LEGACY_TO_REGION = {v: k for k, v in REGION_TO_LEGACY.items()}
CLASS_MAP = {"GeneralCargo": "general_cargo", "Container": "container", "RoRo": "roro", "DryBulk": "drybulk", "Tanker": "tanker"}

def import_style():
    sys.path.insert(0, str(STYLE))
    spec = importlib.util.spec_from_file_location("legacy_wald_curve_style", STYLE / "generate_selected_plots.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    return mod

def rows_for(df, scenario=None, knowledge=None, speed="speedtype", ship="Total"):
    x = df[df.speed_variant.eq(speed) & df.ship_class.eq(ship)].copy()
    if scenario is not None: x = x[x.scenario.eq(scenario)]
    if knowledge is not None: x = x[x.knowledge.eq(knowledge)]
    return x

def draw_curve(ax, frame, region, groups, labels, colors, *, port_id=None, group_col="knowledge", raw_groups=None):
    for group in groups:
        raw = raw_groups[group] if raw_groups else group
        sub = frame[(frame.region.eq(region)) & frame[group_col].eq(raw)] if port_id is None else frame[(frame.port_id.eq(port_id)) & frame[group_col].eq(raw)]
        if sub.empty: continue
        sub = sub.sort_values("duration")
        x = sub.duration.to_numpy(float)
        y = sub.L_days.to_numpy(float)
        lo = sub.CI99_low_days.to_numpy(float)
        hi = sub.CI99_high_days.to_numpy(float)
        color = colors[group]

        linestyle, marker = curve_style(group)
        ax.plot(np.r_[0.0, x], np.r_[0.0, y], color=color, linestyle=linestyle, marker=marker, markersize=3.5, label=labels[group])
        ax.plot(x, y, linestyle="None", marker=marker, markersize=5.5, color=color)
        ax.fill_between(x, lo, hi, color=color, alpha=0.14, linewidth=0)
    ax.scatter([0.0], [0.0], s=22, marker="o", color="#777777", edgecolors="white",
               linewidths=0.6, zorder=5, clip_on=False)
    ax.axhline(0, color="#777777", linewidth=1.0, alpha=0.65)
    ax.set_xlabel("Disruption duration (days)"); ax.set_ylabel("Net Shipping-Days Lost")
    ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.8)
    ax.set_xlim(-0.5, max(50.5, float(frame.duration.max()) + 0.5))
    ax.set_xticks(np.arange(0, max(50, int(frame.duration.max())) + 1, 10))
    if port_id is None:
        ax.legend(loc="upper left", frameon=False)
    else:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False,
                  fontsize="small", handlelength=1.7, columnspacing=1.2, labelspacing=0.22)

def render_global_net(core, style_module):
    tandem=core[core.knowledge.eq("none")&core.scenario.isin(RAW_SCENARIO)]
    info=core[core.scenario.eq("suez_panama_malacca")&core.knowledge.isin(INFO_RAW.values())]
    for frame,groups,labels,colors,dest,gcol,raws in [
        (tandem,SCENARIOS,SCENARIO_LABELS,SCENARIO_COLORS,PAPER/"figures/figure_3/10_Global_net.pdf","scenario",SCENARIO_RAW),
        (info,INFO,INFO_LABELS,INFO_COLORS,PAPER/"figures/figure_4/10_Global_net.pdf","knowledge",INFO_RAW)]:
        fig,ax=style_module.plt.subplots(figsize=(14.7,9.3))
        draw_curve(ax,frame,"World",groups,labels,colors,group_col=gcol,raw_groups=raws)
        fig.tight_layout();dest.parent.mkdir(parents=True,exist_ok=True);fig.savefig(dest,bbox_inches="tight")

        style_module.plt.close(fig)

def plot_curve_set(frame, folder, regions, groups, labels, colors, port_ids=None):
    folder.mkdir(parents=True, exist_ok=True)
    names = [f"{i:02d}_{import_style().slug(r)}" for i, r in enumerate(regions, 1)] if port_ids is None else [f"{i:02d}_{import_style().slug(PORTS[p])}" for i,p in enumerate(port_ids,1)]
    for region, name in zip(regions, names):
        fig, ax = style.plt.subplots(figsize=(14.7, 9.3) if port_ids is None else (9.8, 6.2))
        draw_curve(ax, frame, region, groups, labels, colors, port_id=None if port_ids is None else region)
        fig.tight_layout(); fig.savefig(folder / f"{name}.png", bbox_inches="tight"); style.plt.close(fig)

def heatmap(values, groups, path, *, label_format="{:.2f}", center=None, cmap="YlOrRd", vmin=None, vmax=None, percent=False):
    arr = np.asarray(values, dtype=float)
    masked = np.ma.masked_invalid(arr)
    fig, ax = style.plt.subplots(figsize=(17.2, 9.0), constrained_layout=True)
    if center is None:
        im = ax.imshow(masked, cmap=style.heatmap_cmap(cmap), vmin=vmin, vmax=vmax, aspect="auto")
    else:
        finite = arr[np.isfinite(arr)]
        low = min(-1.0, float(np.nanpercentile(finite, 5))) if finite.size else -1.0
        high = max(3.0, float(np.nanpercentile(finite, 95))) if finite.size else 3.0
        if low >= center: low = center - 1
        if high <= center: high = center + 1
        im = ax.imshow(masked, cmap=style.heatmap_cmap(cmap), norm=TwoSlopeNorm(vmin=low, vcenter=center, vmax=high), aspect="auto")
    cb=style.style_heatmap_axes(fig, ax, im, arr, groups, colorbar_extend="both" if center is not None or percent else "max")
    if percent: cb.ax.yaxis.set_major_formatter(style.PercentFormatter(xmax=100.0, decimals=0))
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i,j]; text = "NA" if not np.isfinite(v) else (f"{v:.0f}%" if percent else ("0" if v == 0 else label_format.format(v)))
            ax.text(j, i, text, ha="center", va="center", fontsize=15.5, color=style.heatmap_text_color(im, v))
    path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, bbox_inches="tight"); style.plt.close(fig)

def slope_values(agg, speed="speedtype"):
    x = rows_for(agg, speed=speed)
    x = x[x.scenario.isin(RAW_SCENARIO) & x.knowledge.eq("none") & x.duration.isin([30,40,50])]
    values = np.full((len(SCENARIOS),len(REGIONS)), np.nan)
    for i,scenario in enumerate(SCENARIOS):
        sc = scenario.lower()
        for j,region in enumerate(REGIONS):
            q=x[x.scenario.eq(sc)&x.region.eq(region)].sort_values("duration")
            if q.duration.astype(float).tolist()==[30.0,40.0,50.0]:
                values[i,j]=np.polyfit(q.duration.to_numpy(float),q.L_days.to_numpy(float),1)[0]
    return values

def signed_slope_to_max_exposure(slopes, static_table):

    values=np.full((len(SCENARIOS),len(REGIONS)),np.nan,dtype=float)
    for i,scenario in enumerate(SCENARIOS):
        for j,region in enumerate(REGIONS):
            rows=static_table[static_table.scenario.eq(scenario.lower())&static_table.region.eq(region)]
            if len(rows)!=1 or not np.isfinite(slopes[i,j]):
                continue
            denominator=float(rows.iloc[0].exposure_upper)
            if np.isfinite(denominator) and denominator>0:
                values[i,j]=slopes[i,j]/denominator
    return values

def static_ratios(port, agg):
    stat=pd.read_csv(ROOT/"data/duration_slopes_static_ratios.csv")
    r30=np.full((2,len(SCENARIOS),len(REGIONS)),np.nan); slratio=np.full_like(r30,np.nan)
    output=[]
    core=agg[agg.speed_variant.eq("speedtype") & agg.ship_class.eq("Total") & agg.knowledge.eq("none")]
    for i,scenario in enumerate(SCENARIOS):
        for j,region in enumerate(REGIONS):
            q=stat[stat.scenario.eq(scenario.lower())&stat.region.eq(region)]
            m=core[core.scenario.eq(scenario.lower())&core.region.eq(region)].set_index("duration")
            if len(q)!=1 or not {30,40,50}.issubset(set(m.index.astype(float))): continue
            row=q.iloc[0]; m=m.loc[[30,40,50]]
            loss=float(m.loc[30.0,"L_days"]); slope=float(np.polyfit(m.index.to_numpy(float),m.L_days.to_numpy(float),1)[0])
            lo=float(row.exposure_lower); hi=float(row.exposure_upper)
            r30[:,i,j]=sorted([loss/(30*lo) if lo>0 else np.nan, loss/(30*hi) if hi>0 else np.nan])
            slratio[:,i,j]=sorted([slope/lo if lo>0 else np.nan, slope/hi if hi>0 else np.nan])
            output.append(dict(scenario=scenario.lower(),region=region,K_calls=row.K_calls,exposure_lower=lo,exposure_upper=hi,L30_days=loss,slope_L_days_per_day=slope,ratio30_lower=r30[0,i,j],ratio30_upper=r30[1,i,j],slope_ratio_lower=slratio[0,i,j],slope_ratio_upper=slratio[1,i,j]))
    fresh=pd.DataFrame(output); fresh.to_csv(OUT/"pooled_static_ratios_100d_after_reopening.csv",index=False)
    return r30,slratio,fresh

def render_triple_speed_net(agg, *, supplemental_only=False):
    import matplotlib.pyplot as plt
    speed=agg[(agg.scenario.eq("suez_panama_malacca")) & agg.ship_class.eq("Total") & agg.region.eq("World") & agg.duration.isin([2,10,30]) & agg.speed_variant.isin(["speedtype","speedtype_plus20"])].copy()
    regimes=[("none","No warning"),("predictable-beginning","Warning only"),("predictable-end","Reopening forecast only"),("both","Full-window information")]
    variants=[("speedtype","#386995","Standard speed"),("speedtype_plus20","#CD7D37","20% higher speed")]
    durations=np.array([2,10,30],dtype=float)
    if len(speed)!=24 or speed.duplicated(["duration","knowledge","speed_variant"]).any():
        raise ValueError("Expected one pooled estimate for each duration, information regime, and speed")
    plt.rcdefaults();plt.rcParams.update({"font.size":9,"axes.labelcolor":"#647180","xtick.color":"#647180","ytick.color":"#647180","axes.edgecolor":"#d7dee6"})
    fig,axes=plt.subplots(2,2,figsize=(8.0,5.6),sharex=True,sharey=True)
    for ax,(knowledge,title) in zip(axes.flat,regimes):
        for variant,color,label in variants:
            q=speed[speed.knowledge.eq(knowledge)&speed.speed_variant.eq(variant)].set_index("duration").reindex(durations)
            y=q.L_days.to_numpy(float);lo=q.CI99_low_days.to_numpy(float);hi=q.CI99_high_days.to_numpy(float)
            ax.plot(np.r_[0.0,durations],np.r_[0.0,y],color=color,linewidth=1.7,label=label,zorder=2)
            ax.errorbar(durations,y,yerr=[y-lo,hi-y],fmt="o",color=color,linewidth=1.5,markersize=4.2,capsize=2,zorder=3)
        ax.scatter([0],[0],s=22,marker="o",color="#777777",edgecolors="white",linewidths=.6,zorder=5,clip_on=False)
        ax.axhline(0,color="#9aa3aa",linewidth=.8,zorder=0);ax.set_title(title,color="#333333",pad=7)
        ax.set_xlim(-1,32);ax.set_xticks([0,2,10,30]);ax.grid(True,axis="y",color="#d8e0e8",linewidth=.7);ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].set_ylabel("Global net shipping-days lost");axes[1,0].set_ylabel("Global net shipping-days lost")
    axes[1,0].set_xlabel("Closure duration (days)");axes[1,1].set_xlabel("Closure duration (days)")
    handles=[plt.Line2D([],[],color=color,marker="o",linewidth=1.7,label=label) for _,color,label in variants]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.005),ncol=2,frameon=False)
    fig.suptitle("Global net shipping-days under higher vessel speeds",color="#333333",y=.99)
    fig.tight_layout(rect=[0,.07,1,.96])
    speed_dir=PAPER/"analysis/figures/speed";speed_dir.mkdir(parents=True,exist_ok=True)
    speed_pdf=speed_dir/"triple_speed_net_shipping_days.pdf"
    fig.savefig(speed_pdf,bbox_inches="tight")
    if not supplemental_only:
        speed_png=speed_dir/"triple_speed_net_shipping_days.png";fig.savefig(speed_png,dpi=220,bbox_inches="tight")
        paper_speed_dir=PAPER/"si/triple_speed";paper_speed_dir.mkdir(parents=True,exist_ok=True)
        shutil.copy2(speed_png,paper_speed_dir/speed_png.name);shutil.copy2(speed_pdf,paper_speed_dir/speed_pdf.name)
    plt.close(fig)

def main():
    global style
    style=import_style(); style.setup_style()
    style.plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    agg=pd.read_csv(ROOT/"data/aggregate_loss.csv")
    if "--speed-only" in sys.argv[2:]:
        render_triple_speed_net(agg,supplemental_only=True)
        return
    port=pd.read_csv(ROOT/"data/port_loss.csv.gz")

    core=agg[agg.ship_class.eq("Total") & agg.speed_variant.eq("speedtype")].copy()

    render_global_net(core,style)
    tandem=core[core.knowledge.eq("none")&core.scenario.isin(RAW_SCENARIO)]
    info=core[core.scenario.eq("suez_panama_malacca")&core.knowledge.isin(INFO_RAW.values())]

    for frame,groups,labels,colors,slug,gcol,raws in [
        (tandem,SCENARIOS,SCENARIO_LABELS,SCENARIO_COLORS,"regional_tandem_net_shipping_days_lost","scenario",SCENARIO_RAW),
        (info,INFO,INFO_LABELS,INFO_COLORS,"regional_predictability_net_shipping_days_lost","knowledge",INFO_RAW)]:
        folder=PAPER/"si/regional_port_level_figures"/slug;folder.mkdir(parents=True,exist_ok=True)
        for idx,region in enumerate(REGIONS[:-1],1):
            fig,ax=style.plt.subplots(figsize=(14.7,9.3));draw_curve(ax,frame,region,groups,labels,colors,group_col=gcol,raw_groups=raws);fig.tight_layout()
            name=style.region_filename(idx,REGION_TO_LEGACY[region]);fig.savefig(folder/Path(name).with_suffix(".pdf"),bbox_inches="tight")
            style.plt.close(fig)

    port_total=port[port.ship_class.eq("Total")&port.speed_variant.eq("speedtype")]
    for frame,groups,labels,colors,slug,gcol,raws in [
        (port_total[port_total.knowledge.eq("none")&port_total.scenario.isin(RAW_SCENARIO)],SCENARIOS,SCENARIO_LABELS,SCENARIO_COLORS,"selected_ports_tandem_net_shipping_days_lost","scenario",SCENARIO_RAW),
        (port_total[port_total.scenario.eq("suez_panama_malacca")&port_total.knowledge.isin(INFO_RAW.values())],INFO,INFO_LABELS,INFO_COLORS,"selected_ports_predictability_net_shipping_days_lost","knowledge",INFO_RAW)]:
        folder=PAPER/"si/regional_port_level_figures"/slug;folder.mkdir(parents=True,exist_ok=True)
        for idx,pid in enumerate(PORTS,1):
            fig,ax=style.plt.subplots(figsize=(9.8,6.2));draw_curve(ax,frame,"",groups,labels,colors,port_id=pid,group_col=gcol,raw_groups=raws);fig.tight_layout()
            dest=folder/f"{idx:02d}_{style.slug(PORTS[pid])}.pdf";fig.savefig(dest,bbox_inches="tight")
            style.plt.close(fig)

    slope_days=slope_values(agg)
    slopes=100.0*slope_days
    heatmap(slopes,SCENARIOS, PAPER/"figures/figure_3/net_shipping_duration_slope_fit30plus_heatmap.png",vmin=0.0,vmax=30.0,percent=True)


    ratio30,ratio_slope,static_summary=static_ratios(port,agg)
    for i,endpoint in enumerate(["lower","upper"]):
        heatmap(ratio30[i],SCENARIOS,PAPER/f"figures/figure_5/dynamic_static_net_loss_ratio_second_order_total_30d_{endpoint}.png",center=1.0,cmap="RdBu_r")
    static_table=pd.read_csv(ROOT/"data/duration_slopes_static_ratios.csv")
    slope_to_max_static=signed_slope_to_max_exposure(slope_days,static_table)
    heatmap(slope_to_max_static,SCENARIOS,
            PAPER/"si/static_slope_comparison/adaptive_slope_to_max_static_exposure.png",
            center=1.0,cmap="RdBu_r")


    render_triple_speed_net(agg)

    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([{"scenario":SCENARIOS[i],"region":REGIONS[j],"slope_pct_per_closure_day":slopes[i,j],
                   "ratio30_lower":ratio30[0,i,j],"ratio30_upper":ratio30[1,i,j],
                   "slope_ratio_lower":ratio_slope[0,i,j],"slope_ratio_upper":ratio_slope[1,i,j]}
                  for i in range(len(SCENARIOS)) for j in range(len(REGIONS))]).to_csv(OUT/"regional_slope_static_ratio_values.csv",index=False)
    (OUT/"render_provenance.json").write_text(json.dumps({"input_aggregate":"data/aggregate_loss.csv",
      "input_port":"data/port_loss.csv.gz","static_ratio_table":"data/duration_slopes_static_ratios.csv",
      "method":"corrected pooled Wald L_days and 99% bounds for a window with 100 post-reopening days; OLS on current pooled L_days with total T = disruption duration + 100 days at 30/40/50; original static exposure bounds retained and ratios recalculated from current adaptive endpoints and slopes",
      "signed_display":"All non-map curve and heatmap point values are shown with sign; no CI crossing-zero masking.",
      "static_slope_comparison":"Signed OLS adaptive slope over 30/40/50-day closures divided by the upper plausible static exposure in each cell; zero or unavailable upper exposure is NA.",
      "style_source":"code/generate_selected_plots.py","scope":"Main Fig3B/3D, Fig4B, Fig5B bounds; SI net regional and port curves; one signed adaptive-slope-to-maximum-static-exposure heatmap; three-duration speed comparison across four timing regimes."},indent=2)+"\n")

if __name__=="__main__": main()
