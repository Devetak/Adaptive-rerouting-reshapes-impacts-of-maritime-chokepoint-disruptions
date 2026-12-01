#!/usr/bin/env python3


from __future__ import annotations
MODULE_DESCRIPTION = 'Render portable SI validation graphics from the CSVs beside this script.\n\nUsage: python plot.py OUTPUT_DIR\nDependencies: numpy, pandas, matplotlib (Basemap is optional for coastlines).\n'

import argparse
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from author_panels import render_markov, render_recovery
BASE_RCPARAMS = matplotlib.rcParams.copy()

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TYPES = ["GeneralCargo", "Container", "RoRo", "DryBulk", "Tanker"]
TYPE_LABEL = {"GeneralCargo":"General Cargo", "Container":"Container", "RoRo":"Ro-Ro", "DryBulk":"Dry Bulk", "Tanker":"Tanker"}
TYPE_COLOR = {"GeneralCargo":"#0072B2", "Container":"#E69F00", "RoRo":"#56B4E9", "DryBulk":"#D55E00", "Tanker":"#193956"}
TYPE_MARKER = {"GeneralCargo":"o", "Container":"s", "RoRo":"^", "DryBulk":"D", "Tanker":"P"}
MARKOV_TYPES = ["Pooled", *TYPES]
MARKOV_LABEL = {"Pooled":"Pooled", **TYPE_LABEL}
MARKOV_COLOR = {"Pooled":"#777777", "GeneralCargo":"#0072B2", "Container":"#E69F00", "RoRo":"#56B4E9", "DryBulk":"#D55E00", "Tanker":"#193956"}
MARKOV_HATCH = {"Pooled":"", "GeneralCargo":"", "Container":"//", "RoRo":"..", "DryBulk":"xx", "Tanker":"\\"}
MARKOV_HATCH_EDGE = "#414141"


def save(fig, out: Path, *, dpi=None, tight=False):
    out.parent.mkdir(parents=True, exist_ok=True)

    kwargs = {"facecolor": "white"}
    if tight:
        kwargs["bbox_inches"] = "tight"
    if dpi is not None:
        kwargs["dpi"] = dpi
    fig.savefig(out, **kwargs)
    plt.close(fig)


def render_calibration(out: Path):
    d = pd.read_csv(DATA / "calibration_points_five_types.csv")
    mpl = matplotlib.rcParams.copy()
    plt.rcParams.update({"font.size":11,"axes.titlesize":16,"axes.labelsize":14,
                         "xtick.labelsize":10,"ytick.labelsize":10,
                         "pdf.fonttype":42,"ps.fonttype":42})
    fig, axes = plt.subplots(3, 2, figsize=(16.8, 18.6))
    for ax, typ in zip(axes.flat, TYPES):
        s = d[d.ship_type == typ]
        x = s.observed_arrivals_per_day.to_numpy(float)
        y = s[f"model_{typ}_per_day"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        x, y = x[ok], y[ok]
        lim = (min(x.min(), y.min()) * .8, max(x.max(), y.max()) * 1.2)
        ax.scatter(x, y, s=18, alpha=.62, color=TYPE_COLOR[typ], marker=TYPE_MARKER[typ],
                   edgecolor="#333333", linewidth=.25)
        ax.plot(lim, lim, "--", color="#666666", linewidth=1.5, label="1:1")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(TYPE_LABEL[typ], fontsize=16, pad=8)
        ax.set_xlabel("Observed arrivals per day")
        ax.set_ylabel("Model steady-state arrivals per day")
        ax.grid(True, which="both", linestyle=":", linewidth=.8, alpha=.55)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    axes.flat[-1].axis("off")
    fig.subplots_adjust(left=.105, right=.985, top=.985, bottom=.045, wspace=.23, hspace=.24)
    dest=out/"si/figure_validation/five_type_calibration_figure.pdf"
    dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest)
    plt.close(fig)
    plt.rcParams.update(mpl)


def render_waiting(out: Path):
    d = pd.read_csv(DATA / "mean_median_waiting_time.csv")
    plt.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42})
    order=("GeneralCargo","Container","RoRo","DryBulk","Tanker")
    colors=TYPE_COLOR
    labels={"GeneralCargo":"General Cargo","Container":"Container","RoRo":"Ro-Ro","DryBulk":"Dry Bulk","Tanker":"Tanker"}
    fig,axis=plt.subplots(figsize=(8.6,7.0));high=max(d.mean_wait_days.max(),d.median_wait_days.max())*1.05;size=lambda rate:5+15*np.power(rate,.6)
    for typ in order:
        g=d[d.vessel_type==typ];axis.scatter(g.median_wait_days,g.mean_wait_days,s=size(g.arrivals_per_day.to_numpy()),alpha=.68,color=colors[typ],marker=TYPE_MARKER[typ],edgecolor="white",linewidth=.3,label=labels[typ],rasterized=False)
    axis.plot([0,high],[0,high],"--",color="#555555",linewidth=1,zorder=0);axis.set_xlim(0,high);axis.set_ylim(0,high);axis.set_aspect("equal",adjustable="box");axis.set_xlabel("Median waiting time (days)",fontsize=14);axis.set_ylabel("Mean waiting time (days)",fontsize=14);axis.tick_params(axis="both",which="major",labelsize=11);axis.grid(True,linestyle=":",linewidth=.55,alpha=.55)
    selected = []
    keys = set()
    highlights=((d.nlargest(2,"median_wait_days"),((-9,-15),(9,8))),(d[d.vessel_type=="Container"].nlargest(2,"mean_wait_days"),((8,13),(9,-14))))
    for points,offsets in highlights:
        for i,(_,p) in enumerate(points.iterrows()):
            key=(int(p.port_id),p.vessel_type)
            if key not in keys:selected.append((p,offsets[i]));keys.add(key)
    for p,offset in selected:
        axis.annotate(p.port_name,(p.median_wait_days,p.mean_wait_days),xytext=offset,textcoords="offset points",ha="right" if offset[0]<0 else "left",va="top" if offset[1]<0 else "bottom",fontsize=9,color="#222222",bbox={"boxstyle":"round,pad=.16","facecolor":"white","edgecolor":"none","alpha":.86},arrowprops={"arrowstyle":"-","color":colors[p.vessel_type],"linewidth":.7},zorder=6)
    handles=[Line2D([],[],marker=TYPE_MARKER[t],linestyle="none",markersize=7,markerfacecolor=colors[t],markeredgecolor="white",label=labels[t]) for t in order if t in set(d.vessel_type)]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.52,.96),ncol=5,frameon=False,fontsize=10)
    rate_keys=(5,10,30,60);rate_handles=[Line2D([],[],marker="o",linestyle="none",markersize=float(np.sqrt(size(rate))),markerfacecolor="#777777",markeredgecolor="white",alpha=.75,label=f"{rate:g}") for rate in rate_keys]
    fig.legend(handles=rate_handles,title="Arrivals/day by vessel type",loc="lower center",bbox_to_anchor=(.52,.025),ncol=4,frameon=False,fontsize=10,title_fontsize=10)
    fig.subplots_adjust(left=.13,right=.98,top=.88,bottom=.22);save(fig,out/"si/figure_validation/mean_median_waiting_time.pdf",tight=True)


def draw_markov_axis(ax, data, panel, title):
    types, orders = panel["types"], panel["orders"]
    centers = np.arange(len(orders), dtype=float); width = .78 / len(types); cap = width * .27
    for i, typ in enumerate(types):
        rows = data[data.type == typ].set_index("k").loc[orders]
        x = centers + (i - (len(types)-1)/2) * width
        est, low, high = (rows[c].to_numpy(float) for c in ("estimate", "ci_low", "ci_high"))
        ax.bar(x, est, width=width*.92, color=MARKOV_COLOR[typ], hatch=MARKOV_HATCH[typ],
               edgecolor=MARKOV_HATCH_EDGE, linewidth=.45, zorder=2)
        ax.vlines(x, low, high, color="#202020", lw=.85, zorder=4)
        ax.hlines(low, x-cap, x+cap, color="#202020", lw=.85, zorder=4); ax.hlines(high, x-cap, x+cap, color="#202020", lw=.85, zorder=4)
    ax.set_title(title, fontsize=10); ax.set_xticks(centers, panel["order_labels"])
    ax.set_xlabel("History-order comparison" if panel["metric"] == "order_gain" else "Markov order", fontsize=9)
    ax.grid(axis="y", color="#d9d9d9", linewidth=.6, alpha=.7); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color("#888")
    ax.tick_params(labelsize=8, length=3, color="#777")
    if panel["metric"] != "perplexity": ax.axhline(0, color="#555", lw=.8, zorder=1)


def basemap(ax, extent):
    try:
        from mpl_toolkits.basemap import Basemap
        m=Basemap(projection="cyl",llcrnrlon=extent[0],urcrnrlon=extent[1],llcrnrlat=extent[2],urcrnrlat=extent[3],resolution="c",ax=ax)
        m.drawcoastlines(color="#8b8b8b",linewidth=.45); m.drawmapboundary(fill_color="#f4f7f9"); m.fillcontinents(color="#ece8df",lake_color="#f4f7f9"); return m
    except Exception:
        ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:]); ax.set_facecolor("#f4f7f9"); return None


def render_region_series(out: Path):

    d=pd.read_csv(DATA/"ever_given_global_region_series.csv"); t=np.sort(d.day_offset.unique()); dates=pd.to_datetime(d.drop_duplicates("day_offset").set_index("day_offset").loc[t].date); pre=(t>=-60)&(t<0); short=(t>=-56)&(t<=30)
    regions=[("Americas","Americas Atlantic","#0072B2", "-"),("Europe","Europe and Mediterranean","#D55E00", "-"),("Africa","Africa and Red Sea","#56B4E9", (0,(4,1.5))),("West Central and South Asia","West, Central, and South Asia","#E69F00", (0,(4,1.5))),("East and Southeast Asia","East and Southeast Asia","#193956", (0,(1.5,1.2))),("Oceania and Pacific","Oceania and Pacific","#B76517", (0,(1.5,1.2)))]
    shade="#e4e5e2";occasion="#746149";ink="#253035";muted="#516066"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.labelcolor":ink,"xtick.color":muted,"ytick.color":muted,"text.color":ink,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False})
    fig=plt.figure(figsize=(8,4.95));left,right,width=.08,.98,.422;top,gap,height=.745,.308,.206
    for j,(key,label,color,linestyle) in enumerate(regions):
        row,col=divmod(j,2);ax=fig.add_axes([left+col*(right-left-width),top-row*gap,width,height]);s=d[d.region==key].sort_values("day_offset");daily=s.calls.to_numpy(float);smooth=100*pd.Series(daily).rolling(7,min_periods=7).mean().to_numpy()/daily[pre].mean()
        ax.set_xlim(-56,30);ax.set_ylim(86,116);ax.set_yticks([90,100,110]);ax.set_xticks([-50,-36,-22,-8,9,23],["1 Feb","15 Feb","1 Mar","15 Mar","1 Apr","15 Apr"]);ax.axvspan(0,6.5,color=shade,lw=0,zorder=0);ax.axhline(100,lw=.65,color="#9ba7a4",zorder=1);ax.grid(axis="y",color="#dce1df",linewidth=.45);ax.spines["bottom"].set_color("#97a3a3");ax.spines["bottom"].set_linewidth(.45);ax.tick_params(length=0,pad=3,labelsize=7.1)
        if col:ax.tick_params(labelleft=False)
        if row<2:ax.tick_params(labelbottom=False)
        ax.plot(t[short],smooth[short],color=color,lw=1.65,ls=linestyle,zorder=3);ax.text(0,1.07,label,transform=ax.transAxes,va="bottom",ha="left",fontsize=9,weight="medium",color=color)
        announcements=[]
        if key=="Africa":announcements=[("2021-03-25","Potential Ever Given dip")]
        elif key=="Europe":announcements=[("2021-04-04","Easter")]
        elif key=="East and Southeast Asia":announcements=[("2021-02-12","Lunar New Year"),("2021-04-04","Qingming")]
        elif key=="West Central and South Asia":announcements=[("2021-02-12","Lunar New Year")]
        for date,labeltext in announcements:
            ix=int(np.flatnonzero(dates==pd.Timestamp(date))[0]);val=smooth[ix];lo,hi=ax.get_ylim();end=(val-lo)/(hi-lo)+.045;ty=.94
            ax.plot([t[ix],t[ix]],[min(end,ty-.075),ty-.07],transform=ax.get_xaxis_transform(),color=occasion,ls=(0,(1.4,2)),lw=.6,zorder=4);ax.text(t[ix],ty,labeltext,transform=ax.get_xaxis_transform(),color=occasion,fontsize=7.1,ha="center",va="top",zorder=5,bbox={"facecolor":"white","edgecolor":"none","alpha":.9,"pad":.3})
    fig.text(.013,.50,"Calls (pre-event mean = 100)",rotation=90,ha="center",va="center",fontsize=7.8);fig.legend(handles=[Line2D([],[],color="#355d70",lw=1.5,label="PortWatch"),Patch(fc=shade,label="Ever Given Incident")],loc="lower center",bbox_to_anchor=(.50,.013),ncol=2,frameon=False,fontsize=8,handlelength=1.6,handletextpad=.45,columnspacing=1.6)
    save(fig,out/"si/figure_validation/04_port_calls.pdf")


def render_ever_given(out: Path):
    base_rc=plt.rcParams.copy()

    d=pd.read_csv(DATA/"ever_given_geographic_dynamics.csv"); weeks=np.arange(-4,4); midpoints=weeks*7+3.5
    BLUE,ORANGE,BLACK="#2878B5","#AD6129","#111111"
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":10,"xtick.labelsize":8.5,"ytick.labelsize":9,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.8,"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"})
    fig=plt.figure(figsize=(7.75,3.2)); left=fig.add_axes([.085,.275,.435,.68]); right=fig.add_axes([.711,.275,.278,.68])
    left.axvspan(0,6.5,facecolor="#EAEAEA",zorder=0);left.axhline(0,color=".52",lw=.65,zorder=1)
    series=[("PortWatch",BLACK,"o","-",1.6,2.7),("closure",BLUE,"s","-",1.7,2.7),("control",ORANGE,"^",(0,(3,2)),1.35,2.8)]
    for arm,color,marker,ls,lw,ms in series:
        rows=d[(d.region=="Red Sea")&(d.source==arm)].sort_values("week")
        if arm!="PortWatch":
            y=rows.change_vs_trend_percent.to_numpy();lo=rows.mean_ci95_low.to_numpy();hi=rows.mean_ci95_high.to_numpy()
            left.errorbar(midpoints,y,yerr=[y-lo,hi-y],fmt="none",ecolor=color,elinewidth=.8,capsize=1.8,capthick=.8,alpha=.82,zorder=2.5)
        left.plot(midpoints,rows.change_vs_trend_percent,color=color,marker=marker,markevery=None if arm=="PortWatch" else [4,5],ms=ms,ls=ls,lw=lw,zorder=3)
    left.set_xlim(-28,28);left.set_ylim(-22,23);left.set_xticks([-28,-14,0,14],["23 Feb","9 Mar","23 Mar","6 Apr"]);left.set_ylabel("Red Sea calls vs. expected (%)",labelpad=5);left.set_xlabel("Date in 2021",labelpad=4);left.grid(axis="y",alpha=.17,lw=.6);left.tick_params(length=3,width=.7)
    regions=["Red Sea","Mediterranean","All other ports"]
    right.set_axisbelow(True);right.grid(axis="x",color=".87",lw=.55);right.set_yticks([2,1,0],["Red Sea","Mediterranean","Other"])
    for y,region in zip([2,1,0],regions):
        for arm,color,marker,ls,lw,ms in series:
            row=d[(d.region==region)&(d.source==arm)&(d.week==0)];x=float(row.change_vs_trend_percent.iloc[0]);yp=y+{"PortWatch":.17,"closure":0,"control":-.17}[arm]
            if arm=="PortWatch":right.plot(x,yp,color=color,marker=marker,ms=4.5,ls="none",zorder=3)
            else:
                lo=float(row.mean_ci95_low.iloc[0]);hi=float(row.mean_ci95_high.iloc[0]);right.errorbar(x,yp,xerr=[[x-lo],[hi-x]],color=color,marker=marker,markersize=4.5,ls="none",capsize=2,elinewidth=.85,capthick=.85,zorder=3)
    right.set_ylim(-.5,2.5);right.spines["left"].set_visible(False);right.axvline(0,color=".52",lw=.65,zorder=1);right.set_xlim(-16.3,4.5);right.set_xticks([-15,-10,-5,0]);right.set_xlabel("23–29 March vs. expected (%)",labelpad=4);right.tick_params(axis="y",length=0,pad=5);right.tick_params(axis="x",length=3,width=.7)
    handles=[Line2D([],[],color=BLACK,lw=1.6,marker="o",ms=2.7,label="PortWatch"),Line2D([],[],color=BLUE,lw=1.7,marker="s",ms=2.7,label="Model with shock"),Line2D([],[],color=ORANGE,lw=1.35,ls=(0,(3,2)),marker="^",ms=2.8,label="Model without shock"),Patch(facecolor="#EAEAEA",label="Ever Given incident")]
    fig.legend(handles=handles,ncol=4,loc="lower center",bbox_to_anchor=(.50,.035),frameon=False,fontsize=7.25,handlelength=1.55,columnspacing=1.05,handletextpad=.45)
    save(fig,out/"si/figure_validation/01_regional_response.pdf",tight=True)
    render_region_series(out)
    plt.rcParams.update(base_rc)


def main():
    p=argparse.ArgumentParser(description=MODULE_DESCRIPTION); p.add_argument("OUTPUT_DIR",type=Path); out=p.parse_args().OUTPUT_DIR.resolve()
    out.mkdir(parents=True,exist_ok=True)
    render_calibration(out); render_waiting(out); render_ever_given(out); render_recovery(out); render_markov(out)
    print(f"Rendered 19 PDF figures under {out}")


if __name__=="__main__": main()
