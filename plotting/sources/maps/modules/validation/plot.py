#!/usr/bin/env python3


from __future__ import annotations
MODULE_DESCRIPTION = 'Render the two map panels used in the submitted validation figures.\n\nUsage: python plot.py OUTPUT_DIR\nDependencies: numpy, pandas, matplotlib, Basemap.\n'

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def save(fig, out: Path, *, dpi=None, tight=False):
    out.parent.mkdir(parents=True, exist_ok=True)

    kwargs = {"facecolor": "white"}
    if tight:
        kwargs["bbox_inches"] = "tight"
    if dpi is not None:
        kwargs["dpi"] = dpi
    fig.savefig(out, **kwargs)
    plt.close(fig)


def render_eg_map(out: Path):
    from mpl_toolkits.basemap import Basemap
    from matplotlib.patches import Polygon
    import matplotlib.patheffects as pe
    d=pd.read_csv(DATA/"ever_given_port_map_changes.csv");xmin,xmax,ymin,ymax=24,67,9,43
    sel=d[d.source=="PortWatch"].sort_values("portwatch_id");assert len(sel)==155
    obs=sel.calls_change_per_day.to_numpy();sim=d[d.source=="TIDES"].sort_values("portwatch_id").calls_change_per_day.to_numpy()
    if not np.array_equal(sel.portwatch_id.to_numpy(),d[d.source=="TIDES"].sort_values("portwatch_id").portwatch_id.to_numpy()):raise ValueError("Map memberships differ")

    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":10,"xtick.labelsize":8.5,"ytick.labelsize":9,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.8,"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"})
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"savefig.facecolor":"white","axes.linewidth":.45})
    fig=plt.figure(figsize=(8,4.58));axes=[fig.add_axes([.034,.209,.455,.696]),fig.add_axes([.513,.209,.455,.696])]
    def project(ax):return Basemap(projection="merc",lat_ts=26,llcrnrlon=xmin,llcrnrlat=ymin,urcrnrlon=xmax,urcrnrlat=ymax,resolution="i",ax=ax)
    m0=project(axes[0])
    cmap=LinearSegmentedColormap.from_list("calls",["#e08214","#fdb863","#fff8ed","#92c5de","#2166ac"]);norm=Normalize(-1,1);halo=[pe.withStroke(linewidth=1.7,foreground=(.99,.98,.94,.82))];sea_halo=[pe.withStroke(linewidth=1,foreground=(.90,.95,.98,.8))]
    country=[("EGYPT",29.2,26.4),("TÜRKIYE",36,39.2),("SAUDI ARABIA",45.4,23.3),("IRAN",55,33.4),("SUDAN",29.9,15.9),("OMAN",55.9,20.4)];seas=[("Mediterranean\nSea",28.2,34,0),("Red Sea",37.4,20.6,-62),("Persian\nGulf",51.4,27.2,-16),("Arabian Sea",60.5,14.5,0)]
    for i,(ax,change,label) in enumerate(zip(axes,[obs,sim],["Observed arrivals","Our Model"])):
        m=m0 if i==0 else project(ax);m.drawmapboundary(fill_color="#e7f0f3",color="#a0aead",linewidth=.35,zorder=-2);m.fillcontinents(color="#e9e5d9",lake_color="#e7f0f3",zorder=0);m.drawcountries(color="#82877a",linewidth=.35,zorder=1);m.drawcoastlines(color="#788985",linewidth=.3,zorder=1)
        for name,lo,la in country:ax.text(*m(lo,la),name,ha="center",va="center",fontsize=6.5,color="#55574d",zorder=2,path_effects=halo,fontstretch="semi-expanded")
        for name,lo,la,rot in seas:ax.text(*m(lo,la),name,ha="center",va="center",rotation=rot,fontsize=7,fontfamily="DejaVu Serif",style="italic",color="#365b72",linespacing=.98,path_effects=sea_halo,zorder=2)
        order=np.argsort(abs(change));px,py=m(sel.longitude.to_numpy()[order],sel.latitude.to_numpy()[order]);ax.scatter(px,py,s=15,c=change[order],cmap=cmap,norm=norm,edgecolors="#424b46",linewidth=.27,zorder=3)
        ax.annotate("Suez Canal",xy=m(32.32,30.58),xytext=m(38.7,32.4),ha="center",va="center",fontsize=7,weight="semibold",arrowprops=dict(arrowstyle="-",color="#323a37",lw=.7,shrinkB=1.6,shrinkA=2),path_effects=halo,color="#28312d",zorder=5);ax.plot(*m(32.32,30.58),marker="+",ms=4.7,color="#252e2b",mew=.9,zorder=4)
        for name,txt in [("Jeddah",(43.2,20.8)),("Jebel Ali",(59.6,23.4))]:
            r=sel[sel.name==name].iloc[0];ax.annotate(name,xy=m(r.longitude,r.latitude),xytext=m(*txt),ha="center",va="center",fontsize=6.7,arrowprops=dict(arrowstyle="-",color="#5f645a",lw=.45,shrinkB=2,shrinkA=1),path_effects=halo,color="#333b32",zorder=5)
        for sp in ax.spines.values():sp.set_color("#a6aea6");sp.set_linewidth(.5)
        ax.set_xticks([]);ax.set_yticks([]);ax.text(0,1.032,label,transform=ax.transAxes,ha="left",va="bottom",fontweight="semibold",fontsize=10.5,color="#222c31")
        if i==1:ax.text(1,1.037,"50-run mean",transform=ax.transAxes,ha="right",va="bottom",fontsize=7.8,color="#4e5658")
    inset=fig.add_axes([.102,.005,.17,.18]);g=Basemap(projection="ortho",lon_0=39,lat_0=23,resolution="c",ax=inset);g.drawmapboundary(fill_color="#e3edf0",color="#a0aead",linewidth=.35,zorder=-2);g.fillcontinents(color="#c7c8bd",lake_color="#e3edf0",zorder=1);g.drawcoastlines(linewidth=.24,color="#858c81",zorder=2)
    lons=np.r_[np.linspace(xmin,xmax,43),np.full(34,xmax),np.linspace(xmax,xmin,43),np.full(34,xmin)];lats=np.r_[np.full(43,ymin),np.linspace(ymin,ymax,34),np.full(43,ymax),np.linspace(ymax,ymin,34)];ix,iy=g(lons,lats);inset.add_patch(Polygon(np.c_[ix,iy],closed=True,facecolor=(.45,.27,.13,.12),edgecolor="#6d4433",lw=.9,zorder=3))
    cax=fig.add_axes([.328,.085,.477,.025]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation="horizontal",extend="both",extendfrac=.035);cb.set_ticks([-1,-.5,0,.5,1],labels=["−1","−0.5","0","+0.5","+1"]);cb.ax.tick_params(length=2,pad=2,labelsize=8,width=.45,color="#7d817d");cb.outline.set_linewidth(.45);cb.outline.set_edgecolor("#878c88");cb.ax.set_title("Change in daily port calls, 23–29 March 2021",fontsize=8.5,pad=5)
    if cb.solids is not None:
        cb.solids.set_rasterized(False); cb.solids.set_edgecolor("face")
    save(fig,out/"si/figure_validation/03_portwatch_and_tides_maps.pdf",dpi=225)


def render_event_group_map(out: Path):
    base_rc=plt.rcParams.copy()

    from mpl_toolkits.basemap import Basemap
    d=pd.read_csv(DATA/"ever_given_event_group_map.csv")
    groups={label:d.event_group.eq(label).to_numpy() for label in ["Other","Mediterranean","Red Sea"]}
    assert {k:int(v.sum()) for k,v in groups.items()}=={"Other":1461,"Mediterranean":168,"Red Sea":24}

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.labelcolor":"#253035","xtick.color":"#516066","ytick.color":"#516066","text.color":"#253035","axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False})
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":8.2,"axes.facecolor":"#F7F9F9","figure.facecolor":"white","savefig.facecolor":"white"})
    fig=plt.figure(figsize=(8,4.2));ax=fig.add_axes([.06,.13,.88,.82],facecolor="white");m=Basemap(projection="cyl",llcrnrlon=-8,urcrnrlon=57,llcrnrlat=8,urcrnrlat=47,resolution="c",ax=ax)
    m.drawmapboundary(fill_color="#F7F9F9",color="#7E8A8C",linewidth=.55);m.fillcontinents(color="#E9E8E1",lake_color="#F7F9F9",zorder=0);m.drawcoastlines(color="#AEB8B9",linewidth=.4,zorder=1);m.drawcountries(color="#D1D6D5",linewidth=.25,zorder=1)
    lon=d.longitude.to_numpy();lat=d.latitude.to_numpy();view=(lon>=-8)&(lon<=57)&(lat>=8)&(lat<=47)
    map_style={"Other":("#8A9291",7,"o"),"Mediterranean":("#2878B5",12,"s"),"Red Sea":("#B75A12",16,"^")}
    for label in ["Other","Mediterranean","Red Sea"]:
        mask=groups[label]&view;color,size,marker=map_style[label]
        xx,yy=m(lon[mask],lat[mask]);ax.scatter(xx,yy,s=size,c=color,marker=marker,linewidths=.35,edgecolors="white",zorder=4)
    ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values():sp.set_color("#7E8A8C");sp.set_linewidth(.55)
    legend=fig.legend(handles=[Line2D([],[],marker=map_style[k][2],ls="none",ms=3.8,color=map_style[k][0],label=k) for k in ["Red Sea","Mediterranean","Other"]],loc="lower center",bbox_to_anchor=(.5,.025),ncol=3,frameon=False,fontsize=7.8,handletextpad=.5,columnspacing=1.45)
    legend.set_zorder(20)
    save(fig,out/"si/figure_validation/05_event_groups_world_map.pdf")
    plt.rcParams.update(base_rc)

def main():
    p=argparse.ArgumentParser(description=MODULE_DESCRIPTION); p.add_argument("OUTPUT_DIR",type=Path); out=p.parse_args().OUTPUT_DIR.resolve()
    out.mkdir(parents=True,exist_ok=True)
    render_eg_map(out)
    render_event_group_map(out)
    print(f"Rendered 2 map figures under {out}")


if __name__=="__main__": main()
