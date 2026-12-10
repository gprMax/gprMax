"""Build organizer figures from the five validated horn outputs and a native COMSOL mesh export."""
import argparse
import io
import re
from itertools import combinations
from pathlib import Path
import zipfile

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd

from testing.validation.compare_horn_fem import cut, gprmax_results
from testing.validation.validate_dgtd_horn_fdtd import build_scene


NAMES = ["gprMax FDTD", "gprMax DGTD", "Hybrid · inside DG", "Hybrid · outside on Yee", "COMSOL FEM"]
COLORS = ["#c15412", "#137b95", "#35803c", "#834999", "#202731"]
STYLES = ["-.", "--", (0, (6, 2, 1, 2)), ":", "-"]
HYB = "gprMax Yee + DGTD"
TET_EDGES = tuple(combinations(range(4), 2))
PRISM_EDGES = ((0,1),(1,2),(2,0),(3,4),(4,5),(5,3),(0,3),(1,4),(2,5))


def save(fig, dest, name):
    fig.savefig(dest / (name+".png"), dpi=175, facecolor="white")
    plt.close(fig)


def comsol_mesh(path):
    raw = path.read_text().splitlines()
    def read(marker, count, dtype):
        return np.loadtxt(io.StringIO("\n".join(raw[marker+1:marker+1+count])),dtype=dtype)
    at = raw.index("# Mesh vertex coordinates")
    nv = int(next(s.split()[0] for s in raw if "# number of mesh vertices" in s))
    vertices = read(at,nv,float)*1000
    cells = {}
    for kind in ("tet","prism"):
        start = next(i for i,s in enumerate(raw) if re.search(r"\b"+kind+r" # type name",s))
        at = raw.index("# Elements",start)
        cells[kind] = read(at,int(raw[at-1].split()[0]),int)
    assert (len(cells["tet"]),len(cells["prism"])) == (70386,16040)
    return vertices,cells


def section(ax, vertices, cells, edges, facecolor="white"):
    coords = vertices[cells]
    yy = coords[:,:,1] - .001
    polygons = []
    for p in coords[(yy.min(1)<0)&(yy.max(1)>0)]:
        iy = p[:,1] - .001
        cut = [p[i]+(p[j]-p[i])*iy[i]/(iy[i]-iy[j]) for i,j in edges if iy[i]*iy[j]<0]
        if len(cut)<3:
            continue
        pts = np.array(cut)[:,[0,2]]
        d = pts-pts.mean(0)
        polygons.append(pts[np.argsort(np.arctan2(d[:,1],d[:,0]))])
    ax.add_collection(PolyCollection(polygons,linewidths=.28,edgecolors="#88a4b3",facecolors=facecolor,zorder=2))


def box(ax, bounds, color, style="-", lw=1.5):
    x,z,X,Z = bounds
    ax.add_patch(Rectangle((x,z), X-x,Z-z,fill=False,ec=color,ls=style,lw=lw,zorder=5))


def lattice(ax, xs, zs):
    lines = [[(x,zs[0]),(x,zs[-1])] for x in xs]+[[(xs[0],z),(xs[-1],z)] for z in zs]
    ax.add_collection(LineCollection(lines,colors="#a3b6c1",linewidths=.34))


def mesh_figure(dest, paths, native):
    fig = plt.figure(figsize=(13.5,8.5), layout="constrained")
    grid = fig.add_gridspec(2,3)
    horn=fig.add_subplot(grid[0,0],projection="3d")
    with h5py.File(paths[1]) as f:
        m=f["dgtd"]; v=m["vertices"][:]*1000; tri=m["tri"][:]; tags=m["tri_names"].asstr()[:][m["tri_group"][:]]
        for tag,col in (("pec","#bdced6"),("feed","#c6783c")):
            horn.add_collection3d(Poly3DCollection(v[tri[tags==tag]],facecolors=col,edgecolors="#557585",linewidths=.28))
    horn.set(xlim=(-22,22),ylim=(-17,17),zlim=(-21,23),xlabel="x (mm)",ylabel="y (mm)",zlabel="z (mm)",
             title="WR-90 pyramidal horn\n22.86 × 10.16 mm feed · 42 × 32 mm aperture")
    horn.set_box_aspect((44,34,44)); horn.view_init(29,-55)
    panels=[fig.add_subplot(grid[i//3,i%3]) for i in range(1,6)]
    details=["0.635 × 0.635 × 1 mm Yee cells","21,845 P2 tetrahedra","6,655 P2 tetrahedra · 2 mm Yee host",
             "6,655 P2 tetrahedra · 2 mm Yee host","70,386 tetrahedra · 16,040 prisms"]
    for i,ax in enumerate(panels):
        if i==0:
            with h5py.File(paths[i]) as h:
                spacing=h.attrs["dx_dy_dz"]*1000; n=h.attrs["nx_ny_nz"]
                off=np.array([70,64,42])*spacing
                lattice(ax,np.arange(n[0]+1)*spacing[0]-off[0],np.arange(n[2]+1)*spacing[2]-off[2])
                lo,hi=(h["ntff/surface"].attrs["logical_bounds"].reshape(2,3)*spacing-off)
                box(ax,[lo[0],lo[2],hi[0],hi[2]],"#c24e18","--")
                # Plot the PEC plates that intersect the section through the guide.
                segments=[]
                for obj in build_scene().geometry_objects:
                    p,q=np.array(obj.kwargs["p1"])*1000-off,np.array(obj.kwargs["p2"])*1000-off
                    if p[1]<=.001<=q[1]:
                        segments.append([p[[0,2]],q[[0,2]]])
                ax.add_collection(LineCollection(segments,colors="#203743",linewidths=1.7,zorder=4))
        elif i in (1,2,3):
            with h5py.File(paths[i]) as h:
                v=h["dgtd/vertices"][:]*1000-(64 if i>=2 else 0)
                if i>=2:
                    lattice(ax,np.arange(-64,65,2),np.arange(-64,65,2))
                section(ax,v,h["dgtd/tet"][:],TET_EDGES)
                if i>=2:
                    box(ax,[-44,-42,44,46],"#204c63")
                if i==3:
                    lo,hi=h["ntff/surface"].attrs["logical_bounds"].reshape(2,3)*2-64
                    limits=[lo[0],lo[2],hi[0],hi[2]]
                else:
                    limits=[-26,-25,26,28]
                box(ax,limits,"#c24e18","--")
        else:
            vertices,cells=native
            section(ax,vertices,cells["tet"],TET_EDGES)
            section(ax,vertices,cells["prism"],PRISM_EDGES,"#e6eff3")
        if i>0:
            for sign in (-1,1):
                ax.plot(np.array([11.43,11.43,21])*sign,[-20,-8,22],c="#203743",lw=1.65,zorder=4)
            ax.plot([-11.43,11.43],[-20,-20],c="#203743",lw=1.65,zorder=4)
        ax.set(aspect="equal",xlim=(-65,65),ylim=(-65,65),xticks=(-60,-30,0,30,60),yticks=(-60,-30,0,30,60),
               xlabel="x (mm)",ylabel="z (mm)",title=NAMES[i]+"\n"+details[i])
    fig.suptitle("Horn geometry and computational meshes",fontsize=19)
    fig.legend(handles=[Line2D([],[],color="#203743",lw=2,label="Horn wall / feed profile"),
                        Line2D([],[],color="#204c63",label="Hybrid coupling boundary"),
                        Line2D([],[],color="#c24e18",ls="--",label="gprMax NTFF surface")],
               loc="outside lower center",ncol=3,frameon=False)
    save(fig,dest,"01_meshes")


def data(base,stem):
    old=pd.read_csv(base/(stem+".csv"))
    new=pd.read_csv(base/"yee_ramahi"/(stem+".csv"))
    df=pd.concat([old,new[new.solver==HYB].assign(solver=NAMES[3])],ignore_index=True)
    return df.replace({"solver":{"gprMax Yee FDTD":NAMES[0],HYB:NAMES[2]}})


def curve(ax,x,y,i,label=None):
    ax.plot(x,y,ls=STYLES[i],color=COLORS[i],lw=1.6,label=label,zorder=6-i if i!=4 else 1)


def patterns(dest,df):
    overview,allaxes=plt.subplots(5,2,figsize=(12,15),layout="constrained",sharex=True,sharey=True)
    for j,ghz in enumerate(range(8,13)):
        fig,axes=plt.subplots(2,2,figsize=(11,6.1),layout="constrained",sharex=True,
                              gridspec_kw={"height_ratios":[2,1]})
        for k,plane in enumerate(("E","H")):
            table=df[(df.frequency_Hz==ghz*1e9)&(df.plane==plane)].pivot(index="signed_theta_deg",columns="solver",values="directivity_dBi")
            for i,name in enumerate(NAMES):
                for ax in (axes[0,k],allaxes[j,k]):
                    curve(ax,table.index,table[name],i,name)
                if i!=4:
                    curve(axes[1,k],table.index,table[name]-table[NAMES[4]],i)
            axes[1,k].axhline(0,color="#75838a",lw=.7)
            axes[0,k].set(title=plane+"-plane",ylim=(-35,16))
            axes[1,k].set(xlabel="Signed angle from boresight (°)")
            allaxes[j,k].set(ylim=(-35,16),title=f"{ghz} GHz · {plane}-plane")
            for ax in (axes[0,k],axes[1,k],allaxes[j,k]):
                ax.set(xlim=(-180,180),xticks=np.arange(-180,181,45))
                ax.grid(alpha=.2)
        axes[0,0].set_ylabel("Directivity (dBi)"); axes[1,0].set_ylabel("Difference from FEM (dB)")
        allaxes[j,0].set_ylabel("Directivity (dBi)")
        fig.suptitle(f"WR-90 horn radiation pattern at {ghz} GHz",fontsize=17)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=5,fontsize=9)
        save(fig,dest,f"02_far_field_{ghz:02d}_GHz")
    for ax in allaxes[-1]: ax.set_xlabel("Signed angle from boresight (°)")
    overview.suptitle("Principal-plane far fields across the operating band",fontsize=18)
    overview.legend(*allaxes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=5)
    save(overview,dest,"02_far_field_all")


def reflection(dest,df):
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained",gridspec_kw={"width_ratios":[1.6,1]})
    for ax in axs:
        for i,name in enumerate(NAMES):
            d=df[df.solver==name].sort_values("frequency_Hz")
            x=d.frequency_Hz/1e9; y=d.S11_dB
            if i in (3,4):
                ax.plot(x,y,ls="none",marker="D" if i==3 else "o",mfc="none" if i==3 else COLORS[i],ms=4.8,
                        mec=COLORS[i],color=COLORS[i],label=name)
            else:
                curve(ax,x,y,i,name)
        ax.set(xlabel="Frequency (GHz)",ylabel="Feed-plane |S₁₁| (dB)")
        ax.grid(alpha=.2)
    axs[0].set(xlim=(8,12),title="Operating band")
    axs[1].set(xlim=(8.1,8.7),title="Reflection minimum")
    fig.suptitle("Feed reflection · both hybrid observers give the same S₁₁",fontsize=16)
    fig.legend(*axs[0].get_legend_handles_labels(),loc="outside lower center",ncol=5,fontsize=9)
    save(fig,dest,"03_s11")


def power_comparison(dest, metrics):
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    for i,name in enumerate(NAMES):
        r=metrics[(metrics.solver==name)&(metrics.plane=="E")].sort_values("frequency_Hz")
        x=r.frequency_Hz/1e9
        curve(axes[0],x,r.boresight_dBi,i,name)
        curve(axes[1],x,100*r.radiated_to_accepted,i,name)
        for ax,y in zip(axes,(r.boresight_dBi,100*r.radiated_to_accepted)):
            ax.scatter(x,y,s=18,color=COLORS[i])
    axes[0].set_ylabel("Boresight directivity (dBi)")
    axes[1].set_ylabel("Radiated / accepted power (%)")
    for ax in axes:
        ax.set(xlabel="Frequency (GHz)",xticks=range(8,13))
        ax.grid(alpha=.2)
    fig.suptitle("Forward directivity and radiated power recovered at each surface",fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=5,fontsize=9)
    save(fig,dest,"02_pattern_and_power")


def timing(dest,base):
    measured=pd.read_csv(base/"yee_ramahi/solve_times.csv")
    rows=measured.iloc[[1,0,2,3]].copy()
    rows.index=[0,1,3,4]
    # Original interior CUDA log records both solver and complete-run timers.
    rows.loc[2]=[NAMES[2],"8–12","one broadband time loop",32.8767,53.7059,"five_hybrid.log"]
    rows=rows.sort_index(); rows["solver"]=NAMES
    rows["separate_far_field_export_s"]=[0,0,0,0,21]
    rows.to_csv(dest/"solve_times.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,4.7),layout="constrained",gridspec_kw={"width_ratios":[1.6,1]})
    yy=np.arange(5)
    for i,r in rows.iterrows():
        axes[0].barh(i,r.run_seconds,height=.56,color="#dce4e8")
        axes[0].barh(i,r.solve_seconds,height=.56,color=COLORS[i])
        total=r.run_seconds+r.separate_far_field_export_s
        if r.separate_far_field_export_s:
            axes[0].barh(i,r.separate_far_field_export_s,left=r.run_seconds,height=.56,color="white",edgecolor="#8898a0",hatch="///")
        axes[0].text(total+2,i,f"{r.solve_seconds:.1f} / {total:.1f}",va="center",fontsize=9)
    axes[0].set(yticks=yy,yticklabels=NAMES,xlim=(0,160),xlabel="Seconds · labels show solve / total",title="Five-frequency comparison")
    axes[0].invert_yaxis()
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc="#647d89",label="Solve"),Patch(fc="#dce4e8",label="Other run time"),
        Patch(fc="white",ec="#8898a0",hatch="///",label="FEM pattern export")],loc="outside lower center",ncol=3,fontsize=9)
    singles=measured.iloc[4:]
    axes[1].bar(range(8,13),singles.solve_seconds,color=COLORS[4],width=.6)
    axes[1].bar_label(axes[1].containers[0],fmt="%.2f",padding=4)
    axes[1].set(xlabel="Frequency (GHz)",ylabel="Study time (s)",ylim=(0,21),title="Individual COMSOL studies")
    fig.suptitle("Horn solve time and time to far-field output",fontsize=17)
    save(fig,dest,"04_solve_time")


def main(base,mesh):
    dest=base/"five_case_figures"; dest.mkdir(exist_ok=True)
    paths=[base/"horn_five_band_fdtd.h5",base/"horn_five_band_standalone.h5",base/"horn_five_band_hybrid.h5",
           base/"yee_ramahi/horn_five_band_hybrid.h5"]
    runs=[gprmax_results(path) for path in paths]
    np.testing.assert_array_equal(runs[2]["s"],runs[3]["s"])
    curves=data(base,"horn_fem_cuts"); s11=data(base,"horn_fem_s11"); metrics=data(base,"horn_fem_metrics")
    assert set(curves.solver)==set(NAMES) and len(curves)==5*5*2*73
    for name,path,run in zip(NAMES,paths,runs):
        np.testing.assert_allclose(s11[s11.solver==name].S11_dB,20*np.log10(abs(run["s"])))
        for plane,angle in (("E",90),("H",0)):
            for j,hz in enumerate(range(8,13)):
                tab=curves[(curves.solver==name)&(curves.plane==plane)&(curves.frequency_Hz==hz*1e9)]
                t,d=cut(run,j,angle)
                np.testing.assert_allclose(tab.signed_theta_deg,t)
                np.testing.assert_allclose(tab.directivity_dBi,d)
    mesh_figure(dest,paths,comsol_mesh(mesh))
    patterns(dest,curves); power_comparison(dest,metrics); reflection(dest,s11); timing(dest,base)
    for stem,frame in (("far_field_cuts",curves),("s11",s11),("metrics",metrics)):
        frame.to_csv(dest/(stem+".csv"),index=False)
    with zipfile.ZipFile(dest/"horn_figures.zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.iterdir()):
            if p.suffix in (".csv",".png",".md"): z.write(p,p.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("comsol_mesh",type=Path)
    args=parser.parse_args()
    main(args.base,args.comsol_mesh)
