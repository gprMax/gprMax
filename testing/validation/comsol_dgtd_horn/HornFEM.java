import com.comsol.model.*;
import com.comsol.model.physics.*;
import com.comsol.model.util.*;
import java.util.*;

/** COMSOL 6.4 RF, full 3-D frequency-domain WR90 horn.
 * Coordinates and fields are in SI. No symmetry images or aperture approximation.
 */
public class HornFEM {
    static int[] only(int[] from, int[]... exclude) {
        TreeSet<Integer> set=new TreeSet<>();
        for(int v:from) set.add(v);
        for(int[] group:exclude) for(int v:group) set.remove(v);
        return set.stream().mapToInt(Integer::intValue).toArray();
    }

    static int[] plane(Model m, String tag, double z) {
        var sel=m.component("c").selection().create(tag,"Box");
        sel.set("entitydim",2); sel.set("condition","inside");
        sel.set("xmin",-.022); sel.set("xmax",.022);
        sel.set("ymin",-.017); sel.set("ymax",.017);
        sel.set("zmin",z-1e-8); sel.set("zmax",z+1e-8);
        return sel.entities(2);
    }

    static Model build(double hmax, String frequenciesGHz) {
        Model m=ModelUtil.create("Horn");
        m.component().create("c",true);
        var c=m.component("c");
        GeomSequence g=c.geom().create("g",3);
        for(String tag:new String[]{"outer","air"}) {
            var sphere=g.create(tag,"Sphere");
            sphere.set("r",tag.equals("outer")?.064:.050);
            sphere.set("selresult","on"); sphere.set("selresultshow","all");
        }
        var tube=g.create("tube","Block");
        tube.set("pos",new double[]{-.01143,-.00508,-.020});
        tube.set("size",new double[]{.02286,.01016,.012});
        tube.set("selresult","on"); tube.set("selresultshow","all");
        var flare=g.create("flare","Hexahedron");
        flare.set("p",new double[][]{
            {-.01143,-.01143,.01143,.01143,-.021,-.021,.021,.021},
            {-.00508,.00508,.00508,-.00508,-.016,.016,.016,-.016},
            {-.008,-.008,-.008,-.008,.022,.022,.022,.022}});
        flare.set("selresult","on"); flare.set("selresultshow","all"); g.run();
        int[] feed=plane(m,"feed",-.020), throat=plane(m,"throat",-.008), mouth=plane(m,"mouth",.022);
        int[] side1=only(c.selection("g_tube_bnd").entities(2),feed,throat);
        int[] side2=only(c.selection("g_flare_bnd").entities(2),throat,mouth);
        int[] shell=only(c.selection("g_outer_dom").entities(3),c.selection("g_air_dom").entities(3));
        System.out.println("BOUNDARIES feed="+Arrays.toString(feed)+" throat="+Arrays.toString(throat)
            +" mouth="+Arrays.toString(mouth)+" guidePEC="+Arrays.toString(side1)+" flarePEC="+Arrays.toString(side2)
            +" pml="+Arrays.toString(shell));
        if(feed.length!=1 || throat.length!=1 || mouth.length!=1 || side1.length!=4 || side2.length!=4 || shell.length!=1)
            throw new IllegalStateException("Unexpected topology in the horn or shell selections");
        var air=c.material().create("airmat","Common");
        air.selection().all(); air.propertyGroup("def").set("relpermittivity","1");
        air.propertyGroup("def").set("relpermeability","1"); air.propertyGroup("def").set("electricconductivity","0[S/m]");
        var pml=c.coordSystem().create("pml","PML");
        pml.selection().set(shell); pml.set("ScalingType","Spherical");
        Physics em=c.physics().create("emw","ElectromagneticWaves","g");
        em.prop("ShapeProperty").set("order_electricfield","2");
        em.create("guidePEC","PerfectElectricConductor",2).selection().set(side1);
        em.create("flarePEC","PerfectElectricConductor",2).selection().set(side2);
        var port=em.create("port","Port",2);
        port.selection().set(feed); port.set("PortType","Rectangular"); port.set("PortModeNumber","10");
        port.set("PortSlit",true); port.set("SlitType","PECBacked");
        // In this finalized geometry the default arrow points out of the bore.
        port.set("PortOrientation","ReversePort"); port.set("PortExcitation","on");
        em.create("ffd","FarFieldDomain",3).selection().named("g_air_dom");
        MeshSequence mesh=c.mesh().create("mesh");
        mesh.automatic(false); mesh.create("ft","FreeTet");
        mesh.feature("size").set("custom","on"); mesh.feature("size").set("hmax",hmax);
        mesh.feature("size").set("hmin",.0015); mesh.feature("size").set("hgrad",1.32);
        mesh.run();
        System.out.println("MESH tetrahedra="+mesh.getNumElem("tet")+" hmax_m="+hmax+" shape=Nedelec_first_kind order=2");
        m.study().create("study");
        m.study("study").create("freq","Frequency");
        m.study("study").feature("freq").set("plist",frequenciesGHz);
        m.study("study").feature("freq").set("punit","GHz");
        return m;
    }

    static void export(Model m) {
        // Nine tensor patches per side with 4x4 Gauss nodes each give a
        // maximum node separation below 2 mm on the 42--50 mm faces.
        int patches=9, n=4*patches, count=6*n*n;
        double[] q={-.8611363115940526,-.3399810435848563,.3399810435848563,.8611363115940526};
        double[] w={.3478548451374539,.6521451548625461,.6521451548625461,.3478548451374539};
        double[] lo={-.025,-.021,-.024}, hi={.025,.021,.026};
        double[][] xyz=new double[3][count+2], normal=new double[3][count];
        double[] area=new double[count]; int at=0;
        for(int a=0;a<3;a++) for(int sign:new int[]{-1,1}) {
            int u=(a+1)%3,v=(a+2)%3;
            for(int i=0;i<n;i++) for(int j=0;j<n;j++,at++) {
                xyz[a][at]=sign<0?lo[a]:hi[a];
                normal[a][at]=sign;
                xyz[u][at]=lo[u]+(hi[u]-lo[u])/patches*(i/4+(q[i%4]+1)*.5);
                xyz[v][at]=lo[v]+(hi[v]-lo[v])/patches*(j/4+(q[j%4]+1)*.5);
                area[at]=(hi[u]-lo[u])*(hi[v]-lo[v])*w[i%4]*w[j%4]/(4.*patches*patches);
            }
        }
        xyz[2][count]=-.015; xyz[2][count+1]=-.025;
        var ev=m.result().numerical().create("probe","Interp");
        ev.set("expr",new String[]{"emw.Ex","emw.Ey","emw.Ez","emw.Hx","emw.Hy","emw.Hz","emw.S11","freq"});
        ev.setInterpolationCoordinates(xyz);
        double[][][] real=ev.getData(), imag=ev.getImagData();
        String[] headers={"frequency_hz","x","y","z","nx","ny","nz","area_m2",
            "Ex_re","Ex_im","Ey_re","Ey_im","Ez_re","Ez_im","Hx_re","Hx_im","Hy_re","Hy_im","Hz_re","Hz_im"};
        double[][] rows=new double[real[0].length*count][headers.length];
        for(int f=0;f<real[0].length;f++) {
            System.out.println("RESPONSE frequency="+real[7][f][0]+" S11="+real[6][f][0]+","+imag[6][f][0]+
                " guideEy="+Math.hypot(real[1][f][count],imag[1][f][count])+
                " rearEy="+Math.hypot(real[1][f][count+1],imag[1][f][count+1]));
            for(int i=0;i<count;i++) {
                double[] row=rows[f*count+i];
                row[0]=real[7][f][i];
                for(int a=0;a<3;a++){row[1+a]=xyz[a][i]; row[4+a]=normal[a][i];}
                row[7]=area[i];
                for(int a=0;a<6;a++){row[8+2*a]=real[a][f][i];row[9+2*a]=imag[a][f][i];}
            }
        }
        var table=m.result().table().create("trace","Table");
        table.setTableData(rows); table.setColumnHeaders(headers); table.save("surface_fields.csv");
        m.result().table().remove("trace");
    }
    public static Model run(double hmax, String frequenciesGHz) {
        Model m=build(hmax,frequenciesGHz);
        m.study("study").run();
        export(m);
        return m;
    }
    public static void main(String[] args) { try{run(.005,"8 9 10 11 12");}catch(Throwable ex){ex.printStackTrace();throw ex;} }
}
