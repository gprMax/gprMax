import com.comsol.model.*;
import com.comsol.model.util.*;

/** Evaluate COMSOL's RF far-field operator on directions from the phase centre.
 * emw.Efar* are range-normalized phasors from COMSOL's spherical Far-Field
 * Calculation. The spatial evaluation point selects the direction, not range.
 * The observation sphere (r=46 mm) lies in homogeneous physical air.
 */
public class NativeHornPattern {
    public static void evaluate(Model m) {
        int nt=37, np=72, rows=nt*np;
        var ev=m.result().numerical().create("nativepattern","Interp");
        ev.set("expr",new String[]{"freq","emw.Efarx","emw.Efary","emw.Efarz"});
        double[][] result=null;
        // Process polar rings separately to limit temporary integral storage.
        for(int t=0;t<nt;t++){
            double theta=Math.toRadians(5*t);
            double[][] xyz=new double[3][(t==0||t==nt-1)?1:np];
            for(int p=0;p<xyz[0].length;p++){
                double phi=Math.toRadians(p*5);
                xyz[0][p]=.046*Math.sin(theta)*Math.cos(phi);
                xyz[1][p]=.046*Math.sin(theta)*Math.sin(phi);
                xyz[2][p]=.046*Math.cos(theta);
            }
            ev.setInterpolationCoordinates(xyz);
            double[][][] r=ev.getData(), im=ev.getImagData();
            if(result==null) result=new double[r[0].length*rows][9];
            for(int f=0;f<r[0].length;f++) for(int p=0;p<np;p++){
                int index=xyz[0].length==1?0:p;
                double[] row=result[f*rows+t*np+p];
                row[0]=r[0][f][index];row[1]=5*t;row[2]=5*p;
                for(int a=0;a<3;a++){row[3+2*a]=r[1+a][f][index];row[4+2*a]=im[1+a][f][index];}
            }
            System.out.println("NATIVE_PATTERN theta_deg="+(5*t));
        }
        var table=m.result().table().create("rfnative","Table");
        table.setTableData(result);
        table.setColumnHeaders(new String[]{"frequency_hz","theta_deg","phi_deg","Efarx_re","Efarx_im",
            "Efary_re","Efary_im","Efarz_re","Efarz_im"});
        table.save("native_field_table.csv");
        m.result().table().remove("rfnative");
    }
    public static void main(String[] args) throws Exception {
        Model m=ModelUtil.load("Pattern","fem_Horn.mph");
        evaluate(m);
        ModelUtil.remove("Pattern");
    }
}
