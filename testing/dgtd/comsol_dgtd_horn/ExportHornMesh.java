import com.comsol.model.Model;
import com.comsol.model.util.ModelUtil;

/** Export the mesh stored in the solved reference, without rebuilding it. */
public class ExportHornMesh {
    public static void main(String[] args) throws Exception {
        Model model = ModelUtil.load("Reference", "../dgtd_horn_fem/guide_inward/fem_Horn.mph");
        var mesh = model.component("c").mesh("mesh");
        if (mesh.getNumElem("tet") != 70386) throw new IllegalStateException("Unexpected reference mesh");
        mesh.export("reference.mphtxt");
        ModelUtil.remove("Reference");
    }
}
