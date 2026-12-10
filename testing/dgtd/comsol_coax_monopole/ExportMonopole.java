import com.comsol.model.util.*;
import java.util.Arrays;

/** Export a previously solved model without re-solving its frequency sweep. */
public class ExportMonopole {
    public static void main(String[] args) throws Exception {
        var m = ModelUtil.load("export", "monopole_monopole.mph");
        if (Arrays.asList(m.result().numerical().tags()).contains("cut")) {
            m.result().numerical().remove("cut");
        }
        if (Arrays.asList(m.result().table().tags()).contains("out")) {
            m.result().table().remove("out");
        }
        CoaxMonopole.export(m);
    }
}
