package dicves.jnnl.weight.impl;

import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;
import java.util.Arrays;
import java.util.Random;

final class InitSupport {
    private InitSupport() {}

    static void checkShape(FMatrixRMaj w, int inputDim, int outputDim) {
        if (w.getNumRows() != inputDim || w.getNumCols() != outputDim) {
            throw new IllegalArgumentException(
                "w shape " + w.getNumRows() + "x" + w.getNumCols() +
                " != (" + inputDim + "x" + outputDim + ")");
        }
    }

    @WithSupport(model = "Claude Fable Latest", onlyEdited = true)
    static void fillUniform(Random rng, FMatrixRMaj m, float lo, float hi) {
        float range = hi - lo;
        float[] d = m.data;
        int n = m.getNumElements();
        for (int i = 0; i < n; i++) {
            d[i] = lo + rng.nextFloat() * range;
        }
    }

    @WithSupport(model = "Claude Fable Latest", onlyEdited = true)
    static void fillGaussian(Random rng, FMatrixRMaj m, float std) {
        float[] d = m.data;
        int n = m.getNumElements();
        for (int i = 0; i < n; i++) {
            d[i] = (float) (rng.nextGaussian() * std);
        }
    }

    static void zero(FMatrixRMaj v) {
        if (v == null) return;
        Arrays.fill(v.data, 0, v.getNumElements(), 0f);
    }
}
