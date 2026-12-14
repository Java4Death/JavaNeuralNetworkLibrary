package dicves.jnnl.weight;

import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;

import java.util.Random;

// created by github.com/dicves-recode
// 2026 30 нояб.
@WithSupport(model = "Claude Fable Latest", onlyEdited = true)
public abstract class WeightInitializer {
  protected Random random = new Random();

  @WithSupport(model = "Claude Fable Latest", onlyEdited = false)
  public void setSeed(long seed) {
    this.random = new Random(seed);
  }

  public abstract void initialize(int inputDim, int outputDim, FMatrixRMaj w, FMatrixRMaj b);
}
