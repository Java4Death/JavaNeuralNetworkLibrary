package dicves.jnnl.optimizer.impl;

import dicves.jnnl.layer.Layer;
import dicves.jnnl.optimizer.Optimizer;
import org.ejml.data.FMatrixRMaj;
import org.ejml.dense.row.CommonOps_FDRM;

public class SGD implements Optimizer {
  private final float learningRate;

  public SGD(float learningRate) {
    this.learningRate = learningRate;
  }

  @Override
  public void step(Layer[] layers) {
    for (Layer layer : layers) {
      FMatrixRMaj[] params = layer.parameters();
      FMatrixRMaj[] grads = layer.gradients();

      for (int i = 0; i < params.length; i++) {
        // param = param - learningRate * grad (встроенная FMA-операция EJML без лишних буферов!)
        CommonOps_FDRM.addEquals(params[i], -learningRate, grads[i]);
      }
    }
  }
}