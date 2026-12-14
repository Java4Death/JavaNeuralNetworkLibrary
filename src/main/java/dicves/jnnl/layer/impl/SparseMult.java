package dicves.jnnl.layer.impl;

import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;

import java.util.Arrays;

/**
 * Умножения на вход слоя, которые пропускают его нулевые элементы. На one-hot входе
 * от каждой строки остаётся одно слагаемое вместо {@code x.numCols}, на плотном входе
 * работы столько же, сколько у EJML.
 *
 * <p>Слагаемые складываются в том же порядке, что и в {@code CommonOps_FDRM}, а
 * пропускаются только равные нулю, поэтому результат на конечных числах тот же.
 * Отличия: ноль в результате всегда {@code +0.0}, а {@code 0 * NaN} и
 * {@code 0 * Infinity} не превращают строку результата в NaN.</p>
 */
@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
final class SparseMult {
  private SparseMult() {
  }

  /**
   * {@code out = x * w}. Замена {@code CommonOps_FDRM.mult(x, w, out)}.
   */
  static void mult(FMatrixRMaj x, FMatrixRMaj w, FMatrixRMaj out) {
    if (x.numCols != w.numRows) {
      throw new IllegalArgumentException(
        "x has " + x.numCols + " columns, but w has " + w.numRows + " rows");
    }
    out.reshape(x.numRows, w.numCols);

    int inputDim = x.numCols;
    int outDim = w.numCols;
    float[] xData = x.data;
    float[] wData = w.data;
    float[] outData = out.data;

    for (int row = 0; row < x.numRows; row++) {
      int xOffset = row * inputDim;
      int outOffset = row * outDim;
      Arrays.fill(outData, outOffset, outOffset + outDim, 0f);

      for (int k = 0; k < inputDim; k++) {
        float value = xData[xOffset + k];
        if (value == 0f) continue;

        int wOffset = k * outDim;
        for (int j = 0; j < outDim; j++) {
          outData[outOffset + j] += value * wData[wOffset + j];
        }
      }
    }
  }

  /**
   * {@code dW = x^T * dZ}. Замена {@code CommonOps_FDRM.multTransA(x, dZ, dW)}.
   */
  static void multTransA(FMatrixRMaj x, FMatrixRMaj dZ, FMatrixRMaj dW) {
    if (x.numRows != dZ.numRows) {
      throw new IllegalArgumentException(
        "x has " + x.numRows + " rows, but dZ has " + dZ.numRows);
    }
    dW.reshape(x.numCols, dZ.numCols);
    dW.zero();

    int inputDim = x.numCols;
    int outDim = dZ.numCols;
    float[] xData = x.data;
    float[] dZData = dZ.data;
    float[] dWData = dW.data;

    for (int row = 0; row < x.numRows; row++) {
      int xOffset = row * inputDim;
      int dZOffset = row * outDim;

      for (int k = 0; k < inputDim; k++) {
        float value = xData[xOffset + k];
        if (value == 0f) continue;

        int dWOffset = k * outDim;
        for (int j = 0; j < outDim; j++) {
          dWData[dWOffset + j] += value * dZData[dZOffset + j];
        }
      }
    }
  }
}
