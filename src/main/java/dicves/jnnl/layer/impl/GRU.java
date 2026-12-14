package dicves.jnnl.layer.impl;

import dicves.jnnl.layer.Layer;
import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.WeightInitializer;
import org.ejml.data.FMatrixRMaj;
import org.ejml.dense.row.CommonOps_FDRM;

import java.util.Arrays;

/**
 * GRU-слой (вариант «reset after», как в PyTorch и cuDNN):
 * <pre>
 *   r  = sigmoid(x * Wr + bWr + h * Ur + bUr)
 *   z  = sigmoid(x * Wz + bWz + h * Uz + bUz)
 *   n  = tanh(x * Wn + bWn + r .* (h * Un + bUn))
 *   h' = (1 - z) .* n + z .* h
 * </pre>
 *
 * <p>Веса трёх гейтов лежат в одной матрице по столбцам: [r | z | n].</p>
 *
 * <p>Слой хранит скрытое состояние: в {@link #predict} оно переходит из вызова
 * в вызов, пока не изменится число семплов или не вызван {@link #resetState()}.
 * При обучении состояние переходит из батча в батч без градиента (truncated BPTT)
 * и сбрасывается через {@link #resetTrainingState(boolean[])}.</p>
 */
@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
public class GRU implements Layer {
  private final int inputDim;
  private final int hiddenDim;

  private final FMatrixRMaj w;  // [inputDim × 3 * hiddenDim]
  private final FMatrixRMaj u;  // [hiddenDim × 3 * hiddenDim]
  private final FMatrixRMaj bW; // [1 × 3 * hiddenDim]
  private final FMatrixRMaj bU; // [1 × 3 * hiddenDim]

  private final FMatrixRMaj dW;
  private final FMatrixRMaj dU;
  private final FMatrixRMaj dbW;
  private final FMatrixRMaj dbU;

  private final FMatrixRMaj[] params;
  private final FMatrixRMaj[] grads;

  // Буферы predict, подстраиваются под число семплов и шагов
  private final FMatrixRMaj state;
  private final FMatrixRMaj xw;
  private final FMatrixRMaj hu;
  private final FMatrixRMaj out;

  // Буферы обучения
  private int trainSteps;
  private FMatrixRMaj lastX;
  private FMatrixRMaj trainState; // [batch × hiddenDim], переходит между батчами
  private FMatrixRMaj h0;         // состояние на входе в текущий батч
  private FMatrixRMaj trainXw;
  private FMatrixRMaj trainHu;
  private FMatrixRMaj trainOut;
  private FMatrixRMaj gates;      // [rows × 3 * hiddenDim]: r, z, n после активации
  private FMatrixRMaj q;          // [rows × hiddenDim]: h * Un + bUn

  private FMatrixRMaj dXw;        // градиент по x * W + bW
  private FMatrixRMaj dHu;        // градиент по h * U + bU на одном шаге
  private FMatrixRMaj hPrev;
  private FMatrixRMaj dhNext;     // градиент, пришедший в h с шага t + 1
  private FMatrixRMaj dhDirect;
  private FMatrixRMaj dX;
  private boolean inputGradientRequired = true;

  public GRU(int inputDim, int hiddenDim) {
    this.inputDim = inputDim;
    this.hiddenDim = hiddenDim;

    int gateDim = 3 * hiddenDim;
    this.w = new FMatrixRMaj(inputDim, gateDim);
    this.u = new FMatrixRMaj(hiddenDim, gateDim);
    this.bW = new FMatrixRMaj(1, gateDim);
    this.bU = new FMatrixRMaj(1, gateDim);

    this.dW = new FMatrixRMaj(inputDim, gateDim);
    this.dU = new FMatrixRMaj(hiddenDim, gateDim);
    this.dbW = new FMatrixRMaj(1, gateDim);
    this.dbU = new FMatrixRMaj(1, gateDim);

    this.params = new FMatrixRMaj[]{w, u, bW, bU};
    this.grads = new FMatrixRMaj[]{dW, dU, dbW, dbU};

    this.state = new FMatrixRMaj(1, hiddenDim);
    this.xw = new FMatrixRMaj(1, gateDim);
    this.hu = new FMatrixRMaj(1, gateDim);
    this.out = new FMatrixRMaj(1, hiddenDim);
  }

  @Override
  public FMatrixRMaj predict(FMatrixRMaj x, int steps) {
    int samples = sampleCount(x, steps);

    if (state.numRows != samples) {
      state.reshape(samples, hiddenDim);
      state.zero();
    }
    xw.reshape(x.numRows, 3 * hiddenDim);
    hu.reshape(samples, 3 * hiddenDim);
    out.reshape(x.numRows, hiddenDim);

    compute(x, steps, state, xw, hu, out, null, null);
    return out;
  }

  @Override
  public void resetState() {
    state.zero();
  }

  @Override
  public void initTrainingBuffers(int batchSize, int steps) {
    int rows = batchSize * steps;
    int gateDim = 3 * hiddenDim;

    this.trainSteps = steps;
    this.trainState = new FMatrixRMaj(batchSize, hiddenDim);
    this.h0 = new FMatrixRMaj(batchSize, hiddenDim);
    this.trainXw = new FMatrixRMaj(rows, gateDim);
    this.trainHu = new FMatrixRMaj(batchSize, gateDim);
    this.trainOut = new FMatrixRMaj(rows, hiddenDim);
    this.gates = new FMatrixRMaj(rows, gateDim);
    this.q = new FMatrixRMaj(rows, hiddenDim);

    this.dXw = new FMatrixRMaj(rows, gateDim);
    this.dHu = new FMatrixRMaj(batchSize, gateDim);
    this.hPrev = new FMatrixRMaj(batchSize, hiddenDim);
    this.dhNext = new FMatrixRMaj(batchSize, hiddenDim);
    this.dhDirect = new FMatrixRMaj(batchSize, hiddenDim);
    this.dX = new FMatrixRMaj(rows, inputDim);
  }

  @Override
  public void resetTrainingState(boolean[] rows) {
    for (int row = 0; row < rows.length; row++) {
      if (rows[row]) {
        Arrays.fill(trainState.data, row * hiddenDim, (row + 1) * hiddenDim, 0f);
      }
    }
  }

  @Override
  public FMatrixRMaj forward(FMatrixRMaj x) {
    this.lastX = x;
    System.arraycopy(trainState.data, 0, h0.data, 0, h0.getNumElements());
    compute(x, trainSteps, trainState, trainXw, trainHu, trainOut, gates, q);
    return trainOut;
  }

  @Override
  public FMatrixRMaj backward(FMatrixRMaj dA) {
    int h = hiddenDim;
    int h2 = 2 * h;
    int h3 = 3 * h;
    int steps = trainSteps;
    int batch = dA.numRows / steps;

    float[] dAData = dA.data;
    float[] outData = trainOut.data;
    float[] h0Data = h0.data;
    float[] gateData = gates.data;
    float[] qData = q.data;
    float[] dXwData = dXw.data;
    float[] dHuData = dHu.data;
    float[] hPrevData = hPrev.data;
    float[] dhNextData = dhNext.data;
    float[] dhDirectData = dhDirect.data;
    float[] dbUData = dbU.data;

    dU.zero();
    dbU.zero();
    // градиент из будущего за границей батча обрезается
    dhNext.zero();

    for (int t = steps - 1; t >= 0; t--) {
      for (int b = 0; b < batch; b++) {
        int row = b * steps + t;
        int gateOffset = row * h3;
        int rowOffset = row * h;
        int stepGateOffset = b * h3;
        int stepOffset = b * h;

        for (int j = 0; j < h; j++) {
          float r = gateData[gateOffset + j];
          float z = gateData[gateOffset + h + j];
          float n = gateData[gateOffset + h2 + j];
          float prev = t == 0 ? h0Data[stepOffset + j] : outData[rowOffset - h + j];

          float dh = dAData[rowOffset + j] + dhNextData[stepOffset + j];
          float dN = dh * (1f - z) * (1f - n * n);
          float dZ = dh * (prev - n) * z * (1f - z);
          float dR = dN * qData[rowOffset + j] * r * (1f - r);
          float dQ = dN * r;

          dXwData[gateOffset + j] = dR;
          dXwData[gateOffset + h + j] = dZ;
          dXwData[gateOffset + h2 + j] = dN;

          dHuData[stepGateOffset + j] = dR;
          dHuData[stepGateOffset + h + j] = dZ;
          dHuData[stepGateOffset + h2 + j] = dQ;

          dbUData[j] += dR;
          dbUData[h + j] += dZ;
          dbUData[h2 + j] += dQ;

          hPrevData[stepOffset + j] = prev;
          dhDirectData[stepOffset + j] = dh * z;
        }
      }

      // dU += hPrev^T * dHu
      CommonOps_FDRM.multAddTransA(hPrev, dHu, dU);

      // dh шага t - 1 = dHu * U^T + dh .* z
      CommonOps_FDRM.multTransB(dHu, u, dhNext);
      CommonOps_FDRM.addEquals(dhNext, dhDirect);
    }

    // Усреднение по батчу уже заложено в dA (см. Loss.gradient), здесь не делим
    SparseMult.multTransA(lastX, dXw, dW);
    CommonOps_FDRM.sumCols(dXw, dbW);

    if (!inputGradientRequired) return null;

    CommonOps_FDRM.multTransB(dXw, w, dX);
    return dX;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  @Override
  public void setInputGradientRequired(boolean required) {
    this.inputGradientRequired = required;
  }

  /**
   * Прогоняет все шаги, обновляя {@code hState} на месте. Кэши {@code gateOut}
   * и {@code qOut} нужны только для backward и в predict равны {@code null}.
   */
  private void compute(
    FMatrixRMaj x, int steps,
    FMatrixRMaj hState, FMatrixRMaj xwBuf, FMatrixRMaj huBuf, FMatrixRMaj hOut,
    FMatrixRMaj gateOut, FMatrixRMaj qOut
  ) {
    int h = hiddenDim;
    int h2 = 2 * h;
    int h3 = 3 * h;
    int batch = x.numRows / steps;

    // Входная часть считается сразу для всех шагов; нули входа (one-hot) пропускаются
    SparseMult.mult(x, w, xwBuf);

    float[] xwData = xwBuf.data;
    float[] huData = huBuf.data;
    float[] stateData = hState.data;
    float[] outData = hOut.data;
    float[] bWData = bW.data;
    float[] bUData = bU.data;

    for (int t = 0; t < steps; t++) {
      CommonOps_FDRM.mult(hState, u, huBuf);

      for (int b = 0; b < batch; b++) {
        int row = b * steps + t;
        int gateOffset = row * h3;
        int rowOffset = row * h;
        int stepGateOffset = b * h3;
        int stepOffset = b * h;

        for (int j = 0; j < h; j++) {
          float r = sigmoid(xwData[gateOffset + j] + bWData[j] + huData[stepGateOffset + j] + bUData[j]);
          float z = sigmoid(xwData[gateOffset + h + j] + bWData[h + j] + huData[stepGateOffset + h + j] + bUData[h + j]);
          float qValue = huData[stepGateOffset + h2 + j] + bUData[h2 + j];
          float n = (float) Math.tanh(xwData[gateOffset + h2 + j] + bWData[h2 + j] + r * qValue);
          float next = (1f - z) * n + z * stateData[stepOffset + j];

          stateData[stepOffset + j] = next;
          outData[rowOffset + j] = next;

          if (gateOut != null) {
            gateOut.data[gateOffset + j] = r;
            gateOut.data[gateOffset + h + j] = z;
            gateOut.data[gateOffset + h2 + j] = n;
            qOut.data[rowOffset + j] = qValue;
          }
        }
      }
    }
  }

  private int sampleCount(FMatrixRMaj x, int steps) {
    if (steps <= 0 || x.numRows % steps != 0) {
      throw new IllegalArgumentException(
        "Row count " + x.numRows + " is not a multiple of " + steps + " steps");
    }
    return x.numRows / steps;
  }

  private static float sigmoid(float x) {
    return 1.0f / (1.0f + (float) Math.exp(-x));
  }

  @Override
  public void initialize(WeightInitializer initializer) {
    initializer.initialize(inputDim, 3 * hiddenDim, w, bW);
    initializer.initialize(hiddenDim, 3 * hiddenDim, u, bU);
  }

  @Override
  public int parameterCount() {
    return w.getNumElements() + u.getNumElements() + bW.getNumElements() + bU.getNumElements();
  }

  @Override
  public FMatrixRMaj[] parameters() {
    return params;
  }

  @Override
  public FMatrixRMaj[] gradients() {
    return grads;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  @Override
  public boolean[] decayMask() {
    // w и u затухают, bW и bU — нет
    return new boolean[]{true, true, false, false};
  }
}
