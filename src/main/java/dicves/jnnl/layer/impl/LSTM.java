package dicves.jnnl.layer.impl;

import dicves.jnnl.layer.Layer;
import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.WeightInitializer;
import org.ejml.data.FMatrixRMaj;
import org.ejml.dense.row.CommonOps_FDRM;

import java.util.Arrays;

/**
 * LSTM-слой:
 * <pre>
 *   i  = sigmoid(x * Wi + h * Ui + bi)
 *   f  = sigmoid(x * Wf + h * Uf + bf)
 *   g  = tanh(x * Wg + h * Ug + bg)
 *   o  = sigmoid(x * Wo + h * Uo + bo)
 *   c' = f .* c + i .* g
 *   h' = o .* tanh(c')
 * </pre>
 *
 * <p>Веса четырёх гейтов лежат в одной матрице по столбцам: [i | f | g | o].
 * Смещение одно на гейт: второе, как у GRU, здесь было бы тем же самым параметром.</p>
 *
 * <p>Слой хранит скрытое состояние {@code h} и состояние ячейки {@code c}: в
 * {@link #predict} они переходят из вызова в вызов, пока не изменится число семплов
 * или не вызван {@link #resetState()}. При обучении состояние переходит из батча в
 * батч без градиента (truncated BPTT) и сбрасывается через
 * {@link #resetTrainingState(boolean[])}.</p>
 */
@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
public class LSTM implements Layer {
  private final int inputDim;
  private final int hiddenDim;

  private final FMatrixRMaj w; // [inputDim × 4 * hiddenDim]
  private final FMatrixRMaj u; // [hiddenDim × 4 * hiddenDim]
  private final FMatrixRMaj b; // [1 × 4 * hiddenDim]

  private final FMatrixRMaj dW;
  private final FMatrixRMaj dU;
  private final FMatrixRMaj db;

  private final FMatrixRMaj[] params;
  private final FMatrixRMaj[] grads;

  // Буферы predict, подстраиваются под число семплов и шагов
  private final FMatrixRMaj state;
  private final FMatrixRMaj cell;
  private final FMatrixRMaj xw;
  private final FMatrixRMaj hu;
  private final FMatrixRMaj out;

  // Буферы обучения
  private int trainSteps;
  private FMatrixRMaj lastX;
  private FMatrixRMaj trainState; // [batch × hiddenDim], переходит между батчами
  private FMatrixRMaj trainCell;  // [batch × hiddenDim], переходит между батчами
  private FMatrixRMaj h0;         // h на входе в текущий батч
  private FMatrixRMaj c0;         // c на входе в текущий батч
  private FMatrixRMaj trainXw;
  private FMatrixRMaj trainHu;
  private FMatrixRMaj trainOut;
  private FMatrixRMaj gates;      // [rows × 4 * hiddenDim]: i, f, g, o после активации
  private FMatrixRMaj cells;      // [rows × hiddenDim]: c каждого шага
  private FMatrixRMaj cellTanh;   // [rows × hiddenDim]: tanh(c) каждого шага

  private FMatrixRMaj dZ;         // градиент по x * W + h * U + b на всех шагах
  private FMatrixRMaj dZStep;     // он же на одном шаге
  private FMatrixRMaj hPrev;
  private FMatrixRMaj dhNext;     // градиент, пришедший в h с шага t + 1
  private FMatrixRMaj dcNext;     // градиент, пришедший в c с шага t + 1
  private FMatrixRMaj dX;
  private boolean inputGradientRequired = true;

  public LSTM(int inputDim, int hiddenDim) {
    this.inputDim = inputDim;
    this.hiddenDim = hiddenDim;

    int gateDim = 4 * hiddenDim;
    this.w = new FMatrixRMaj(inputDim, gateDim);
    this.u = new FMatrixRMaj(hiddenDim, gateDim);
    this.b = new FMatrixRMaj(1, gateDim);

    this.dW = new FMatrixRMaj(inputDim, gateDim);
    this.dU = new FMatrixRMaj(hiddenDim, gateDim);
    this.db = new FMatrixRMaj(1, gateDim);

    this.params = new FMatrixRMaj[]{w, u, b};
    this.grads = new FMatrixRMaj[]{dW, dU, db};

    this.state = new FMatrixRMaj(1, hiddenDim);
    this.cell = new FMatrixRMaj(1, hiddenDim);
    this.xw = new FMatrixRMaj(1, gateDim);
    this.hu = new FMatrixRMaj(1, gateDim);
    this.out = new FMatrixRMaj(1, hiddenDim);
  }

  @Override
  public FMatrixRMaj predict(FMatrixRMaj x, int steps) {
    int samples = sampleCount(x, steps);

    if (state.numRows != samples) {
      state.reshape(samples, hiddenDim);
      cell.reshape(samples, hiddenDim);
      state.zero();
      cell.zero();
    }
    xw.reshape(x.numRows, 4 * hiddenDim);
    hu.reshape(samples, 4 * hiddenDim);
    out.reshape(x.numRows, hiddenDim);

    compute(x, steps, state, cell, xw, hu, out, null, null, null);
    return out;
  }

  @Override
  public void resetState() {
    state.zero();
    cell.zero();
  }

  @Override
  public void initTrainingBuffers(int batchSize, int steps) {
    int rows = batchSize * steps;
    int gateDim = 4 * hiddenDim;

    this.trainSteps = steps;
    this.trainState = new FMatrixRMaj(batchSize, hiddenDim);
    this.trainCell = new FMatrixRMaj(batchSize, hiddenDim);
    this.h0 = new FMatrixRMaj(batchSize, hiddenDim);
    this.c0 = new FMatrixRMaj(batchSize, hiddenDim);
    this.trainXw = new FMatrixRMaj(rows, gateDim);
    this.trainHu = new FMatrixRMaj(batchSize, gateDim);
    this.trainOut = new FMatrixRMaj(rows, hiddenDim);
    this.gates = new FMatrixRMaj(rows, gateDim);
    this.cells = new FMatrixRMaj(rows, hiddenDim);
    this.cellTanh = new FMatrixRMaj(rows, hiddenDim);

    this.dZ = new FMatrixRMaj(rows, gateDim);
    this.dZStep = new FMatrixRMaj(batchSize, gateDim);
    this.hPrev = new FMatrixRMaj(batchSize, hiddenDim);
    this.dhNext = new FMatrixRMaj(batchSize, hiddenDim);
    this.dcNext = new FMatrixRMaj(batchSize, hiddenDim);
    this.dX = new FMatrixRMaj(rows, inputDim);
  }

  @Override
  public void resetTrainingState(boolean[] rows) {
    for (int row = 0; row < rows.length; row++) {
      if (rows[row]) {
        Arrays.fill(trainState.data, row * hiddenDim, (row + 1) * hiddenDim, 0f);
        Arrays.fill(trainCell.data, row * hiddenDim, (row + 1) * hiddenDim, 0f);
      }
    }
  }

  @Override
  public FMatrixRMaj forward(FMatrixRMaj x) {
    this.lastX = x;
    System.arraycopy(trainState.data, 0, h0.data, 0, h0.getNumElements());
    System.arraycopy(trainCell.data, 0, c0.data, 0, c0.getNumElements());
    compute(x, trainSteps, trainState, trainCell, trainXw, trainHu, trainOut, gates, cells, cellTanh);
    return trainOut;
  }

  @Override
  public FMatrixRMaj backward(FMatrixRMaj dA) {
    int h = hiddenDim;
    int h2 = 2 * h;
    int h3 = 3 * h;
    int h4 = 4 * h;
    int steps = trainSteps;
    int batch = dA.numRows / steps;

    float[] dAData = dA.data;
    float[] outData = trainOut.data;
    float[] h0Data = h0.data;
    float[] c0Data = c0.data;
    float[] gateData = gates.data;
    float[] cellData = cells.data;
    float[] tanhData = cellTanh.data;
    float[] dZData = dZ.data;
    float[] dZStepData = dZStep.data;
    float[] hPrevData = hPrev.data;
    float[] dhNextData = dhNext.data;
    float[] dcNextData = dcNext.data;

    dU.zero();
    // градиент из будущего за границей батча обрезается
    dhNext.zero();
    dcNext.zero();

    for (int t = steps - 1; t >= 0; t--) {
      for (int s = 0; s < batch; s++) {
        int row = s * steps + t;
        int gateOffset = row * h4;
        int rowOffset = row * h;
        int stepGateOffset = s * h4;
        int stepOffset = s * h;

        for (int j = 0; j < h; j++) {
          float i = gateData[gateOffset + j];
          float f = gateData[gateOffset + h + j];
          float g = gateData[gateOffset + h2 + j];
          float o = gateData[gateOffset + h3 + j];
          float tanhC = tanhData[rowOffset + j];
          float cPrev = t == 0 ? c0Data[stepOffset + j] : cellData[rowOffset - h + j];

          float dh = dAData[rowOffset + j] + dhNextData[stepOffset + j];
          float dc = dh * o * (1f - tanhC * tanhC) + dcNextData[stepOffset + j];

          float dI = dc * g * i * (1f - i);
          float dF = dc * cPrev * f * (1f - f);
          float dG = dc * i * (1f - g * g);
          float dO = dh * tanhC * o * (1f - o);

          dZData[gateOffset + j] = dI;
          dZData[gateOffset + h + j] = dF;
          dZData[gateOffset + h2 + j] = dG;
          dZData[gateOffset + h3 + j] = dO;

          dZStepData[stepGateOffset + j] = dI;
          dZStepData[stepGateOffset + h + j] = dF;
          dZStepData[stepGateOffset + h2 + j] = dG;
          dZStepData[stepGateOffset + h3 + j] = dO;

          hPrevData[stepOffset + j] = t == 0 ? h0Data[stepOffset + j] : outData[rowOffset - h + j];
          // dc шага t - 1 = dc .* f
          dcNextData[stepOffset + j] = dc * f;
        }
      }

      // dU += hPrev^T * dZStep
      CommonOps_FDRM.multAddTransA(hPrev, dZStep, dU);

      // dh шага t - 1 = dZStep * U^T: прямой связи h -> h' у LSTM нет, только через гейты
      CommonOps_FDRM.multTransB(dZStep, u, dhNext);
    }

    // Усреднение по батчу уже заложено в dA (см. Loss.gradient), здесь не делим
    SparseMult.multTransA(lastX, dZ, dW);
    CommonOps_FDRM.sumCols(dZ, db);

    if (!inputGradientRequired) return null;

    CommonOps_FDRM.multTransB(dZ, w, dX);
    return dX;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  @Override
  public void setInputGradientRequired(boolean required) {
    this.inputGradientRequired = required;
  }

  /**
   * Прогоняет все шаги, обновляя {@code hState} и {@code cState} на месте. Кэши
   * {@code gateOut}, {@code cellOut} и {@code tanhOut} нужны только для backward
   * и в predict равны {@code null}.
   */
  private void compute(
    FMatrixRMaj x, int steps,
    FMatrixRMaj hState, FMatrixRMaj cState, FMatrixRMaj xwBuf, FMatrixRMaj huBuf, FMatrixRMaj hOut,
    FMatrixRMaj gateOut, FMatrixRMaj cellOut, FMatrixRMaj tanhOut
  ) {
    int h = hiddenDim;
    int h2 = 2 * h;
    int h3 = 3 * h;
    int h4 = 4 * h;
    int batch = x.numRows / steps;

    // Входная часть считается сразу для всех шагов; нули входа (one-hot) пропускаются
    SparseMult.mult(x, w, xwBuf);

    float[] xwData = xwBuf.data;
    float[] huData = huBuf.data;
    float[] stateData = hState.data;
    float[] cStateData = cState.data;
    float[] outData = hOut.data;
    float[] bData = b.data;

    boolean cache = gateOut != null;
    float[] gateData = cache ? gateOut.data : null;
    float[] cellData = cache ? cellOut.data : null;
    float[] tanhData = cache ? tanhOut.data : null;

    for (int t = 0; t < steps; t++) {
      CommonOps_FDRM.mult(hState, u, huBuf);

      for (int s = 0; s < batch; s++) {
        int row = s * steps + t;
        int gateOffset = row * h4;
        int rowOffset = row * h;
        int stepGateOffset = s * h4;
        int stepOffset = s * h;

        for (int j = 0; j < h; j++) {
          float i = sigmoid(xwData[gateOffset + j] + huData[stepGateOffset + j] + bData[j]);
          float f = sigmoid(xwData[gateOffset + h + j] + huData[stepGateOffset + h + j] + bData[h + j]);
          float g = (float) Math.tanh(xwData[gateOffset + h2 + j] + huData[stepGateOffset + h2 + j] + bData[h2 + j]);
          float o = sigmoid(xwData[gateOffset + h3 + j] + huData[stepGateOffset + h3 + j] + bData[h3 + j]);

          float c = f * cStateData[stepOffset + j] + i * g;
          float tanhC = (float) Math.tanh(c);
          float next = o * tanhC;

          cStateData[stepOffset + j] = c;
          stateData[stepOffset + j] = next;
          outData[rowOffset + j] = next;

          if (cache) {
            gateData[gateOffset + j] = i;
            gateData[gateOffset + h + j] = f;
            gateData[gateOffset + h2 + j] = g;
            gateData[gateOffset + h3 + j] = o;
            cellData[rowOffset + j] = c;
            tanhData[rowOffset + j] = tanhC;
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

  /**
   * Смещение forget-гейта после инициализации равно 1: в начале обучения ячейка
   * помнит своё состояние, и градиент по длинной последовательности не затухает.
   */
  @Override
  public void initialize(WeightInitializer initializer) {
    initializer.initialize(inputDim, 4 * hiddenDim, w, b);
    initializer.initialize(hiddenDim, 4 * hiddenDim, u, b);
    Arrays.fill(b.data, hiddenDim, 2 * hiddenDim, 1f);
  }

  @Override
  public int parameterCount() {
    return w.getNumElements() + u.getNumElements() + b.getNumElements();
  }

  @Override
  public FMatrixRMaj[] parameters() {
    return params;
  }

  @Override
  public FMatrixRMaj[] gradients() {
    return grads;
  }

  @Override
  public boolean[] decayMask() {
    // w и u затухают, b — нет
    return new boolean[]{true, true, false};
  }
}
