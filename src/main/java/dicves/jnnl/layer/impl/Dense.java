package dicves.jnnl.layer.impl;

import dicves.jnnl.activation.Activation;
import dicves.jnnl.layer.Layer;
import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.WeightInitializer;
import org.ejml.data.FMatrixRMaj;
import org.ejml.dense.row.CommonOps_FDRM;

// created by github.com/dicves-recode
// 2026 29 нояб.
public class Dense implements Layer {
  private final FMatrixRMaj w;
  private final FMatrixRMaj b;
  // this 2 fields mutable; use carefully
  private final FMatrixRMaj z;
  private final FMatrixRMaj a;

  // Буферы для обучения (под batchSize)
  private FMatrixRMaj lastX;
  private FMatrixRMaj trainZ;
  private FMatrixRMaj trainA;

  // Буферы градиентов (понадобятся на Шаге 2)
  public FMatrixRMaj dW;
  public FMatrixRMaj db;
  private FMatrixRMaj dZ;
  private FMatrixRMaj dX;
  private boolean inputGradientRequired = true;

  private final FMatrixRMaj[] params;
  private final FMatrixRMaj[] grads;

  private final Activation activation;

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public Dense(int inputDim, int hiddenDim, Activation activation) {
    this.w = new FMatrixRMaj(inputDim, hiddenDim);
    this.b = new FMatrixRMaj(1, hiddenDim);
    // подстраиваются под число семплов в predict
    this.z = new FMatrixRMaj(1, hiddenDim);
    this.a = new FMatrixRMaj(1, hiddenDim);
    this.activation = activation;

    // Градиенты весов и байасов не зависят от batchSize — создаём сразу
    this.dW = new FMatrixRMaj(inputDim, hiddenDim);
    this.db = new FMatrixRMaj(1, hiddenDim);

    this.params = new FMatrixRMaj[]{w, b};
    this.grads = new FMatrixRMaj[]{dW, db};
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  @Override
  public FMatrixRMaj predict(FMatrixRMaj x, int steps) {
    compute(x, z, a);
    return a;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  @Override
  public void initTrainingBuffers(int batchSize, int steps) {
    // шаги последовательности для Dense — обычные строки
    int rows = batchSize * steps;
    this.trainZ = new FMatrixRMaj(rows, w.numCols);
    this.trainA = new FMatrixRMaj(rows, w.numCols);
    this.dZ = new FMatrixRMaj(rows, w.numCols);
    this.dX = new FMatrixRMaj(rows, w.numRows);
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  @Override
  public void initialize(WeightInitializer initializer) {
    initializer.initialize(w.numRows, w.numCols, w, b);
  }

  @Override
  public FMatrixRMaj forward(FMatrixRMaj x) {
    // Сохраняем ссылку на вход батча, он понадобится в backward для dW = lastX^T * dZ
    this.lastX = x;
    compute(x, trainZ, trainA);
    return trainA;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  @Override
  public FMatrixRMaj backward(FMatrixRMaj dA) {
    // Усреднение по батчу уже заложено в dA (см. Loss.gradient), здесь не делим

    // 1. dZ = dA .* activation'(trainZ)
    activation.backward(trainZ, trainA, dA, dZ);

    // 2. dW = lastX^T * dZ, нули входа (one-hot) пропускаются
    SparseMult.multTransA(lastX, dZ, dW);

    // 3. db = sumCols(dZ)
    CommonOps_FDRM.sumCols(dZ, db);

    if (!inputGradientRequired) return null;

    // 4. dX = dZ * w^T
    CommonOps_FDRM.multTransB(dZ, w, dX);
    return dX;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  @Override
  public void setInputGradientRequired(boolean required) {
    this.inputGradientRequired = required;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private void compute(FMatrixRMaj x, FMatrixRMaj zOut, FMatrixRMaj aOut) {
    zOut.reshape(x.numRows, w.numCols);
    aOut.reshape(x.numRows, w.numCols);

    // 1. z = x * w, нули входа (one-hot) пропускаются
    SparseMult.mult(x, w, zOut);

    // 2. z += b
    for (int row = 0; row < zOut.numRows; row++) {
      int offset = row * zOut.numCols;
      for (int col = 0; col < zOut.numCols; col++) {
        zOut.data[offset + col] += b.data[col];
      }
    }

    // 3. a = activation(z)
    activation.forward(zOut, aOut);
  }

  @Override
  public int parameterCount() {
    return w.getNumElements() + b.getNumElements();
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
    // w затухает, b — нет
    return new boolean[]{true, false};
  }

  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  public Activation activation() {
    return activation;
  }
}
