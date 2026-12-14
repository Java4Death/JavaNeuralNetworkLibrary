package dicves.jnnl.optimizer.impl;

import dicves.jnnl.layer.Layer;
import dicves.jnnl.optimizer.Optimizer;
import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;

/**
 * Adam (Adaptive Moment Estimation) — адаптивный оптимизатор, который хранит
 * экспоненциально сглаженные первый (m) и второй (v) моменты градиента и
 * нормирует шаг на их основе.
 *
 * <p>Обновление параметра на шаге {@code t}:</p>
 * <pre>
 *   m = beta1 * m + (1 - beta1) * g
 *   v = beta2 * v + (1 - beta2) * g^2
 *   m_hat = m / (1 - beta1^t)
 *   v_hat = v / (1 - beta2^t)
 *   param -= learningRate * m_hat / (sqrt(v_hat) + epsilon)
 * </pre>
 *
 * <p>Буферы {@code m} и {@code v} выделяются в {@link #init(Layer[])} под форму
 * каждого параметра, поэтому в {@link #step(Layer[])} не создаётся мусор.</p>
 */
@WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
public class Adam implements Optimizer {
  private static final float DEFAULT_BETA1 = 0.9f;
  private static final float DEFAULT_BETA2 = 0.999f;
  private static final float DEFAULT_EPSILON = 1e-8f;

  private final float learningRate;
  private final float beta1;
  private final float beta2;
  private final float epsilon;

  // [layer][parameter] -> буферы моментов, форма совпадает с параметром
  private FMatrixRMaj[][] moment1;
  private FMatrixRMaj[][] moment2;

  private int timestep;

  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  public Adam(float learningRate) {
    this(learningRate, DEFAULT_BETA1, DEFAULT_BETA2, DEFAULT_EPSILON);
  }

  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  public Adam(float learningRate, float beta1, float beta2, float epsilon) {
    if (!(learningRate > 0f)) {
      throw new IllegalArgumentException("learningRate must be > 0, got " + learningRate);
    }
    if (!(beta1 >= 0f && beta1 < 1f)) {
      throw new IllegalArgumentException("beta1 must be in [0, 1), got " + beta1);
    }
    if (!(beta2 >= 0f && beta2 < 1f)) {
      throw new IllegalArgumentException("beta2 must be in [0, 1), got " + beta2);
    }
    if (!(epsilon > 0f)) {
      throw new IllegalArgumentException("epsilon must be > 0, got " + epsilon);
    }

    this.learningRate = learningRate;
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.epsilon = epsilon;
  }

  /**
   * Выделяет буферы моментов под все параметры слоёв и сбрасывает счётчик шагов.
   * Вызывается один раз перед началом обучения.
   */
  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  @Override
  public void init(Layer[] layers) {
    moment1 = new FMatrixRMaj[layers.length][];
    moment2 = new FMatrixRMaj[layers.length][];

    for (int l = 0; l < layers.length; l++) {
      FMatrixRMaj[] params = layers[l].parameters();
      moment1[l] = new FMatrixRMaj[params.length];
      moment2[l] = new FMatrixRMaj[params.length];

      for (int i = 0; i < params.length; i++) {
        FMatrixRMaj param = params[i];
        moment1[l][i] = new FMatrixRMaj(param.numRows, param.numCols);
        moment2[l][i] = new FMatrixRMaj(param.numRows, param.numCols);
      }
    }

    timestep = 0;
  }

  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  @Override
  public void step(Layer[] layers) {
    // Ленивая инициализация: оптимизатор можно использовать и без явного init().
    if (moment1 == null) init(layers);
    if (moment1.length != layers.length) {
      throw new IllegalStateException(
        "Adam was initialized for " + moment1.length + " layers, but got " + layers.length
      );
    }

    timestep++;

    // Свёрнутая форма bias correction:
    // lr * m_hat / (sqrt(v_hat) + eps) =
    //   [lr * sqrt(1 - beta2^t) / (1 - beta1^t)] * m / (sqrt(v) + eps * sqrt(1 - beta2^t))
    float bias1 = 1f - (float) Math.pow(beta1, timestep);
    float bias2Sqrt = (float) Math.sqrt(1f - Math.pow(beta2, timestep));
    float stepSize = learningRate * bias2Sqrt / bias1;
    float epsilonHat = epsilon * bias2Sqrt;

    for (int l = 0; l < layers.length; l++) {
      FMatrixRMaj[] params = layers[l].parameters();
      FMatrixRMaj[] grads = layers[l].gradients();

      if (params.length != grads.length || params.length != moment1[l].length) {
        throw new IllegalStateException(
          "Parameter/gradient mismatch in layer " + l
            + ": params=" + params.length + ", grads=" + grads.length
            + ", buffers=" + moment1[l].length
        );
      }

      for (int i = 0; i < params.length; i++) {
        applyUpdate(params[i], grads[i], moment1[l][i], moment2[l][i], stepSize, epsilonHat);
      }
    }
  }

  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  private void applyUpdate(
    FMatrixRMaj param,
    FMatrixRMaj grad,
    FMatrixRMaj m,
    FMatrixRMaj v,
    float stepSize,
    float epsilonHat
  ) {
    if (param.numRows != grad.numRows || param.numCols != grad.numCols) {
      throw new IllegalArgumentException("Parameter and gradient shapes differ");
    }

    float[] p = param.data;
    float[] g = grad.data;
    float[] mData = m.data;
    float[] vData = v.data;

    for (int i = 0; i < p.length; i++) {
      float gradient = g[i];

      float mNew = beta1 * mData[i] + (1f - beta1) * gradient;
      float vNew = beta2 * vData[i] + (1f - beta2) * gradient * gradient;

      mData[i] = mNew;
      vData[i] = vNew;

      p[i] -= stepSize * mNew / ((float) Math.sqrt(vNew) + epsilonHat);
    }
  }
}
