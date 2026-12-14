package dicves.jnnl.optimizer.impl;

import dicves.jnnl.layer.Layer;
import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;
import org.ejml.dense.row.CommonOps_FDRM;

/**
 * AdamW — {@link Adam} с отделённым (decoupled) weight decay: на каждом шаге веса
 * сначала уменьшаются напрямую, а потом делается обычный шаг Adam.
 *
 * <pre>
 *   param -= learningRate * weightDecay * param
 *   param -= learningRate * m_hat / (sqrt(v_hat) + epsilon)
 * </pre>
 *
 * <p>Затухание не добавляется к градиенту и не проходит через моменты, поэтому
 * все веса уменьшаются с одной и той же силой, каким бы ни был их адаптивный шаг.
 * Уменьшаются только параметры, отмеченные в {@link Layer#decayMask()}: матрицы
 * весов, но не смещения.</p>
 */
@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
public class AdamW extends Adam {
  private static final float DEFAULT_WEIGHT_DECAY = 0.01f;

  private final float weightDecay;
  // 1 - learningRate * weightDecay
  private final float decayFactor;

  // [layer][parameter] -> затухает ли параметр
  private boolean[][] decayMasks;

  /**
   * AdamW с weightDecay = 0.01.
   */
  public AdamW(float learningRate) {
    this(learningRate, DEFAULT_WEIGHT_DECAY);
  }

  public AdamW(float learningRate, float weightDecay) {
    super(learningRate);
    this.weightDecay = weightDecay;
    this.decayFactor = decayFactor(learningRate, weightDecay);
  }

  public AdamW(float learningRate, float beta1, float beta2, float epsilon, float weightDecay) {
    super(learningRate, beta1, beta2, epsilon);
    this.weightDecay = weightDecay;
    this.decayFactor = decayFactor(learningRate, weightDecay);
  }

  private static float decayFactor(float learningRate, float weightDecay) {
    if (!(weightDecay >= 0f) || Float.isInfinite(weightDecay)) {
      throw new IllegalArgumentException("weightDecay must be finite and >= 0, got " + weightDecay);
    }
    // иначе вес за один шаг обнулится или сменит знак
    if (!(learningRate * weightDecay < 1f)) {
      throw new IllegalArgumentException(
        "learningRate * weightDecay must be < 1, got " + learningRate + " * " + weightDecay);
    }
    return 1f - learningRate * weightDecay;
  }

  public float weightDecay() {
    return weightDecay;
  }

  @Override
  public void init(Layer[] layers) {
    super.init(layers);

    decayMasks = new boolean[layers.length][];
    for (int l = 0; l < layers.length; l++) {
      boolean[] mask = layers[l].decayMask();
      int paramCount = layers[l].parameters().length;
      if (mask.length != paramCount) {
        throw new IllegalStateException(
          "Layer " + l + " has " + paramCount + " parameters, but its decayMask has " + mask.length);
      }
      decayMasks[l] = mask;
    }
  }

  @Override
  public void step(Layer[] layers) {
    // Ленивая инициализация, как в Adam
    if (decayMasks == null) init(layers);
    if (decayMasks.length != layers.length) {
      throw new IllegalStateException(
        "AdamW was initialized for " + decayMasks.length + " layers, but got " + layers.length);
    }

    if (weightDecay > 0f) {
      for (int l = 0; l < layers.length; l++) {
        FMatrixRMaj[] params = layers[l].parameters();
        for (int i = 0; i < params.length; i++) {
          if (decayMasks[l][i]) CommonOps_FDRM.scale(decayFactor, params[i]);
        }
      }
    }

    super.step(layers);
  }
}
