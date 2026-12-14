package dicves.jnnl.layer;

import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.WeightInitializer;
import org.ejml.data.FMatrixRMaj;

import java.util.Arrays;

// created by github.com/dicves-recode
// 2026 30 нояб.

/**
 * Матрицы между слоями имеют форму [samples * steps × features]: строка
 * {@code sample * steps + step}, то есть шаги одного семпла идут подряд.
 */
public interface Layer {
  /**
   * inference only
   *
   * @param steps число шагов последовательности в каждом семпле
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  FMatrixRMaj predict(FMatrixRMaj x, int steps);

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  void initTrainingBuffers(int batchSize, int steps);
  FMatrixRMaj forward(FMatrixRMaj x);
  FMatrixRMaj backward(FMatrixRMaj dA);

  /**
   * Нужен ли градиент по входу слоя. Первому слою сети он не нужен: его вход —
   * данные батча, дальше градиенту идти некуда. Если {@code required == false},
   * {@link #backward} считает только градиенты параметров и возвращает {@code null}.
   * По умолчанию градиент по входу считается.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  default void setInputGradientRequired(boolean required) {
  }

  int parameterCount();

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  void initialize(WeightInitializer initializer);

  /**
   * Сбрасывает состояние, накопленное между вызовами {@link #predict}.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  default void resetState() {
  }

  /**
   * Сбрасывает состояние обучения для строк батча, в которых началась новая
   * последовательность.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  default void resetTrainingState(boolean[] rows) {
  }

  // Массивы обучаемых параметров (например, [w, b]) и их градиентов ([dW, db])
  default FMatrixRMaj[] parameters() {
    return new FMatrixRMaj[0];
  }

  default FMatrixRMaj[] gradients() {
    return new FMatrixRMaj[0];
  }

  /**
   * Какие из {@link #parameters()} уменьшает weight decay: {@code true} — матрица
   * весов, {@code false} — смещения, которые к нулю не тянут. Порядок тот же,
   * что у {@link #parameters()}. По умолчанию затухают все параметры.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  default boolean[] decayMask() {
    boolean[] mask = new boolean[parameters().length];
    Arrays.fill(mask, true);
    return mask;
  }
}
