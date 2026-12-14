package dicves.jnnl.layer;

import dicves.jnnl.activation.Activation;
import dicves.jnnl.utility.WithSupport;

// created by github.com/dicves-recode
// 2026 29 нояб.
@WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
public record LayerConfig(
  LayerType type,
  int hiddenDim,
  Activation activation
) {
  /**
   * Dense-слой.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public LayerConfig(int hiddenDim, Activation activation) {
    this(LayerType.DENSE, hiddenDim, activation);
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public static LayerConfig dense(int hiddenDim, Activation activation) {
    return new LayerConfig(LayerType.DENSE, hiddenDim, activation);
  }

  /**
   * GRU-слой. Активации у него фиксированные (sigmoid для гейтов, tanh для кандидата),
   * поэтому {@link #activation()} равен {@code null}.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public static LayerConfig gru(int hiddenDim) {
    return new LayerConfig(LayerType.GRU, hiddenDim, null);
  }

  /**
   * LSTM-слой. Активации у него фиксированные (sigmoid для гейтов, tanh для кандидата
   * и выхода ячейки), поэтому {@link #activation()} равен {@code null}.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public static LayerConfig lstm(int hiddenDim) {
    return new LayerConfig(LayerType.LSTM, hiddenDim, null);
  }
}
