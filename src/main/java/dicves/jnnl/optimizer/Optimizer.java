package dicves.jnnl.optimizer;

import dicves.jnnl.layer.Layer;

// created by github.com/dicves-recode
// 2026 30 нояб.
public interface Optimizer {
  // Вызывается один раз перед стартом обучения (понадобится для Adam, чтобы выделить буферы m и v)
  default void init(Layer[] layers) {}

  // Один шаг обновления весов после backward()
  void step(Layer[] layers);
}
