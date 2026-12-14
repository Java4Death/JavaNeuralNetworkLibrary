package dicves.jnnl.layer;

import dicves.jnnl.utility.WithSupport;

@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
public enum LayerType {
  DENSE,
  GRU,
  LSTM
}
