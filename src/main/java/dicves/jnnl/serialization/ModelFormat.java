package dicves.jnnl.serialization;

import dicves.jnnl.NN;
import dicves.jnnl.utility.WithSupport;

import java.io.IOException;
import java.nio.file.Path;

// created by github.com/dicves-recode
// 2026 3 дек.
@WithSupport(model = "Claude Sonnet 4.5 (latest)", onlyEdited = false)
public interface ModelFormat {
  void save(NN model, Path path) throws IOException;
  NN load(Path path) throws IOException;
}
