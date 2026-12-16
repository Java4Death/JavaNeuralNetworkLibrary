package dicves.jnnl.serialization;

import dicves.jnnl.NN;
import dicves.jnnl.activation.Activation;
import dicves.jnnl.data.Schema;
import dicves.jnnl.data.Tensor;
import dicves.jnnl.layer.LayerConfig;
import dicves.jnnl.layer.impl.Dense;
import dicves.jnnl.layer.impl.GRU;
import dicves.jnnl.layer.impl.LSTM;
import dicves.jnnl.serialization.impl.BinaryModelFormat;
import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.impl.XavierNormal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
class ModelSerializationTest {
  private static final Schema IN = Schema.of("a", "b");
  private static final Schema OUT = Schema.of("y");

  private final ModelFormat format = new BinaryModelFormat();

  @Test
  void roundTripKeepsLayersOfEveryTypeAndPredictions(@TempDir Path dir) throws IOException {
    NN nn = NN.create().seed(9)
      .inputSchema(IN)
      .outputSchema(OUT)
      .layer(LayerConfig.lstm(6))
      .layer(LayerConfig.gru(5))
      .layer(LayerConfig.lstm(3))
      .layer(LayerConfig.dense(1, Activation.TANH))
      .weightInitializer(new XavierNormal())
      .build();

    Path file = dir.resolve("stacked.jnnl");
    format.save(nn, file);
    NN loaded = format.load(file);

    assertEquals(IN, loaded.inputSchema());
    assertEquals(OUT, loaded.outputSchema());
    assertEquals(nn.parameterCount(), loaded.parameterCount());
    assertInstanceOf(LSTM.class, loaded.layers()[0]);
    assertInstanceOf(GRU.class, loaded.layers()[1]);
    assertInstanceOf(LSTM.class, loaded.layers()[2]);
    assertInstanceOf(Dense.class, loaded.layers()[3]);

    Random random = new Random(21);
    Tensor original = Tensor.withSchema(IN);
    Tensor copy = Tensor.withSchema(IN);
    for (int step = 0; step < 12; step++) {
      float[] values = {(float) random.nextGaussian(), (float) random.nextGaussian()};
      original.addStep(values);
      copy.addStep(values);
    }

    // веса совпадают бит в бит, поэтому и ответы сравниваются без допуска
    Tensor expected = nn.predict(original.finishSample());
    Tensor actual = loaded.predict(copy.finishSample());
    for (int step = 0; step < 12; step++) {
      assertEquals(expected.get(0, step, 0), actual.get(0, step, 0), 0f, "step " + step);
    }
  }

  @Test
  void rejectsForeignFile(@TempDir Path dir) throws IOException {
    Path file = dir.resolve("foreign.jnnl");
    Files.write(file, new byte[]{0, 1, 2, 3});

    assertThrows(IOException.class, () -> format.load(file));
  }
}
