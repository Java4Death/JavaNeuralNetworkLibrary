package dicves.jnnl.serialization;

import dicves.jnnl.data.DataSet;
import dicves.jnnl.data.Schema;
import dicves.jnnl.serialization.impl.BinaryDataSetFormat;
import dicves.jnnl.utility.WithSupport;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

@WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
class DataSetSerializationTest {
  private static final Schema IN = Schema.of("x", "y");
  private static final Schema OUT = Schema.of("z");

  private final DataSetFormat format = new BinaryDataSetFormat();

  @Test
  void roundTripKeepsSchemasAndSequences(@TempDir Path dir) throws IOException {
    DataSet original = new DataSet(IN, OUT)
      .addSequence(sequence(0, 3, IN.elementCount()), sequence(100, 3, OUT.elementCount()))
      .addSequence(sequence(10, 1, IN.elementCount()), sequence(110, 1, OUT.elementCount()));

    Path file = dir.resolve("data.jnds");
    format.save(original, file);

    DataSet loaded = format.load(file);

    assertEquals(IN, loaded.inputSchema());
    assertEquals(OUT, loaded.outputSchema());
    assertEquals(2, loaded.size());
    assertEquals(3, loaded.sequenceSteps(0));
    assertEquals(1, loaded.sequenceSteps(1));

    assertArrayEquals(original.inputSequence(0), loaded.inputSequence(0));
    assertArrayEquals(original.targetSequence(0), loaded.targetSequence(0));
    assertArrayEquals(original.inputSequence(1), loaded.inputSequence(1));
    assertArrayEquals(original.targetSequence(1), loaded.targetSequence(1));
  }

  @Test
  void loadAllConcatenatesSavedDataSets(@TempDir Path dir) throws IOException {
    DataSet first = new DataSet(IN, OUT)
      .addSequence(sequence(0, 2, IN.elementCount()), sequence(100, 2, OUT.elementCount()));
    DataSet second = new DataSet(IN, OUT)
      .addSequence(sequence(10, 1, IN.elementCount()), sequence(110, 1, OUT.elementCount()))
      .addSequence(sequence(20, 2, IN.elementCount()), sequence(120, 2, OUT.elementCount()));

    Path firstFile = dir.resolve("first.jnds");
    Path secondFile = dir.resolve("second.jnds");
    format.save(first, firstFile);
    format.save(second, secondFile);

    DataSet merged = format.loadAll(firstFile, secondFile);

    assertEquals(3, merged.size());
    assertEquals(2, merged.sequenceSteps(0));
    assertEquals(1, merged.sequenceSteps(1));
    assertEquals(2, merged.sequenceSteps(2));

    assertArrayEquals(new float[]{0, 1, 2, 3}, merged.inputSequence(0));
    assertArrayEquals(new float[]{10, 11}, merged.inputSequence(1));
    assertArrayEquals(new float[]{20, 21, 22, 23}, merged.inputSequence(2));
    assertArrayEquals(new float[]{120, 121}, merged.targetSequence(2));
  }

  @Test
  void mergeWritesOneFileWithAllSequences(@TempDir Path dir) throws IOException {
    DataSet first = new DataSet(IN, OUT)
      .addSequence(sequence(0, 1, IN.elementCount()), sequence(100, 1, OUT.elementCount()));
    DataSet second = new DataSet(IN, OUT)
      .addSequence(sequence(10, 2, IN.elementCount()), sequence(110, 2, OUT.elementCount()));

    Path firstFile = dir.resolve("first.jnds");
    Path secondFile = dir.resolve("second.jnds");
    Path mergedFile = dir.resolve("merged.jnds");
    format.save(first, firstFile);
    format.save(second, secondFile);

    format.merge(mergedFile, firstFile, secondFile);

    DataSet merged = format.load(mergedFile);
    assertEquals(2, merged.size());
    assertArrayEquals(new float[]{0, 1}, merged.inputSequence(0));
    assertArrayEquals(new float[]{10, 11, 12, 13}, merged.inputSequence(1));
    assertArrayEquals(new float[]{110, 111}, merged.targetSequence(1));
  }

  @Test
  void rejectsDataSetsWithDifferentSchemas(@TempDir Path dir) throws IOException {
    DataSet first = new DataSet(IN, OUT)
      .add(new float[]{0, 0}, new float[]{0});
    DataSet second = new DataSet(Schema.of("other"), OUT)
      .add(new float[]{0}, new float[]{0});

    Path firstFile = dir.resolve("first.jnds");
    Path secondFile = dir.resolve("second.jnds");
    format.save(first, firstFile);
    format.save(second, secondFile);

    assertThrows(IllegalArgumentException.class, () -> format.loadAll(firstFile, secondFile));
  }

  @Test
  void rejectsForeignFile(@TempDir Path dir) throws IOException {
    Path file = dir.resolve("foreign.jnds");
    Files.write(file, new byte[]{0, 1, 2, 3});

    assertThrows(IOException.class, () -> format.load(file));
  }

  private static float[][] sequence(float start, int steps, int elements) {
    float[][] sequence = new float[steps][elements];
    for (int step = 0; step < steps; step++) {
      for (int element = 0; element < elements; element++) {
        sequence[step][element] = start + step * elements + element;
      }
    }
    return sequence;
  }
}
