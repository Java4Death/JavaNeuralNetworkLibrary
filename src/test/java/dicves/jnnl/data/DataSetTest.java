package dicves.jnnl.data;

import dicves.jnnl.utility.WithSupport;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
class DataSetTest {
  private static final Schema IN = Schema.of("x");
  private static final Schema OUT = Schema.of("y");

  @Test
  void chunksKeepOrderAndMarkNewSequences() {
    DataSet dataSet = new DataSet(IN, OUT)
      .addSequence(sequence(0, 6), sequence(100, 6))
      .addSequence(sequence(10, 4), sequence(110, 4))
      .addSequence(sequence(20, 5), sequence(120, 5));

    List<DataSet.Batch> batches = dataSet.createBatches(2, 2, false, new Random(0));

    assertEquals(3, batches.size());

    assertArrayEquals(new float[]{0, 1, 10, 11}, batches.get(0).x().data);
    assertArrayEquals(new float[]{100, 101, 110, 111}, batches.get(0).y().data);
    assertArrayEquals(new boolean[]{true, true}, batches.get(0).resets());

    assertArrayEquals(new float[]{2, 3, 12, 13}, batches.get(1).x().data);
    assertArrayEquals(new boolean[]{false, false}, batches.get(1).resets());

    // вторая строка закончила свою последовательность и взяла следующую
    assertArrayEquals(new float[]{4, 5, 20, 21}, batches.get(2).x().data);
    assertArrayEquals(new float[]{104, 105, 120, 121}, batches.get(2).y().data);
    assertArrayEquals(new boolean[]{false, true}, batches.get(2).resets());

    assertEquals(4, batches.get(0).x().numRows);
    assertEquals(1, batches.get(0).x().numCols);
  }

  @Test
  void withoutTbpttWholeSequencesGoIntoBatch() {
    DataSet dataSet = new DataSet(IN, OUT)
      .addSequence(sequence(0, 3), sequence(100, 3))
      .addSequence(sequence(10, 3), sequence(110, 3));

    List<DataSet.Batch> batches = dataSet.createBatches(2, 0, false, new Random(0));

    assertEquals(1, batches.size());
    assertArrayEquals(new float[]{0, 1, 2, 10, 11, 12}, batches.get(0).x().data);
    assertArrayEquals(new boolean[]{true, true}, batches.get(0).resets());
  }

  @Test
  void rejectsLengthsThatDoNotFit() {
    DataSet dataSet = new DataSet(IN, OUT)
      .addSequence(sequence(0, 6), sequence(100, 6))
      .addSequence(sequence(10, 4), sequence(110, 4));

    // без TBPTT длины обязаны совпадать
    assertThrows(IllegalArgumentException.class, () -> dataSet.batchSteps(0));
    // последовательность короче куска
    assertThrows(IllegalArgumentException.class, () -> dataSet.batchSteps(5));
    assertEquals(4, dataSet.batchSteps(4));

    assertThrows(IllegalArgumentException.class,
      () -> new DataSet(IN, OUT).addSequence(sequence(0, 2), sequence(0, 3)));
  }

  private static float[][] sequence(int start, int steps) {
    float[][] sequence = new float[steps][1];
    for (int step = 0; step < steps; step++) sequence[step][0] = start + step;
    return sequence;
  }
}
