package dicves.jnnl.training.result;

import dicves.jnnl.utility.WithSupport;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
class TrainingResultTest {

  @Test
  void minAndMaxCoverAllCompletedEpochs() {
    TrainingResult result = TrainingResult.of(new float[]{0.5f, 2f, 0.25f, 9f}, 1_000, 3);

    assertEquals(0.5f, result.startLoss());
    assertEquals(0.25f, result.finalLoss());
    assertEquals(0.25f, result.minLoss());
    // четвёртая эпоха не завершена и в статистику не попадает
    assertEquals(2f, result.maxLoss());
    assertArrayEquals(new float[]{0.5f, 2f, 0.25f}, result.losses());
  }

  @Test
  void maxOfZeroLossesIsZero() {
    TrainingResult result = TrainingResult.of(new float[]{0f, 0f}, 1_000, 2);

    assertEquals(0f, result.minLoss());
    assertEquals(0f, result.maxLoss());
  }

  @Test
  void epsIsFractionalForSlowEpochs() {
    TrainingResult result = TrainingResult.of(new float[]{1f}, 4_000, 1);

    assertEquals(0.25f, result.EPS(), 1e-6f);
  }

  @Test
  void epsStaysFiniteWhenTrainingTookLessThanMillisecond() {
    TrainingResult result = TrainingResult.of(new float[]{1f, 1f, 1f}, 0, 3);

    assertEquals(3_000f, result.EPS(), 1e-3f);
  }

  @Test
  void epsIsZeroWithoutCompletedEpochs() {
    TrainingResult result = TrainingResult.of(new float[5], 0, 0);

    assertEquals(0f, result.EPS());
    assertEquals(0f, result.minLoss());
    assertEquals(0f, result.maxLoss());
  }
}
