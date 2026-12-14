package dicves.jnnl.training.result;

import dicves.jnnl.utility.WithSupport;

import java.util.Arrays;

// created by github.com/dicves-recode
// 2026 1 дек.
@WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
public record TrainingResult(
  // Training statistics
  float startLoss,
  float finalLoss,
  float minLoss,
  float maxLoss,
  float[] losses,

  // Time statistics
  long trainingTime, // millis
  String formattedTime, // e.g. "22m 15s 200ms"

  // Training information
  int epochsCompleted,
  float EPS // эпох в секунду, дробное: у долгих эпох оно меньше 1
) {
  /**
   * @param losses          loss по эпохам; значения после {@code epochsCompleted} отбрасываются,
   *                        так что в {@link #losses()} попадают только завершённые эпохи
   * @param epochsCompleted число полностью завершённых эпох
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public static TrainingResult of(float[] losses, long trainingTimeMillis, int epochsCompleted) {
    // при остановке раньше времени массив длиннее числа завершённых эпох
    if (losses.length != epochsCompleted) {
      losses = Arrays.copyOf(losses, epochsCompleted);
    }

    float start = epochsCompleted > 0 ? losses[0] : 0f;
    float fin = epochsCompleted > 0 ? losses[epochsCompleted - 1] : 0f;
    float min = Float.MAX_VALUE;
    // Float.MIN_VALUE — наименьшее положительное число, а не самое маленькое
    float max = -Float.MAX_VALUE;

    for (int i = 0; i < epochsCompleted; i++) {
      if (losses[i] < min) min = losses[i];
      if (losses[i] > max) max = losses[i];
    }
    if (epochsCompleted == 0) {
      min = 0f;
      max = 0f;
    }

    // короче миллисекунды таймер не различает: считаем как за 1 мс, а не делим на 0
    float seconds = Math.max(trainingTimeMillis, 1L) / 1000f;

    return new TrainingResult(
      start,
      fin,
      min,
      max,
      losses,
      trainingTimeMillis,
      formatDuration(trainingTimeMillis),
      epochsCompleted,
      epochsCompleted / seconds
    );
  }

  private static String formatDuration(long millis) {
    long minutes = millis / 60_000;
    long seconds = (millis % 60_000) / 1_000;
    long ms = millis % 1_000;

    if (minutes > 0) return String.format("%dm %ds %dms", minutes, seconds, ms);
    if (seconds > 0) return String.format("%ds %dms", seconds, ms);
    return ms + "ms";
  }
}
