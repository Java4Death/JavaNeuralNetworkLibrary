package dicves.jnnl.training.result;

// created by github.com/dicves-recode
// 2026 1 дек.
public record EpochResult(
  int epoch,
  int totalEpochs,
  float progress, // epoch / totalEpochs
  long time,      // ms
  float loss
) {
  public EpochResult(int epoch, int totalEpochs, long time, float loss) {
    this(epoch, totalEpochs, (float) epoch / totalEpochs, time, loss);
  }
}
