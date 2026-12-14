package dicves.jnnl.serialization;

import dicves.jnnl.data.DataSet;
import dicves.jnnl.utility.WithSupport;

import java.io.IOException;
import java.nio.file.Path;

// created by github.com/dicves-recode
// 2026 7 дек.
@WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
public interface DataSetFormat {
  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  void save(DataSet dataSet, Path path) throws IOException;

  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  DataSet load(Path path) throws IOException;

  /**
   * Загружает несколько сохранённых датасетов и склеивает их в один:
   * последовательности идут в том же порядке, что и переданные файлы.
   *
   * @throws IllegalArgumentException если датасетов нет или их схемы не совпадают
   */
  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  default DataSet loadAll(Path... paths) throws IOException {
    if (paths == null || paths.length == 0) {
      throw new IllegalArgumentException("At least one data set path is required");
    }

    DataSet merged = load(paths[0]);
    for (int i = 1; i < paths.length; i++) {
      merged.addAll(load(paths[i]));
    }
    return merged;
  }

  /**
   * Склеивает несколько сохранённых датасетов в один файл.
   *
   * @throws IllegalArgumentException если датасетов нет или их схемы не совпадают
   */
  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  default void merge(Path output, Path... inputs) throws IOException {
    save(loadAll(inputs), output);
  }
}
