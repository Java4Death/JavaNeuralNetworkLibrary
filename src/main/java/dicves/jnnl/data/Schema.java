package dicves.jnnl.data;

import dicves.jnnl.utility.WithSupport;

import java.util.Arrays;
import java.util.List;

// created by github.com/dicves-recode
// 2026 29 нояб.
@WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
public record Schema(
  List<String> elementNames
) {
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public static Schema of(String... elementNames) {
    return new Schema(Arrays.asList(elementNames));
  }

  public static Schema of(List<String> elementNames) {
    return new Schema(elementNames);
  }

  public int indexOf(String elementName) {
    if (!elementNames.contains(elementName)) return -1;
    return elementNames.indexOf(elementName);
  }

  public String nameOf(int elementIndex) {
    return elementNames.get(elementIndex);
  }

  public boolean contains(String elementName) {
    return elementNames.contains(elementName);
  }

  public int elementCount() {
    return elementNames.size();
  }
}
